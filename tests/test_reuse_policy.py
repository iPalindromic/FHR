"""ReuseAwarePolicy against vLLM's cache-policy interface (vendored), rule by rule.

The policy keeps the chunks most likely to be loaded from host memory again, by any request. Much reuse is
between different requests that share a beginning, not a conversation coming back; the last tests replay
such traffic through the simulator against vLLM's own orders.
"""

import random

import pytest

from fhr3._compat import ensure_vllm

ensure_vllm()

from vllm.v1.kv_offload.base import ReqContext, make_offload_key  # noqa: E402
from vllm.v1.kv_offload.cpu.policies.base import CachePolicy, ChunkStatus  # noqa: E402

from fhr3 import signals  # noqa: E402
from fhr3.policy.vllm_reuse_policy import OWN, SHARED, ReuseAwarePolicy, ReuseModel, ReuseSettings  # noqa: E402
from fhr3.sim.engine import SimConfig, simulate  # noqa: E402
from fhr3.sim.trace import Request  # noqa: E402

TPC = 16


class Harness:
    """Drives a policy the way vLLM's CPU offload manager does: a request loads the chunks of its
    beginning that the tier holds, then stores the chunks it had to compute."""

    def __init__(self, capacity=8, **settings):
        self.now = 0.0
        settings.setdefault("refresh_s", 0.0)
        self.policy = ReuseAwarePolicy(capacity, settings=ReuseSettings(**settings), clock=lambda: self.now, background=False)
        self.capacity, self.n, self.next_id = capacity, 0, 0

    def key(self, name):
        return make_offload_key(name.encode().ljust(8, b"."), 0)

    def request(self, chain, **sig):
        """One request whose prompt is the chunks ``chain``. Returns (chunks loaded, stored or not)."""
        self.n += 1
        params = signals.attach(None, signals.Signal(**sig)) if sig else None
        ctx = ReqContext(req_id=f"r{self.n}", kv_transfer_params=params)
        keys = [self.key(x) for x in chain]
        for i, k in enumerate(keys):
            ctx.set_offload_key_position(k, (i + 1) * TPC)
        hit = 0
        while hit < len(keys) and self.policy.get(keys[hit]) is not None:
            hit += 1
        reused, new = keys[:hit], keys[hit:]
        if reused:
            self.policy.on_request_access(reused, ctx)
        stored = True
        if new:
            self.policy.on_store_miss(new, ctx)
            self.policy.on_request_access(new, ctx)
            need = len(self.policy.res) + len(new) - self.capacity
            if need > 0:
                out = self.policy.evict(need, set(keys))
                stored = out is not None
            if stored:
                for k in new:
                    c = ChunkStatus(self.next_id); self.next_id += 1
                    self.policy.insert(k, c, ctx)
                    c.ref_cnt = 0
                    self.policy.mark_evictable(k)
        self.policy.on_request_finished((tuple(keys),), set(new) if stored else set(), set(reused), ctx)
        return hit, stored

    def has(self, name):
        return self.policy.get(self.key(name)) is not None

    def held(self, names):
        return [x for x in names if self.has(x)]


def chain(prefix, n, start=0):
    return [f"{prefix}{i}" for i in range(start, start + n)]


def test_is_a_vllm_cache_policy_and_basic_bookkeeping():
    h = Harness()
    assert isinstance(h.policy, CachePolicy)
    assert h.request(["a1", "a2"], session="A") == (0, True)
    assert h.has("a1") and h.has("a2") and h.policy.stats["policy"] == "reuse"
    h.policy.remove(h.key("a2"))
    assert not h.has("a2")
    h.policy.clear()
    assert not h.has("a1") and h.policy.evict(0, set()) == []


def test_a_chunk_is_never_evicted_while_a_held_chunk_depends_on_it():
    """A chunk is only usable if every chunk before it is held. Whatever the scores say, eviction takes the
    end of a chain first; under random traffic no held chunk is ever left without the one before it."""
    h = Harness(capacity=24)
    rng = random.Random(3)
    docs = {d: chain(f"d{d}_", 6) for d in range(5)}
    for i in range(400):
        h.now += rng.uniform(0.5, 30.0)
        d = rng.randrange(5)
        prompt = docs[d][: rng.randint(2, 6)] + [f"q{i}_{j}" for j in range(rng.randint(1, 4))]
        h.request(prompt, session=f"s{i}", app=f"app{d % 2}")
        for k, c in h.policy.res.items():
            assert c.parent is None or c.parent in h.policy.res, "a held chunk lost the chunk before it"
            assert c.kids == sum(1 for o in h.policy.res.values() if o.parent == k)
    assert len(h.policy.res) <= 24 and h.policy.stats["evicted"] > 100 and h.policy.stats["errors"] == 0


def test_the_shared_part_of_an_application_is_learned_and_outlives_the_requests_own_text():
    """An API application: every request is the same instructions (4 chunks) and then text of its own (4 chunks),
    and no request ever comes back. The policy is told nothing but a label. It learns how deep requests of the
    application reuse what earlier ones left, and when room is needed the requests' own text goes, not the
    instructions."""
    h = Harness(capacity=16)
    instructions = chain("t", 4)
    for i in range(40):
        h.now += 20.0
        h.request(instructions + chain(f"u{i}_", 4), session=f"s{i}", app="api")
    assert h.policy._shared_depth("api") == 4 * TPC                      # learned from the requests themselves
    assert h.held(instructions) == instructions
    shared = [c for c in h.policy.res.values() if c.cls[0] == SHARED]
    assert len(shared) == 4 and all(c.cls == (SHARED, "api") for c in shared)
    # a different application's text arrives in bulk: the instructions are still there afterwards
    for i in range(30):
        h.now += 20.0
        h.request(chain(f"x{i}_", 6), session=f"o{i}", app="other")
        h.now += 20.0
        hit, _ = h.request(instructions + chain(f"v{i}_", 2), session=f"p{i}", app="api")
        assert hit == 4, f"the instructions were evicted at round {i}"


def test_a_chunk_evicted_and_then_needed_again_teaches_the_policy():
    """Evicting too early must be noticed, or it reinforces itself (nothing is reused because nothing is kept).
    The policy remembers what it evicted; storing such a chunk again counts as the tier having been needed."""
    h = Harness(capacity=4)
    h.request(chain("a", 4), session="A", app="x")
    h.now += 40.0
    h.request(chain("b", 4), session="B", app="y")                       # a's chunks are evicted
    assert not h.has("a0") and h.key("a0") in h.policy.ghost
    h.policy.model.invalidate()
    before = h.policy.model.hazard((OWN, "x", 1), 3)                     # idle for 60 to 120 seconds
    h.now += 40.0
    h.request(chain("a", 4), session="C", app="x")                       # ... and are needed again, 80 seconds after their last use
    assert h.policy.stats["evicted_then_needed"] == 4
    h.policy.model.invalidate()
    assert h.policy.model.hazard((OWN, "x", 1), 3) > before
    assert all(c.shared for k, c in h.policy.res.items() if k in {h.key(x) for x in chain("a", 4)})   # another conversation used them


def test_a_refused_store_is_remembered_so_that_refusing_does_not_feed_itself():
    """A class whose chunks are refused is never seen to be loaded from the tier. If nothing else were counted,
    it would look worthless for ever. A refused chunk that a later request has to compute again counts as needed."""
    h = Harness(capacity=6, min_class_support=4.0)
    m = h.policy.model
    for _ in range(60):
        m.advance((OWN, "hot", 1), -1, 1); m.returned((OWN, "hot", 1), 1)
        m.advance((OWN, "cold", 1), -1, 8)
    h.request(chain("h", 6), session="H", app="hot")
    h.now += 2.0
    assert h.request(chain("c", 3), session="C1", app="cold") == (0, False)     # refused ...
    assert h.key("c0") in h.policy.ghost
    m.invalidate()
    before = m.hazard((OWN, "cold", 1), 1)
    for i in range(12):                                                         # ... and needed again and again
        h.now += 20.0
        h.request(chain("c", 3), session=f"C{i + 2}", app="cold")
    m.invalidate()
    assert h.policy.stats["evicted_then_needed"] >= 3 and m.hazard((OWN, "cold", 1), 1) > before


def test_done_and_ephemeral_release_a_conversations_own_chunks_but_not_shared_ones():
    h = Harness(capacity=12)
    h.request(chain("t", 3) + chain("a", 3), session="A", app="x")
    h.now += 5.0
    h.request(chain("t", 3) + chain("b", 3), session="B", app="x")       # t is now shared
    h.now += 5.0
    h.request(chain("t", 3) + chain("a", 3) + ["a_end"], session="A", app="x", done=True)
    assert h.policy.stats["done_marks"] == 1
    h.now += 5.0
    h.request(chain("z", 5), session="Z", app="y")                       # room is needed: A's chunks go first
    assert h.held(chain("t", 3)) == chain("t", 3) and h.held(chain("b", 3)) == chain("b", 3)
    assert not h.has("a_end") and len(h.held(chain("a", 3))) < 3
    # a session that returns after "done" is live again
    h.request(chain("t", 3) + chain("c", 2), session="A", app="x")
    assert h.policy.sess["A"].done is False


def test_keep_tokens_and_an_expected_return_are_honoured():
    h = Harness(capacity=8)
    h.request(chain("a", 4), session="A", app="x", keep_tokens=2 * TPC)  # the client compacted: only two chunks survive
    h.request(chain("b", 3), session="B", app="x", expected_return_s=30.0)
    h.now += 1.0
    h.request(chain("c", 3), session="C", app="x")
    assert h.held(chain("a", 4)) == ["a0", "a1"] and h.held(chain("b", 3)) == chain("b", 3)
    h.now += 1.0
    stored = h.request(chain("d", 6), session="D", app="x")[1]           # B is held: D may not displace it
    assert h.held(chain("b", 3)) == chain("b", 3) or not stored


def test_new_chunks_are_not_stored_when_they_are_worth_less_than_what_they_would_displace():
    h = Harness(capacity=8, min_class_support=4.0)
    m = h.policy.model
    for _ in range(50):                                                  # application "hot": its chunks are loaded again soon
        m.advance((OWN, "hot", 1), -1, 1); m.returned((OWN, "hot", 1), 1)
    for _ in range(50):                                                  # application "cold": never
        m.advance((OWN, "cold", 1), -1, 8)
    h.request(chain("h", 8), session="H", app="hot")
    h.now += 2.0
    hit, stored = h.request(chain("c", 4), session="C", app="cold")
    assert not stored and h.policy.stats["stores_skipped"] == 1 and h.held(chain("h", 8)) == chain("h", 8)
    h.now += 2.0
    assert h.request(chain("g", 4), session="G", app="hot")[1]           # an equal may displace an older equal


def test_with_a_tier_behind_host_memory_no_store_is_refused():
    """vLLM brings a chunk back from a lower tier through host memory, by the same call as a store. A refusal
    there makes the pod compute a chunk it holds on disk."""
    def cold_after_hot(**settings):
        h = Harness(capacity=8, min_class_support=4.0, **settings)
        m = h.policy.model
        for _ in range(50):
            m.advance((OWN, "hot", 1), -1, 1); m.returned((OWN, "hot", 1), 1)
        for _ in range(50):
            m.advance((OWN, "cold", 1), -1, 8)
        h.request(chain("h", 8), session="H", app="hot")
        h.now += 2.0
        return h, h.request(chain("c", 4), session="C", app="cold")[1]

    h, stored = cold_after_hot()                                         # as shipped: the store is refused
    assert not stored and h.policy.stats["stores_skipped"] == 1 and h.policy.stats["refuse_stores"] == 1
    h, stored = cold_after_hot(refuse_stores=False)                      # a tier behind host memory: room is made
    assert stored and h.policy.stats["stores_skipped"] == 0 and h.policy.stats["refuse_stores"] == 0
    assert h.held(chain("c", 4)) == chain("c", 4) and len(h.held(chain("h", 8))) == 4
    assert h.held(chain("h", 8)) == chain("h", 4)                        # and what goes is a chain's end, not its beginning


def test_the_refusal_setting_is_read_from_the_environment(monkeypatch):
    assert ReuseSettings.from_env().refuse_stores is True
    for word in ("0", "false", "No", "off"):
        monkeypatch.setenv("FHR3_POLICY_REFUSE_STORES", word)
        assert ReuseSettings.from_env().refuse_stores is False
    monkeypatch.setenv("FHR3_POLICY_REFUSE_STORES", "1")
    assert ReuseSettings.from_env().refuse_stores is True


def test_the_chunks_of_a_refused_store_are_named_for_the_collector(tmp_path):
    """vLLM publishes no event for a store that did not happen: the policy's stats file names the chunks."""
    import base64
    import json

    from fhr3.policy.vllm_reuse_policy import _Stats

    h = Harness(capacity=8, min_class_support=4.0, stats_path=str(tmp_path / "stats.json"))
    m = h.policy.model
    for _ in range(50):
        m.advance((OWN, "hot", 1), -1, 1); m.returned((OWN, "hot", 1), 1)
    for _ in range(50):
        m.advance((OWN, "cold", 1), -1, 8)
    h.request(chain("h", 8), session="H", app="hot")
    h.now += 2.0
    assert not h.request(chain("c", 4), session="C", app="cold")[1]
    _Stats(h.policy).once()
    pub = json.loads((tmp_path / "stats.json").read_text())["refused"]
    blob = base64.b64decode(pub["hashes"])
    assert pub["total"] == 4 and pub["hash_bytes"] == 8
    # the last 8 bytes of the block hash inside each key (the key ends with 4 bytes of group index)
    assert [blob[i:i + 8] for i in range(0, len(blob), 8)] == [h.key(x)[-12:-4] for x in chain("c", 4)]
    h.now += 2.0
    assert h.request(chain("g", 4), session="G", app="hot")[1]           # a store that goes through names nothing
    assert h.policy.refusals.published()["total"] == 4


def test_choosing_victims_never_stops_the_tier():
    """vLLM calls evict from its scheduler. If scoring fails, the oldest chunks go and the store proceeds."""
    h = Harness(capacity=4)
    h.request(chain("a", 4), session="A")
    h.now += 1.0
    h.policy._evict = lambda n, protected: (_ for _ in ()).throw(RuntimeError("boom"))
    hit, stored = h.request(chain("b", 2), session="B")
    assert stored and h.policy.stats["errors"] == 1 and not h.has("a3") and h.has("a0")
    # and a failure in any other hook is swallowed, with the request served
    h.policy._begin = lambda ctx: (_ for _ in ()).throw(RuntimeError("boom"))
    ctx = ReqContext(req_id="x", kv_transfer_params=None)
    h.policy.on_request_access([h.key("a0")], ctx)
    h.policy.on_request_finished(((),), set(), set(), ctx)
    assert h.policy.stats["errors"] >= 3
    assert h.policy.stats["evict_calls"] >= 1 and h.policy.stats["evict_seconds"] >= 0.0


def test_touch_of_vllm_0_33_is_taken_as_a_request_access():
    """vLLM 0.33.0 (NVIDIA Dynamo 1.7.1's workers) requires ``touch`` of a policy and reports a request's reads through
    it; vLLM 0.34 reports them through on_request_access. The policy must load in both and treat the two alike."""
    a, b = Harness(8), Harness(8)
    for h in (a, b):
        h.request(chain("a", 4), session="A")
        h.now += 1.0
    ctx_a, ctx_b = (ReqContext(req_id="x", kv_transfer_params=None) for _ in range(2))
    a.policy.touch([a.key("a0"), a.key("a1")], ctx_a)
    b.policy.on_request_access([b.key("a0"), b.key("a1")], ctx_b)
    for h, ctx in ((a, ctx_a), (b, ctx_b)):
        h.policy.on_request_finished(((h.key("a0"), h.key("a1")),), set(), {h.key("a0"), h.key("a1")}, ctx)
    numbers = lambda h: {k: v for k, v in h.policy.stats.items() if isinstance(v, int)}
    assert a.policy.stats["errors"] == 0 and numbers(a) == numbers(b)
    assert "touch" in ReuseAwarePolicy.__dict__


def test_the_model_borrows_from_the_parent_class_and_forgets():
    m = ReuseModel(min_support=20.0, half_life_s=600.0)
    assert m.parent((OWN, "app", 3)) == (OWN, 3) and m.parent((OWN, 3)) == (OWN,) and m.parent((OWN,)) is None
    assert m.parent((SHARED, "app")) == (SHARED,) and m.parent((SHARED,)) is None
    for _ in range(200):
        m.advance((SHARED, "a"), -1, 1); m.returned((SHARED, "a"), 1)     # shared chunks of a: needed again within 30 s
        m.advance((OWN, "a", 1), -1, 8)                                   # own chunks of a: never
    # an application nobody has seen scores like the pooled class of its kind, not like nothing
    assert m.effective((SHARED, "new")) == (SHARED,) and m.effective((SHARED, "a")) == (SHARED, "a")
    assert m.score((SHARED, "new"), 0.0) == m.score((SHARED,), 0.0) > 10 * m.score((OWN, "new", 1), 0.0)
    # the counts reach every parent
    assert m.ar[(SHARED,)][1] == 200 and m.ar[None][1] == 400 and m.rt[None][1] == 200
    # old evidence fades and classes without any are dropped
    m.decay(0.0); m.decay(6000.0)
    assert m.ar[(SHARED,)][1] < 1.0 and (SHARED, "a") not in m.ar


def api_traffic(seed=1, requests=3000, apps=12, shared=20, own=30):
    """Requests that each stand alone: an application's instructions, then text nobody sends again."""
    rng = random.Random(seed)
    out, t = [], 0.0
    weights = [1.0 / (i + 1) for i in range(apps)]
    for i in range(requests):
        t += rng.expovariate(4.0)
        a = rng.choices(range(apps), weights)[0]
        ids = [f"app{a}:{j}" for j in range(shared + a)] + [f"r{i}:{j}" for j in range(rng.randint(own // 2, own))]
        chain_, acc = [], b""
        for x in ids:
            acc = __import__("hashlib").blake2b(acc + x.encode(), digest_size=16).digest()
            chain_.append(acc)
        out.append(Request(ts=t, chain=chain_, tenant="t", session=f"c{i}", turn=1, app=f"app{a}"))
    return out


@pytest.mark.parametrize("host_chunks", [300, 1200])
def test_on_single_request_traffic_it_computes_less_than_vllms_own_orders_and_the_return_aware_policy(host_chunks):
    """The shape production API traffic has: no request returns, and all reuse is between requests that share a
    beginning. The return-aware policy, which asks whether a conversation returns, has nothing to go on there.

    What is asserted: with host memory short, a clear lead over LRU and the return-aware policy, and no more
    computed than under vLLM's ARC order; with room for nearly everything, nothing lost against any of them."""
    reqs = api_traffic()
    computed = {}
    for policy in ("lru", "arc", "return", "reuse"):
        cfg = SimConfig(gpu_chunks=250, host_chunks=host_chunks, tokens_per_chunk=16, host_policy=policy, replicas=2,
                        routing="prefix", signals="none" if policy in ("lru", "arc") else "identity")
        computed[policy] = simulate(reqs, cfg).computed_tokens
    best_other = min(computed["lru"], computed["arc"], computed["return"])
    if host_chunks == 300:                                               # memory short: clearly ahead of LRU and the return-aware policy,
        assert computed["reuse"] < 0.97 * min(computed["lru"], computed["return"])
        assert computed["reuse"] <= computed["arc"]                      # and not behind ARC
    else:                                                                # room for nearly everything: nothing to gain, and nothing lost
        assert computed["reuse"] < computed["lru"] and computed["reuse"] <= 1.005 * best_other
