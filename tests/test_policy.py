"""ReturnAwarePolicy against vLLM's cache-policy interface (vendored), rule by rule."""

import pytest

from fhr3._compat import ensure_vllm

ensure_vllm()

from vllm.v1.kv_offload.base import ReqContext, make_offload_key  # noqa: E402
from vllm.v1.kv_offload.cpu.policies.base import CachePolicy, ChunkStatus  # noqa: E402

from fhr3 import signals  # noqa: E402
from fhr3.buckets import NB  # noqa: E402
from fhr3.policy.return_model import ReturnModel  # noqa: E402
from fhr3.policy.vllm_return_policy import PolicySettings, ReturnAwarePolicy  # noqa: E402

TPC = 16


class Harness:
    """Drives a policy the way vLLM's CPU offload manager does."""

    def __init__(self, capacity=8, **settings):
        self.now = 0.0
        self.policy = ReturnAwarePolicy(capacity, settings=PolicySettings(refresh_s=0.0, **settings),
                                        clock=lambda: self.now, background=False)
        self.capacity, self.n, self.next_id = capacity, 0, 0

    def key(self, name):
        return make_offload_key(name.encode().ljust(8, b"."), 0)

    def request(self, names, reuse=(), **sig):
        """Store chunks ``names`` (in prefix order) for one request. Returns True if stored."""
        self.n += 1
        params = signals.attach(None, signals.Signal(**sig)) if sig else None
        ctx = ReqContext(req_id=f"r{self.n}", kv_transfer_params=params)
        keys = [self.key(x) for x in names]
        for i, k in enumerate([self.key(x) for x in reuse] + keys):
            ctx.set_offload_key_position(k, (i + 1) * TPC)
        if reuse:
            self.policy.on_request_access([self.key(x) for x in reuse], ctx)
        stored = True
        if keys:
            self.policy.on_store_miss(keys, ctx)
            self.policy.on_request_access(keys, ctx)
            need = len(self.policy.chunks) + len(keys) - self.capacity
            if need > 0:
                out = self.policy.evict(need, set(keys))
                stored = out is not None
            if stored:
                for k in keys:
                    c = ChunkStatus(self.next_id); self.next_id += 1
                    self.policy.insert(k, c, ctx)
                    c.ref_cnt = 0
                    self.policy.mark_evictable(k)
        self.policy.on_request_finished((tuple(keys),), set(keys) if stored else set(), {self.key(x) for x in reuse}, ctx)
        return stored

    def has(self, name):
        return self.policy.get(self.key(name)) is not None


def test_is_a_vllm_cache_policy_and_basic_bookkeeping():
    h = Harness()
    assert isinstance(h.policy, CachePolicy)
    assert h.request(["a1", "a2"], session="A")
    assert h.has("a1") and h.has("a2")
    h.policy.remove(h.key("a2"))
    assert not h.has("a2")
    h.policy.clear()
    assert not h.has("a1") and h.policy.evict(0, set()) == []


def test_done_session_is_released_before_an_older_live_one():
    h = Harness(capacity=4)
    h.request(["a1", "a2"], session="A", done=False)
    h.now = 50
    h.request(["b1", "b2"], session="B", done=True)          # B is more recent, but it has ended
    h.now = 51
    assert h.request(["c1", "c2"], session="C", done=False)
    assert h.has("a1") and h.has("a2")
    assert not h.has("b1") and not h.has("b2")


def test_deepest_chunk_of_a_session_goes_first():
    h = Harness(capacity=3)
    h.request(["a1", "a2", "a3"], session="A")
    h.now = 600
    assert h.request(["b1"], session="B")
    assert h.has("a1") and h.has("a2") and not h.has("a3")   # what remains is still a usable prefix


def test_store_is_skipped_when_incoming_scores_lower_and_nothing_changes():
    h = Harness(capacity=2)
    h.request(["a1", "a2"], session="A", done=False)
    h.now = 1
    before = dict(h.policy.chunks)
    assert h.request(["e1"], session="E", ephemeral=True) is False     # rule 4: evict() returned None
    assert dict(h.policy.chunks) == before                             # and it was atomic
    assert h.policy.stats["stores_skipped"] == 1
    # ... and the chunk that was not stored is named for the collector, which gets no event for it
    assert h.policy.refusals.published() == {"total": 1, "hash_bytes": 8,
                                             "hashes": __import__("base64").b64encode(h.key("e1")[-12:-4]).decode()}


def test_refusals_keep_the_most_recent_and_count_all():
    from fhr3.policy.refusals import Refusals

    r = Refusals(keep=3)
    r.add(bytes([i]) * 8 + b"\0\0\0\0" for i in range(5))
    r.add(["short", 7, b"tiny"])                                       # not vLLM offload keys: not counted
    pub = r.published()
    assert pub["total"] == 5 and __import__("base64").b64decode(pub["hashes"]) == b"".join(bytes([i]) * 8 for i in (2, 3, 4))


def test_keep_tokens_releases_what_lies_beyond():
    h = Harness(capacity=4)
    h.request(["a1", "a2", "a3", "a4"], session="A")
    h.now = 5
    h.request([], reuse=["a1"], session="A", keep_tokens=2 * TPC)      # the client compacted to two chunks
    assert h.request(["b1", "b2"], session="B")
    assert h.has("a1") and h.has("a2") and not h.has("a3") and not h.has("a4")


def test_explicit_hold_outranks_a_more_recent_unheld_session():
    h = Harness(capacity=4)
    h.request(["a1", "a2"], session="A", expected_return_s=300, expires_s=900)
    h.now = 100
    h.request(["b1", "b2"], session="B")
    h.now = 101
    assert h.request(["c1", "c2"], session="C")
    assert h.has("a1") and h.has("a2") and not h.has("b1")


def test_an_expiry_alone_is_a_release_deadline_not_a_hold():
    h = Harness(capacity=4)
    h.request(["a1", "a2"], session="A", expires_s=900)                # the adapter's default, no expected return
    h.now = 100
    h.request(["b1", "b2"], session="B")
    h.now = 101
    assert h.request(["c1", "c2"], session="C")
    assert not h.has("a2") and h.has("b1")                             # A competed on its learned score, and was older
    assert h.policy.stats["held_chunks"] == 0


def test_hold_ends_at_expiry():
    h = Harness(capacity=4)
    h.request(["a1", "a2"], session="A", expected_return_s=30, expires_s=60)
    h.now = 100                                                       # past the expiry
    h.request(["b1", "b2"], session="B")
    h.now = 101
    assert h.request(["c1", "c2"], session="C")
    assert not h.has("a1") and not h.has("a2")


def test_signal_budget_demotes_the_farthest_expected_return():
    h = Harness(capacity=6, signal_share=0.34)                         # holds may take two chunks
    h.request(["n1", "n2"], session="near", tenant="t", expected_return_s=10, expires_s=3000)
    h.request(["f1", "f2"], session="far", tenant="t", expected_return_s=2000, expires_s=3000)
    h.now = 1
    h.request(["u1", "u2"], session="U")                               # no signal at all
    h.now = 2
    assert h.request(["x1", "x2"], session="X")
    assert h.has("n1") and h.has("n2")                                 # inside the budget: still held
    assert h.policy.stats["over_budget_sessions"] >= 1
    assert not (h.has("f1") and h.has("f2") and h.has("u1") and h.has("u2"))


def test_without_session_identity_it_orders_by_idle_age_and_skips_nothing():
    h = Harness(capacity=4)
    for i in range(60):                                                # enough requests to judge
        h.now = float(i)
        assert h.request([f"p{i}"]) is True
    assert h.policy.degraded
    assert all(h.has(f"p{i}") for i in range(56, 60)) and not h.has("p0")
    assert h.policy.stats["stores_skipped"] == 0


def test_chunk_reused_by_a_second_session_becomes_a_template_and_goes_last():
    h = Harness(capacity=3)
    h.request(["t1", "a1"], session="A", done=False)
    h.now = 1
    h.request(["b1"], reuse=["t1"], session="B", done=False)           # B reuses A's first chunk
    assert h.key("t1") in h.policy.tpl
    h.now = 200
    assert h.request(["c1"], session="C", done=False)
    assert h.has("t1")


def test_a_template_nobody_uses_any_more_goes_before_a_waiting_conversation():
    """Two users open with the same question by chance. If the chunks they share were protected for
    good, such chunks would come to fill the tier, stores would be refused and live conversations
    discarded. Protection lasts only while a chunk is in use."""
    h = Harness(capacity=4)
    h.request(["q1"], session="A", done=False)
    h.now = 1
    h.request(["b1"], reuse=["q1"], session="B", done=False)           # a second user, the same opening
    assert h.key("q1") in h.policy.tpl
    h.now = 280
    h.request(["c1", "c2"], session="C", done=False)                   # the tier is full: q1 b1 c1 c2
    h.now = 310                                                         # q1 was last used 309 s ago
    assert h.request(["d1"], session="D", done=False)
    assert not h.has("q1") and h.has("b1") and h.has("c1") and h.has("c2") and h.has("d1")
    assert h.policy.stats["templates_aged"] == 1 and h.policy.stats["stores_skipped"] == 0
    assert h.key("q1") not in h.policy.tpl


def test_a_template_in_steady_use_keeps_its_protection_and_an_aged_one_regains_it_on_use():
    h = Harness(capacity=4, template_idle_s=100.0)
    h.request(["sys"], session="A", done=False)
    for i, t in enumerate(range(50, 1000, 50)):                        # some session uses it every 50 s
        h.now = t
        assert h.request([f"u{i}"], reuse=["sys"], session=f"S{i}", done=True)
        assert h.has("sys") and h.key("sys") in h.policy.tpl
    assert h.policy.stats["templates_aged"] == 0
    h.now = 1200                                                        # nobody for 250 s: no longer protected
    h.request([], session="idle-check", done=False)
    assert h.key("sys") not in h.policy.tpl and h.key("sys") in h.policy.rel and h.has("sys")
    h.now = 1201
    h.request([], reuse=["sys"], session="Z", done=False)              # used again before it was discarded
    assert h.key("sys") in h.policy.tpl and h.key("sys") not in h.policy.rel
    h.now = 1202
    assert h.request(["z1", "z2", "z3"], session="Z2", done=False) and h.has("sys")


def _tier_of_one_template_and_one_held_chunk(uses=0, **settings):
    """Host memory with room for two chunks: t1, which sessions A and B both used (a template), and b1 of
    session B, which said it will be back (a hold, so no ordinary session may evict it). ``uses`` more
    requests then use t1, early on."""
    h = Harness(capacity=2, **settings)
    h.request(["t1"], session="A", done=False)
    h.now = 1
    h.request(["b1"], reuse=["t1"], session="B", expected_return_s=1000.0)
    assert h.key("t1") in h.policy.tpl
    for i in range(uses):
        h.now = 2 + i
        h.request([], reuse=["t1"], session=f"S{i}", done=True)
    return h


def test_a_template_few_requests_use_makes_room_for_a_conversation_likely_to_return():
    """Rule 7, nothing is exempt. If a template in use were no victim at all, a tier full of templates
    and holds would skip every store until the templates had been idle for five minutes."""
    h = _tier_of_one_template_and_one_held_chunk(template_idle_s=10_000.0)    # so that t1 is not released by age
    h.now = 2000                                                       # t1: two requests, the last 1,999 s ago
    assert h.policy._tpl_rate(h.key("t1"), h.now) == pytest.approx(2 / 2004)
    assert h.request(["c1"], session="C", done=False)                  # stored, in t1's place
    assert not h.has("t1") and h.has("b1") and h.has("c1")
    assert h.policy.stats["templates_evicted"] == 1 and h.policy.stats["stores_skipped"] == 0
    assert h.key("t1") not in h.policy.tpl and h.key("t1") not in h.policy.tpl_use


def test_a_template_many_requests_use_is_kept_and_the_store_is_skipped():
    h = _tier_of_one_template_and_one_held_chunk(uses=38)              # 40 requests in the first 40 s
    assert h.policy.tpl_use[h.key("t1")][1] == 40                      # each request counted once
    h.now = 280
    assert not h.request(["c1"], session="C", done=False)
    assert h.has("t1") and h.has("b1") and not h.has("c1")
    assert h.policy.stats["templates_evicted"] == 0 and h.policy.stats["stores_skipped"] == 1
    # A hold outranks sessions, and a nearer return outranks a farther one: D takes B's place.
    # It does not outrank a template that many requests use.
    h.now = 281
    assert h.request(["d1"], session="D", expected_return_s=30.0)
    assert h.has("t1") and h.has("d1") and not h.has("b1") and h.policy.stats["templates_evicted"] == 0


def test_a_template_a_request_used_a_moment_ago_is_never_the_victim():
    h = _tier_of_one_template_and_one_held_chunk()
    h.now = 280
    h.request([], reuse=["t1"], session="Z", done=True)                # in use right now
    h.now = 281
    assert not h.request(["c1"], session="C", done=False)
    assert h.has("t1") and h.policy.stats["stores_skipped"] == 1


def test_admission_compares_with_the_request_that_is_storing_not_the_one_seen_last():
    """evict() is not told which request it makes room for. If the policy took the request it saw
    first most recently, a request that began before another and stored after it would be judged by the
    other's score. Here the other is a one-off request (score 0), and X's store would be skipped."""
    h = Harness(capacity=2)
    h.request(["l1", "l2"], session="L", done=False)
    h.now = 200
    p = h.policy
    x = ReqContext(req_id="x", kv_transfer_params=signals.attach(None, signals.Signal(session="X", done=False)))
    y = ReqContext(req_id="y", kv_transfer_params=signals.attach(None, signals.Signal(session="Y", ephemeral=True)))
    kx = [h.key("x1")]
    x.set_offload_key_position(kx[0], TPC)
    p.on_request_access([], x)                                         # X is first seen, at its lookup
    p.on_request_access([], y)                                         # then Y, a one-off request
    assert p.cur == "Y"
    p.on_store_miss(kx, x)                                             # X goes on to store
    p.on_request_access(kx, x)
    assert p.cur == "X"
    out = p.evict(1, set(kx))
    assert out is not None and [k for k, _ in out] == [h.key("l2")]    # L, idle for 200 s, scores below X
    assert p.stats["stores_skipped"] == 0


def test_a_new_return_table_takes_the_place_of_the_last_and_local_evidence_stays():
    """The analyzer publishes its table again every half minute. Added on top of the last, each copy
    would grow the table (200, 400, 600 in the first bucket after three loads) until it outweighed
    what the replica had learned from its own traffic."""
    m = ReturnModel()
    m.advance((3,), -1, 0); m.returned((3,), 0)                        # the replica's own evidence: one session, back at once
    table = {"3": {"at_risk": [1000.0] * NB, "returned": [900.0] + [0.0] * (NB - 1)}}
    for _ in range(3):
        m.load_priors(table)
    assert m.ar[(3,)][0] == pytest.approx(201.0) and m.rt[(3,)][0] == pytest.approx(181.0)
    assert m.ar[None][0] == pytest.approx(201.0) and m.rt[None][0] == pytest.approx(181.0)
    m.load_priors({"3": {"at_risk": [100.0] * NB, "returned": [0.0] * NB}})     # the next table says otherwise
    assert m.ar[(3,)][0] == pytest.approx(101.0) and m.rt[(3,)][0] == pytest.approx(1.0)
    assert m.hazard((3,), 0) < 0.2
    m.load_priors({})                                                  # no table: only what it learned itself
    assert m.ar[(3,)][0] == pytest.approx(1.0) and m.rt[(3,)][0] == pytest.approx(1.0)
    assert m.ar[None][0] == pytest.approx(1.0)


def test_a_request_that_stores_and_reuses_nothing_still_ends_its_session():
    """The client's close is a one-character request kept away from host memory: it has no chunk.
    vLLM still hands it to the policy when it finishes."""
    h = Harness(capacity=4)
    h.request(["a1", "a2"], session="A", done=False)
    h.now = 1
    h.request(["b1", "b2"], session="B", done=False)
    h.now = 2
    h.request([], session="B", done=True)                               # B's user closed the window
    assert h.policy.stats["done_marks"] == 1
    h.now = 3
    assert h.request(["c1", "c2"], session="C", done=False)
    assert h.has("a1") and h.has("a2") and not h.has("b1") and not h.has("b2")   # B went, though A is older


def test_an_ended_mark_is_not_learned_as_a_return():
    """A close reaches the policy as a request of its session a few seconds after the last turn.
    Counted as that session returning, with every ending marked, it would teach the model that
    all sessions return within seconds."""
    h = Harness(capacity=64)
    for i in range(20):                                                 # twenty one-turn sessions, each closed 10 s later
        h.now = i * 100.0
        h.request([f"s{i}"], session=f"S{i}", done=False)
        h.now += 10.0
        h.request([], session=f"S{i}", done=True)
    m = h.policy.model
    assert sum(sum(v) for v in m.rt.values()) == 0                      # nobody came back
    assert sum(m.ar[("live", 1)]) >= 20                                 # and all twenty were seen idle after turn 1
    assert h.policy.stats["done_marks"] == 20 and h.policy.stats["returns_after_done"] == 0
    # a real second turn is still a return, and a real last turn marked done at the time is one too
    h.now = 5000.0
    h.request(["x1"], session="X", done=False)
    h.now = 5060.0
    h.request(["x2"], reuse=["x1"], session="X", done=True)
    assert sum(m.rt[None]) == 1 and sum(m.rt[("live", 1)]) == 1         # one return, in the pool and in its class
    assert h.policy.sess["X"].turns == 2 and h.policy.sess["S19"].turns == 1  # a mark is not a turn


def test_return_after_done_is_counted_and_the_session_is_live_again():
    h = Harness(capacity=4)
    h.request(["a1", "a2"], session="A", done=True)
    h.now = 20
    h.request(["a3"], reuse=["a1", "a2"], session="A", done=False)
    assert h.policy.stats["returns_after_done"] == 1
    h.now = 21
    assert h.request(["b1"], session="B", done=True) and h.has("a1") and h.has("a3")


def test_leased_chunks_are_passed_over():
    class Leased(ChunkStatus):
        retained = True

    h = Harness(capacity=2)
    h.request(["a1"], session="A", done=True)
    k = h.key("a2"); ctx = ReqContext(req_id="lease"); c = Leased(99)
    h.policy.insert(k, c, ctx); c.ref_cnt = 0; h.policy.mark_evictable(k)
    out = h.policy.evict(1, set())
    assert out is not None and out[0][0] == h.key("a1")


# -- the return model ------------------------------------------------------------

def test_model_with_one_class_orders_like_lru():
    m = ReturnModel()
    for _ in range(200):                                               # returns thin out with age
        m.advance((1,), -1, 0); m.returned((1,), 0)
    for _ in range(200):
        m.advance((1,), -1, NB - 1)
    scores = [m.index((1,), age) for age in (1, 20, 100, 500, 3000)]
    assert scores == sorted(scores, reverse=True)


def test_model_separates_classes_and_shrinks_small_ones_toward_the_pool():
    m = ReturnModel()
    for _ in range(300):
        m.advance(("live",), -1, 2); m.returned(("live",), 2)          # always back within a minute
        m.advance(("done",), -1, NB - 1)                               # never back
    assert m.index(("live",), 5) > 20 * m.index(("done",), 5)
    assert m.index(("new",), 5) == pytest.approx(m.index(None, 5), rel=0.2)   # no data: the pooled estimate


def test_priors_seed_the_model_and_bad_input_is_ignored():
    m = ReturnModel()
    m.load_priors({"3": {"at_risk": [1000.0] * NB, "returned": [900.0] + [0.0] * (NB - 1)},
                   "x": {"at_risk": [1], "returned": [1]}, "4": {"at_risk": "no"}})
    assert m.hazard((3,), 0) > 0.8
    assert m.ar[(3,)][0] == pytest.approx(200.0)                       # scaled down so local data soon wins


def test_score_table_tracks_the_exact_index():
    m = ReturnModel()
    for _ in range(100):
        m.advance((2,), -1, 3); m.returned((2,), 3)
    for age in (0, 10, 70, 130, 2000):
        assert m.score((2,), age) == pytest.approx(m.index((2,), age), rel=0.6)
    m.advance((2,), -1, 0); m.invalidate()
    assert m.score((2,), 0) == pytest.approx(m.index((2,), 0))


def test_a_chunk_released_twice_is_evicted_once():
    """Under overload requests of one session overtake each other: the session is marked done,
    comes back and is marked done again, and its chunks stand twice in the release queue. Taking
    one twice would raise inside vLLM's scheduler, where an exception ends the engine."""
    h = Harness(capacity=6)
    h.request(["a1", "a2"], session="A", done=True)
    h.now = 20
    h.request(["a3"], reuse=["a1", "a2"], session="A", done=False)          # it came back
    h.now = 21
    h.request([], reuse=["a1", "a2", "a3"], session="A", done=True)         # and ended again
    queued = list(h.policy.released)
    assert queued.count(h.key("a1")) == 2                                   # queued twice: the case under test
    h.now = 22
    assert h.request(["b1", "b2", "b3", "b4", "b5", "b6"], session="B")     # three victims wanted, three chunks to give
    assert not h.has("a1") and not h.has("a2") and not h.has("a3") and h.has("b6")
    assert h.policy.stats["evicted"] == 3 and len(h.policy.chunks) == 6


def test_evict_passes_over_queue_entries_whose_chunk_is_gone():
    h = Harness(capacity=4)
    h.request(["a1", "a2"], session="A", done=True)
    h.policy.released.append(h.key("zz"))                                   # a stale entry, however it got there
    h.policy.rel.add(h.key("zz"))
    h.now = 5
    assert h.request(["b1", "b2", "b3", "b4"], session="B")
    assert h.has("b4") and not h.has("a1")


def test_a_fault_while_choosing_victims_skips_the_store_instead_of_raising():
    """The policy runs inside vLLM's scheduler: an exception there ends the engine."""
    h = Harness(capacity=2)
    h.request(["a1", "a2"], session="A", done=True)

    def broken(n, protected):
        raise KeyError(b"gone")

    h.policy._evict = broken
    assert h.policy.evict(1, set()) is None                    # vLLM reads None as "do not store"
    assert h.policy.stats["errors"] == 1
    assert h.has("a1") and h.has("a2")                         # nothing was half done


def test_random_out_of_order_traffic_never_faults_the_policy():
    """Requests of one session overtaking each other, sessions marked done more than once, chunks
    shared, one-off requests, holds: whatever the order, choosing victims must not fault (the
    fault is contained, so it would show only in the counter) and the books must balance."""
    import random

    rng = random.Random(20261128)
    for trial in range(30):
        h = Harness(capacity=rng.choice([6, 12, 24]))
        sessions: dict = {}
        for step in range(400):
            h.now += rng.choice([0.0, 0.1, 1.0, 5.0, 40.0])
            sid = f"s{rng.randrange(12)}"
            have = sessions.setdefault(sid, [])
            reuse = have[:rng.randint(0, len(have))] if rng.random() < 0.8 else []
            new = [f"{sid}-{trial}-{step}-{j}" for j in range(rng.randint(0, 4))]
            if rng.random() < 0.15 and sessions:                       # text another session already holds
                other = rng.choice(list(sessions.values()))
                reuse = other[:rng.randint(0, len(other))]
            sig = {"session": sid}
            kind = rng.random()
            if kind < 0.35:
                sig["done"] = True
            elif kind < 0.5:
                sig["done"] = False
            elif kind < 0.6:
                sig["ephemeral"] = True
            elif kind < 0.75:
                sig.update(expected_return_s=rng.choice([1.0, 30.0]), expires_s=rng.choice([5.0, 120.0]))
            if kind > 0.97:
                sig = {}                                               # a request with no identity at all
            if h.request(new, reuse=[x for x in reuse if h.has(x)], **sig):
                have.extend(new)
            sessions[sid] = [x for x in have if h.has(x)]
            p = h.policy
            assert p.stats.get("errors", 0) == 0, (trial, step)
            assert len(p.chunks) <= h.capacity
            assert all(k in p.chunks for k in p.rel), (trial, step)    # nothing released that is not held
            assert all(k in p.chunks for k in p.tpl), (trial, step)
