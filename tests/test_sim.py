"""The tier model and replay loop, on small traces where the right answer is known by hand."""

import pytest

from fhr3.signals import Signal
from fhr3.sim.engine import SimConfig, simulate
from fhr3.sim.trace import Request, from_mooncake, infer_sessions, mark_done, read_trace, write_trace


def c(*names):
    return [n.encode().ljust(8, b".") for n in names]


def share(reqs, **kw):
    kw.setdefault("gpu_chunks", 2)
    kw.setdefault("tokens_per_chunk", 16)
    return simulate(reqs, SimConfig(**kw))


def test_repeat_within_the_gpu_cache_is_a_gpu_hit():
    r = share([Request(0, c("a", "b")), Request(1, c("a", "b", "x"))], host_chunks=4)
    assert r.gpu_hit_tokens == 2 * 16 and r.host_hit_tokens == 0
    assert r.computed_tokens == 3 * 16 and r.cached_share == pytest.approx(2 / 5)


def test_chunk_pushed_off_the_gpu_is_reloaded_from_the_host_tier():
    reqs = [Request(0, c("a", "b")), Request(1, c("x", "y")), Request(2, c("a", "b"))]
    r = share(reqs, host_chunks=8)
    assert r.host_hit_tokens == 2 * 16 and r.recomputed_tokens == 0
    none = share(reqs, host_chunks=0)
    assert none.host_hit_tokens == 0 and none.recomputed_tokens == 2 * 16


def test_threshold_stores_on_the_second_computation_only():
    reqs = [Request(0, c("a", "b")), Request(1, c("x", "y")), Request(2, c("a", "b")),
            Request(3, c("p", "q")), Request(4, c("a", "b"))]
    r = share(reqs, host_chunks=8, admission_threshold=2)
    assert r.host_hit_tokens == 2 * 16            # only the third use is served from the host tier
    assert r.recomputed_tokens == 2 * 16          # the second use paid for the admission


def test_a_prefix_is_usable_only_up_to_its_first_missing_chunk():
    reqs = [Request(0, c("a", "b", "d")), Request(1, c("x", "y", "z")), Request(2, c("a", "q", "d"))]
    r = share(reqs, gpu_chunks=3, host_chunks=8)
    assert r.host_hit_tokens == 16                # "a" only: "d" sits behind a chunk that differs


def test_storage_tier_serves_what_the_host_tier_lost():
    reqs = [Request(0, c("a", "b")), Request(1, c("p", "q")), Request(2, c("r", "s")), Request(3, c("a", "b"))]
    without = share(reqs, host_chunks=2)
    with_store = share(reqs, host_chunks=2, storage_chunks=16)
    assert without.cached_share == 0 and with_store.storage_hit_tokens == 2 * 16
    assert with_store.storage_writes == 6          # a, b, p, q, r, s written once each


def test_under_round_robin_only_a_shared_store_reaches_the_other_replica():
    reqs = [Request(0, c("a", "b")), Request(1, c("a", "b"))]         # second request lands on replica 2
    local = share(reqs, host_chunks=4, replicas=2, storage_chunks=8)
    shared = share(reqs, host_chunks=4, replicas=2, storage_chunks=8, storage_shared=True)
    assert local.cached_share == 0 and shared.storage_hit_tokens == 2 * 16
    assert [x.requests for x in shared.per_replica] == [1, 1]


def test_prefix_and_session_routing_keep_a_conversation_on_one_replica():
    reqs = [Request(float(i), c("s", "u", *[f"t{j}" for j in range(i)]), session="S") for i in range(6)]
    for routing in ("prefix", "session"):
        r = share(reqs, gpu_chunks=16, host_chunks=16, replicas=3, routing=routing)
        assert sorted(x.requests for x in r.per_replica) == [0, 0, 6]
    rr = share(reqs, gpu_chunks=16, host_chunks=16, replicas=3)
    assert [x.requests for x in rr.per_replica] == [2, 2, 2] and rr.cached_share < r.cached_share


def test_cache_aware_routing_follows_the_cache():
    reqs = [Request(0, c("a", "b", "c")), Request(10, c("a", "b", "c", "d"))]
    r = share(reqs, gpu_chunks=8, host_chunks=8, replicas=2, routing="cacheaware")
    assert r.gpu_hit_tokens == 3 * 16


def test_second_write_policy_writes_only_what_the_fleet_computed_before():
    reqs = [Request(0, c("a", "b")), Request(10, c("p", "q")), Request(20, c("r", "s")), Request(30, c("a", "b")),
            Request(40, c("t", "u")), Request(50, c("v", "w")), Request(60, c("a", "b"))]
    r = share(reqs, host_chunks=2, storage_chunks=16, storage_write="second", refresh_s=1.0)
    assert r.storage_writes == 2 and r.storage_hit_tokens == 2 * 16   # stored at the second computation


def test_end_of_session_signal_makes_room_for_a_live_session():
    live = [Request(0, c("L1", "L2"), session="L", signal=Signal(done=False)),
            Request(100, c("L1", "L2", "L3"), session="L", signal=Signal(done=False))]
    one_offs = [Request(10.0 + i, c(f"o{i}a", f"o{i}b"), session=f"O{i}", signal=Signal(done=True)) for i in range(20)]
    reqs = sorted(live + one_offs, key=lambda r: r.ts)
    lru = share(reqs, host_chunks=4)
    sig = share(reqs, host_chunks=4, host_policy="return", signals="full")
    assert lru.host_hit_tokens == 0 and sig.host_hit_tokens == 2 * 16


def test_offload_cap_keeps_a_one_off_tail_out_of_the_host_tier():
    reqs = [Request(0, c("t1", "t2", "x1", "x2"), session="A", max_offload_tokens=32),
            Request(1, c("p", "q", "r", "s"), session="B"),
            Request(2, c("t1", "t2", "x1", "x2"), session="A")]
    r = share(reqs, gpu_chunks=4, host_chunks=16, signals="full")
    assert r.host_hit_tokens == 2 * 16            # the template came back; the tail was never offloaded


def test_config_is_validated():
    for bad in (dict(routing="nearest"), dict(host_policy="mru"), dict(storage_write="some"), dict(signals="yes")):
        with pytest.raises(ValueError):
            SimConfig(gpu_chunks=1, host_chunks=1, **bad)


# -- traces ----------------------------------------------------------------------

def test_trace_round_trip(tmp_path):
    reqs = [Request(1.5, c("a", "b"), tenant="t", session="s1", turn=2, signal=Signal(done=True), max_offload_tokens=64)]
    p = tmp_path / "t.jsonl"
    write_trace(str(p), reqs)
    back = list(read_trace(str(p)))
    assert back[0].chain == reqs[0].chain and back[0].signal.done is True
    assert (back[0].session, back[0].turn, back[0].max_offload_tokens) == ("s1", 2, 64)


def test_sessions_are_inferred_from_lineage_and_branches_are_new_sessions():
    reqs = [Request(0, c("sys", "a1", "tail")),                    # conversation A
            Request(1, c("sys", "b1", "tail2")),                   # shares only the template: new session
            Request(2, c("sys", "a1", "a2", "tail3"))]             # A continues: all but A's last chunk
    infer_sessions(reqs)
    assert reqs[0].session == reqs[2].session != reqs[1].session
    assert [r.turn for r in reqs] == [1, 1, 2]
    mark_done(reqs)
    assert [r.signal.done for r in reqs] == [False, True, True]


def test_mooncake_conversion(tmp_path):
    p = tmp_path / "m.jsonl"
    p.write_text('{"timestamp": 1500, "input_length": 900, "output_length": 5, "hash_ids": [0, 7]}\n'
                 '{"timestamp": 2500, "input_length": 1400, "output_length": 5, "hash_ids": [0, 7, 9]}\n')
    reqs = from_mooncake(str(p))
    assert reqs[0].ts == 1.5 and reqs[1].chain[:2] == reqs[0].chain and len(reqs[1].chain[0]) == 16


# -- engine cores inside a replica ----------------------------------------------------------------

def test_engine_cores_inside_a_replica_each_have_their_own_cache():
    """vLLM data parallel: one replica, several engine cores, requests spread over them inside the
    replica."""
    import dataclasses

    from fhr3.ids import DeploymentSpec
    from fhr3.sim.matrix import base_config

    def conversation(n):                                     # n requests, each extending the last
        return [Request(ts=float(i), chain=[bytes([7, j]) for j in range(i + 1)]) for i in range(n)]

    one = SimConfig(gpu_chunks=1000, host_chunks=1000, tokens_per_chunk=16)
    two = dataclasses.replace(one, ranks=2)
    solo, split = simulate(conversation(40), one), simulate(conversation(40), two)
    assert len(split.per_replica) == 2 and len(solo.per_replica) == 1
    assert [p.requests for p in split.per_replica] == [20, 20]                 # the cores take turns
    assert split.cached_tokens < solo.cached_tokens                           # each turn finds the turn before last
    # two cores in one replica behave as two replicas behind round-robin routing
    assert split.cached_tokens == simulate(conversation(40), dataclasses.replace(one, replicas=2)).cached_tokens

    # routing chooses the replica; the core inside it is not the router's to choose
    fleet = dataclasses.replace(one, replicas=2, ranks=2, routing="prefix")
    res = simulate(conversation(40), fleet)
    assert len(res.per_replica) == 4
    assert sorted(p.requests for p in res.per_replica) == [0, 0, 20, 20]       # one conversation: one replica, both its cores

    spec = DeploymentSpec(name="d", model_id="m", block_size=16, bytes_per_token=1000, gpu_cache_tokens=1600,
                          host_bytes=16000 * 10, data_parallel=2, replicas=3, routing="affinity")
    assert (base_config(spec, "replica").replicas, base_config(spec, "replica").ranks) == (1, 2)
    assert (base_config(spec, "fleet").replicas, base_config(spec, "fleet").ranks) == (3, 2)
    assert base_config(dataclasses.replace(spec, engine="sglang", hash_algo="sglang-native"), "fleet").ranks == 1
    import pytest
    with pytest.raises(ValueError):
        SimConfig(gpu_chunks=1, host_chunks=1, ranks=0)


def test_the_collector_listens_to_every_engine_core_of_its_replica(tmp_path, monkeypatch):
    import json as _json
    import os as _os

    from fhr3.collector.service import CollectorConfig

    dep = tmp_path / "deployment.json"
    dep.write_text(_json.dumps({"name": "d", "model_id": "m", "block_size": 16, "data_parallel": 2}))
    for name in [n for n in _os.environ if n.startswith("FHR3_")]:
        monkeypatch.delenv(name)
    monkeypatch.setenv("FHR3_DEPLOYMENT_FILE", str(dep))
    monkeypatch.setenv("FHR3_ANALYZER_URL", "http://x")
    monkeypatch.setenv("FHR3_REPLAY_PORT", "5657")
    assert CollectorConfig.from_env().ranks == 2                 # from the deployment description
    monkeypatch.setenv("FHR3_RANKS", "4")
    assert CollectorConfig.from_env().ranks == 4                 # unless the operator says otherwise


# -- what a request offers to host memory ------------------------------------------------------------------

def test_arc_keeps_a_beginning_that_a_second_request_used_from_gpu_memory():
    """vLLM offers a request's whole prompt to host memory, so a chunk the request found in GPU memory counts
    as used there too, and ARC keeps what was used twice. With the computed chunks only, ARC never hears of
    uses that GPU memory served and behaves like LRU."""
    reqs = [Request(0, c("s1", "s2", "a")), Request(1, c("s1", "s2", "b"))]              # the second finds s1, s2 in GPU memory
    reqs += [Request(2.0 + i, c(f"o{i}a", f"o{i}b")) for i in range(6)]                  # twelve chunks nobody uses again
    reqs += [Request(10, c("s1", "s2", "c"))]
    run = lambda **kw: share(reqs, gpu_chunks=4, host_chunks=6, **kw)                    # noqa: E731
    assert run(host_policy="arc").host_hit_tokens == 2 * 16                              # s1, s2 outlived the twelve
    assert run(host_policy="arc", host_offer="computed").host_hit_tokens == 0            # computed chunks only: ARC as LRU
    assert run(host_policy="lru").host_hit_tokens == 0                                   # LRU drops them either way


def test_a_chunk_found_in_gpu_memory_that_host_memory_dropped_is_stored_again():
    """The other half of offering the whole prompt: host memory gets back a chunk it had evicted while the
    chunk was still in GPU memory, the next time a request uses it."""
    from fhr3.sim.engine import SimResult, _Env, _key, _Replica

    reqs = [Request(0, c("a", "b")), Request(1, c("x", "y")), Request(2, c("m", "n")), Request(3, c("a", "b"))]
    held = {}
    for offer in ("prompt", "computed"):
        rep = _Replica("r0", SimConfig(gpu_chunks=6, host_chunks=4, tokens_per_chunk=16, host_offer=offer), _Env(), None, None)
        for i, r in enumerate(reqs):
            rep.serve(i, r, SimResult())
        assert rep.res.gpu_hit_tokens == 2 * 16                                           # the last request needed nothing computed
        held[offer] = [name for name in ("a", "b", "x", "y", "m", "n") if rep.mgr.ready(_key(c(name)[0]))]
    assert held["prompt"] == ["a", "b", "m", "n"] and held["computed"] == ["x", "y", "m", "n"]


def test_the_threshold_counts_a_request_served_from_gpu_memory_as_an_offer():
    """With the whole prompt offered, the second request that carries a chunk is its second offer even when
    GPU memory served it, so the chunk is in host memory when GPU memory has lost it."""
    reqs = [Request(0, c("a", "b")), Request(1, c("a", "b")), Request(2, c("x", "y")), Request(3, c("a", "b"))]
    assert share(reqs, host_chunks=8, admission_threshold=2).host_hit_tokens == 2 * 16
    assert share(reqs, host_chunks=8, admission_threshold=2, host_offer="computed").host_hit_tokens == 0


# -- policies by name ----------------------------------------------------------------------------------------

def test_host_policies_are_chosen_by_name_and_the_old_names_still_work():
    """A policy to be judged is registered once and needs no change to the pod model."""
    from fhr3.sim.policies import make_policy, policy_names, register_policy

    assert set(policy_names()) >= {"lru", "arc", "return", "reuse", "bound"}
    reqs = [Request(0, c("a", "b")), Request(1, c("x", "y")), Request(2, c("a", "b"))]
    for name in ("lru", "arc", "return", "reuse"):
        assert share(reqs, host_chunks=8, host_policy=name, signals="identity").host_hit_tokens == 2 * 16
    assert type(make_policy("arc", 8, SimConfig(gpu_chunks=1, host_chunks=8), lambda: 0.0)).__name__ == "ARCCachePolicy"
    built = []

    def never_evicts(chunks, cfg, clock):                                                  # a policy of one's own: vLLM's LRU, counted
        built.append(chunks)
        return make_policy("lru", chunks, cfg, clock)

    register_policy("test-only-counted-lru", never_evicts)
    assert share(reqs, host_chunks=8, host_policy="test-only-counted-lru", replicas=2).requests == 3 and built == [8, 8]
    with pytest.raises(ValueError):
        register_policy("lru", never_evicts)                                               # a name is given once
    with pytest.raises(ValueError):
        SimConfig(gpu_chunks=1, host_chunks=1, host_policy="not-registered")


# -- the per-pod bound ---------------------------------------------------------------------------------------

def grow(*parts):
    """A chain whose every chunk stands for everything before it, as prefix IDs do."""
    import hashlib

    out, acc = [], b""
    for p in parts:
        acc = hashlib.blake2b(acc + p.encode(), digest_size=8).digest()
        out.append(acc)
    return out


def test_the_bound_is_taken_pod_by_pod_from_the_requests_each_pod_was_sent():
    """One pooled cache sees every repeat, so for a group it bounds nothing. Pod by pod, a repeat that was
    sent to another pod has to be computed, and so has one the pod had no room to keep."""
    from fhr3.analyzer.ceiling import ceiling, pod_bound

    reqs = [Request(0, grow("a", "b")), Request(1, grow("x", "y")), Request(2, grow("a", "b"))]
    one = pod_bound(reqs, [0, 0, 0], pods=1, room_chunks=2)
    assert (one["computed_chunks"], one["hit_chunks"], one["new_chunks"]) == (4, 2, 4)     # x, y are not worth the room
    assert pod_bound(reqs, [0, 0, 0], pods=1, room_chunks=1)["computed_chunks"] == 5       # room for a only: b is computed again
    assert pod_bound(reqs, [0, 0, 0], pods=1, room_chunks=0)["computed_chunks"] == 6
    split = pod_bound(reqs, [0, 0, 1], pods=2, room_chunks=100)                            # the repeat went to the other pod
    assert split["computed_chunks"] == 6 and [p["requests"] for p in split["pods"]] == [2, 1]
    assert ceiling(reqs, 200)["share"] == pytest.approx(2 / 6)                             # the pooled ceiling still calls it a hit


def test_no_policy_computes_fewer_tokens_than_the_bound_for_its_placement():
    """What the bound is for: every policy, with or without requests that overlap and answers that take room,
    stays at or above it. Random traffic over shared beginnings, small rooms, three policies, both offer rules."""
    import random

    from fhr3.analyzer.ceiling import pod_bound

    rng = random.Random(3)
    reqs, t = [], 0.0
    for i in range(400):
        t += rng.expovariate(2.0)
        app = rng.randrange(6)
        doc = rng.randrange(8)
        parts = [f"app{app}-{j}" for j in range(4)] + [f"doc{app}-{doc}-{j}" for j in range(rng.randint(1, 6))] + [f"own{i}"]
        reqs.append(Request(t, grow(*parts), session=f"s{app}-{doc}", turn=1))
    timed = [Request(r.ts, r.chain, session=r.session, turn=1, ttft_s=0.2, duration_s=rng.uniform(0.3, 3.0), output_tokens=rng.randint(1, 60))
             for r in reqs]
    for trace in (reqs, timed):
        for gpu, host in ((6, 0), (8, 12), (20, 40)):
            base = dict(gpu_chunks=gpu, host_chunks=host, tokens_per_chunk=16, replicas=3, signals="identity")
            for policy in ("lru", "arc", "reuse"):
                for offer in ("prompt", "computed"):
                    res = simulate(trace, SimConfig(host_policy=policy, host_offer=offer, **base))
                    floor = pod_bound(trace, res.placement, 3, gpu + host)["computed_chunks"] * 16
                    assert res.computed_tokens >= floor, (policy, offer, gpu, host)
            bound = simulate(trace, SimConfig(host_policy="bound", **base))
            assert bound.computed_tokens == pod_bound(trace, bound.placement, 3, gpu + host)["computed_chunks"] * 16


def test_the_bound_is_a_policy_name_and_reports_one_room_per_pod():
    """host_policy="bound" replays the placement and returns the fewest tokens the pods could have computed:
    hits are from the pod's one room of GPU and host memory, not from a tier."""
    reqs = [Request(0, grow("a", "b")), Request(1, grow("a", "b")), Request(2, grow("x", "y")), Request(3, grow("x", "y")),
            Request(4, grow("a", "b")), Request(5, grow("a", "b", "c"))]
    res = share(reqs, gpu_chunks=1, host_chunks=1, host_policy="bound", replicas=2)         # round robin: pod 0 gets a.., x.., a..
    assert res.placement == [0, 1, 0, 1, 0, 1]
    # pod 0: a b | x y | a b with room for two: a, b kept, x, y computed. pod 1: a b | x y | a b c: the same, and c is new
    assert (res.computed_tokens, res.room_hit_tokens) == ((4 + 5) * 16, (2 + 2) * 16)
    assert res.gpu_hit_tokens == res.host_hit_tokens == 0 and res.cached_share == pytest.approx(4 / 13)
    assert [p.computed_tokens for p in res.per_replica] == [4 * 16, 5 * 16] and res.recomputed_tokens == 0
    lru = share(reqs, gpu_chunks=1, host_chunks=1, replicas=2)
    assert lru.computed_tokens > res.computed_tokens                                        # a real pod of that size does worse


# -- replay as routed ----------------------------------------------------------------------------------------

def test_a_request_goes_to_the_pod_its_trace_row_names():
    """A capture that says which pod served a request is replayed with that placement, whatever the router
    model would have chosen: the pods' memory can then be judged apart from the router model."""
    reqs = [Request(float(i), c("a", "b", f"t{i}"), pod="g-3" if i != 2 else "g-0") for i in range(5)]
    res = share(reqs, gpu_chunks=8, host_chunks=8, replicas=4)                               # round robin would deal them in turn
    assert res.placement == [0, 0, 1, 0, 0] and res.pod_names == ["g-3", "g-0"]
    assert [p.requests for p in res.per_replica] == [4, 1, 0, 0]
    assert res.gpu_hit_tokens == 3 * 2 * 16                                                  # the three later requests on g-3 found a, b
    by_router = share(reqs, gpu_chunks=8, host_chunks=8, replicas=4, replay_as_routed=False)
    assert by_router.placement == [0, 1, 2, 3, 0] and by_router.pod_names == []
    mixed = [Request(0, c("a")), Request(1, c("a"), pod="g-1"), Request(2, c("a"))]         # rows without a pod go by the router
    assert share(mixed, host_chunks=4, replicas=3).placement == [0, 0, 2]
    with pytest.raises(ValueError):
        share(reqs, gpu_chunks=8, host_chunks=8, replicas=1)                                 # two pods named, one configured


# -- time per chunk per tier, and requests that overlap -----------------------------------------------------

def test_a_run_reports_the_prompt_processing_time_and_a_storage_hit_is_not_free():
    """With a time per chunk for each tier the replay says how long the prompts took, so a tier that is
    slower than computing again shows as a loss. Without them nothing changes and the time is zero."""
    reqs = [Request(0, c("a", "b")), Request(10, c("p", "q")), Request(20, c("r", "s")), Request(30, c("a", "b"))]
    times = dict(gpu_compute_ms_per_chunk=5.0, host_load_ms_per_chunk=1.0, storage_fetch_ms_per_chunk=50.0)
    plain = share(reqs, host_chunks=2, storage_chunks=16)
    timed = share(reqs, host_chunks=2, storage_chunks=16, **times)
    assert plain.prompt_ms == 0.0 and plain.storage_hit_tokens == 2 * 16
    assert timed.as_dict() == dict(plain.as_dict(), prompt_ms=6 * 5.0 + 2 * 50.0)            # six computed, two fetched
    no_storage = share(reqs, host_chunks=2, **times)
    assert no_storage.prompt_ms == 8 * 5.0 < timed.prompt_ms                                 # computing them again was faster
    from_host = share([Request(0, c("a", "b")), Request(10, c("x", "y")), Request(20, c("a", "b"))], host_chunks=8, **times)
    assert from_host.prompt_ms == 4 * 5.0 + 2 * 1.0
    assert [p.prompt_ms for p in from_host.per_replica] == [22.0]


def test_a_running_request_keeps_its_chunks_in_gpu_memory():
    """Requests that overlap: vLLM cannot evict the chunks of a request that is still running. One at a time,
    the same three requests lose the first one's chunks to the second."""
    def trace(duration):
        return [Request(0, c("a", "b"), duration_s=duration), Request(1, c("p", "q", "r", "s")), Request(2, c("a", "b", "z"))]

    assert share(trace(10.0), gpu_chunks=4, host_chunks=0).gpu_hit_tokens == 2 * 16
    assert share(trace(None), gpu_chunks=4, host_chunks=0).gpu_hit_tokens == 0


def test_chunks_can_be_reused_from_the_moment_their_request_is_scheduled():
    """vLLM enters a chunk in its table when it gives it room, before it is computed. A request that arrives
    while another is still computing the same beginning is served from it."""
    reqs = [Request(0.0, c("a", "b"), ttft_s=1.0, duration_s=2.0), Request(0.5, c("a", "b", "x"))]
    res = share(reqs, gpu_chunks=8, host_chunks=0)
    assert res.gpu_hit_tokens == 2 * 16 and res.computed_tokens == 3 * 16


def test_an_answer_takes_gpu_room_chunk_by_chunk_and_goes_first():
    """An answer being generated takes room that cached prompts lose, a chunk at a time between the first
    token and the end; once the request has ended the answer's chunks are evicted before its prompt's."""
    def probe(at, answer):
        return [Request(0, c("a", "b", "d")),
                Request(1, c("x", "y"), ttft_s=0.0, duration_s=4.0, output_tokens=answer),      # four chunks over four seconds
                Request(at, c("a", "b", "d"))]

    assert share(probe(1.5, 64), gpu_chunks=6, host_chunks=0).gpu_hit_tokens == 3 * 16          # one chunk of the answer so far
    assert share(probe(2.5, 64), gpu_chunks=6, host_chunks=0).gpu_hit_tokens == 2 * 16          # two: the prompt's tail went
    assert share(probe(4.5, 64), gpu_chunks=6, host_chunks=0).gpu_hit_tokens == 0               # all four
    assert share(probe(4.5, None), gpu_chunks=6, host_chunks=0).gpu_hit_tokens == 3 * 16        # a trace without answers: as before
    ended = [Request(0, c("a", "b"), output_tokens=32), Request(1, c("x", "y")), Request(2, c("p", "q")), Request(3, c("a", "b"))]
    assert share(ended, gpu_chunks=6, host_chunks=0).gpu_hit_tokens == 2 * 16                    # p, q took the answer's place, not a, b


def test_times_are_estimated_when_the_trace_has_none():
    """Without recorded times the per-chunk times and the time per answer token say how long a request runs,
    so requests overlap; with neither, every request is over before the next arrives."""
    from fhr3.sim.trace import run_times

    r = Request(0, c("a", "b"), output_tokens=100)
    assert run_times(r) == (0.0, 0.0)
    assert run_times(r, prompt_ms=40.0, output_ms_per_token=20.0) == (0.04, 0.04 + 2.0)
    assert run_times(Request(0, c("a"), ttft_s=0.3, duration_s=1.5, output_tokens=100), 40.0, 20.0) == (0.3, 1.5)   # recorded wins
    reqs = [Request(0, c("a", "b"), output_tokens=100), Request(1, c("p", "q", "r", "s")), Request(2, c("a", "b", "z"))]
    assert share(reqs, gpu_chunks=11, host_chunks=0).gpu_hit_tokens == 2 * 16
    assert share(reqs, gpu_chunks=4, host_chunks=0).gpu_hit_tokens == 0                           # over at once: a, b evicted
    assert share(reqs, gpu_chunks=4, host_chunks=0, output_ms_per_token=50.0).gpu_hit_tokens == 2 * 16   # still running at 2 s: kept


def test_trace_round_trip_keeps_what_the_deployment_did_with_a_request(tmp_path):
    """The richer capture: the pod, the answer's length, the two times, what the engine reported as cached,
    and the router's own pieces survive writing and reading; a request served wholly from cache is a row too."""
    reqs = [Request(1.5, c("a", "b"), pod="g-2", output_tokens=180, ttft_s=0.31, duration_s=5.2, cached_tokens=32, pieces=[11, 12, 13]),
            Request(2.5, c("a", "b"))]
    p = tmp_path / "t.jsonl"
    write_trace(str(p), reqs)
    back = list(read_trace(str(p)))
    assert (back[0].pod, back[0].output_tokens, back[0].ttft_s, back[0].duration_s, back[0].cached_tokens) == ("g-2", 180, 0.31, 5.2, 32)
    assert back[0].pieces == [11, 12, 13] and back[1].pod is None and back[1].duration_s is None
    res = share(back, gpu_chunks=8, host_chunks=0)
    assert res.recorded_cached_tokens == 32 and res.gpu_hit_tokens == 32                          # the replay agrees with the engine


# -- one call for a candidate --------------------------------------------------------------------------------

def test_a_candidate_is_judged_by_tokens_computed_and_each_pods_share():
    """What the configurator can call: a router with its settings, a policy and the pods' memory in, the prompt
    tokens computed and each pod's share of the prompt tokens out, as means over the seeds."""
    from fhr3.sim.judge import judge_settings

    reqs = [Request(float(i), c("sys1", "sys2", "sys3", f"own{i}")) for i in range(40)]
    out = judge_settings(reqs, pods=4, gpu_chunks=16, host_chunks=16, policy="lru", router="prefixaware",
                         router_settings={"prefix_min_match_chars": 0}, seeds=(1, 2, 3))
    assert out["prompt_tokens"] == 40 * 4 * 16 and len(out["runs"]) == 3
    assert out["pod_prompt_shares"] == [1.0, 0.0, 0.0, 0.0] and out["busiest_pod_prompt_share"] == 1.0   # the default: all on one pod
    assert out["computed_tokens"] == (3 + 40) * 16 and out["computed_share"] == pytest.approx(43 / 160)
    spread = judge_settings(reqs, pods=4, gpu_chunks=16, host_chunks=16, router="roundrobin")
    assert spread["pod_prompt_shares"] == [0.25] * 4 and spread["computed_tokens"] == (4 * 3 + 40) * 16
    floor = judge_settings(reqs, pods=4, gpu_chunks=16, host_chunks=16, router="roundrobin", policy="bound")
    assert floor["computed_tokens"] == spread["computed_tokens"]                                   # nothing left to gain by retention
    with pytest.raises(ValueError):
        judge_settings(reqs, pods=4, gpu_chunks=16, host_chunks=16, seeds=())


def test_storage_order_read_with_weight_one_is_last_use_order():
    """FHR 3.2's trial order for a full storage tier ("read": chunks never read back go first) is the last-use order
    exactly when the weight is 1, and never computes more than writing order on a trace where chunks are read back."""
    from fhr3.sim.engine import SimConfig, simulate
    from fhr3.sim.trace import Request

    def chain(conv: int, n: int) -> list:
        return [f"c{conv}-{i}".encode() for i in range(n)]

    reqs, t = [], 0.0
    for rnd in range(6):                                   # conversations 0..2 come back every round, 3.. never do
        for conv in (0, 1, 2):
            reqs.append(Request(ts=t, chain=chain(conv, 6 + rnd), tenant="t", session=f"s{conv}", turn=rnd + 1)); t += 1.0
        for one in range(4):
            reqs.append(Request(ts=t, chain=chain(100 + rnd * 10 + one, 8), tenant="t", session=f"o{rnd}-{one}", turn=1)); t += 1.0
    base = dict(gpu_chunks=8, host_chunks=8, tokens_per_chunk=16, storage_chunks=40, storage_write="all", replicas=1)
    used = simulate(reqs, SimConfig(storage_order="used", **base))
    same = simulate(reqs, SimConfig(storage_order="read", storage_unread_weight=1.0, **base))
    read = simulate(reqs, SimConfig(storage_order="read", storage_unread_weight=4.0, **base))
    written = simulate(reqs, SimConfig(storage_order="written", **base))
    assert same.computed_tokens == used.computed_tokens
    assert read.computed_tokens <= used.computed_tokens <= written.computed_tokens
