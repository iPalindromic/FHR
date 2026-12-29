"""The router models, on small traces where the right pod follows from the router's own rule."""

import pytest

from fhr3.sim.engine import ROUTINGS, SimConfig, pod_shares, simulate
from fhr3.sim.routers import PodLoad, router_names
from fhr3.sim.trace import Request


def c(*names):
    return [n.encode().ljust(8, b".") for n in names]


def run(reqs, **kw):
    kw.setdefault("gpu_chunks", 64)
    kw.setdefault("host_chunks", 0)
    kw.setdefault("replicas", 4)
    return simulate(reqs, SimConfig(tokens_per_chunk=16, **kw))


def test_the_routers_have_names_and_the_old_names_are_still_there():
    assert set(router_names()) >= {"roundrobin", "random", "prefix", "session", "cacheaware", "hinted", "prefixaware", "dynamo-kv"}
    assert ROUTINGS == router_names()
    for bad in (dict(routing="kvaware"), dict(router_affinity="soft"), dict(prefix_min_match_chars=-1), dict(host_offer="all")):
        with pytest.raises(ValueError):
            SimConfig(gpu_chunks=1, host_chunks=1, **bad)


# -- the open-source vLLM router's prefix-aware rule ----------------------------------------------------------

def opening(n, own):
    """Requests that share three chunks of instructions (192 characters at 4 characters a token) and differ after."""
    return [Request(float(i), c("sys1", "sys2", "sys3", f"{own}{i}")) for i in range(n)]


def test_with_the_routers_default_every_request_of_a_shared_opening_goes_to_one_pod():
    """Without a minimum match length any shared piece is a match, so an opening that many requests share
    takes all of them to the pod that got the first."""
    res = run(opening(40, "q"), routing="prefixaware")
    assert sorted(p.requests for p in res.per_replica) == [0, 0, 0, 40]


def test_below_the_minimum_match_length_a_request_goes_to_a_pod_with_the_fewest_in_flight():
    """--prefix-min-match-length: a match shorter than it does not decide, the load does. Requests that are
    still running are what the router counts, so they spread; a match at least that long still decides."""
    busy = [Request(r.ts, r.chain, duration_s=1000.0) for r in opening(40, "q")]
    res = run(busy, routing="prefixaware", prefix_min_match_chars=256)                 # 192 characters shared: too short
    assert [p.requests for p in res.per_replica] == [10, 10, 10, 10]
    res = run(busy, routing="prefixaware", prefix_min_match_chars=192)                 # exactly long enough
    assert sorted(p.requests for p in res.per_replica) == [0, 0, 0, 40]
    conversation = [Request(float(i), c("sys1", "sys2", "sys3", "doc1", "doc2", *[f"turn{j}" for j in range(i)]), duration_s=1000.0)
                    for i in range(6)]
    res = run(conversation, routing="prefixaware", prefix_min_match_chars=256)         # five chunks shared: 320 characters
    assert sorted(p.requests for p in res.per_replica) == [0, 0, 0, 6]
    idle = run(opening(40, "q"), routing="prefixaware", prefix_min_match_chars=256)    # nothing in flight: a draw among all four
    assert min(p.requests for p in idle.per_replica) >= 3


def test_a_request_that_carries_the_routers_pieces_is_matched_on_them():
    """The router matches 128 characters of text at a time, a trace holds chunks of tokens. With the pieces
    in the trace the match is the router's own; without them it is counted in whole chunks."""
    same_text = [Request(float(i), c(f"other-chunks-{i}"), pieces=["p1", "p2", f"own{i}"]) for i in range(12)]
    res = run(same_text, routing="prefixaware", prefix_min_match_chars=256)             # two pieces match: 256 characters
    assert sorted(p.requests for p in res.per_replica) == [0, 0, 0, 12]
    busy = [Request(r.ts, r.chain, pieces=r.pieces, duration_s=1000.0) for r in same_text]
    res = run(busy, routing="prefixaware", prefix_min_match_chars=257)
    assert [p.requests for p in res.per_replica] == [3, 3, 3, 3]
    long_tokens = run(opening(40, "q"), routing="prefixaware", prefix_min_match_chars=256, chars_per_token=6.0)
    assert sorted(p.requests for p in long_tokens.per_replica) == [0, 0, 0, 40]         # three chunks are now 288 characters


# -- NVIDIA Dynamo's KV-aware rule ---------------------------------------------------------------------------

def test_dynamos_weights_decide_between_a_busy_worker_that_holds_the_prompt_and_an_idle_one():
    """The rule from Dynamo's source, by hand. Worker A runs two requests that use 14 chunks and holds the
    four chunks of the next prompt; worker B is idle. As shipped (1 and 1): A costs max(4 - 4, 0) + 14 = 14,
    B costs 4 + 4 = 8, and the prompt is computed again on B. With the weights at 8 and 4: A costs
    8 x max(4 - 16, 0) + 14 = 14, B costs 8 x 4 + 4 = 36, and it is served from A's memory."""
    reqs = [Request(0.0, c("a", "b", "c", "d"), pod="A", ttft_s=0.1, duration_s=100.0),
            Request(1.0, c(*[f"x{i}" for i in range(10)]), pod="A", ttft_s=0.1, duration_s=100.0),
            Request(2.0, c("warm"), pod="B", ttft_s=0.1, duration_s=0.2),                  # B exists, and is idle again
            Request(3.0, c("a", "b", "c", "d"), ttft_s=0.1, duration_s=1.0)]
    shipped = run(reqs, routing="dynamo-kv", replicas=2)
    assert shipped.placement == [0, 0, 1, 1] and shipped.gpu_hit_tokens == 0
    raised = run(reqs, routing="dynamo-kv", replicas=2, prefill_load_scale=8.0, overlap_credit=4.0)
    assert raised.placement == [0, 0, 1, 0] and raised.gpu_hit_tokens == 4 * 16


def test_dynamo_counts_the_prompts_still_being_computed_on_a_worker():
    """The first term of the rule: prompt chunks in prefill on the worker. Two workers each run a request of
    20 chunks; A's is still being computed. As shipped a new request of two chunks costs (20 + 2) + 22 = 44
    on A and 2 + 22 = 24 on B, so it always goes to B. With that term weighted 0 both cost 22: a draw."""
    reqs = [Request(0.0, c(*[f"long{i}" for i in range(20)]), pod="A", ttft_s=2.0, duration_s=100.0),
            Request(0.0, c(*[f"other{i}" for i in range(20)]), pod="B", ttft_s=0.1, duration_s=100.0),
            Request(1.0, c("new1", "new2"), ttft_s=0.1, duration_s=0.2)]
    shipped = {run(reqs, routing="dynamo-kv", replicas=2, seed=seed).placement[2] for seed in range(8)}
    unweighted = {run(reqs, routing="dynamo-kv", replicas=2, seed=seed, prefill_load_scale=0.0).placement[2] for seed in range(8)}
    assert shipped == {1} and unweighted == {0, 1}


def test_dynamo_told_about_the_tiers_behind_gpu_memory_sends_a_request_where_its_chunks_are_on_disk():
    """From Dynamo 1.5.1 the router is told what a vLLM worker holds in host memory and in its file tier, and takes
    those chunks off the prompt work with weights of their own. Worker A computes a prompt of four chunks; three
    other prompts then push it out of A's GPU memory (4 chunks) and host memory (4 chunks), so it is left in A's
    storage tier only. B stays idle. With the weights at 0 the router sees nothing of it on A: A costs 4 + 4 and B
    costs 4 + 4, a draw, and where it goes to B the prompt is computed again. With the disk weight at 1, A costs
    max(4 - 4, 0) + 4 = 4 against B's 8: every time to A, and served from A's disk."""
    reqs = [Request(0.0, c("a", "b", "c", "d"), pod="A", ttft_s=0.1, duration_s=0.2),
            Request(1.0, c("e", "f", "g", "h"), pod="A", ttft_s=0.1, duration_s=0.2),
            Request(2.0, c("i", "j", "k", "l"), pod="A", ttft_s=0.1, duration_s=0.2),
            Request(3.0, c("m", "n", "o", "p"), pod="A", ttft_s=0.1, duration_s=0.2),
            Request(4.0, c("warm"), pod="B", ttft_s=0.1, duration_s=0.2),
            Request(5.0, c("a", "b", "c", "d"), ttft_s=0.1, duration_s=0.2)]
    room = dict(routing="dynamo-kv", replicas=2, gpu_chunks=4, host_chunks=4, storage_chunks=100)
    blind = {run(reqs, seed=seed, **room).placement[5] for seed in range(12)}
    told = [run(reqs, seed=seed, router_disk_hit_weight=1.0, **room) for seed in range(12)]
    assert blind == {0, 1}
    assert {r.placement[5] for r in told} == {0} and all(r.storage_hit_tokens == 4 * 16 for r in told)
    # and the weights change nothing where a deployment has no tier behind GPU memory
    plain = dict(routing="dynamo-kv", replicas=2, gpu_chunks=4)
    assert run(reqs, **plain).placement == run(reqs, router_host_hit_weight=1.0, router_disk_hit_weight=1.0, **plain).placement


def test_dynamos_session_affinity_keeps_a_session_on_its_first_worker(monkeypatch):
    """Hard affinity, the only kind in Dynamo 1.4.2: later requests of a session go to the worker of its
    first, whatever the cost says. FHR's adapter uses it by naming its routing key as the session."""
    reqs = [Request(0.0, c("a", "b", "c", "d"), session="s1", pod="A", ttft_s=0.1, duration_s=100.0),
            Request(1.0, c(*[f"x{i}" for i in range(10)]), session="s2", pod="A", ttft_s=0.1, duration_s=100.0),
            Request(2.0, c("warm"), session="s3", pod="B", ttft_s=0.1, duration_s=0.2),
            Request(3.0, c("a", "b", "c", "d", "e"), session="s1", ttft_s=0.1, duration_s=1.0)]
    assert run(reqs, routing="dynamo-kv", replicas=2).placement == [0, 0, 1, 1]              # by cost: to the idle worker
    held = run(reqs, routing="dynamo-kv", replicas=2, router_affinity="session")
    assert held.placement == [0, 0, 1, 0] and held.gpu_hit_tokens == 4 * 16

    class DocumentIsTheKey:                                                                   # stands in for fhr3.affinity.RouteHints
        def key(self, tenant, chain):
            return chain[2]

    monkeypatch.setattr("fhr3.sim.routers.RouteHints", DocumentIsTheKey)
    docs = [Request(0.1 * i, c("sys1", "sys2", f"doc{i % 5}", f"q{i}"), ttft_s=0.05, duration_s=30.0) for i in range(60)]
    by_cost = run(docs, routing="dynamo-kv", replicas=3)
    keyed = run(docs, routing="dynamo-kv", replicas=3, router_affinity="hinted")
    workers_of = lambda res, d: {pod for i, pod in enumerate(res.placement) if i % 5 == d}   # noqa: E731
    assert all(len(workers_of(keyed, d)) == 1 for d in range(5))                             # FHR's key as the session: one worker a document
    assert any(len(workers_of(by_cost, d)) > 1 for d in range(5))                            # by cost alone the load spreads them


# -- what a router sees of a pod, on every pod model --------------------------------------------------------

def test_a_pods_load_is_counted_while_its_requests_run():
    load = PodLoad()
    load.track_in_use = True
    load.began(c("a", "b", "x"), uncached=3)
    load.began(c("a", "b", "y"), uncached=1)
    assert (load.inflight, load.prefill_chunks, len(load.in_use)) == (2, 4, 4)               # a, b counted once
    assert load.in_use_with(c("a", "b", "z")) == 5
    load.prefilled(3)
    load.ended(c("a", "b", "x"))
    assert (load.inflight, load.prefill_chunks, sorted(load.in_use)) == (1, 1, sorted(c("a", "b", "y")))


@pytest.mark.parametrize("more", [dict(engine="sglang", host_chunks=8), dict(ranks=2), dict(host_chunks=8, host_policy="arc")])
def test_the_new_routers_work_with_every_pod_model(more):
    """SGLang pods, pods of several engine cores and pods with host memory all show a router the same things."""
    busy = [Request(r.ts, r.chain, ttft_s=0.2, duration_s=50.0) for r in opening(24, "q")]
    spread = run(busy, routing="prefixaware", prefix_min_match_chars=256, replicas=3, **more)
    ranks = more.get("ranks", 1)
    assert [round(x, 3) for x in pod_shares(spread, ranks)] == [round(1 / 3, 3)] * 3         # by requests in flight
    together = run(busy, routing="dynamo-kv", prefill_load_scale=32.0, overlap_credit=16.0, replicas=3, **more)
    assert together.requests == 24 and max(pod_shares(together, ranks)) > 0.9                # the credit outweighs the load


def test_a_router_learns_from_requests_that_were_placed_as_routed():
    """A row that names its pod is not the router's choice, but the real router saw the request: a later row
    without a pod follows the match to where the first was sent."""
    reqs = [Request(0.0, c("sys1", "sys2", "sys3", "q0"), pod="g-2")] + opening(10, "later")
    res = run([Request(float(i), r.chain, pod=r.pod) for i, r in enumerate(reqs)], routing="prefixaware", prefix_min_match_chars=128)
    assert res.placement == [0] * 11 and res.pod_names == ["g-2"]


def test_the_replay_matrix_takes_a_router_model_and_reports_each_pods_load():
    """What the configurator reads today (run_matrix) works with the new routers: the busiest pod's share of
    the requests and of the tokens to compute stand beside the reuse."""
    from fhr3.sim.matrix import run_matrix

    busy = [Request(r.ts, r.chain, duration_s=1000.0) for r in opening(40, "q")]
    one_pod, spread = run_matrix(busy, [SimConfig(gpu_chunks=64, host_chunks=0, tokens_per_chunk=16, replicas=4, routing="prefixaware", name="default"),
                                        SimConfig(gpu_chunks=64, host_chunks=0, tokens_per_chunk=16, replicas=4, routing="prefixaware",
                                                  prefix_min_match_chars=256, name="minimum match 256")])
    assert one_pod["busiest_request_share"] == 1.0 and spread["busiest_request_share"] == 0.25
    assert one_pod["cached_share"] > spread["cached_share"] > 0                       # the price of spreading: three more first computations
    assert spread["config"]["prefix_min_match_chars"] == 256


def test_dynamos_credit_above_one_hides_the_queue_and_its_decay_or_a_credit_of_one_shows_it_again():
    """With Dynamo's overlap credit above 1, a worker that holds a request's beginning costs nothing until a long queue
    has built up on it. The scale alone (credit 1) lets the queue count from the first request, and the credit's
    decay from the second."""
    # 24 requests a second apart, none finished computing when the next arrives: three shared chunks, eight of their own.
    busy = [Request(float(i), c("sys1", "sys2", "sys3", *[f"own{i}-{j}" for j in range(8)]), ttft_s=60.0, duration_s=120.0) for i in range(24)]

    def longest_row(**kw):
        """The most requests in a row that were sent to one worker while the others had less to do."""
        placed = run(busy, routing="dynamo-kv", replicas=3, **kw).placement
        best = cur = 1
        for a, b in zip(placed, placed[1:]):
            cur = cur + 1 if a == b else 1
            best = max(best, cur)
        return best

    herded = longest_row(prefill_load_scale=32.0, overlap_credit=16.0)
    assert herded >= 6                                                      # six or more queue on one worker before the router looks elsewhere
    assert longest_row(prefill_load_scale=32.0, overlap_credit=16.0, overlap_credit_decay=1.0) <= 3
    assert longest_row(prefill_load_scale=32.0, overlap_credit=1.0) <= 2
    assert longest_row() <= 2                                               # as shipped
