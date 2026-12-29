"""Ceiling, replay matrix, recommendation, rendered settings and canary verification."""

import json
import os

import pytest

from fhr3.analyzer.ceiling import ceiling, ceilings, shared_chunks
from dataclasses import replace

from fhr3.configurator.recommend import Budget
from fhr3.configurator.recommend import recommend as recommend_unmeasured
from fhr3.configurator.render import render
from fhr3.configurator.verify import cached_share, parse_prometheus, verify
from fhr3.ids import DeploymentSpec
from fhr3.sim.engine import SimConfig, simulate
from fhr3.sim.matrix import FP8_ROW, base_config, build_matrix, run_matrix
from fhr3.sim.trace import Request, infer_sessions


def c(*names):
    return [n.encode().ljust(8, b".") for n in names]


def recommend(spec, rows, budget=None, **kw):
    """Most tests below are about the other rules, so their storage tiers have been timed and give a chunk back
    faster than the GPU computes it (1 ms against 4). The fetch-speed rule has tests of its own."""
    budget = budget or Budget()
    if budget.storage_fetch_ms_per_chunk is None and budget.gpu_compute_ms_per_chunk is None:
        budget = replace(budget, storage_fetch_ms_per_chunk=1.0, gpu_compute_ms_per_chunk=4.0)
    return recommend_unmeasured(spec, rows, budget, **kw)


def spec(**kw):
    d = dict(name="d", model_id="m", block_size=16, bytes_per_token=1000, gpu_cache_tokens=64 * 16,
             host_bytes=200 * 16 * 1000, replicas=1)
    d.update(kw)
    return DeploymentSpec(**d)


def conversations(n=30, turns=3, shared=2):
    """n conversations over a shared template, turns interleaved so history must outlive other traffic."""
    reqs = []
    for turn in range(turns):
        for s in range(n):
            chain = c(*[f"sys{i}" for i in range(shared)], *[f"s{s}t{j}" for j in range(turn + 1)], f"s{s}tail{turn}")
            reqs.append(Request(turn * 100.0 + s, chain))
    infer_sessions(reqs)
    return reqs


# -- ceiling ---------------------------------------------------------------------

def test_ceiling_bounds_what_a_real_policy_reaches_and_splits_by_sharing():
    reqs = conversations()
    top = ceiling(reqs, 40, k=20)
    lru = simulate(reqs, SimConfig(gpu_chunks=0, host_chunks=40, tokens_per_chunk=16)).cached_share
    assert lru <= top["share"] <= top["every_repeat"] + 1e-9
    assert top["share"] == pytest.approx(top["template"] + top["private"])
    assert top["template"] > 0                    # the template is shared by 30 sessions
    assert ceiling(reqs, 10_000)["share"] == pytest.approx(top["every_repeat"])   # everything fits
    assert [x["memory_multiple"] for x in ceilings(reqs, 40)] == [1, 2, 4]


def test_shared_chunks_counts_sessions_not_requests():
    reqs = conversations(n=5, turns=4)
    assert shared_chunks(reqs, k=5) == set(c("sys0", "sys1"))        # 20 requests, but only 5 sessions
    assert ceiling([], 10)["share"] == 0.0


# -- matrix ----------------------------------------------------------------------

def test_replica_capture_gets_no_routing_or_shared_store_rows():
    cfgs = build_matrix(spec(replicas=4, routing="affinity"), "replica", has_sessions=True, has_signals=False)
    assert all(x.replicas == 1 and x.routing == "roundrobin" and not x.storage_shared for x in cfgs)
    assert cfgs[0].name == "current" and len({x.name for x in cfgs}) == len(cfgs)


def test_fleet_capture_replays_through_the_real_replica_count_at_real_sizes():
    s = spec(replicas=4, routing="affinity")
    cfgs = build_matrix(s, "fleet", has_sessions=True, has_signals=True)
    assert base_config(s, "fleet").routing == "prefix"
    assert all(x.replicas == 4 for x in cfgs)                         # matched load: never a different fleet size
    assert {x.routing for x in cfgs} >= {"roundrobin", "prefix", "cacheaware", "session"}
    assert any(x.storage_shared for x in cfgs) and any(x.signals == "full" for x in cfgs)
    assert not any(x.storage_chunks and x.admission_threshold >= 2 for x in cfgs)
    with pytest.raises(ValueError):
        build_matrix(s, "cluster", True, True)


def test_matrix_rows_carry_results_and_costs():
    reqs = conversations()
    s = spec()
    rows = run_matrix(reqs, build_matrix(s, "replica", True, False), s)
    cur = next(r for r in rows if r["name"] == "current")
    assert cur["host_bytes"] == s.host_chunks * s.bytes_per_chunk and cur["storage_write_share"] == 0
    stored = next(r for r in rows if r["config"]["storage_chunks"] and r["config"]["storage_write"] == "all")
    assert stored["storage_write_bytes_s"] > 0 and stored["storage_bytes"] > 0
    assert all(0 <= r["cached_share"] <= 1 for r in rows)


# -- recommendation --------------------------------------------------------------

def row(name, share, **cfg):
    base = dict(host_policy="lru", admission_threshold=0, storage_chunks=0, storage_shared=False, storage_write="all",
                routing="roundrobin", replicas=4, host_chunks=100, signals="none", max_tracker_size=64000)
    base.update(cfg)
    return {"name": name, "config": base, "cached_share": share, "host_bytes": base["host_chunks"] * 1000,
            "storage_bytes": base["storage_chunks"] * 1000, "storage_write_bytes_s": 5.0 if base["storage_chunks"] else 0.0}


ROWS = [row("current", 0.05), row("threshold", 0.08, admission_threshold=2),
        row("prefix threshold", 0.15, admission_threshold=2, routing="prefix"),
        row("shared store", 0.26, storage_chunks=1600, storage_shared=True),
        row("store with threshold", 0.30, storage_chunks=1600, admission_threshold=2),
        row("second write", 0.21, storage_chunks=1600, storage_shared=True, storage_write="second"),
        row("signals", 0.22, host_policy="return", signals="full", routing="prefix"),
        row("more host", 0.12, host_chunks=400)]


def test_no_storage_tier_is_recommended_unless_it_gives_a_chunk_back_faster_than_the_gpu_computes_it():
    """A shared file tier inside the size and write-rate budgets can take longer to find and read a chunk than
    the GPU takes to compute it, and requests then queue behind the fetches. The replay counts a fetched chunk
    as free, so the tier's speed has to be measured and given."""
    s = spec(replicas=4)
    unmeasured = recommend_unmeasured(s, ROWS)
    assert unmeasured.action != "storage" and unmeasured.row["config"]["storage_chunks"] == 0
    why = dict(unmeasured.rejected)
    assert why["shared store"].startswith("storage fetch speed not measured") and "--storage-fetch-ms-per-chunk" in why["shared store"]
    assert any(r.startswith("not offered: ") and "storage fetch speed not measured" in r for r in unmeasured.reasons)
    half = recommend_unmeasured(s, ROWS, Budget(storage_fetch_ms_per_chunk=1.0))        # one figure is not a comparison
    assert dict(half.rejected)["shared store"].startswith("storage fetch speed not measured")
    slow = recommend_unmeasured(s, ROWS, Budget(storage_fetch_ms_per_chunk=38.0, gpu_compute_ms_per_chunk=3.9))
    assert slow.action != "storage"
    assert dict(slow.rejected)["shared store"] == ("storage tier slower than recomputing: a chunk comes back from the tier in "
                                                   "38.0 ms and the GPU computes it again in 3.9 ms")
    assert any("The replay counts a chunk fetched from storage as free" in r for r in slow.reasons)
    fast = recommend_unmeasured(s, ROWS, Budget(storage_fetch_ms_per_chunk=0.8, gpu_compute_ms_per_chunk=3.9))
    assert (fast.action, fast.row["name"]) == ("storage", "shared store")
    assert any("0.8 ms, against 3.9 ms" in r for r in fast.reasons)
    # a tier the deployment already runs is not rejected here: there is nothing to recommend about it
    deployed = [row("current", 0.26, storage_chunks=1600, storage_shared=True), row("threshold", 0.08, admission_threshold=2)]
    assert "current" not in dict(recommend_unmeasured(s, deployed).rejected)


def test_levers_are_pulled_in_order_and_each_is_gated():
    rec = recommend(spec(replicas=4), ROWS)
    assert (rec.action, rec.phase, rec.row["name"]) == ("storage", 2, "shared store")
    assert rec.predicted_share == 0.26 and rec.current_share == 0.05
    assert ("store with threshold", "vLLM rejects an admission threshold together with a storage tier") in rec.rejected
    assert any("not been validated" in r for r in rec.reasons)


def test_budget_removes_what_the_operator_cannot_afford():
    s = spec(replicas=4)
    no_store = recommend(s, ROWS, Budget(max_storage_bytes=0))
    assert (no_store.action, no_store.row["name"]) == ("signals", "signals")
    stock = recommend(s, ROWS, Budget(max_storage_bytes=0, allow_signals=False, max_host_bytes=100_000))
    assert (stock.action, stock.row["name"]) == ("configure", "prefix threshold")
    fixed = recommend(s, ROWS, Budget(max_storage_bytes=0, allow_signals=False, allow_routing_change=False,
                                      max_host_bytes=100_000))
    assert fixed.row["name"] == "threshold"
    slow_disk = recommend(s, ROWS, Budget(max_storage_write_bytes_s=1.0))
    assert slow_disk.action == "signals"


def test_gates():
    s = spec(replicas=4)
    stop = recommend(s, [row("current", 0.40), row("threshold", 0.42, admission_threshold=2)], ceiling_share=0.43)
    assert stop.action == "stop" and stop.phase == 0                 # under five points of room: nothing to do
    small_store = recommend(s, [row("current", 0.10), row("threshold", 0.20, admission_threshold=2),
                                row("store", 0.23, storage_chunks=1600)])
    assert small_store.row["name"] == "threshold"                    # the store adds 3 points: below its gate
    keep = recommend(s, [row("current", 0.20), row("other", 0.205, admission_threshold=2)], ceiling_share=0.40)
    assert keep.action == "keep" and keep.row is None


def test_cheaper_row_wins_a_near_tie_and_sglang_is_marked_as_unmodelled():
    rows = [row("current", 0.05), row("big", 0.300, storage_chunks=6400), row("small", 0.299, storage_chunks=1600)]
    assert recommend(spec(replicas=4), rows).row["name"] == "small"
    rec = recommend(spec(replicas=4, engine="sglang"), rows)
    assert any("SGLang" in r for r in rec.reasons)


def test_sglang_matrix_uses_its_own_model_and_settings():
    s = spec(engine="sglang", replicas=2, routing="roundrobin")
    cfgs = build_matrix(s, "fleet", has_sessions=True, has_signals=True)
    assert all(x.engine == "sglang" and x.host_policy == "lru" for x in cfgs)
    assert any(x.write_policy == "write_back" for x in cfgs) and any(x.session_cache for x in cfgs)
    assert not any(x.storage_write == "second" for x in cfgs)
    sess = row("session cache", 0.30, session_cache=True, signals="full")
    rec = recommend(s, [row("current", 0.05), row("stock", 0.10, admission_threshold=2), sess])
    assert (rec.action, rec.phase) == ("signals", 3)
    assert recommend(s, [row("current", 0.05), row("stock", 0.10, admission_threshold=2), sess],
                     Budget(allow_signals=False)).action == "configure"


# -- rendered settings -----------------------------------------------------------

def test_vllm_settings():
    s = spec()
    thr = render(s, row("t", 0.1, admission_threshold=2, replicas=1)["config"])
    extra = thr["kv_transfer_config"]["kv_connector_extra_config"]
    assert extra["store_threshold"] == 2 and extra["eviction_policy"] == "lru" and "spec_name" not in extra
    # vLLM's default writes only prompts to host memory, so an answer is computed again when the next
    # turn sends it back. The replay assumes answers are kept, so every rendered configuration keeps them.
    assert extra["offload_prompt_only"] is False and '"offload_prompt_only":false' in thr["args"][1]
    # Without host-memory events the collector cannot tell a chunk loaded back from one computed again.
    assert extra["self_describing_kv_events"] is True and '"self_describing_kv_events":true' in thr["args"][1]
    assert any("offload_prompt_only" in n for n in thr["notes"])
    assert json.loads(thr["args"][1]) == thr["kv_transfer_config"] and thr["router"] is None
    assert thr["kv_events_config"]["endpoint"] == "tcp://127.0.0.1:5557"
    store = render(s, row("s", 0.1, storage_chunks=1600, storage_shared=True)["config"], "/mnt/kv")
    extra = store["kv_transfer_config"]["kv_connector_extra_config"]
    assert extra["spec_name"] == "TieringOffloadingSpec" and "store_threshold" not in extra
    assert extra["offload_prompt_only"] is False and extra["self_describing_kv_events"] is True
    assert extra["secondary_tiers"][0] == {"type": "fs", "root_dir": "/mnt/kv", "enable_kv_events": True, "locality": "REMOTE"}
    assert any("store-manager" in n for n in store["notes"]) and store["router"]["hyperpod_strategy"] == "roundrobin"
    sig = render(s, row("p", 0.1, host_policy="return", signals="full", routing="session")["config"])
    extra = sig["kv_transfer_config"]["kv_connector_extra_config"]
    assert extra["eviction_policy"] == "ReturnAwarePolicy" and extra["offload_prompt_only"] is False
    assert extra["self_describing_kv_events"] is True
    assert extra["cache_policy_module_path"] == "fhr3.policy.vllm_return_policy"


def test_the_rendered_policy_path_really_loads():
    import importlib

    mod = importlib.import_module("fhr3.policy.vllm_return_policy")
    assert hasattr(mod, "ReturnAwarePolicy")
    mod = importlib.import_module("fhr3.policy.vllm_reuse_policy")
    assert hasattr(mod, "ReuseAwarePolicy")


def test_the_settings_name_fhr_3_1s_policy_when_a_configuration_asks_for_it():
    """FHR 3.1's policy asks how likely a KV block is to be needed again by any request. The settings name it,
    and not FHR 3.0's policy, when a configuration asks for it."""
    out = render(spec(), row("p", 0.1, host_policy="reuse", routing="prefix")["config"])
    extra = out["kv_transfer_config"]["kv_connector_extra_config"]
    assert extra["eviction_policy"] == "ReuseAwarePolicy" and extra["cache_policy_module_path"] == "fhr3.policy.vllm_reuse_policy"
    assert any("reuse-aware" in n and "adapter" in n for n in out["notes"])
    arc = render(spec(), row("a", 0.1, host_policy="arc")["config"])
    assert arc["kv_transfer_config"]["kv_connector_extra_config"]["eviction_policy"] == "arc"       # vLLM's own: by name


def test_a_storage_tier_can_be_given_its_index_and_its_guard():
    """A lookup in a shared file system can take longer than computing the chunk again, and requests then queue
    behind the store. With the index a replica knows from memory what the store holds; with the
    guard it stops fetching while that is slower than the GPU. Both are FHR's tier plug-in, also when every chunk
    is written."""
    s = spec()
    cfg = row("s", 0.1, storage_chunks=1600, storage_shared=True)["config"]
    plain = render(s, cfg, "/mnt/kv")["kv_transfer_config"]["kv_connector_extra_config"]["secondary_tiers"][0]
    assert plain["type"] == "fs"                                             # nothing asked for: vLLM's own tier
    out = render(s, cfg, "/mnt/kv", storage_index=True, storage_guard_ms=4.0)
    tier = out["kv_transfer_config"]["kv_connector_extra_config"]["secondary_tiers"][0]
    assert tier["type"] == "SecondWriteTier" and tier["inner"]["root_dir"] == "/mnt/kv" and tier["write"] == "all"
    assert tier["index"] is True and tier["index_max_chunks"] == 1920 and tier["gpu_compute_ms_per_chunk"] == 4.0
    assert any("every replica" in n for n in out["notes"]) and any("4 ms" in n for n in out["notes"])
    second = render(s, row("w", 0.1, storage_chunks=1600, storage_write="second")["config"], "/mnt/kv")
    tier = second["kv_transfer_config"]["kv_connector_extra_config"]["secondary_tiers"][0]
    assert tier == {"type": "SecondWriteTier", "module_path": "fhr3.policy.vllm_second_write_tier",
                    "inner": {"type": "fs", "root_dir": "/mnt/kv", "enable_kv_events": True, "locality": "LOCAL"}}


def test_larger_offload_chunks_are_written_as_vllms_own_setting():
    """A deployment described with chunks of 16 GPU blocks (256 tokens) must run with them: vLLM 0.34.0 reads
    "blocks_per_chunk" from the connector's extra settings and offloads single blocks without it."""
    cfg = row("s", 0.1, storage_chunks=100, storage_shared=True)["config"]
    plain = render(spec(), cfg, "/mnt/kv")
    assert "blocks_per_chunk" not in plain["kv_transfer_config"]["kv_connector_extra_config"]
    assert any("blocks_per_chunk, for example 16" in n for n in plain["notes"])
    out = render(spec(blocks_per_chunk=16), cfg, "/mnt/kv")
    extra = out["kv_transfer_config"]["kv_connector_extra_config"]
    assert extra["blocks_per_chunk"] == 16 and "block_size" not in extra          # vLLM refuses the two together
    assert not any("blocks_per_chunk, for example" in n for n in out["notes"])


def test_sglang_settings():
    s = spec(engine="sglang", bytes_per_token=57344)
    out = render(s, row("x", 0.1, admission_threshold=2, storage_chunks=1600, storage_shared=True, signals="full",
                        session_cache=True)["config"])
    a = out["args"]
    assert a[a.index("--hicache-write-policy") + 1] == "write_through_selective"
    assert "--enable-session-radix-cache" in a and "--enable-cache-report" in a
    assert "enable_kv_cache_events" not in a[a.index("--kv-events-config") + 1]
    # Storage, as the v0.5.23 release takes it: the file backend with its own size limit. That
    # release has no --hicache-storage-key-scheme option, and an unknown option stops the server.
    assert a[a.index("--hicache-storage-backend") + 1] == "file"
    assert "--hicache-storage-key-scheme" not in a
    extra = json.loads(a[a.index("--hicache-storage-backend-extra-config") + 1])
    assert extra["file_storage_path"] == "/mnt/fhr3-kv"
    replicas = row("x", 0.1)["config"]["replicas"]
    total = 1600 * s.bytes_per_chunk
    assert extra["max_size"] == (total // replicas if replicas > 1 else total)
    assert any("same parallel layout" in n for n in out["notes"])


def test_sglang_shared_storage_gives_each_replica_an_equal_part_of_the_budget():
    s = spec(engine="sglang", bytes_per_token=57344)
    cfg = dict(row("x", 0.1, storage_chunks=1600, storage_shared=True)["config"], replicas=4)
    a = render(s, cfg)["args"]
    extra = json.loads(a[a.index("--hicache-storage-backend-extra-config") + 1])
    assert extra["max_size"] == 1600 * s.bytes_per_chunk // 4
    solo = dict(row("x", 0.1, storage_chunks=1600, storage_shared=False)["config"], replicas=4)
    a = render(s, solo)["args"]
    assert json.loads(a[a.index("--hicache-storage-backend-extra-config") + 1])["max_size"] == 1600 * s.bytes_per_chunk


# -- canary verification ---------------------------------------------------------

def test_prometheus_scrape_and_cached_share():
    before = parse_prometheus('# HELP x\nvllm:prefix_cache_queries_total{model="m"} 100\nvllm:prefix_cache_hits_total{model="m"} 10\n')
    after = parse_prometheus('vllm:prefix_cache_queries_total{model="m"} 300\nvllm:prefix_cache_hits_total{model="m"} 40\n'
                             'vllm:external_prefix_cache_hits_total{model="m"} 20\nbroken line\n')
    assert cached_share("vllm", before, after) == pytest.approx(0.25)
    assert cached_share("vllm", after, after) is None


def test_verdicts():
    ok = verify(0.153, 0.149, control_share=0.055, predicted_control_share=0.053, canary_ttft_s=0.61, control_ttft_s=0.64)
    assert ok.accept and ok.simulator_validated
    off = verify(0.153, 0.10)
    assert not off.accept and not off.simulator_validated and "simulator defect" in off.reasons[-1]
    slow = verify(0.153, 0.150, canary_ttft_s=0.70, control_ttft_s=0.60)
    assert not slow.accept and slow.simulator_validated
    no_better = verify(0.15, 0.15, control_share=0.16, predicted_control_share=0.16)
    assert not no_better.accept
    assert not verify(0.15, None).accept


def test_a_deployment_with_no_host_tier_is_offered_one_sized_from_its_gpu_cache():
    # An SGLang server with its GPU cache only: every row would be a multiple of a host tier of
    # zero, and the replay would have nothing to recommend.
    from fhr3.ids import DeploymentSpec
    from fhr3.sim.matrix import build_matrix

    spec = DeploymentSpec(name="d", model_id="m", engine="sglang", block_size=16, bytes_per_token=1000,
                          gpu_cache_tokens=9600, host_bytes=0)
    rows = build_matrix(spec, "replica", has_sessions=False, has_signals=False)
    by_name = {c.name: c for c in rows}
    assert by_name["current"].host_chunks == 0
    assert by_name["add a host tier 4x the GPU cache, store all"].host_chunks == 2400
    assert by_name["add a host tier 16x the GPU cache, write back"].host_chunks == 9600
    storage = by_name["add a host tier 4x the GPU cache and storage 16x that per replica, write all"]
    assert (storage.host_chunks, storage.storage_chunks) == (2400, 38400)      # storage sits behind a host tier
    assert all(c.host_chunks > 0 for c in rows if c.name != "current")
    # A deployment that has a host tier keeps the rows it always had.
    names = {c.name for c in build_matrix(DeploymentSpec(name="d", model_id="m", block_size=16, bytes_per_token=1000,
                                                         gpu_cache_tokens=9600, host_bytes=64_000_000),
                                          "replica", has_sessions=False, has_signals=False)}
    assert {"host 2x, threshold", "storage 16x per replica, write all"} <= names
    assert not any(n.startswith("add a host tier") for n in names)


def test_the_recommendation_says_what_the_budget_keeps_out():
    from fhr3.configurator.recommend import Budget, recommend
    from fhr3.ids import DeploymentSpec

    def row(name, share, host_bytes, **cfg):
        config = {"host_policy": "lru", "storage_chunks": 0, "storage_write": "all", "admission_threshold": 0,
                  "routing": "roundrobin", "session_cache": False, **cfg}
        return {"name": name, "config": config, "cached_share": share, "host_bytes": host_bytes,
                "storage_bytes": 0, "storage_write_bytes_s": 0.0}

    spec = DeploymentSpec(name="d", model_id="m", engine="sglang", block_size=16)
    rows = [row("current", 0.042, 0), row("add a host tier 16x the GPU cache, store all", 0.204, 9_000_000)]
    rec = recommend(spec, rows, Budget(max_host_bytes=0), ceiling_share=0.149)
    assert rec.action == "keep"
    assert any("outside the budget: add a host tier 16x the GPU cache, store all would reach 20.4%" in r
               for r in rec.reasons)
    assert rec.reasons[-1] == "no change is worth making inside the budget"
    allowed = recommend(spec, rows, Budget(max_host_bytes=10_000_000), ceiling_share=0.149)
    assert (allowed.action, allowed.row["name"]) == ("configure", "add a host tier 16x the GPU cache, store all")
    assert not any("outside the budget" in r for r in allowed.reasons)


def test_sglang_host_tier_is_given_as_the_ratio_that_was_simulated():
    # SGLang's --hicache-size takes whole gigabytes: a simulated 3.67 GB tier would have been
    # rendered as 4 GB. The ratio to its GPU pool gives the simulated size exactly.
    from fhr3.ids import DeploymentSpec

    s = DeploymentSpec(name="d", model_id="m", engine="sglang", block_size=16, bytes_per_token=57344,
                       gpu_cache_tokens=9600, host_bytes=0)
    cfg = row("x", 0.1, host_chunks=4000)["config"]
    a = render(s, cfg)["args"]
    assert "--hicache-size" not in a
    assert a[a.index("--hicache-ratio") + 1] == "6.6667"               # 4,000 host pages over 600 GPU pages
    unsized = DeploymentSpec(name="d", model_id="m", engine="sglang", block_size=16, bytes_per_token=57344)
    a = render(unsized, cfg)["args"]                                   # no GPU pool size known: whole GB, rounded up
    assert a[a.index("--hicache-size") + 1] == "4"


def test_a_storage_recommendation_says_what_it_writes_and_names_the_cheaper_row():
    """The write rate, not the size, can be what a storage tier runs out of."""
    s = spec(bytes_per_token=57344)                                     # 16-token chunks of 917,504 bytes
    def storage_row(name, share, write, rate):
        r = row(name, share, storage_chunks=1600, storage_shared=True, storage_write=write)
        return dict(r, storage_write_bytes_s=rate)
    rows = [row("current", 0.05), storage_row("write all", 0.26, "all", 47e6), storage_row("write second", 0.22, "second", 10e6)]
    rec = recommend(s, rows)
    assert rec.action == "storage" and rec.row["name"] == "write all"
    line = next(r for r in rec.reasons if "MB/s" in r)
    assert "47 MB/s" in line and "51 chunks a second" in line and "each chunk is a file" in line
    assert "write second" in line and "22.0%" in line and "5 times fewer writes" in line and "--allow-second-write" in line
    # second-write is the choice: its own rate, and no pointer to itself
    rec = recommend(s, rows, Budget(allow_second_write=True, max_storage_write_bytes_s=20e6))
    assert rec.row["name"] == "write second"
    line = next(r for r in rec.reasons if "MB/s" in r)
    assert "10 MB/s" in line and "fewer writes" not in line
    # a cheaper row that saves less than half the writes is not worth pointing to
    close = [row("current", 0.05), storage_row("write all", 0.26, "all", 47e6), storage_row("write second", 0.22, "second", 30e6)]
    assert "fewer writes" not in next(r for r in recommend(s, close).reasons if "MB/s" in r)
    # no storage, no write cost
    assert not any("MB/s" in r for r in recommend(s, [row("current", 0.05), row("threshold", 0.12, admission_threshold=2)]).reasons)


def test_the_sglang_caveat_is_only_about_what_has_not_been_checked_live():
    """The caveat is about SGLang's storage model, so it comes with a storage recommendation only."""
    s = spec(engine="sglang")
    plain = recommend(s, [row("current", 0.05), row("write back", 0.12)])
    assert plain.action == "configure" and not any("SGLang" in r for r in plain.reasons)
    stored = recommend(s, [row("current", 0.05), row("store", 0.26, storage_chunks=1600)])
    assert stored.action == "storage" and any("SGLang storage model has not been checked" in r for r in stored.reasons)


def test_vllm_settings_state_the_shared_memory_the_cpu_tier_needs():
    """A pod whose /dev/shm is smaller than the CPU tier does not start."""
    s = spec(bytes_per_token=57344)
    out = render(s, row("x", 0.1, host_chunks=4000)["config"])
    tier = 4000 * s.bytes_per_chunk
    assert out["kv_transfer_config"]["kv_connector_extra_config"]["cpu_bytes_to_use"] == tier
    assert out["shm_bytes"] == tier + (1 << 30)
    note = next(n for n in out["notes"] if "/dev/shm" in n)
    assert str(tier + (1 << 30)) in note and "data-parallel rank" in note and "memory limit" in note
    assert "shm_bytes" not in render(spec(engine="sglang"), row("x", 0.1)["config"])
    # a replica of two engine cores holds the tier twice
    two = render(spec(bytes_per_token=57344, data_parallel=2), row("x", 0.1, host_chunks=4000)["config"])
    assert two["shm_bytes"] == 2 * tier + (1 << 30)
    assert "this replica's 2 cores" in next(n for n in two["notes"] if "/dev/shm" in n)


def test_the_production_vllm_manifest_removes_what_an_earlier_engine_left_in_shared_memory():
    """An engine that stops leaves its host-memory tier's file in the pod's /dev/shm, the restarted engine makes
    another, and a pod that restarts a failing engine runs out of shared memory."""
    path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "deploy", "k8s", "vllm-worker.yaml")
    text = open(path).read()
    assert 'postStart:' in text and 'rm -f /dev/shm/vllm_offload_*.mmap' in text
    # Only with a storage tier: without one vLLM keeps no named file, and nothing is left behind.
    assert not any("vllm_offload_*.mmap" in n for n in render(spec(), row("current", 0.2, replicas=1)["config"])["notes"])
    stored = row("s", 0.3, replicas=1, storage_chunks=1600)["config"]
    assert any("vllm_offload_*.mmap" in n for n in render(spec(), stored, "/mnt/kv")["notes"])


def test_the_production_vllm_manifest_mounts_shared_memory_as_large_as_its_cpu_tier():
    import re
    path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "deploy", "k8s", "vllm-worker.yaml")
    text = open(path).read()
    tier = int(re.search(r'"cpu_bytes_to_use": (\d+)', text).group(1))
    assert "{ name: dshm, mountPath: /dev/shm }" in text
    size = re.search(r"name: dshm, emptyDir: \{ medium: Memory, sizeLimit: (\d+)Gi \}", text)
    assert size and int(size.group(1)) * 2 ** 30 >= tier + (1 << 30)


# -- FHR 3.1: the engines' and routers' own settings in the matrix ------------------------------------------

def names_of(s, scope="fleet", **kw):
    return [c.name for c in build_matrix(s, scope, has_sessions=True, has_signals=False, **kw)]


def test_the_matrix_tries_vllms_arc_order_8_bit_kv_blocks_and_fhr_3_1s_policy():
    """vLLM's ARC order is a setting, with no FHR code, and can compute fewer prompt tokens than LRU. A matrix
    that does not try it compares FHR's policy with the wrong baseline."""
    s = spec(replicas=4, routing="affinity")
    cfgs = {c.name: c for c in build_matrix(s, "fleet", has_sessions=True, has_signals=False)}
    arc = cfgs["host memory ordered by ARC (vLLM's own)"]
    assert arc.host_policy == "arc" and arc.host_chunks == cfgs["current"].host_chunks and arc.signals == "none"
    fp8 = cfgs[FP8_ROW]             # 1.6 times the tokens in GPU memory, not twice
    assert (fp8.kv_dtype, fp8.gpu_chunks, fp8.host_chunks) == ("fp8", int(1.6 * s.gpu_chunks), 2 * s.host_chunks)
    reuse = cfgs["reuse-aware (FHR 3.1), session identity, routing prefix"]
    assert reuse.host_policy == "reuse" and reuse.signals == "identity"
    # A deployment that already runs ARC is replayed as that, and is not offered it again.
    on_arc = build_matrix(spec(host_policy="arc"), "replica", has_sessions=True, has_signals=False)
    assert on_arc[0].host_policy == "arc" and not any(c.name.startswith("host memory ordered by ARC") for c in on_arc)
    # SGLang has neither vLLM's orders nor FHR's plug-in.
    sg = names_of(DeploymentSpec(name="d", model_id="m", engine="sglang", block_size=16, bytes_per_token=1000,
                                 gpu_cache_tokens=1024, host_bytes=3_200_000), scope="replica")
    assert not any("ARC" in n or "8-bit" in n or "reuse-aware" in n for n in sg)


def test_an_8_bit_row_costs_half_the_host_memory_per_chunk():
    s = spec()
    cfgs = [c for c in build_matrix(s, "replica", has_sessions=True, has_signals=False) if c.name == "current" or c.kv_dtype]
    cur, fp8 = run_matrix(conversations(), cfgs, s)
    assert fp8["config"]["host_chunks"] == 2 * cur["config"]["host_chunks"] and fp8["host_bytes"] == cur["host_bytes"]
    assert fp8["cached_share"] >= cur["cached_share"]


def test_the_matrix_tries_the_settings_of_the_deployments_own_router():
    """The open-source vLLM router's minimum match length, NVIDIA Dynamo's two weights: the candidates of
    `fhr3 router-advice`, replayed with everything else as deployed."""
    prefix = {c.name: c for c in build_matrix(spec(replicas=4, routing="prefixaware", router_prefix_min_match=512), "fleet",
                                              has_sessions=True, has_signals=False)}
    assert prefix["current"].prefix_min_match_chars == 512
    assert prefix["router: minimum match 4,096 characters"].prefix_min_match_chars == 4096
    assert "router: minimum match 512 characters" not in prefix                 # that is the deployment as it runs
    assert prefix["reuse-aware (FHR 3.1), session identity, routing prefixaware"].prefix_min_match_chars == 512
    dynamo = {c.name: c for c in build_matrix(spec(replicas=4, routing="dynamo-kv", host_bytes=0), "fleet",
                                              has_sessions=True, has_signals=False)}
    # The scale alone first (credit 1); where the credit is raised too, Dynamo's credit decay is on.
    row8 = dynamo["router: prefill load scale 8, overlap credit 1"]
    assert (row8.routing, row8.prefill_load_scale, row8.overlap_credit, row8.overlap_credit_decay) == ("dynamo-kv", 8.0, 1.0, 0.0)
    raised = dynamo["router: prefill load scale 32, overlap credit 16, credit decay 1"]
    assert (raised.prefill_load_scale, raised.overlap_credit, raised.overlap_credit_decay) == (32.0, 16.0, 1.0)
    assert not any(n.startswith("router:") for n in names_of(spec(replicas=4, routing="affinity")))
    assert not any(n.startswith("router:") for n in names_of(spec(replicas=4, routing="prefixaware"), scope="replica"))


def test_8_bit_kv_blocks_are_recommended_only_when_allowed_and_the_settings_say_what_they_cost():
    s = spec(replicas=1)
    rows = [row("current", 0.20, replicas=1), row("8-bit", 0.38, replicas=1, kv_dtype="fp8", host_chunks=200)]
    rows[1]["host_bytes"] = rows[0]["host_bytes"]
    rec = recommend(s, rows)
    assert rec.action == "keep" and any("8-bit KV blocks change the model's answers" in why for _n, why in rec.rejected)
    rec = recommend(s, rows, Budget(allow_fp8_kv=True))
    assert rec.action == "configure" and rec.row["name"] == "8-bit"
    out = render(s, rec.row["config"])
    assert out["args"][-2:] == ["--kv-cache-dtype", "fp8"]
    assert out["kv_transfer_config"]["kv_connector_extra_config"]["cpu_bytes_to_use"] == 200 * (s.bytes_per_chunk // 2)
    assert any("answers change" in n and "compare answers on your own prompts" in n for n in out["notes"])
    # Among rows that do equally well the 16-bit one is taken.
    same = [row("current", 0.20, replicas=1), row("more host", 0.38, replicas=1, host_chunks=110), rows[1]]
    assert recommend(s, same, Budget(allow_fp8_kv=True, max_host_bytes=10 ** 9)).row["name"] == "more host"


def _routed(name, share, busiest, **cfg):
    r = row(name, share, routing="prefixaware", **cfg)
    r.update(replicas=4, busiest_request_share=busiest, busiest_computed_share=busiest)
    return r


def test_a_router_setting_that_overloads_one_replica_is_not_taken_and_the_mildest_equal_is():
    s = spec(replicas=4, routing="prefixaware")
    rows = [_routed("current", 0.40, 0.27, prefix_min_match_chars=4096),
            _routed("router: minimum match 0 characters", 0.52, 0.50, prefix_min_match_chars=0),
            _routed("router: minimum match 512 characters", 0.50, 0.29, prefix_min_match_chars=512),
            _routed("router: minimum match 1,024 characters", 0.495, 0.28, prefix_min_match_chars=1024)]
    rec = recommend(s, rows)
    assert rec.action == "configure" and rec.row["name"] == "router: minimum match 512 characters"
    assert ("router: minimum match 0 characters", "would give one of 4 replicas 50% of the work (even share 25%): "
            "each application's requests open alike") in rec.rejected
    out = render(s, rec.row["config"])
    assert out["router"]["vllm_router_args"] == ["--routing-logic", "prefixaware", "--prefix-min-match-length", "512"]
    assert out["router"]["hyperpod_strategy"] == "prefixaware" and any("minimum match of 512 characters" in n for n in out["notes"])


def test_a_router_that_overloads_one_replica_today_is_changed_even_when_nothing_more_comes_from_cache():
    """The open-source vLLM router as shipped can send one pod far more than its even share of the requests.
    Where another minimum match reuses as much and spreads the work, it is recommended."""
    s = spec(replicas=4, routing="prefixaware")
    rows = [_routed("current", 0.50, 0.40, prefix_min_match_chars=0),
            _routed("router: minimum match 512 characters", 0.499, 0.29, prefix_min_match_chars=512),
            _routed("router: minimum match 1,024 characters", 0.49, 0.31, prefix_min_match_chars=1024),
            _routed("router: minimum match 8,192 characters", 0.44, 0.27, prefix_min_match_chars=8192)]
    rec = recommend(s, rows, Budget(gate_measure=0.0))
    assert rec.action == "configure" and rec.row["name"] == "router: minimum match 512 characters"
    assert any("gives one of 4 replicas 40% of the work today" in why for why in rec.reasons)
    # A router within the limit is left alone when nothing is gained.
    rows[0].update(busiest_request_share=0.30, busiest_computed_share=0.30)
    assert recommend(s, rows, Budget(gate_measure=0.0)).action == "keep"


def test_dynamos_weights_are_written_as_frontend_arguments():
    s = spec(replicas=4, routing="dynamo-kv", host_bytes=0)
    cfg = row("router: prefill load scale 8, overlap credit 4", 0.5, routing="dynamo-kv", prefill_load_scale=8.0,
              overlap_credit=4.0, host_chunks=0)["config"]
    out = render(s, cfg)
    assert out["router"]["dynamo_frontend_args"] == ["--router-prefill-load-scale", "8", "--router-kv-overlap-score-credit", "4"]
    assert out["router"]["hyperpod_strategy"] == "kvaware" and any("dynamoSpec.frontend.args" in n for n in out["notes"])
    # A credit above 1 is written with what it costs; the scale alone is not, and the decay is passed on when it is set.
    assert any("hides a worker's queue from the router" in n for n in out["notes"])
    plain = render(s, dict(cfg, prefill_load_scale=32.0, overlap_credit=1.0))
    assert not any("hides a worker's queue" in n for n in plain["notes"])
    decayed = render(s, dict(cfg, prefill_load_scale=32.0, overlap_credit=16.0, overlap_credit_decay=1.0))
    assert decayed["router"]["dynamo_frontend_args"][-2:] == ["--router-kv-overlap-score-credit-decay", "1"]


def test_cache_aware_admission_is_written_when_asked_for_and_said_to_be_outside_the_replay():
    s = spec()
    cfg = row("current", 0.2, replicas=1)["config"]
    assert "--cache-aware-admission-window" not in render(s, cfg)["args"]
    out = render(s, cfg, admission_window=16)
    assert out["args"][-2:] == ["--cache-aware-admission-window", "16"]
    assert any("the replay does not model waiting" in n for n in out["notes"])


def test_sglangs_eviction_order_can_be_chosen():
    s = DeploymentSpec(name="d", model_id="m", engine="sglang", block_size=16, bytes_per_token=1000, gpu_cache_tokens=1024,
                       host_bytes=3_200_000)
    cfg = row("current", 0.2, replicas=1)["config"]
    args = render(s, cfg)["args"]
    assert args[args.index("--radix-eviction-policy") + 1] == "lru"
    out = render(s, cfg, sglang_eviction="priority")
    assert out["args"][out["args"].index("--radix-eviction-policy") + 1] == "priority"
    assert any("sglang_priority" in n for n in out["notes"])
    out = render(s, cfg, sglang_eviction="slru")
    assert any("models SGLang's least-recently-used order only" in n for n in out["notes"])
    with pytest.raises(ValueError):
        render(s, cfg, sglang_eviction="fifo")
