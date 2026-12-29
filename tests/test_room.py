"""fhr3 room: how much room for KV blocks the traffic needs, where to put it, and the settings for it."""

import json

import pytest

from fhr3.cli import PASSTHROUGH
from fhr3.ids import DeploymentSpec
from fhr3.sim.engine import SimConfig, simulate
from fhr3.sim.policies import make_policy
from fhr3.sim.trace import Request, write_trace
from fhr3.tools import room

TPC = 16
BPT = 100                       # bytes of KV data a token, so a chunk is 1,600 bytes
CHUNK = TPC * BPT


def chunk(name: str) -> bytes:
    return name.encode().ljust(8, b".")


def conversations(n=40, turns=3, grow=6):
    """``n`` conversations of ``turns`` turns. Every turn repeats the conversation so far and adds ``grow`` chunks;
    all first turns come before any second turn, so a pod needs room for every conversation to reuse anything."""
    out, t = [], 0.0
    for turn in range(1, turns + 1):
        for c in range(n):
            chain = [chunk(f"c{c}-{i}") for i in range(turn * grow)]
            out.append(Request(t, chain, session=f"s{c}", turn=turn))
            t += 1.0
    return out


def spec(**kw):
    base = dict(name="d", model_id="m", engine="vllm", block_size=TPC, bytes_per_token=BPT, gpu_cache_tokens=8 * TPC,
                host_bytes=16 * CHUNK, replicas=1, routing="roundrobin", host_policy="lru")
    base.update(kw)
    return DeploymentSpec(**base)


def rows_for(requests=None, **kw):
    s = spec()
    return s, room.curve(requests or conversations(), room.today(s, "replica", TPC), s, **kw)


NEW_TEXT = 40 * 18 * TPC        # each conversation's 18 chunks are computed once at least
PROMPTS = 40 * (6 + 12 + 18) * TPC


def test_the_tool_is_an_fhr3_command():
    assert PASSTHROUGH["room"][0] == "fhr3.tools.room"


def test_the_curve_has_today_the_two_bounds_and_a_tier_that_reaches_the_floor():
    _s, rows = rows_for()
    assert [r["kind"] for r in rows[:3]] == ["today", "floor", "best-order"]
    now, floor, ideal = rows[:3]
    assert now["prompt_tokens"] == PROMPTS and floor["computed_tokens"] == NEW_TEXT
    assert now["computed_tokens"] > 1.5 * NEW_TEXT                  # 24 chunks of room against 240 that come before a next turn
    assert NEW_TEXT < ideal["computed_tokens"] <= now["computed_tokens"]
    tiers = [r for r in rows if r["kind"] == "storage"]
    assert [r["storage_bytes"] for r in tiers] == sorted(r["storage_bytes"] for r in tiers) and tiers[0]["storage_bytes"] == 16 * CHUNK
    assert [r["computed_tokens"] for r in tiers] == sorted((r["computed_tokens"] for r in tiers), reverse=True)
    assert tiers[-1]["computed_tokens"] <= NEW_TEXT * 1.01 and tiers[-1]["from_storage"] > 0
    assert all(r["host_bytes"] == 16 * CHUNK for r in tiers)        # host memory stays as it is
    assert not [r for r in rows if r["kind"] == "host"]             # and is not grown unless a limit above today's is given


def test_sizes_stop_at_the_limits_given():
    _s, rows = rows_for(max_storage_bytes=64 * CHUNK, max_host_bytes=64 * CHUNK)
    assert max(r["storage_bytes"] for r in rows if r["kind"] == "storage") == 64 * CHUNK
    assert [r["host_bytes"] for r in rows if r["kind"] == "host"] == [32 * CHUNK, 64 * CHUNK]
    _s, none = rows_for(storage=False)
    assert not [r for r in none if r["kind"].startswith("storage")]


def test_a_host_memory_limit_between_two_steps_is_tried_itself():
    """An operator who allows 48 chunks is not served by a table that stops at 32."""
    _s, rows = rows_for(storage=False, max_host_bytes=48 * CHUNK)
    hosts = [r for r in rows if r["kind"] == "host"]
    assert [r["host_bytes"] for r in hosts] == [32 * CHUNK, 48 * CHUNK] and "limit given" in hosts[-1]["label"]
    assert hosts[-1]["computed_tokens"] <= hosts[0]["computed_tokens"]
    _s, exact = rows_for(storage=False, max_host_bytes=64 * CHUNK)              # a limit that is a step is not tried twice
    assert [r["host_bytes"] for r in exact if r["kind"] == "host"] == [32 * CHUNK, 64 * CHUNK]


def test_a_tier_is_offered_only_if_it_was_timed_and_is_faster_than_the_gpu():
    _s, rows = rows_for()
    untimed = room.decide(rows)
    assert untimed["action"] in ("order", "keep") and "not been timed" in untimed["not_offered"][0]
    slow = room.decide(rows, fetch_ms=22.0, compute_ms=4.0)
    assert slow["action"] in ("order", "keep") and "22 ms" in slow["not_offered"][0]
    fast = room.decide(rows, fetch_ms=0.5, compute_ms=4.0)
    assert fast["action"] == "storage" and fast["row"]["kind"] == "storage" and not fast["not_offered"]
    assert fast["row"]["computed_tokens"] <= rows[1]["computed_tokens"] * 1.01
    assert any("GiB" in why and "MB a second" in why for why in fast["reasons"])


def test_the_smallest_tier_that_reaches_the_target_is_named():
    _s, rows = rows_for()
    choice = room.decide(rows, fetch_ms=0.5, compute_ms=4.0)
    tiers = [r for r in rows if r["kind"] == "storage"]
    reaching = [r for r in tiers if r["computed_tokens"] <= rows[1]["computed_tokens"] * 1.01]
    assert choice["row"] is reaching[0]
    loose = room.decide(rows, fetch_ms=0.5, compute_ms=4.0, within=0.5)             # a wider target can only name a smaller tier
    first = next(r for r in tiers if r["computed_tokens"] <= rows[1]["computed_tokens"] * 1.5)
    assert loose["row"] is first and first["storage_bytes"] <= choice["row"]["storage_bytes"]


def test_a_tier_close_to_what_a_pod_writes_in_five_minutes_carries_a_warning():
    """The store manager keeps what was written in the last five minutes whatever the limit."""
    base = [_row("today", 1000), _row("floor", 700), _row("best-order", 800)]
    tier = dict(_row("storage", 705, label="a tier"), storage_bytes=10 * 2 ** 30, storage_written_bytes=20 * 2 ** 30)
    quiet = room.decide(base + [dict(tier, storage_write_bytes_s=1e6)], fetch_ms=0.5, compute_ms=4.0)
    busy = room.decide(base + [dict(tier, storage_write_bytes_s=30e6)], fetch_ms=0.5, compute_ms=4.0)
    assert quiet["action"] == busy["action"] == "storage"
    assert not any("store manager does not delete" in w for w in quiet["reasons"])
    assert any("store manager does not delete" in w and "8.4 GiB" in w for w in busy["reasons"])


def test_a_tier_that_writes_more_than_the_disk_takes_is_not_offered():
    _s, rows = rows_for()
    choice = room.decide(rows, fetch_ms=0.5, compute_ms=4.0, max_storage_write_bytes_s=1.0)
    assert choice["action"] != "storage" and "above the limit" in choice["not_offered"][0]


def test_more_host_memory_is_the_answer_where_no_tier_can_be():
    s = spec()
    rows = room.curve(conversations(), room.today(s, "replica", TPC), s, storage=False, max_host_bytes=16 * 16 * CHUNK)
    choice = room.decide(rows)
    assert choice["action"] == "host" and choice["row"]["host_bytes"] > 16 * CHUNK and choice["row"]["storage_bytes"] == 0


def test_no_room_is_asked_for_where_today_is_at_the_floor():
    s = spec(host_bytes=2000 * CHUNK)
    rows = room.curve(conversations(), room.today(s, "replica", TPC), s)
    choice = room.decide(rows, fetch_ms=0.5, compute_ms=4.0)
    assert choice["action"] == "none" and choice["row"] is None and "more room would save nothing" in choice["reasons"][0]
    assert room.settings(s, rows, choice, fetch_ms=0.5, compute_ms=4.0) is None


def _row(kind, tokens, policy="lru", label=None):
    return {"kind": kind, "label": label or kind, "host_policy": policy, "computed_tokens": tokens, "seconds": 1800.0, "host_bytes": 0,
            "storage_bytes": 0, "storage_written_bytes": 0, "storage_write_bytes_s": 0.0}


def test_without_room_fhrs_policy_is_named_only_where_it_computes_a_percent_fewer_than_arc():
    base = [_row("today", 1000), _row("floor", 700), _row("best-order", 800)]
    much = room.decide(base + [_row("order", 960, "arc"), _row("order", 900, "reuse")])
    assert much["action"] == "order" and much["row"]["host_policy"] == "reuse"
    little = room.decide(base + [_row("order", 960, "arc"), _row("order", 955, "reuse")])
    assert little["action"] == "order" and little["row"]["host_policy"] == "arc"
    nothing = room.decide(base + [_row("order", 996, "arc"), _row("order", 995, "reuse")])
    assert nothing["action"] == "keep" and nothing["row"] is None
    assert "closes 50% of that gap" in much["reasons"][1] and "room is worth more here" in much["reasons"][1]


def test_settings_for_a_tier_use_the_index_and_no_guard_on_a_fast_disk():
    s, rows = rows_for()
    choice = room.decide(rows, fetch_ms=0.5, compute_ms=4.0)
    out = room.settings(s, rows, choice, fetch_ms=0.5, compute_ms=4.0)
    extra = out["kv_transfer_config"]["kv_connector_extra_config"]
    tier = extra["secondary_tiers"][0]
    assert extra["spec_name"] == "TieringOffloadingSpec" and extra["cpu_bytes_to_use"] == 16 * CHUNK
    assert tier["type"] == "SecondWriteTier" and tier["index"] is True and tier["write"] == "all" and "gpu_compute_ms_per_chunk" not in tier
    assert tier["inner"] == {"type": "fs", "root_dir": "/mnt/fhr3-kv", "enable_kv_events": True, "locality": "LOCAL"}
    assert extra["eviction_policy"] == "ReuseAwarePolicy" and out["env"] == {"FHR3_POLICY_REFUSE_STORES": "0"}
    assert any("guard against slow fetches is left off" in n for n in out["notes"]) and any("hostPath" in n for n in out["notes"])
    assert any(str(choice["row"]["storage_bytes"]) in n for n in out["notes"])           # the store manager's budget


def test_the_guard_is_set_where_the_tier_is_fast_by_a_small_margin_only():
    s, rows = rows_for()
    choice = room.decide(rows, fetch_ms=3.0, compute_ms=4.0)
    tier = room.settings(s, rows, choice, fetch_ms=3.0, compute_ms=4.0)["kv_transfer_config"]["kv_connector_extra_config"]["secondary_tiers"][0]
    assert tier["gpu_compute_ms_per_chunk"] == 4.0
    assert room.GUARD_FROM == 0.5


def test_without_fhr_code_the_settings_are_vllms_own_tier_and_order():
    s = spec()
    rows = room.curve(conversations(), room.today(s, "replica", TPC), s, fhr_code=False)
    assert not [r for r in rows if r["host_policy"] == "reuse"]
    choice = room.decide(rows, fetch_ms=0.5, compute_ms=4.0)
    out = room.settings(s, rows, choice, fetch_ms=0.5, compute_ms=4.0, fhr_code=False)
    extra = out["kv_transfer_config"]["kv_connector_extra_config"]
    assert extra["secondary_tiers"][0]["type"] == "fs" and extra["eviction_policy"] == "arc" and out["env"] == {}
    assert any("asks the file system for every KV block" in n for n in out["notes"])


def test_both_kinds_of_record_are_read(tmp_path):
    from test_router_advice import _capture

    s = spec()
    trace = tmp_path / "trace.jsonl"
    write_trace(str(trace), conversations(n=4))
    requests, per, about = room.load(str(trace), s)
    assert len(requests) == 12 and per == TPC and about["record"] == "the collector's"
    capture = _capture(tmp_path / "capture.jsonl", requests=30)
    requests, per, about = room.load(str(capture), s)
    assert len(requests) == 30 and per == 64 and about["record"] == "the adapter's"
    cfg = room.today(spec(gpu_cache_tokens=6400, host_bytes=640 * 64 * BPT), "replica", per, about)
    assert cfg.gpu_chunks == 100 and cfg.host_chunks == 640 and cfg.tokens_per_chunk == 64 and cfg.chars_per_token == pytest.approx(4.0)


def test_the_command_prints_the_curve_the_recommendation_and_the_settings(tmp_path, capsys):
    trace, dep = tmp_path / "trace.jsonl", tmp_path / "d.json"
    write_trace(str(trace), conversations())
    dep.write_text(json.dumps(dict(name="d", model_id="m", engine="vllm", block_size=TPC, bytes_per_token=BPT, gpu_cache_tokens=8 * TPC,
                                   host_bytes=16 * CHUNK, replicas=1, routing="roundrobin", host_policy="lru")))
    args = [str(trace), "--deployment", str(dep), "--scope", "replica", "--storage-fetch-ms-per-chunk", "0.5", "--gpu-compute-ms-per-chunk", "4"]
    assert room.main(args) == 0
    text = capsys.readouterr().out
    assert "Recommendation: add a storage tier on each pod's disk." in text and "<- recommended" in text
    assert "FHR3_POLICY_REFUSE_STORES=0" in text and "TieringOffloadingSpec" in text and "Fewest possible" in text
    assert room.main(args + ["--json"]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["recommendation"]["action"] == "storage" and out["settings"]["env"] == {"FHR3_POLICY_REFUSE_STORES": "0"}
    assert out["rows"][1]["computed_tokens"] == NEW_TEXT
    assert room.main([str(trace), "--deployment", str(dep), "--scope", "replica", "--no-storage"]) == 0
    assert "Recommendation: " in capsys.readouterr().out


def test_a_deployment_without_sizes_is_refused(tmp_path):
    with pytest.raises(SystemExit, match="bytes_per_token"):
        room.today(spec(bytes_per_token=0), "replica", TPC)


# -- the simulator's storage tier, as vLLM 0.34.0 brings chunks back from it ---------------------------------------------

def test_a_chunk_comes_back_from_storage_only_if_host_memory_gives_it_room():
    """vLLM asks the host tier for room for each chunk it brings back, and a chunk on its way in cannot be evicted. A
    beginning longer than host memory therefore comes back only as far as host memory reaches."""
    a, b, c, q = chunk("a"), chunk("b"), chunk("c"), chunk("q")
    requests = [Request(0, [a, b]), Request(1, [a, b, c]),                                # the store holds a, b, c
                Request(2, [chunk("x"), chunk("y")]), Request(3, [chunk("z"), chunk("w")]),  # GPU and host memory lose them
                Request(4, [a, b, c, q])]
    r = simulate(requests, SimConfig(gpu_chunks=2, host_chunks=2, storage_chunks=100, tokens_per_chunk=TPC))
    last = simulate(requests[:4], SimConfig(gpu_chunks=2, host_chunks=2, storage_chunks=100, tokens_per_chunk=TPC))
    assert r.storage_hit_tokens - last.storage_hit_tokens == 2 * TPC                      # a and b; c finds no room and is computed
    roomy = simulate(requests, SimConfig(gpu_chunks=2, host_chunks=4, storage_chunks=100, tokens_per_chunk=TPC))
    assert roomy.computed_tokens < r.computed_tokens


def test_fhrs_policy_refuses_stores_only_where_host_memory_is_the_last_tier():
    def refuses(**kw):
        cfg = SimConfig(gpu_chunks=2, host_chunks=4, host_policy="reuse", **kw)
        return make_policy("reuse", 4, cfg, lambda: 0.0).settings.refuse_stores

    assert refuses() is True and refuses(storage_chunks=100) is False
    assert refuses(storage_chunks=100, policy_refuses_stores=True) is True and refuses(policy_refuses_stores=False) is False


def test_how_soon_conversations_return_is_reported_and_the_store_loses_the_unused_first_with_fhr_code():
    """FHR 3.2: `fhr3 room` says how soon KV blocks are needed again, and replays a full tier that loses the block
    unused longest when FHR's plug-in (which marks use) is in the engine."""
    from fhr3.sim.trace import Request
    from fhr3.tools import room

    def chain(conv: int, n: int) -> list:
        return [f"c{conv}-{i}".encode() for i in range(n)]

    reqs = [Request(ts=0.0, chain=chain(1, 10), tenant="t", session="a", turn=1),
            Request(ts=30.0, chain=chain(1, 12), tenant="t", session="a", turn=2),        # 10 blocks again after 30 s
            Request(ts=40.0, chain=chain(2, 8), tenant="t", session="b", turn=1),
            Request(ts=440.0, chain=chain(2, 9), tenant="t", session="b", turn=2),        # 8 blocks again after 400 s
            Request(ts=500.0, chain=chain(3, 5), tenant="t", session=None, turn=1)]
    back = room.returns(reqs, 16)
    assert back["repeated_tokens"] == (10 + 8) * 16 and back["returning_requests"] == 2
    assert back["within"][60] == pytest.approx(10 / 18) and back["within"][180] == pytest.approx(10 / 18)
    assert back["within"][600] == 1.0 and back["seconds_for_90_percent"] == 400.0
    assert room.returns([reqs[0], reqs[2]], 16) is None                                  # no session returns
