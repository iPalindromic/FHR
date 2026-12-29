"""How much room for KV blocks a deployment's traffic needs, and the settings that give it: ``fhr3 room``.

    fhr3 room TRACE --deployment deployment.json [--scope fleet|replica]
              [--storage-fetch-ms-per-chunk MS --gpu-compute-ms-per-chunk MS]
              [--max-host-bytes N] [--max-storage-bytes N] [--max-storage-write-bytes-s N]
              [--no-storage] [--no-fhr-code] [--within 0.01] [--storage-root DIR] [--json]

Why it exists. A pod computes prompt tokens again although it had held their KV blocks: mostly one conversation's
own history, evicted from host memory and needed again some minutes later. Which conversation returns can be told
in advance only weakly, so a better order in host memory recovers a part of that. Room recovers all of it: with
enough room behind host memory the pods compute only text that no pod has seen before. So the first question for a
deployment is how much room its traffic needs and where to put it, and only where no room can be added, which
order to keep in the room there is.

What it does. It replays the deployment's own recorded requests through FHR's simulator, which runs the engines'
tier rules and the real policy code, at growing sizes of host memory and of a storage tier on each pod's own disk,
and reports for each size the prompt tokens the pods would compute. Beside them it gives two bounds for the same
placement of requests: the fewest tokens the pods could compute with room without limit (what is left is text no
pod has seen before), and the fewest with today's room in the best possible order. It then names the smallest
room inside the operator's limits that comes within ``--within`` of the first bound, and prints the engine settings
for it.

    TRACE         the collector's request trace (``fhr3 replay`` takes the same), or the adapter's record of the
                  traffic (``capture_path``); the format is recognised
    --deployment  the deployment as it runs today (the file ``fhr3 replay`` takes): pods, GPU and host memory for
                  KV blocks, bytes of KV data per token, the router and its settings

What it recommends, in this order:

1. A storage tier on each pod's own disk, if it has been timed and a KV block comes back from it sooner than the
   GPU computes it (``fhr3 tier-speed`` and ``scripts/gpu_compute_speed.py`` give the two figures). Host memory
   stays as it is. On vLLM the settings use FHR's tier plug-in with its index, which answers from memory whether a
   block is on disk; vLLM's own file tier asks the file system for every block, and requests wait for the answers.
   The plug-in's guard against slow fetches is set only where the tier is fast by a small margin (a block comes
   back in half the GPU's time or more): on a much faster tier the guard can only cost reuse.
2. More host memory, where the operator allows it (``--max-host-bytes``) and no storage tier can be offered.
3. Where no room can be added: the best order for the room there is. vLLM's ARC order, or FHR 3.1's policy where
   it computes at least 1% fewer tokens in the replay.

What it prints. The table of sizes with the prompt tokens computed at each, the two bounds, the recommendation with
its reasons, how soon KV blocks are needed again, and the engine's settings with notes (``--json`` gives the same
as one object).

What its estimate rests on. A replay of the recorded requests through the simulator, with the tier kept at its size
in the order ``--storage-order`` names (FHR's store manager deletes the KV blocks written longest ago, or those
unused longest where the tier plug-in marks use). The replay counts prompt tokens. It does not give waiting times,
it cannot see reuse over gaps longer than the record, and it takes the tier's speed as given: time the tier under
the load it will have, and check the setting on one pod first.

Not covered: a store shared by all pods (``fhr3 replay`` tries one), and SGLang's storage tier, whose model in the
replay has not been checked against a live SGLang.
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict, replace
from typing import Any

from ..configurator.render import render
from ..ids import DeploymentSpec
from ..sim.engine import SimConfig, simulate
from ..sim.matrix import base_config
from ..sim.policies import BOUND
from ..sim.trace import Request, infer_sessions, read_trace

ROOM_STEPS = (1, 2, 4, 8, 16, 32, 64, 128)     # sizes tried, as multiples of the pod's room today
# FHR's store manager never deletes a KV block written within its min_age_s (300 s as shipped), so a tier cannot be kept
# smaller than what a pod writes in that time.
STORE_MIN_AGE_S = 300.0
HOST_STEPS = (2, 4, 8, 16)
NO_LIMIT = 1 << 40                              # chunks: more than any record holds
SAME = 0.01                                     # rows this close in tokens computed are not told apart
MIN_GAIN = 0.01                                 # a change must save this share of the tokens computed today
# The tier plug-in's guard stops fetching while a KV block comes back slower than the GPU computes it. It is set only
# where the tier, timed idle, needs at least this share of the GPU's time for a block: such a tier can fall behind the
# GPU under load. A tier that is many times faster than the GPU falls behind only under very heavy writing, and the
# guard then costs reuse for very little time saved; a tier slower than the GPU is not offered at all.
GUARD_FROM = 0.5


def load(path: str, spec: DeploymentSpec) -> tuple[list[Request], int, dict[str, Any]]:
    """The requests, the tokens one of their blocks stands for, and what the file says about itself."""
    with open(path, encoding="utf-8") as f:
        first = next((line for line in f if line.strip()), "")
    try:
        adapters = "marks" in json.loads(first)
    except ValueError:
        adapters = False
    if adapters:
        from .router_advice import read_capture

        requests, about = read_capture(path)
        return requests, max(1, round(about["tokens_per_block"])), {"record": "the adapter's", **about}
    requests = list(read_trace(path))
    if any(r.session is None for r in requests):
        infer_sessions(requests)
    return requests, spec.tokens_per_chunk, {"record": "the collector's", "requests": len(requests)}


def today(spec: DeploymentSpec, scope: str, tokens_per_chunk: int, about: dict | None = None) -> SimConfig:
    """The deployment as it runs, in blocks of the record's size."""
    if spec.bytes_per_token <= 0:
        raise SystemExit("the deployment description needs bytes_per_token (KV bytes a token takes): sizes cannot be given without it")
    cfg = base_config(spec, scope)
    per = spec.bytes_per_token * tokens_per_chunk
    cfg = replace(cfg, tokens_per_chunk=tokens_per_chunk, gpu_chunks=max(1, spec.gpu_cache_tokens // tokens_per_chunk),
                  host_chunks=spec.host_bytes // per, storage_chunks=spec.storage_bytes // per, name="today")
    if about and about.get("bytes_per_token"):
        cfg = replace(cfg, chars_per_token=about["bytes_per_token"])        # the router cuts the request's text, not tokens
    return cfg


def _run(requests: list[Request], cfg: SimConfig, kind: str, label: str, bytes_per_chunk: int, seconds: float) -> dict[str, Any]:
    r = simulate(requests, cfg)
    return {"kind": kind, "label": label, "seconds": seconds, "host_policy": cfg.host_policy, "host_chunks": cfg.host_chunks, "storage_chunks": cfg.storage_chunks,
            "host_bytes": cfg.host_chunks * bytes_per_chunk, "storage_bytes": cfg.storage_chunks * bytes_per_chunk,
            "prompt_tokens": r.prompt_tokens, "computed_tokens": r.computed_tokens,
            "from_gpu_memory": r.gpu_hit_tokens, "from_host_memory": r.host_hit_tokens, "from_storage": r.storage_hit_tokens,
            "storage_written_bytes": r.storage_writes * bytes_per_chunk // max(1, cfg.replicas),         # a pod, in the record's span
            "storage_write_bytes_s": r.storage_writes * bytes_per_chunk / seconds / max(1, cfg.replicas),
            "config": asdict(cfg)}


def curve(requests: list[Request], cfg0: SimConfig, spec: DeploymentSpec, *, max_host_bytes: int | None = None,
          max_storage_bytes: int | None = None, storage: bool = True, fhr_code: bool = True, within: float = 0.01,
          storage_order: str = "written") -> list[dict[str, Any]]:
    """Every row of the report: today, the two bounds, the orders at today's room, more host memory, a storage tier."""
    per = spec.bytes_per_token * cfg0.tokens_per_chunk
    seconds = max(1e-9, requests[-1].ts - requests[0].ts) if len(requests) > 1 else 1.0
    vllm = cfg0.engine == "vllm"
    sessions = any(r.session is not None for r in requests)
    plain = dict(storage_chunks=0, storage_shared=False, admission_threshold=0)
    rows = [_run(requests, cfg0, "today", "today", per, seconds)]
    rows.append(_run(requests, replace(cfg0, host_policy=BOUND, signals="none", host_chunks=NO_LIMIT, **plain), "floor",
                     "room without limit (what is left is text no pod has seen)", per, seconds))
    rows.append(_run(requests, replace(cfg0, host_policy=BOUND, signals="none", **plain), "best-order",
                     "today's room in the best possible order (knows the future)", per, seconds))
    floor = rows[1]["computed_tokens"]

    def reached(row: dict) -> bool:
        return row["computed_tokens"] <= floor * (1 + within)

    order = "arc" if vllm else cfg0.host_policy
    if vllm and cfg0.host_chunks > 0:
        if cfg0.host_policy != "arc" or cfg0.storage_chunks or cfg0.admission_threshold >= 2:
            rows.append(_run(requests, replace(cfg0, host_policy="arc", signals="none", **plain), "order",
                             "today's room, host memory ordered by ARC (vLLM's own)", per, seconds))
        if fhr_code and sessions and cfg0.host_policy != "reuse":
            rows.append(_run(requests, replace(cfg0, host_policy="reuse", signals="identity", **plain), "order",
                             "today's room, host memory ordered by FHR 3.1's policy", per, seconds))
    # More host memory, up to the operator's limit. Without a host tier today the unit is the GPU's room.
    unit = cfg0.host_chunks or cfg0.gpu_chunks
    steps = HOST_STEPS if cfg0.host_chunks else (1,) + HOST_STEPS
    largest = 0
    for m in steps:
        size = unit * m
        if max_host_bytes is None or size * per > max_host_bytes:
            break
        largest = size
        rows.append(_run(requests, replace(cfg0, host_policy=order, signals="none", host_chunks=size, **plain), "host",
                         f"host memory {m} times {'today' if cfg0.host_chunks else 'the GPU room'}", per, seconds))
        if reached(rows[-1]):
            break
    else:
        largest = 0                                     # every step fitted: the limit lies beyond the last step
    # The limit itself, where it lies between two steps and the target is not reached below it: an operator who allows
    # 12 GiB is not served by a table that stops at 8.
    if max_host_bytes is not None and not (rows and rows[-1]["kind"] == "host" and reached(rows[-1])):
        size = max_host_bytes // per
        if size >= 1.1 * max(largest, cfg0.host_chunks) and (largest or steps[0] * unit * per > max_host_bytes or cfg0.host_chunks):
            rows.append(_run(requests, replace(cfg0, host_policy=order, signals="none", host_chunks=size, **plain), "host",
                             f"host memory at the limit given ({max_host_bytes / 2 ** 30:.3g} GiB a pod)", per, seconds))
    # A storage tier on each pod's own disk, behind today's host memory (both engines put storage behind host memory).
    if storage:
        behind = cfg0.host_chunks or cfg0.gpu_chunks
        for m in ROOM_STEPS:
            size = behind * m
            if max_storage_bytes is not None and size * per > max_storage_bytes:
                break
            row = _run(requests, replace(cfg0, host_policy=order, signals="none", host_chunks=behind, storage_chunks=size,
                                         storage_shared=False, storage_write="all", storage_order=storage_order, admission_threshold=0), "storage",
                       ("" if cfg0.host_chunks else "a host tier the size of the GPU room and ") + f"a storage tier of {m} times that room on each pod's disk",
                       per, seconds)
            rows.append(row)
            if reached(row) or row["storage_written_bytes"] <= row["storage_bytes"]:
                break                                   # at the floor, or the tier never filled: a larger one changes nothing
        last = rows[-1]
        if vllm and fhr_code and sessions and last["kind"] == "storage":
            c = replace(SimConfig(**last["config"]), host_policy="reuse", signals="identity")
            rows.append(_run(requests, c, "storage-fhr", "the same tier with FHR 3.1's policy in host memory (set not to refuse stores)", per, seconds))
    return rows


def decide(rows: list[dict[str, Any]], *, fetch_ms: float | None = None, compute_ms: float | None = None,
           max_storage_write_bytes_s: float | None = None, within: float = 0.01) -> dict[str, Any]:
    """Which row to recommend, and why. ``action`` is "none", "storage", "host", "order" or "keep"."""
    now, floor = rows[0], rows[1]["computed_tokens"]
    target = floor * (1 + within)
    reasons: list[str] = []
    not_offered: list[str] = []

    def fewer(row: dict) -> float:
        return 1.0 - row["computed_tokens"] / now["computed_tokens"] if now["computed_tokens"] else 0.0

    def pick(kind: str) -> dict | None:
        cand = [r for r in rows if r["kind"] == kind]
        if not cand:
            return None
        hit = [r for r in cand if r["computed_tokens"] <= target]
        return hit[0] if hit else min(cand, key=lambda r: r["computed_tokens"])

    if now["computed_tokens"] <= target:
        return {"action": "none", "row": None, "not_offered": [], "target_tokens": target,
                "reasons": [f"today the pods compute {now['computed_tokens']:,} prompt tokens, within {within:.0%} of the fewest possible "
                            f"({floor:,}): more room would save nothing on this traffic"]}
    tier = pick("storage")
    if tier is not None:
        if fetch_ms is None or compute_ms is None:
            not_offered.append(f"a storage tier ({tier['label']}) would compute {fewer(tier):.1%} fewer prompt tokens in the replay, but it has "
                               "not been timed: give --storage-fetch-ms-per-chunk (`fhr3 tier-speed`, run on the pods' disk) and "
                               "--gpu-compute-ms-per-chunk (scripts/gpu_compute_speed.py)")
            tier = None
        elif fetch_ms >= compute_ms:
            not_offered.append(f"a storage tier would compute {fewer(tier):.1%} fewer prompt tokens in the replay, but a KV block comes back "
                               f"from it in {fetch_ms:g} ms and the GPU computes it in {compute_ms:g} ms: it would make requests wait longer")
            tier = None
        elif max_storage_write_bytes_s is not None and tier["storage_write_bytes_s"] > max_storage_write_bytes_s:
            not_offered.append(f"a storage tier would write {tier['storage_write_bytes_s'] / 1e6:,.0f} MB a second on each pod, above the limit given")
            tier = None
    host = pick("host")
    choice = tier
    if host is not None and (choice is None or host["computed_tokens"] < choice["computed_tokens"] * (1 - SAME)):
        choice = host
    if choice is not None and fewer(choice) >= MIN_GAIN:
        what = "a storage tier on each pod's disk" if choice["kind"] == "storage" else "more host memory"
        reasons.append(f"{what}: {choice['label']}. The pods would compute {choice['computed_tokens']:,} prompt tokens against "
                       f"{now['computed_tokens']:,} today ({fewer(choice):.1%} fewer)")
        if choice["computed_tokens"] <= target:
            reasons.append(f"that is within {within:.0%} of the fewest these pods can compute on this traffic ({floor:,})")
        else:
            reasons.append(f"that is {choice['computed_tokens'] / floor - 1:.1%} above the fewest possible ({floor:,}): the limits given leave no larger size")
        if choice["kind"] == "storage":
            reasons.append(f"in the record's {rows[0]['seconds'] / 60:.0f} minutes each pod would write {choice['storage_written_bytes'] / 2 ** 30:,.1f} GiB "
                           f"to the tier ({choice['storage_write_bytes_s'] / 1e6:,.0f} MB a second): the disk must take that beside the reads")
            reasons.append(f"a KV block comes back from the tier in {fetch_ms:g} ms against {compute_ms:g} ms to compute it; time the tier again "
                           "under load on one pod before all pods use it")
            least = choice["storage_write_bytes_s"] * STORE_MIN_AGE_S
            if choice["storage_bytes"] < 2 * least:
                reasons.append(f"FHR's store manager does not delete a KV block written in the last {STORE_MIN_AGE_S / 60:.0f} minutes: at this write "
                               f"rate that is {least / 2 ** 30:,.1f} GiB a pod, close to the size named, so expect the tier to run above it")
        return {"action": choice["kind"], "row": choice, "reasons": reasons, "not_offered": not_offered, "target_tokens": target}
    # No room can be added: the best order for the room there is.
    orders = [r for r in rows if r["kind"] == "order"]
    best = min(orders, key=lambda r: r["computed_tokens"]) if orders else None
    fhr = next((r for r in orders if r["host_policy"] == "reuse"), None)
    arc = next((r for r in orders if r["host_policy"] == "arc"), None)
    if fhr is not None and arc is not None and fhr["computed_tokens"] > arc["computed_tokens"] * (1 - SAME):
        best = arc if arc["computed_tokens"] <= now["computed_tokens"] else None       # FHR's policy only where it earns its place
    ideal = rows[2]["computed_tokens"]
    if best is not None and fewer(best) >= MIN_GAIN:
        reasons.append(f"no room can be added inside the limits given, so the order in today's room: {best['label']}. The pods would compute "
                       f"{best['computed_tokens']:,} prompt tokens against {now['computed_tokens']:,} today ({fewer(best):.1%} fewer)")
        gap = now["computed_tokens"] - ideal
        closed = (now["computed_tokens"] - best["computed_tokens"]) / gap if gap > 0 else 1.0
        reasons.append(f"an order that knew the future would compute {ideal:,} in the same room: this one closes {closed:.0%} of that gap. "
                       f"With room without limit any order computes {floor:,}, so room is worth more here than a better order")
        return {"action": "order", "row": best, "reasons": reasons, "not_offered": not_offered, "target_tokens": target}
    reasons.append(f"nothing inside the limits given computes at least {MIN_GAIN:.0%} fewer prompt tokens than today ({now['computed_tokens']:,}); "
                   f"room without limit would compute {floor:,}")
    return {"action": "keep", "row": None, "reasons": reasons, "not_offered": not_offered, "target_tokens": target}


def settings(spec: DeploymentSpec, rows: list[dict[str, Any]], choice: dict[str, Any], *, fetch_ms: float | None, compute_ms: float | None,
             fhr_code: bool = True, storage_root: str = "/mnt/fhr3-kv") -> dict[str, Any] | None:
    """The engine's settings for the recommended row, in the deployment's own block size."""
    row = choice.get("row")
    if row is None:
        return None
    cfg = dict(row["config"])
    per = spec.bytes_per_chunk
    cfg["tokens_per_chunk"] = spec.tokens_per_chunk
    # Host memory that stays as it is keeps the deployment's own figure, to the byte.
    cfg["host_chunks"] = spec.host_chunks if row["host_bytes"] == rows[0]["host_bytes"] else row["host_bytes"] // per
    cfg["storage_chunks"] = row["storage_bytes"] // per
    cfg["gpu_chunks"] = spec.gpu_chunks
    notes: list[str] = []
    index, guard = False, None
    if row["kind"] == "storage" and spec.engine == "vllm":
        fhr_row = next((r for r in rows if r["kind"] == "storage-fhr"), None)
        if fhr_code:
            index = True
            if fhr_row is not None and fhr_row["computed_tokens"] <= row["computed_tokens"] * (1 + SAME):
                cfg["host_policy"], cfg["signals"] = "reuse", "identity"
                notes.append("Host memory is ordered by FHR 3.1's policy, set not to refuse stores, with FHR's tier plug-in and its index around "
                             "vLLM's file tier. In the replay that computes no more prompt tokens than vLLM's own ARC order on the same tier, "
                             "and the index answers from memory whether a KV block is on disk, so a request does not wait for the file system.")
            else:
                notes.append("Host memory stays on vLLM's ARC order (FHR 3.1's policy computed more in the replay), with FHR's tier plug-in and its "
                             "index around vLLM's file tier. Try that combination under load on one pod before all pods use it.")
            if fetch_ms is not None and compute_ms is not None and fetch_ms >= GUARD_FROM * compute_ms:
                guard = compute_ms
            else:
                notes.append("The plug-in's guard against slow fetches is left off: the tier is timed at less than half the GPU's time for a KV "
                             "block. On a fast disk the guard can cost reuse: it refuses blocks that would have been cheaper to fetch than to compute.")
        else:
            notes.append("vLLM's own file tier, with no FHR code in the image. It asks the file system for every KV block, and requests wait "
                         "for the answers. FHR's tier plug-in answers from an index in memory.")
        if fhr_code:
            notes.append("FHR's tier plug-in refreshes a KV block file's time stamp whenever the block is used (mark_used, on by default "
                         "in FHR 3.2), so `fhr3 store-manager` deletes the block unused longest, across every engine that shares the "
                         "directory. Without the plug-in the time stamp is the time of writing and the block written longest ago goes first.")
        notes.append("Where the tier lives: a directory of the pod's own on a disk of the node. A pod's emptyDir volume may not be on the "
                     "node's fastest disk: on SageMaker HyperPod it can be on the node's EBS volume, while the node's NVMe instance store is "
                     "mounted at /opt/dlami/nvme and reached through a hostPath volume. Time the directory with `fhr3 tier-speed --root`. "
                     "A hostPath directory outlives its pod: empty it before the engine starts (deploy/k8s/vllm-worker.yaml shows how).")
    out = render(spec, cfg, storage_root, index, guard)
    out["notes"] = list(out.get("notes", [])) + notes
    return out


def _gib(n: float) -> str:
    return f"{n / 2 ** 30:,.1f} GiB"


RETURN_WITHIN_S = (60.0, 180.0, 600.0)


def returns(requests: list[Request], tokens_per_chunk: int) -> dict[str, Any] | None:
    """How soon a conversation comes back for its own KV blocks (FHR 3.2): the time a store has to span.

    For every request after the first of its session: the prompt tokens that repeat the beginning of an earlier request
    of the same session, and the time since that earlier request. Which conversation returns cannot be told in advance,
    but when it returns usually can: most of those tokens come back within minutes. So a store is sized by the minutes
    of traffic it holds, and what has been idle for longer is what it can lose.
    None for a record without sessions, or one in which no session returns.
    """
    seen: dict[Any, dict] = {}
    gaps: list[tuple[float, int]] = []
    for q in requests:
        if q.session is None:
            continue
        mine = seen.setdefault(q.session, {})
        matched, last = 0, None
        for i, block in enumerate(q.chain):
            if matched == i and block in mine:
                matched, last = matched + 1, mine[block]
            mine[block] = q.ts
        if matched and last is not None:
            gaps.append((q.ts - last, matched * tokens_per_chunk))
    total = sum(t for _, t in gaps)
    if not total:
        return None
    gaps.sort()
    run, p90 = 0, gaps[-1][0]
    for gap, t in gaps:
        run += t
        if run >= 0.9 * total:
            p90 = gap
            break
    return {"repeated_tokens": total, "returning_requests": len(gaps),
            "within": {int(s): sum(t for g, t in gaps if g <= s) / total for s in RETURN_WITHIN_S},
            "seconds_for_90_percent": p90}


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="fhr3 room", description=__doc__.split("\n\n")[0])
    p.add_argument("trace", help="the collector's request trace, or the adapter's record of the traffic (capture_path)")
    p.add_argument("--deployment", required=True, help="the deployment as it runs today (JSON, as for `fhr3 replay`)")
    p.add_argument("--scope", choices=["fleet", "replica"], default="fleet", help="fleet: the record holds every pod's requests. replica: one pod's")
    p.add_argument("--storage-fetch-ms-per-chunk", type=float, help="how fast a KV block comes back from the pods' disk (`fhr3 tier-speed`)")
    p.add_argument("--gpu-compute-ms-per-chunk", type=float, help="how fast the GPU computes one (scripts/gpu_compute_speed.py)")
    p.add_argument("--max-host-bytes", type=int, help="the most host memory a pod may use for KV blocks; default: today's, so host memory is not grown")
    p.add_argument("--max-storage-bytes", type=int, help="the most a pod's storage tier may hold; default: no limit")
    p.add_argument("--max-storage-write-bytes-s", type=float, help="the most a pod may write to its tier a second")
    p.add_argument("--no-storage", action="store_true", help="the pods have no disk for a tier: do not try one")
    p.add_argument("--no-fhr-code", action="store_true", help="the engine's image carries no FHR code: vLLM's own orders and its own file tier only")
    p.add_argument("--within", type=float, default=0.01, help="how close to the fewest possible prompt tokens counts as there (default 0.01)")
    p.add_argument("--storage-root", default="/mnt/fhr3-kv", help="where the tier is mounted in the pod")
    p.add_argument("--storage-order", choices=["written", "used"], default=None,
                   help="what a full tier loses first. used: the KV blocks unused longest; the default with FHR's code in the engine, whose "
                        "tier plug-in marks every use on the block's file (FHR 3.2), so that `fhr3 store-manager` deletes by last use. "
                        "written: the blocks written longest ago; the default with --no-fhr-code, where nothing marks a use")
    p.add_argument("--json", action="store_true")
    a = p.parse_args(argv)
    with open(a.deployment) as f:
        spec = DeploymentSpec.from_dict(json.load(f))
    requests, tokens_per_chunk, about = load(a.trace, spec)
    if len(requests) < 2:
        print(f"{a.trace}: {len(requests)} usable requests: nothing to replay", file=sys.stderr)
        return 1
    cfg0 = today(spec, a.scope, tokens_per_chunk, about)
    order = a.storage_order or ("written" if a.no_fhr_code else "used")
    rows = curve(requests, cfg0, spec, max_host_bytes=a.max_host_bytes, max_storage_bytes=a.max_storage_bytes,
                 storage=not a.no_storage, fhr_code=not a.no_fhr_code, within=a.within, storage_order=order)
    choice = decide(rows, fetch_ms=a.storage_fetch_ms_per_chunk, compute_ms=a.gpu_compute_ms_per_chunk,
                    max_storage_write_bytes_s=a.max_storage_write_bytes_s, within=a.within)
    back = returns(requests, tokens_per_chunk)
    out = {"deployment": spec.name, "record": about, "tokens_per_block": tokens_per_chunk, "rows": rows, "recommendation": choice,
           "returns": back, "storage_order": order,
           "settings": settings(spec, rows, choice, fetch_ms=a.storage_fetch_ms_per_chunk, compute_ms=a.gpu_compute_ms_per_chunk,
                                fhr_code=not a.no_fhr_code, storage_root=a.storage_root)}
    if a.json:
        print(json.dumps(out, indent=2, default=str))
        return 0
    now, floor = rows[0], rows[1]
    pods = cfg0.replicas
    print(f"{spec.name}: {len(requests):,} requests over {rows[0]['seconds'] / 60:.0f} minutes ({about['record']} record), replayed on {pods} "
          f"pod{'s' if pods != 1 else ''} with room for {cfg0.gpu_chunks * tokens_per_chunk:,} tokens of KV blocks in GPU memory and "
          f"{_gib(now['host_bytes'])} of host memory each.")
    print(f"Prompt tokens received: {now['prompt_tokens']:,}. Computed today: {now['computed_tokens']:,} ({now['computed_tokens'] / now['prompt_tokens']:.1%}). "
          f"Fewest possible: {floor['computed_tokens']:,} ({floor['computed_tokens'] / now['prompt_tokens']:.1%}).\n")
    print(f"{'room on each pod':78s} {'host memory':>12s} {'disk tier':>11s} {'prompt tokens computed':>23s} {'against today':>14s}")
    for r in rows:
        if r["kind"] == "today":
            change = ""
        else:
            change = f"{r['computed_tokens'] / now['computed_tokens'] - 1:+.1%}"
        mark = "  <- recommended" if r is choice.get("row") else ""
        bound = r["kind"] in ("floor", "best-order")
        print(f"{r['label'][:78]:78s} {'' if bound else _gib(r['host_bytes']):>12s} {'' if bound or not r['storage_bytes'] else _gib(r['storage_bytes']):>11s} "
              f"{r['computed_tokens']:>23,} {change:>14s}{mark}")
    print("\nLower is better. The two rows without sizes are bounds, not settings.")
    words = {"none": "no more room is needed", "storage": "add a storage tier on each pod's disk", "host": "give the pods more host memory",
             "order": "change the order in host memory", "keep": "leave the deployment as it is"}
    print(f"\nRecommendation: {words[choice['action']]}.")
    for why in choice["reasons"]:
        print(f"  - {why}")
    for why in choice["not_offered"]:
        print(f"  - not offered: {why}")
    if back:
        w = back["within"]
        print(f"\nHow soon KV blocks are needed again: of the {back['repeated_tokens']:,} prompt tokens that repeat a conversation's own earlier "
              f"prompt, {w[60]:.0%} come back within 1 minute, {w[180]:.0%} within 3 minutes and {w[600]:.0%} within 10 minutes "
              f"(90% within {back['seconds_for_90_percent'] / 60:.1f} minutes).")
        row = choice.get("row")
        if row and row.get("storage_bytes") and row.get("storage_written_bytes"):
            minutes = row["storage_bytes"] / (row["storage_written_bytes"] / row["seconds"]) / 60.0
            print(f"The recommended tier holds about {minutes:.0f} minutes of this traffic's writes on each pod. "
                  f"A full tier loses first what was {'unused' if order == 'used' else 'written'} longest ago.")
    if out["settings"]:
        s = out["settings"]
        print("\nSettings:")
        print("  " + " ".join(f"'{x}'" if str(x).startswith("{") else str(x) for x in s.get("args", [])))
        for name, value in (s.get("env") or {}).items():
            print(f"  environment of the engine's container: {name}={value}")
        for note in s.get("notes", []):
            print(f"  note: {note}")
    print("\nThis counts prompt tokens, not waiting time, and sees no reuse over gaps longer than the record. Check the setting on one pod first.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
