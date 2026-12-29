"""Which setting of the router in front of the model pods computes the fewest prompt tokens, on a deployment's own traffic.

    fhr3 router-advice CAPTURE --router dynamo|vllm-prefix --pods 4 --gpu-tokens 83232 [--host-tokens 0]
                       [--policy lru|arc|reuse] [--max-load-factor 1.5] [--seeds 3] [--json]

Why it exists. A router decides which pod gets a request, and with it whether the pod already holds the KV blocks
of the request's beginning. NVIDIA Dynamo's router as shipped puts load first and spreads requests that begin alike
over all its workers; with its own settings raised the workers compute fewer prompt tokens. The open-source vLLM
router has the opposite fault as shipped: it can send one pod far more than its even share of the requests, until
its minimum match length is raised. The right value depends on the traffic. This tool replays the routers' rules
over a deployment's own requests, so that a setting can be chosen before it is tried on the deployment.

How far it can be trusted. Its estimate rests on a replay, not on the deployment. The record's blocks are 256 bytes
of text, several times as long as the KV blocks of 16 tokens in which a pod reuses, so its token counts lie somewhat
above what the pods compute. Read the differences between settings, not the absolute counts.

What it reads. The adapter's record of the traffic (``capture_path`` in the adapter's settings; see
``fhr3.adapter.capture``): one line per request with its times, sizes and keyed hashes of its text in
blocks of 256 bytes. No text. It replays those requests through FHR's simulator, which runs the routers'
rules as read from their sources (``fhr3.sim.routers``) and the real eviction policy code, once for each
candidate setting, and prints for each the prompt tokens the pods would compute and the share of the prompt
tokens the busiest pod would get.

What it recommends. The candidate that computes the fewest tokens among those that give no pod more than
``--max-load-factor`` times its even share (1.5 by default: 37.5% with four pods). Candidates within 1% of
each other count as equal, and the mildest of them is named. A setting that reuses more by overloading one
pod is not a gain. If the router as shipped is itself over that limit, the best candidate within it is
recommended even when it computes no fewer tokens; if it is within the limit, a change is recommended only
when it computes at least 1% fewer.

For NVIDIA Dynamo the recommendation is always a setting with the overlap credit at 1 (the prefill load scale
raised alone). Dynamo's two settings are not alike: the scale weighs the prompt work a request would cause on
a worker, queue included; a credit above 1 counts held KV blocks for more than they are worth, and the router
then no longer sees the queue of a worker that holds a request's beginning. This tool counts tokens and load,
not waiting, so it cannot judge that cost. Settings with the credit raised (always with Dynamo's credit decay)
are replayed and shown; where one computes at least 1% fewer tokens than the recommendation it is named as an
alternative, with what it risks. The tool also says how much of the traffic sits under the single most common
long beginning: if that is more than one pod's even share, a raised credit sends that family to one pod.

What it cannot tell. Waiting times: it counts tokens and load, not seconds. It uses the times the capture
recorded, so a setting that would shorten or lengthen requests is replayed with the old times. Check the
recommended setting on the deployment before relying on it; the same capture taken afterwards shows the result.
"""

from __future__ import annotations

import argparse
import json
import sys
from typing import Any

from ..sim.judge import judge_settings
from ..sim.routers import DYNAMO_WEIGHTS, PREFIX_MIN_MATCH
from ..sim.trace import Request

BLOCK_BYTES = 256
DEFAULT_BYTES_PER_TOKEN = 4.0
SAME = 0.01                 # candidates this close in tokens computed are not told apart
# Candidates, mildest first (fhr3.sim.routers). Dynamo: (prefill load scale, overlap credit, credit decay); 1, 1 and 0 is
# Dynamo as shipped. The open-source vLLM router: --prefix-min-match-length in characters; 0 is the router as shipped.
LONG_BEGINNING_TOKENS = 2048        # a beginning this long, shared by a family of requests, is what a raised credit herds on


def read_capture(path: str) -> tuple[list[Request], dict[str, Any]]:
    """The adapter's capture as simulator requests, and what the file says about its own units."""
    requests, texts, tokens, marks, skipped = [], 0, 0, 0, 0
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
                chain = [bytes.fromhex(m) for m in row["marks"]]
                at = float(row["t"])
            except (ValueError, KeyError, TypeError):
                skipped += 1
                continue
            if not chain or row.get("status", 200) >= 400:
                skipped += 1
                continue
            if isinstance(row.get("p"), int) and row["p"] > 0:
                texts += row.get("bytes") or len(chain) * BLOCK_BYTES
                tokens += row["p"]
                marks += len(chain)
            requests.append(Request(ts=at, chain=chain, session=row.get("sid"), app=row.get("app"),
                                    output_tokens=row.get("o"), ttft_s=row.get("ttft"), duration_s=row.get("dur"),
                                    cached_tokens=row.get("c")))
    requests.sort(key=lambda r: r.ts)
    bytes_per_token = texts / tokens if tokens else DEFAULT_BYTES_PER_TOKEN
    tokens_per_block = tokens / marks if marks else BLOCK_BYTES / DEFAULT_BYTES_PER_TOKEN
    return requests, {"requests": len(requests), "skipped": skipped, "bytes_per_token": bytes_per_token,
                      "tokens_per_block": tokens_per_block, "tokens_reported": tokens > 0}


def candidates(router: str, bytes_per_token: float) -> list[tuple[str, str, dict]]:
    """(label, the setting as the router takes it, the simulator's settings) for each candidate, mildest first."""
    if router == "dynamo":
        return [(f"prefill load scale {s}, overlap credit {c}" + (f", credit decay {d}" if d else "") + (" (as shipped)" if (s, c, d) == (1, 1, 0) else ""),
                 f"--router-prefill-load-scale {s} --router-kv-overlap-score-credit {c}" + (f" --router-kv-overlap-score-credit-decay {d}" if d else ""),
                 {"prefill_load_scale": float(s), "overlap_credit": float(c), "overlap_credit_decay": float(d)}) for s, c, d in DYNAMO_WEIGHTS]
    return [(f"minimum match {n:,} characters" + (" (as shipped)" if n == 0 else ""), f"--prefix-min-match-length {n}",
             {"prefix_min_match_chars": n, "chars_per_token": bytes_per_token}) for n in PREFIX_MIN_MATCH]


def advise(requests: list[Request], *, router: str, pods: int, gpu_tokens: int, host_tokens: int, tokens_per_block: float,
           bytes_per_token: float, policy: str = "lru", max_load_factor: float = 1.5, seeds: int = 3) -> dict[str, Any]:
    """Judge every candidate and choose. Returns the rows and the index of the recommended one (None: keep as shipped)."""
    per_chunk = max(1, round(tokens_per_block))
    name = "dynamo-kv" if router == "dynamo" else "prefixaware"
    rows = []
    for label, flags, settings in candidates(router, bytes_per_token):
        got = judge_settings(requests, pods=pods, gpu_chunks=max(1, gpu_tokens // per_chunk), host_chunks=host_tokens // per_chunk,
                             policy=policy, router=name, router_settings=settings, tokens_per_chunk=per_chunk,
                             seeds=tuple(range(5, 5 + seeds)), signals="identity" if policy in ("reuse", "return") else "none")
        rows.append({"label": label, "flags": flags, "computed_tokens": got["computed_tokens"], "prompt_tokens": got["prompt_tokens"],
                     "computed_share": got["computed_share"], "busiest_pod_share": got["busiest_pod_prompt_share"],
                     "credit_above_1": settings.get("overlap_credit", 1.0) > 1.0})
    limit = max_load_factor / pods
    shipped = rows[0]
    for r in rows:
        r["against_shipped"] = r["computed_tokens"] / shipped["computed_tokens"] - 1.0
        r["over_load_limit"] = r["busiest_pod_share"] > limit
    # The recommendation comes from the candidates that leave the router aware of every pod's queue (Dynamo: credit 1).
    plain = [i for i, r in enumerate(rows) if not r["credit_above_1"]]
    k, reason = choose([rows[i] for i in plain])
    chosen = plain[k]
    # A candidate with the credit raised is named beside it only if it computes at least 1% fewer tokens within the load limit.
    more = [i for i, r in enumerate(rows) if r["credit_above_1"] and not r["over_load_limit"]
            and r["computed_tokens"] <= rows[chosen]["computed_tokens"] * (1 - SAME)]
    alternative = None
    if more:
        best = min(more, key=lambda i: rows[i]["computed_tokens"])
        alternative = next(i for i in more if rows[i]["computed_tokens"] <= rows[best]["computed_tokens"] * (1 + SAME))
    return {"rows": rows, "recommended": chosen, "reason": reason, "alternative_with_credit_above_1": alternative, "load_limit": limit,
            "tokens_per_chunk": per_chunk, "long_beginning": long_beginning(requests, tokens_per_block) if router == "dynamo" else None}


def long_beginning(requests: list[Request], tokens_per_block: float) -> dict[str, Any]:
    """How much of the traffic sits under the single most common beginning of ``LONG_BEGINNING_TOKENS`` tokens or more.

    A capture's marks continue one another, so the mark at a depth names the whole beginning up to it. The share is of
    the requests' blocks, which stand for their prompt tokens.
    """
    depth = max(1, int(-(-LONG_BEGINNING_TOKENS // max(1.0, tokens_per_block))))
    total = sum(len(r.chain) for r in requests)
    families: dict = {}
    for r in requests:
        if len(r.chain) >= depth:
            key = r.chain[depth - 1]
            n, blocks = families.get(key, (0, 0))
            families[key] = (n + 1, blocks + len(r.chain))
    if not families or not total:
        return {"tokens": LONG_BEGINNING_TOKENS, "share": 0.0, "requests": 0}
    n, blocks = max(families.values(), key=lambda v: v[1])
    return {"tokens": LONG_BEGINNING_TOKENS, "share": blocks / total, "requests": n}


def choose(rows: list[dict]) -> tuple[int, str]:
    """The index of the row to recommend (0: the router as shipped) and why, in a word: ``fewer_tokens``,
    ``load`` (as shipped overloads one pod and this one does not), ``no_gain`` or ``all_over_limit``."""
    shipped = rows[0]
    within = [i for i, r in enumerate(rows) if not r["over_load_limit"]]
    if not within:
        return 0, "all_over_limit"
    best = min(within, key=lambda i: rows[i]["computed_tokens"])
    # Among candidates that do equally well, the mildest: the first within SAME of the best.
    chosen = next(i for i in within if rows[i]["computed_tokens"] <= rows[best]["computed_tokens"] * (1 + SAME))
    if chosen == 0:
        return 0, "no_gain"
    if rows[chosen]["computed_tokens"] <= shipped["computed_tokens"] * (1 - SAME):
        return chosen, "fewer_tokens"
    if shipped["over_load_limit"]:
        return chosen, "load"
    return 0, "no_gain"


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="fhr3 router-advice", description=__doc__.split("\n\n")[0])
    p.add_argument("capture", help="the adapter's record of the traffic (its capture_path)")
    p.add_argument("--router", choices=["dynamo", "vllm-prefix"], required=True,
                   help="dynamo: NVIDIA Dynamo's KV-aware router and its two weights. vllm-prefix: the open-source vLLM "
                        "router's prefix-aware rule and its minimum match length")
    p.add_argument("--pods", type=int, required=True, help="model pods (Dynamo: workers) behind the router")
    p.add_argument("--gpu-tokens", type=int, required=True,
                   help="room for KV blocks in one pod's GPU memory, in tokens (vLLM logs it at start as 'GPU KV cache size')")
    p.add_argument("--host-tokens", type=int, default=0, help="room for KV blocks in one pod's host memory, in tokens; 0: none")
    p.add_argument("--policy", choices=["lru", "arc", "reuse"], default="lru",
                   help="what decides which KV blocks host memory keeps: vLLM's lru or arc, or FHR 3.1's reuse-aware policy")
    p.add_argument("--max-load-factor", type=float, default=1.5,
                   help="a setting is not recommended if it gives one pod more than this many times its even share of the prompt tokens")
    p.add_argument("--seeds", type=int, default=3, help="draws to average (the routers break ties at random)")
    p.add_argument("--json", action="store_true")
    a = p.parse_args(argv)
    requests, about = read_capture(a.capture)
    if len(requests) < 2:
        print(f"{a.capture}: {about['requests']} usable requests ({about['skipped']} lines skipped): nothing to replay", file=sys.stderr)
        return 1
    out = advise(requests, router=a.router, pods=a.pods, gpu_tokens=a.gpu_tokens, host_tokens=a.host_tokens,
                 tokens_per_block=about["tokens_per_block"], bytes_per_token=about["bytes_per_token"], policy=a.policy,
                 max_load_factor=a.max_load_factor, seeds=a.seeds)
    out["capture"] = about
    if a.json:
        print(json.dumps(out, indent=2))
        return 0
    seconds = requests[-1].ts - requests[0].ts
    print(f"{about['requests']:,} requests over {seconds / 60:.0f} minutes ({about['skipped']} lines skipped); "
          f"{about['bytes_per_token']:.1f} bytes of request to a prompt token"
          + ("" if about["tokens_reported"] else " (assumed: the answers reported no token counts)") + ".")
    print(f"Replayed on {a.pods} pods with room for {a.gpu_tokens:,} tokens of KV blocks in GPU memory"
          + (f" and {a.host_tokens:,} in host memory ({a.policy})" if a.host_tokens else "") + ".\n")
    print(f"{'setting':62s} {'prompt tokens computed':>22s} {'against as shipped':>19s} {'busiest pod':>12s}")
    for i, r in enumerate(out["rows"]):
        mark = ("  <- recommended" if i == out["recommended"] else "  (over the load limit)" if r["over_load_limit"]
                else "  <- alternative: hides a pod's queue from the router" if i == out.get("alternative_with_credit_above_1") else "")
        print(f"{r['label']:62s} {r['computed_tokens']:>22,.0f} {r['against_shipped']:>+18.1%} {r['busiest_pod_share']:>11.1%}{mark}")
    chosen = out["rows"][out["recommended"]]
    print(f"\nLower is better. A pod's even share is {1 / a.pods:.1%}; a setting that gives one pod more than {out['load_limit']:.1%} is not recommended.")
    shipped = out["rows"][0]
    if out["reason"] == "all_over_limit":
        print("Recommendation: none. Every candidate, the router as shipped included, gives one pod more than the limit; "
              "this traffic needs more pods or another routing rule.")
    elif out["reason"] == "no_gain":
        print("Recommendation: leave the router as shipped; no candidate computes at least 1% fewer tokens within the load limit.")
    elif out["reason"] == "load":
        print(f"Recommendation: {chosen['flags']}  (as shipped the router gives one pod {shipped['busiest_pod_share']:.1%} of the prompt tokens; "
              f"with this setting {chosen['busiest_pod_share']:.1%}, and {chosen['against_shipped']:+.1%} prompt tokens computed in this replay).")
    else:
        print(f"Recommendation: {chosen['flags']}  ({-chosen['against_shipped']:.1%} fewer prompt tokens computed in this replay).")
    alt, fam = out.get("alternative_with_credit_above_1"), out.get("long_beginning")
    if fam is not None:
        heavy = fam["share"] > 1.0 / a.pods
        print(f"\nThe most common beginning of {fam['tokens']:,} tokens or more covers {fam['share']:.1%} of the prompt tokens ({fam['requests']:,} requests); "
              f"a pod's even share is {1 / a.pods:.1%}."
              + (" That family is more than one pod can take: do not raise Dynamo's overlap credit above 1 on this traffic." if heavy else ""))
        if alt is not None:
            r = out["rows"][alt]
            print(f"Alternative, if GPU work matters more than waiting: {r['flags']}  ({1 - r['computed_tokens'] / chosen['computed_tokens']:.1%} fewer prompt tokens "
                  "than the recommendation in this replay). With the credit above 1 the router no longer sees the queue of a pod that holds a request's beginning: "
                  "requests can wait there while other pods are idle." + (" Not advised here, for the reason above." if heavy else ""))
    print("This counts tokens and load, not waiting time. Try the setting on the deployment and take the capture again.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
