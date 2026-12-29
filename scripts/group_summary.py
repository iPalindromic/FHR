"""Summarise one run of the enterprise mix against a group of servers.

    python3 group_summary.py DIR [--label TEXT] [--warm-s 300]

Reads from DIR what the run left behind:

* ``results.jsonl``          the driver's record of every request (scripts/live_enterprise.py)
* ``g-*-metrics.txt``        each server's own counters (vLLM's /metrics) at the end of the run
* ``preflight.json``         the check, made just before the traffic started, that every server and adapter
                             had nothing in memory and nothing counted (scripts/group_preflight.py); optional

Writes ``summary.json`` there and prints the figures. The tokens the group processed are taken from
the servers' counters, because they cover everything the servers were sent, including requests FHR
itself makes; the driver's records give the split by application and the timings.
"""

from __future__ import annotations

import argparse
import collections
import glob
import json
import os
import re
import statistics


def q(v: list, p: float):
    return v[min(len(v) - 1, int(len(v) * p))] if v else None


def engine_counters(path: str) -> dict:
    t = open(path).read()

    def g(name: str, extra: str = "") -> float:
        m = re.search(r"^vllm:" + name + r"\{[^}]*" + extra + r"[^}]*\} (\S+)", t, re.M)
        return float(m.group(1)) if m else 0.0
    n_it = g("inter_token_latency_seconds_count")
    return {"prompt_tokens": int(g("prompt_tokens_total")), "cached_tokens": int(g("prompt_tokens_cached_total")),
            "generation_tokens": int(g("generation_tokens_total")),
            "requests": int(g("request_success_total", 'finished_reason="stop"') + g("request_success_total", 'finished_reason="length"')),
            "ms_between_tokens": 1000 * g("inter_token_latency_seconds_sum") / n_it if n_it else None,
            "queue_s_mean": g("request_queue_time_seconds_sum") / max(1.0, g("request_queue_time_seconds_count")),
            "host_to_gpu_bytes": int(g("kv_offload_total_bytes_total", 'transfer_type="CPU_to_GPU"')),
            "gpu_to_host_bytes": int(g("kv_offload_total_bytes_total", 'transfer_type="GPU_to_CPU"'))}


def stats(rows: list) -> dict:
    prompt = sum(r["prompt_tokens"] for r in rows)
    cached = sum(r["cached_tokens"] for r in rows)
    ttft = sorted(r["ttft_s"] for r in rows if r.get("ttft_s") is not None)
    return {"requests": len(rows), "prompt_tokens": prompt, "cached_tokens": cached, "processed_tokens": prompt - cached,
            "reused_share": cached / prompt if prompt else 0.0, "prompt_tokens_mean": prompt / len(rows) if rows else 0.0,
            "completion_tokens": sum(r.get("completion_tokens") or 0 for r in rows),
            "ttft_mean_s": statistics.mean(ttft) if ttft else None, "ttft_p50_s": q(ttft, .5), "ttft_p95_s": q(ttft, .95),
            "ttft_p99_s": q(ttft, .99), "latency_mean_s": statistics.mean(r["latency_s"] for r in rows) if rows else None}


def clean_start(folder: str, ok: list, group: dict | None) -> dict:
    """The evidence that this run inherited nothing from an earlier one.

    Before the run: ``preflight.json``, written by ``group_preflight.py`` just before the
    traffic started (None if the run was started without it). After the run, two things that
    could not hold on servers that had served anything else: the first request of every
    application reused nothing, and the servers' counters add up to exactly what the driver sent.
    """
    path = os.path.join(folder, "preflight.json")
    before = json.load(open(path)) if os.path.exists(path) and os.path.getsize(path) else None
    first = {}
    for r in sorted(ok, key=lambda r: r["sent"]):
        first.setdefault(r["app"], {"reused_tokens": r["cached_tokens"], "prompt_tokens": r["prompt_tokens"]})
    exact = None
    if group:
        exact = (group["prompt_tokens"] == sum(r["prompt_tokens"] for r in ok) and group["cached_tokens"] == sum(r["cached_tokens"] for r in ok)
                 and group["requests"] == len(ok))
    return {"before_the_run": before, "first_request_of_each_application": first, "servers_counted_exactly_this_run": exact}


def main(argv: list | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("dir")
    p.add_argument("--label", default="")
    p.add_argument("--warm-s", type=float, default=300.0, help="the steady figures leave out this much of the start")
    a = p.parse_args(argv)
    rows = [json.loads(line) for line in open(os.path.join(a.dir, "results.jsonl"))]
    real = [r for r in rows if not r.get("mark")]
    ok = [r for r in real if "error" not in r]
    marks = [r for r in rows if r.get("mark")]
    errors = collections.Counter(r["error"] for r in real if "error" in r)
    t0 = min(r["sent"] for r in real)
    span = max(r["sent"] for r in real) - t0
    out = {"label": a.label, "requests": len(real), "failed": len(real) - len(ok), "errors": dict(errors),
           "sessions": len({r["session"] for r in real}), "seconds": span, "requests_per_s": len(real) / span if span else 0.0,
           "marks": len(marks), "marks_failed": sum("error" in r for r in marks), "all": stats(ok),
           "steady": stats([r for r in ok if r["sent"] - t0 >= a.warm_s]), "apps": {}}
    for app in sorted({r["app"] for r in ok}):
        mine = [r for r in ok if r["app"] == app]
        s = stats(mine)
        turns = collections.Counter(r["turn"] for r in mine)
        s["sessions"] = len({r["session"] for r in mine})
        s["first_turn_reused_share"] = (sum(r["cached_tokens"] for r in mine if r["turn"] == 1)
                                        / max(1, sum(r["prompt_tokens"] for r in mine if r["turn"] == 1)))
        later = [r for r in mine if r["turn"] > 1]
        s["later_turn_reused_share"] = sum(r["cached_tokens"] for r in later) / max(1, sum(r["prompt_tokens"] for r in later))
        s["requests_per_session"] = len(mine) / s["sessions"]
        s["max_turn"] = max(turns)
        out["apps"][app] = s
    servers = {}
    for path in sorted(glob.glob(os.path.join(a.dir, "g-*-metrics.txt"))):
        servers[os.path.basename(path)[:-len("-metrics.txt")]] = engine_counters(path)
    if servers:
        tot = {k: sum(s[k] for s in servers.values()) for k in ("prompt_tokens", "cached_tokens", "generation_tokens", "requests",
                                                                "host_to_gpu_bytes", "gpu_to_host_bytes")}
        tot["processed_tokens"] = tot["prompt_tokens"] - tot["cached_tokens"]
        tot["reused_share"] = tot["cached_tokens"] / tot["prompt_tokens"] if tot["prompt_tokens"] else 0.0
        tot["requests_per_server"] = {name: s["requests"] for name, s in servers.items()}
        its = [s["ms_between_tokens"] for s in servers.values() if s["ms_between_tokens"]]
        tot["ms_between_tokens"] = statistics.mean(its) if its else None
        tot["queue_s_mean"] = statistics.mean(s["queue_s_mean"] for s in servers.values())
        out["group"] = tot
        out["servers"] = servers
    out["clean_start"] = clean_start(a.dir, ok, out.get("group"))
    json.dump(out, open(os.path.join(a.dir, "summary.json"), "w"), indent=1)
    c = out["clean_start"]
    before = c["before_the_run"]
    print(f"   clean start: before the run {'not checked' if before is None else 'verified clean' if before['clean'] else 'NOT CLEAN'}"
          + (f" ({len(before['servers'])} servers, {len(before['adapters'])} adapters, checked {before['checked']})" if before else "")
          + f"; first request of each application reused {sum(v['reused_tokens'] for v in c['first_request_of_each_application'].values())} tokens"
          + ("" if c["servers_counted_exactly_this_run"] is None else
             f"; servers counted exactly what the driver sent: {'yes' if c['servers_counted_exactly_this_run'] else 'NO'}"))

    al = out["all"]
    print(f"== {a.label or a.dir}: {out['requests']:,} requests ({out['failed']} failed {dict(errors) or ''}), "
          f"{out['sessions']:,} sessions, {out['requests_per_s']:.2f} requests/s, {out['marks']} 'ended' marks")
    print(f"   driver: prompt {al['prompt_tokens']:,}  reused {al['reused_share']:.2%}  processed {al['processed_tokens']:,}  "
          f"TTFT mean {al['ttft_mean_s']:.3f} s  p50 {al['ttft_p50_s']:.3f}  p95 {al['ttft_p95_s']:.3f}  p99 {al['ttft_p99_s']:.3f}")
    if servers:
        g = out["group"]
        print(f"   group (servers' own counters): prompt {g['prompt_tokens']:,}  reused {g['reused_share']:.2%}  "
              f"processed {g['processed_tokens']:,}  generated {g['generation_tokens']:,}  "
              f"{g['ms_between_tokens']:.1f} ms between tokens  queue {g['queue_s_mean']:.3f} s  "
              f"requests per server {list(g['requests_per_server'].values())}")
    print(f"   {'application':16} {'sessions':>8} {'requests':>8} {'prompt/req':>10} {'reused':>8} {'turn 1':>8} {'later':>8} "
          f"{'processed':>11} {'TTFT mean':>10} {'p95':>7}")
    for app, s in out["apps"].items():
        print(f"   {app:16} {s['sessions']:>8,} {s['requests']:>8,} {s['prompt_tokens_mean']:>10,.0f} {s['reused_share']:>8.1%} "
              f"{s['first_turn_reused_share']:>8.1%} {s['later_turn_reused_share']:>8.1%} {s['processed_tokens']:>11,} "
              f"{s['ttft_mean_s']:>10.3f} {s['ttft_p95_s']:>7.2f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
