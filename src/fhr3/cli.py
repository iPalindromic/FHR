"""``fhr3`` command line.

In the pod:      collector
In the cluster:  analyzer, store-manager, adapter
Offline:         replay, ceiling, verify, compare, report, merge-captures, convert-mooncake
For teams:       prefix-id
Setup:           keygen, salt-digest
"""

from __future__ import annotations

import argparse
import base64
import json
import logging
import os
import secrets
import signal
import sys
import time


def _collector(a) -> int:
    from .collector.service import Collector, CollectorConfig

    c = Collector(CollectorConfig.from_env())
    for sig in (signal.SIGTERM, signal.SIGINT):
        signal.signal(sig, lambda *_: c.stop())           # the loop then flushes once more and returns
    c.run()
    return 0


def _analyzer(a) -> int:
    from .analyzer.server import AnalyzerService, ServiceConfig

    import threading

    svc = AnalyzerService(ServiceConfig.load(a.config))
    done = threading.Event()
    # The handler only sets a flag. Stopping the server from inside a signal handler would wait
    # for the accept loop from the thread that runs it, and never return.
    for sig in (signal.SIGTERM, signal.SIGINT):
        signal.signal(sig, lambda *_: done.set())
    svc.serve(block=False)
    while not done.wait(1.0):
        pass
    svc.stop()                                            # saves the snapshot, if one is configured
    return 0


def _load_trace(path: str, infer: bool):
    from .sim.trace import infer_sessions, read_trace

    reqs = list(read_trace(path))
    if infer or any(r.session is None for r in reqs):
        infer_sessions(reqs)
    return reqs


def _replay(a) -> int:
    """Phases 0 and 1 in one command: the ceiling, the replay matrix, the recommendation, the settings."""
    from .analyzer.ceiling import ceilings
    from .configurator.recommend import Budget, recommend
    from .configurator.render import render
    from .ids import DeploymentSpec
    from .sim.matrix import build_matrix, run_matrix
    from .sim.trace import mark_done

    with open(a.deployment) as f:
        spec = DeploymentSpec.from_dict(json.load(f))
    if a.storage_guard and a.gpu_compute_ms_per_chunk is None:
        raise SystemExit("--storage-guard needs --gpu-compute-ms-per-chunk: the time the GPU takes to compute a chunk again")
    reqs = _load_trace(a.trace, a.infer_sessions)
    if a.exact_done:
        mark_done(reqs)
    has_signals = any(r.signal is not None for r in reqs)
    rows = run_matrix(reqs, build_matrix(spec, a.scope, has_sessions=True, has_signals=has_signals), spec)
    # The ceiling is one ideal cache with all the memory the capture's traffic had: one replica's
    # for a replica capture, the whole fleet's for a fleet capture.
    memory = (spec.gpu_chunks + spec.host_chunks) * (spec.replicas if a.scope == "fleet" else 1)
    ceil = ceilings(reqs, memory, a.k)
    budget = Budget(
        # Growing host memory is the operator's call: without a budget, stay at today's size.
        max_host_bytes=a.max_host_bytes if a.max_host_bytes is not None else spec.host_bytes, max_storage_bytes=a.max_storage_bytes,
        max_storage_write_bytes_s=a.max_storage_write_bytes_s, allow_routing_change=not a.keep_routing,
        allow_cache_aware_router=not a.plain_router,
        allow_signals=not a.no_signals, allow_second_write=a.allow_second_write, allow_fp8_kv=a.allow_fp8_kv,
        storage_fetch_ms_per_chunk=a.storage_fetch_ms_per_chunk, gpu_compute_ms_per_chunk=a.gpu_compute_ms_per_chunk,
    )
    rec = recommend(spec, rows, budget, ceiling_share=ceil[0]["share"], simulator_validated=a.validated)
    out = {"deployment": spec.name, "requests": len(reqs), "ceiling": ceil, "matrix": rows,
           "recommendation": rec.as_dict(),
           "settings": (render(spec, rec.row["config"], a.storage_root, a.storage_index,
                               a.gpu_compute_ms_per_chunk if a.storage_guard else None,
                               a.cache_aware_admission_window, a.sglang_eviction) if rec.row else None)}
    if a.json:
        print(json.dumps(out, indent=2))
        return 0
    cur = rec.current_share
    print(f"{spec.name}: {len(reqs)} requests. Current configuration serves {cur:.1%} of prompt tokens from cache.")
    print(f"Ceiling at this memory {ceil[0]['share']:.1%} (shared templates {ceil[0]['template']:.1%}, "
          f"session history {ceil[0]['private']:.1%}); every repeat {ceil[0]['every_repeat']:.1%}.")
    print(f"\n{'cached':>7} {'written':>8}  configuration")
    for r in sorted(rows, key=lambda r: -r["cached_share"]):
        print(f"{r['cached_share']:7.1%} {r['storage_write_share']:8.1%}  {r['name']}")
    print(f"\nRecommendation: {rec.action}" + (f" -> {rec.row['name']} ({rec.predicted_share:.1%})" if rec.row else ""))
    for why in rec.reasons:
        print(f"  - {why}")
    if out["settings"]:
        print("\nSettings:")
        print("  " + " ".join(f"'{x}'" if x.startswith("{") else x for x in out["settings"]["args"]))
        for name, value in (out["settings"].get("env") or {}).items():
            print(f"  environment of the engine's container: {name}={value}")
        if out["settings"]["router"]:
            router = out["settings"]["router"]
            print(f"  router: {router['strategy']}"
                  + "".join(f"\n  {key.replace('_', ' ')}: {' '.join(router[key])}" for key in ("vllm_router_args", "dynamo_frontend_args")
                            if router.get(key)))
        for n in out["settings"]["notes"]:
            print(f"  note: {n}")
    return 0


def _ceiling(a) -> int:
    from .analyzer.ceiling import ceilings, pod_bound

    reqs = _load_trace(a.trace, a.infer_sessions)
    if not a.per_pod:
        print(json.dumps(ceilings(reqs, a.capacity, a.k), indent=2))
        return 0
    # The fewest chunks each pod could have computed with the requests it was really sent: what is left for any
    # retention policy, split of memory or admission rule on that pod. Needs a trace that names each request's pod.
    named = [r for r in reqs if r.pod is not None]
    if not named:
        raise SystemExit("--per-pod needs a trace whose rows name the pod that served each request (field \"pod\")")
    pods = sorted({r.pod for r in named})
    index = {name: i for i, name in enumerate(pods)}
    out = pod_bound(named, [index[r.pod] for r in named], len(pods), a.capacity)
    for name, row in zip(pods, out["pods"]):
        row["pod"] = name
    out.update(capacity_chunks=a.capacity, requests=len(named), requests_without_a_pod=len(reqs) - len(named))
    print(json.dumps(out, indent=2))
    return 0


def _verify(a) -> int:
    import urllib.request

    from .configurator.verify import cached_share, mean_ttft, parse_prometheus, verify

    def scrape(url: str) -> dict:
        with urllib.request.urlopen(url.rstrip("/") + "/metrics", timeout=10) as r:
            return parse_prometheus(r.read().decode())

    before = {u: scrape(u) for u in (a.canary_url, a.control_url) if u}
    time.sleep(a.window_s)
    after = {u: scrape(u) for u in before}
    canary = cached_share(a.engine, before[a.canary_url], after[a.canary_url])
    control = cached_share(a.engine, before[a.control_url], after[a.control_url]) if a.control_url else None
    # Time to first token comes from the engines' own histograms unless given on the command line.
    c_ttft = a.canary_ttft if a.canary_ttft is not None else mean_ttft(a.engine, before[a.canary_url], after[a.canary_url])
    k_ttft = a.control_ttft
    if k_ttft is None and a.control_url:
        k_ttft = mean_ttft(a.engine, before[a.control_url], after[a.control_url])
    v = verify(a.predicted, canary, control, a.predicted_control, c_ttft, k_ttft, a.tolerance)
    print(json.dumps(v.__dict__, indent=2))
    return 0 if v.accept else 1


def _compare(a) -> int:
    """A live A/B run: the cached share of two replicas over the same window.

    This is how SGLang settings are judged until its tier model is validated, and
    the first step of every canary: run it with both replicas on the same configuration to
    measure the noise before reading a difference as an effect.
    """
    import urllib.request

    from .configurator.verify import METRICS, cached_share, mean_ttft, parse_prometheus

    names = dict(METRICS[a.engine])
    if a.queries_metric:
        names["queries"] = a.queries_metric
    if a.hits_metric:
        names["hits"] = a.hits_metric

    def scrape(url: str) -> dict:
        with urllib.request.urlopen(url.rstrip("/") + "/metrics", timeout=10) as r:
            return parse_prometheus(r.read().decode())

    before = {u: scrape(u) for u in (a.a_url, a.b_url)}
    time.sleep(a.window_s)
    after = {u: scrape(u) for u in before}
    sa = cached_share(a.engine, before[a.a_url], after[a.a_url], names)
    sb = cached_share(a.engine, before[a.b_url], after[a.b_url], names)
    out = {"engine": a.engine, "window_s": a.window_s,
           "a": {"url": a.a_url, "cached_share": sa, "mean_ttft_s": mean_ttft(a.engine, before[a.a_url], after[a.a_url])},
           "b": {"url": a.b_url, "cached_share": sb, "mean_ttft_s": mean_ttft(a.engine, before[a.b_url], after[a.b_url])},
           "difference": (sb - sa) if sa is not None and sb is not None else None}
    print(json.dumps(out, indent=2))
    return 0


def _report(a) -> int:
    import ssl
    import urllib.parse
    import urllib.request

    q = {"deployment": a.deployment, "limit": str(a.limit), "format": "md" if a.markdown else "json"}
    if a.tenant:
        q["tenant"] = a.tenant
    ctx = None
    if a.url.startswith("https://"):
        ctx = ssl.create_default_context(cafile=a.ca)
        if a.cert and a.key:
            ctx.load_cert_chain(a.cert, a.key)
    with urllib.request.urlopen(a.url.rstrip("/") + "/v1/report?" + urllib.parse.urlencode(q), timeout=30, context=ctx) as r:
        body = r.read().decode()
    if a.out:
        with open(a.out, "w") as f:
            f.write(body)
    else:
        print(body)
    return 0


def _convert_mooncake(a) -> int:
    from .sim.trace import from_mooncake, infer_sessions, write_trace

    reqs = from_mooncake(a.src)
    infer_sessions(reqs)
    write_trace(a.dst, reqs)
    print(f"{len(reqs)} requests, {len({r.session for r in reqs})} sessions")
    return 0


def _merge_captures(a) -> int:
    """A fleet capture is every replica's capture, in time order."""
    import heapq

    from .sim.trace import read_trace, write_trace

    merged = list(heapq.merge(*[read_trace(p) for p in a.captures], key=lambda r: r.ts))
    write_trace(a.out, merged)
    print(f"{len(merged)} requests from {len(a.captures)} captures")
    return 0


def _salt_digest(a) -> int:
    from .ids import KeyRing

    print(KeyRing.load(a.keys).salt_digest(sys.stdin.readline().rstrip("\n")))
    return 0


def _keygen(a) -> int:
    print(base64.b64encode(secrets.token_bytes(32)).decode())
    return 0


PASSTHROUGH = {
    "prefix-id": ("fhr3.tools.prefix_tool", "compute prefix IDs or content fingerprints of your own prompts"),
    "store-manager": ("fhr3.storemgr.cli", "keep a shared KV store inside its size, age and tenant rules"),
    "tier-speed": ("fhr3.tools.tier_speed", "time how fast a storage tier gives a chunk back, before recommending it"),
    "room": ("fhr3.tools.room", "how much room for KV blocks the traffic needs (host memory, a tier on the pods' disk), and the settings for it"),
    "router-advice": ("fhr3.tools.router_advice", "which router setting computes the fewest prompt tokens, replayed on the adapter's "
                                                  "record of a deployment's own traffic (NVIDIA Dynamo's weights, the vLLM router's minimum match)"),
    "adapter": ("fhr3.adapter.cli", "run the signal adapter (router filter)"),
}


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=os.environ.get("FHR3_LOG_LEVEL", "INFO"),
                        format="%(asctime)s %(name)s %(levelname)s %(message)s")
    argv = sys.argv[1:] if argv is None else argv
    if argv and argv[0] in PASSTHROUGH:
        import importlib

        return importlib.import_module(PASSTHROUGH[argv[0]][0]).main(argv[1:])

    p = argparse.ArgumentParser(prog="fhr3", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("collector", help="run the in-pod event collector (configured by FHR3_* environment variables)")
    s = sub.add_parser("analyzer", help="run the analyzer service")
    s.add_argument("--config", required=True)

    r = sub.add_parser("replay", help="ceiling, replay matrix, recommendation and settings for a captured trace")
    r.add_argument("trace")
    r.add_argument("--deployment", required=True, help="deployment JSON, with the real tier sizes")
    r.add_argument("--scope", choices=["replica", "fleet"], required=True,
                   help="what the capture covers: one replica, or every replica of the deployment")
    r.add_argument("--infer-sessions", action="store_true", help="rebuild sessions from prefix lineage")
    r.add_argument("--exact-done", action="store_true",
                   help="add an exact end-of-session signal to each session's last request (an upper bound)")
    r.add_argument("--k", type=int, default=20, help="sessions that make a chunk a shared template")
    r.add_argument("--max-host-bytes", type=int, help="per replica; default: the current host tier size")
    r.add_argument("--max-storage-bytes", type=int)
    r.add_argument("--max-storage-write-bytes-s", type=float)
    r.add_argument("--keep-routing", action="store_true", help="do not consider a routing change")
    r.add_argument("--plain-router", action="store_true",
                   help="the router cannot follow what each replica holds: do not consider cache-aware routing")
    r.add_argument("--no-signals", action="store_true", help="do not consider lifecycle signals")
    r.add_argument("--allow-second-write", action="store_true",
                   help="consider the write-on-second-computation storage tier (a vLLM plug-in)")
    r.add_argument("--storage-fetch-ms-per-chunk", type=float,
                   help="milliseconds to find one chunk in the storage tier and read it, measured where the replicas run "
                        "(`fhr3 tier-speed`). Without this and the next figure no storage tier is recommended")
    r.add_argument("--gpu-compute-ms-per-chunk", type=float,
                   help="milliseconds the GPU takes to compute one chunk again under load (scripts/gpu_compute_speed.py)")
    r.add_argument("--storage-index", action="store_true",
                   help="vLLM storage tier: keep in each replica's memory what the store holds, so that a lookup never "
                        "touches the file system (FHR's tier plug-in; must then be on in every replica)")
    r.add_argument("--storage-guard", action="store_true",
                   help="vLLM storage tier: stop fetching while a chunk comes back slower than the GPU computes it "
                        "(needs --gpu-compute-ms-per-chunk)")
    r.add_argument("--allow-fp8-kv", action="store_true",
                   help="vLLM: consider KV blocks in 8 bits (--kv-cache-dtype fp8): twice the room in the same memory, "
                        "and answers that differ. Compare answers on your own prompts first")
    r.add_argument("--cache-aware-admission-window", type=int, default=0, metavar="N",
                   help="vLLM 0.34.0: add --cache-aware-admission-window N to the settings printed (requests whose beginning "
                        "is in GPU memory are admitted first). Not part of the replay: it changes waiting, not reuse")
    r.add_argument("--sglang-eviction", choices=["lru", "lfu", "slru", "priority", "tlru"], default="lru",
                   help="SGLang: the eviction order written into the settings (--radix-eviction-policy). 'priority' with the "
                        "adapter's sglang_priority setting lets FHR say which requests' KV blocks go first")
    r.add_argument("--validated", action="store_true", help="the simulator matched this deployment's live counters")
    r.add_argument("--storage-root", default="/mnt/fhr3-kv")
    r.add_argument("--json", action="store_true")

    c = sub.add_parser("ceiling", help="the offline optimum for a trace at a cache size")
    c.add_argument("trace")
    c.add_argument("--capacity", type=int, required=True, help="chunks, GPU and host tier together")
    c.add_argument("--per-pod", action="store_true",
                   help="for a trace that names the pod of each request: the fewest chunks each pod could have computed with "
                        "the requests it was sent and --capacity chunks of room of its own. What is left on a pod for any "
                        "retention policy; routing can go below it")
    c.add_argument("--k", type=int, default=20)
    c.add_argument("--infer-sessions", action="store_true")

    v = sub.add_parser("verify", help="compare a canary's live cached share with the replay's prediction")
    v.add_argument("--engine", choices=["vllm", "sglang"], required=True)
    v.add_argument("--canary-url", required=True)
    v.add_argument("--control-url")
    v.add_argument("--predicted", type=float, required=True)
    v.add_argument("--predicted-control", type=float)
    v.add_argument("--canary-ttft", type=float)
    v.add_argument("--control-ttft", type=float)
    v.add_argument("--window-s", type=float, default=3600.0)
    v.add_argument("--tolerance", type=float, default=0.02)

    cm = sub.add_parser("compare", help="live A/B: cached share of two replicas over the same window")
    cm.add_argument("--engine", choices=["vllm", "sglang"], required=True)
    cm.add_argument("--a-url", required=True, help="replica A (the control)")
    cm.add_argument("--b-url", required=True, help="replica B (the candidate)")
    cm.add_argument("--window-s", type=float, default=3600.0)
    cm.add_argument("--queries-metric", help="override the prompt-token counter name")
    cm.add_argument("--hits-metric", action="append", help="override the cached-token counter name(s)")

    rp = sub.add_parser("report", help="fetch a report from the analyzer")
    rp.add_argument("--url", required=True)
    rp.add_argument("--deployment", required=True)
    rp.add_argument("--tenant")
    rp.add_argument("--limit", type=int, default=100)
    rp.add_argument("--markdown", action="store_true")
    rp.add_argument("--out")
    rp.add_argument("--ca"); rp.add_argument("--cert"); rp.add_argument("--key")

    mc = sub.add_parser("merge-captures", help="merge the replicas' captures into one fleet capture")
    mc.add_argument("captures", nargs="+")
    mc.add_argument("--out", required=True)
    m = sub.add_parser("convert-mooncake", help="convert a Mooncake FAST'25 trace to the FHR trace format")
    m.add_argument("src"); m.add_argument("dst")
    d = sub.add_parser("salt-digest", help="print the salt-map digest of a salt read from stdin")
    d.add_argument("--keys", required=True)
    sub.add_parser("keygen", help="print a random 256-bit key, base64")
    for name, (_mod, text) in PASSTHROUGH.items():
        sub.add_parser(name, help=text, add_help=False)

    a = p.parse_args(argv)
    return {"collector": _collector, "analyzer": _analyzer, "replay": _replay, "ceiling": _ceiling,
            "verify": _verify, "compare": _compare, "report": _report, "convert-mooncake": _convert_mooncake, "merge-captures": _merge_captures,
            "salt-digest": _salt_digest, "keygen": _keygen}[a.cmd](a)


if __name__ == "__main__":
    raise SystemExit(main())
