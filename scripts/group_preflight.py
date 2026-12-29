"""Check that a group of servers starts a run with nothing in memory and nothing counted.

A comparison of two runs means something only if neither inherits anything from an earlier one:
no saved text in GPU memory or host memory, and counters that cover this run alone. The group
test gets that by never using a server twice (each run has new pods). This script checks it
rather than assuming it, immediately before the traffic starts, and writes what it found. The
start script (``start.sh``, written by ``make_group_live.py``) runs it and does not start the
traffic unless it passes.

    python3 group_preflight.py --server http://g-0...:8000 [--server ...] \\
                               [--adapter http://adapter.example.svc:8080 ...] --out /work/preflight.json

For every server (vLLM's ``/metrics``) all of these must be zero:

* requests answered, prompt tokens received, prompt tokens served from memory, tokens generated;
* requests running or waiting;
* the share of the GPU's memory for saved text that is in use (``vllm:kv_cache_usage_perc``);
* the share of host memory for saved text that is in use, and the bytes ever moved between the
  GPU and host memory (``vllm:kv_offload_*``);
* where the host-memory cache is LMCache: the bytes it holds, the tokens it has ever stored and
  the lookups it has ever answered (``lmcache:local_cache_usage`` and two counters).

For every copy of FHR's adapter (``/fhr/metrics``): requests handled, sessions known and route
keys given must be zero, so FHR has learned nothing yet either.

The time each server process started is recorded, so a reader can see that it started after
the previous run ended. Exit status 0 if everything is clean, 1 if not, 2 if a server or
adapter could not be asked within ``--wait-s`` seconds (a run does not start on a server that
was not checked).
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
import urllib.request

# name in the record -> (metric, how values with different labels are combined)
SERVER_ZERO = {
    "requests_answered": ("vllm:request_success_total", sum),
    "prompt_tokens": ("vllm:prompt_tokens_total", sum),
    "prompt_tokens_from_memory": ("vllm:prompt_tokens_cached_total", sum),
    "generated_tokens": ("vllm:generation_tokens_total", sum),
    "requests_running": ("vllm:num_requests_running", sum),
    "requests_waiting": ("vllm:num_requests_waiting", sum),
    "gpu_memory_for_saved_text_in_use": ("vllm:kv_cache_usage_perc", max),
    "host_memory_for_saved_text_in_use": ("vllm:kv_offload_cpu_cache_usage_perc", max),
    "bytes_moved_between_gpu_and_host": ("vllm:kv_offload_total_bytes_total", sum),
    # A server whose host-memory cache is LMCache (SageMaker HyperPod's managed cache) publishes these instead.
    "lmcache_bytes_in_host_memory": ("lmcache:local_cache_usage", max),
    "lmcache_tokens_stored": ("lmcache:num_stored_tokens_total", sum),
    "lmcache_lookups": ("lmcache:num_lookup_requests_total", sum),
}
ADAPTER_ZERO = ("requests", "sessions_tracked", "sessions_derived", "route_keys")


def metric(text: str, name: str, combine) -> float:
    """The value of a Prometheus metric, its labelled series combined; 0 if the server has not created it."""
    values = [float(v) for v in re.findall(r"^" + re.escape(name) + r"(?:\{[^}]*\})? (\S+)$", text, re.M)]
    return float(combine(values)) if values else 0.0


def check_server(text: str, now: float) -> dict:
    """What one server's /metrics says about a clean start."""
    found = {key: metric(text, name, combine) for key, (name, combine) in SERVER_ZERO.items()}
    started = metric(text, "process_start_time_seconds", max)
    return {
        "clean": all(v == 0.0 for v in found.values()),
        "not_zero": sorted(k for k, v in found.items() if v != 0.0),
        "process_started": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(started)) if started else None,
        "process_age_s": round(now - started, 1) if started else None,
        **found,
    }


def check_adapter(counters: dict) -> dict:
    found = {key: counters.get(key, 0) for key in ADAPTER_ZERO}
    return {"clean": all(v == 0 for v in found.values()), "not_zero": sorted(k for k, v in found.items() if v != 0), **found}


def fetch(url: str, wait_s: float = 0.0, timeout: float = 20.0) -> str:
    """The page at ``url``. One that cannot be reached is asked again for ``wait_s`` seconds.

    The name of a pod that has only just become ready may not resolve yet.
    """
    deadline = time.time() + wait_s
    while True:
        try:
            return urllib.request.urlopen(url, timeout=timeout).read().decode()
        except OSError:
            if time.time() >= deadline:
                raise
            time.sleep(3.0)


def main(argv: list | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--server", action="append", default=[], help="base URL of a server; repeat")
    p.add_argument("--adapter", action="append", default=[], help="base URL of a copy of FHR's adapter; repeat")
    p.add_argument("--wait-s", type=float, default=120.0,
                   help="how long to keep asking a server or adapter that cannot be reached, before failing")
    p.add_argument("--out", required=True)
    a = p.parse_args(argv)
    if not a.server:
        raise SystemExit("give at least one --server")
    record = {"checked": None, "servers": {}, "adapters": {}}
    try:
        for url in a.server:
            text = fetch(url.rstrip("/") + "/metrics", a.wait_s)
            record["servers"][url] = check_server(text, time.time())
        for url in a.adapter:
            record["adapters"][url] = check_adapter(json.loads(fetch(url.rstrip("/") + "/fhr/metrics", a.wait_s)))
        record["checked"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    except (OSError, ValueError) as e:
        print(f"preflight: could not ask {url}: {type(e).__name__}: {e}", file=sys.stderr)
        return 2
    parts = list(record["servers"].items()) + list(record["adapters"].items())
    record["clean"] = all(v["clean"] for _url, v in parts)
    json.dump(record, open(a.out, "w"), indent=1)
    for url, v in parts:
        age = f", process started {v['process_started']} ({v['process_age_s']:.0f} s ago)" if v.get("process_started") else ""
        print(f"preflight: {url}: {'clean' if v['clean'] else 'NOT CLEAN: ' + ', '.join(v['not_zero'])}{age}")
    print(f"preflight: {'every server and adapter starts with nothing in memory and nothing counted' if record['clean'] else 'FAILED: the traffic must not start'}")
    return 0 if record["clean"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
