"""Replay a hashed trace against a live vLLM or SGLang server at its real arrival times.

The trace is the format ``fhr3 replay`` reads (``fhr3.sim.trace``): one request per line with a
timestamp, a tenant and a chain of chunk IDs. Each chunk ID becomes a fixed block of
``--tokens-per-chunk`` token IDs drawn from a generator seeded with the ID, so the server sees
prompts that share prefixes exactly as the trace says, and the same file can be given to the
simulator. ``max_tokens`` is 1 by default: the test measures what the prompt reuses.

Two optional fields say more than a chain can. ``content`` lists, chunk by chunk, an ID of the
chunk's own text: two chunks with the same content ID get the same tokens even where their
chain IDs differ, which is what a prompt that puts a date or a user name before its shared
text looks like. ``app`` names the application; with ``--via-adapter`` it is sent as
``x-fhr-app``, as an operator's gateway would.

One JSON line is written per request with prompt tokens, cached tokens and latency. Standard
library only, so it runs in any container that has Python.

    python3 live_driver.py --trace trace.jsonl --url http://127.0.0.1:8000 --model qwen \\
        --tokens-per-chunk 16 --salt t-1=salt-of-t1 --out results.jsonl
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor


def chunk_tokens(chunk_id: str, n: int) -> list[int]:
    """The token IDs that stand for one chunk ID. The same ID always gives the same tokens."""
    rng = random.Random(int(chunk_id[:16], 16) * 1_000_003 + 17)
    return [rng.randrange(1000, 50000) for _ in range(n)]


def prompt_tokens(chain: list[str], n: int, cache: dict | None = None) -> list[int]:
    out: list[int] = []
    for cid in chain:
        block = cache.get(cid) if cache is not None else None
        if block is None:
            block = chunk_tokens(cid, n)
            if cache is not None:
                cache[cid] = block
        out.extend(block)
    return out


def request_tokens(r: dict, n: int, cache: dict | None = None) -> list[int]:
    """The prompt of one trace request: from its content IDs where it has them, else from its chain."""
    return prompt_tokens(r.get("content") or r["chain"], n, cache)


def request_body(engine: str, model: str, tokens: list[int], salt: str | None, max_tokens: int,
                 session: str | None, signal: dict | None) -> dict:
    body: dict = {"model": model, "prompt": tokens, "max_tokens": max_tokens, "temperature": 0}
    if salt:
        body["cache_salt"] = salt
    if engine == "vllm":
        if signal:
            body["kv_transfer_params"] = {"fhr": signal}
    elif session:
        body["session_id"] = session              # SGLang carries session identity on the request
    return body


def cached_tokens(usage: dict) -> int:
    return int((usage.get("prompt_tokens_details") or {}).get("cached_tokens") or 0)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--trace", required=True)
    p.add_argument("--url", default="http://127.0.0.1:8000")
    p.add_argument("--urls", help="comma-separated replica URLs; overrides --url")
    p.add_argument("--routing", choices=["roundrobin", "prefix"], default="roundrobin",
                   help="with --urls: roundrobin sends request i to replica i modulo the number of replicas; "
                        "prefix sends requests that start with the same chunks to the same replica, as the "
                        "simulator's prefix routing does")
    p.add_argument("--affinity-chunks", type=int, default=2, help="chunks of the prompt that prefix routing hashes")
    p.add_argument("--engine", default="vllm", choices=["vllm", "sglang"])
    p.add_argument("--model", required=True, help="served model name")
    p.add_argument("--tokens-per-chunk", type=int, default=16)
    p.add_argument("--salt", action="append", default=[], metavar="TENANT=SALT",
                   help="cache salt each tenant's requests carry; repeat per tenant")
    p.add_argument("--max-tokens", type=int, default=1)
    p.add_argument("--speed", type=float, default=1.0, help="time compression factor")
    p.add_argument("--limit-s", type=float, default=None, help="replay only the first N seconds of the trace")
    p.add_argument("--limit-n", type=int, default=None, help="replay only the first N requests")
    p.add_argument("--send-signals", action="store_true",
                   help="send the trace's session identity and lifecycle signals (lever 3)")
    p.add_argument("--via-adapter", action="store_true",
                   help="--url is FHR's signal adapter: state the session and its end in request headers, "
                        "as an application behind a gateway does, and let the adapter write the signals")
    p.add_argument("--no-done", action="store_true",
                   help="do not say when a conversation ends: an application that cannot know")
    p.add_argument("--workers", type=int, default=64)
    p.add_argument("--timeout-s", type=float, default=300.0)
    p.add_argument("--out", required=True)
    a = p.parse_args(argv)

    salts = dict(s.split("=", 1) for s in a.salt)
    reqs = [json.loads(line) for line in open(a.trace) if line.strip()]
    t0 = reqs[0]["ts"] if reqs else 0.0
    if a.limit_s is not None:
        reqs = [r for r in reqs if r["ts"] - t0 <= a.limit_s]
    if a.limit_n is not None:
        reqs = reqs[:a.limit_n]
    urls = [u.rstrip("/") + "/v1/completions" for u in (a.urls.split(",") if a.urls else [a.url])]
    blocks: dict[str, list[int]] = {}
    out = open(a.out, "w", buffering=1)
    lock = threading.Lock()
    done = {"n": 0, "errors": 0, "prompt": 0, "cached": 0}
    start = time.time() + 1.0

    def run(i: int, r: dict, tokens: list[int]) -> None:
        signal = None
        if a.send_signals and r.get("session"):
            signal = dict(r.get("signal") or {}, session=r["session"], tenant=r.get("tenant", ""))
            if a.no_done:
                signal.pop("done", None)
            if r.get("turn") is not None:
                signal["turn"] = r["turn"]
        headers = {"Content-Type": "application/json"}
        if a.via_adapter and r.get("session"):
            headers["x-session-id"] = r["session"]
            headers["x-fhr-tenant"] = r.get("tenant", "")
            if r.get("app"):
                headers["x-fhr-app"] = r["app"]
            if (r.get("signal") or {}).get("done") and not a.no_done:
                headers["x-fhr-done"] = "true"
            signal = None                                         # the adapter writes it
        body = request_body(a.engine, a.model, tokens, salts.get(r.get("tenant", "")), a.max_tokens,
                            r.get("session") if a.send_signals and not a.via_adapter else None, signal)
        replica = i % len(urls)
        if a.routing == "prefix" and len(urls) > 1 and r["chain"]:
            head = b"".join(bytes.fromhex(c) for c in r["chain"][:a.affinity_chunks])
            replica = int.from_bytes(hashlib.sha256(head).digest()[:8], "big") % len(urls)
        req = urllib.request.Request(urls[replica], data=json.dumps(body).encode(), headers=headers, method="POST")
        sent = time.time()
        rec = {"i": i, "replica": replica, "ts": r["ts"], "chunks": len(r["chain"]), "sent": round(sent - start, 3),
               "lag_s": round(sent - start - (r["ts"] - t0) / a.speed, 3)}
        if r.get("app"):
            rec["app"] = r["app"]
        try:
            with urllib.request.urlopen(req, timeout=a.timeout_s) as resp:
                usage = json.load(resp).get("usage") or {}
            rec.update(prompt_tokens=usage.get("prompt_tokens"), cached_tokens=cached_tokens(usage),
                       latency_s=round(time.time() - sent, 4))
        except urllib.error.HTTPError as e:
            rec.update(error=f"HTTP {e.code}", detail=e.read(300).decode("utf-8", "replace"))
        except Exception as e:                                    # keep going: one line per request, always
            rec.update(error=e.__class__.__name__)
        with lock:
            out.write(json.dumps(rec) + "\n")
            done["n"] += 1
            if "error" in rec:
                done["errors"] += 1
            else:
                done["prompt"] += rec["prompt_tokens"] or 0
                done["cached"] += rec["cached_tokens"]

    last_report = time.time()
    with ThreadPoolExecutor(max_workers=a.workers) as pool:
        for i, r in enumerate(reqs):
            tokens = request_tokens(r, a.tokens_per_chunk, blocks)
            due = start + (r["ts"] - t0) / a.speed
            delay = due - time.time()
            if delay > 0:
                time.sleep(delay)
            pool.submit(run, i, r, tokens)
            if time.time() - last_report >= 60.0:
                last_report = time.time()
                with lock:
                    share = done["cached"] / done["prompt"] if done["prompt"] else 0.0
                    print(f"{time.strftime('%H:%M:%S')} sent {i + 1}/{len(reqs)} done {done['n']} "
                          f"errors {done['errors']} cached share {share:.4f}", flush=True)
    out.close()
    share = done["cached"] / done["prompt"] if done["prompt"] else 0.0
    print(json.dumps({"requests": done["n"], "errors": done["errors"], "prompt_tokens": done["prompt"],
                      "cached_tokens": done["cached"], "cached_share": round(share, 5),
                      "wall_s": round(time.time() - start, 1)}), flush=True)
    return 0 if done["errors"] == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
