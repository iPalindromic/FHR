"""How long the GPU takes to compute one chunk again, from a run's per-request results.

    python3 scripts/gpu_compute_speed.py RESULTS.jsonl --tokens-per-chunk 16

A storage tier is worth offloading to only if a chunk comes back from it sooner than this
(`fhr3 tier-speed`, `fhr3 replay --gpu-compute-ms-per-chunk`). The figure is the slope of time to
first token against the prompt tokens that were not served from the KV cache, over every answered
request: what one more token to compute adds to the wait, under the load of that run. Queueing and
fixed overheads go into the intercept, not the slope.

RESULTS.jsonl is one JSON object per request with ``ttft_s``, ``prompt_tokens`` and
``cached_tokens`` (scripts/live_enterprise.py writes it; any driver's log with those three will do).
"""
import argparse
import json
import sys


def slope_ms_per_token(rows) -> tuple[float, int]:
    """Least-squares slope of TTFT (ms) on computed prompt tokens, and the number of requests used."""
    xs, ys = [], []
    for r in rows:
        if r.get("error") or r.get("ttft_s") is None or not r.get("prompt_tokens"):
            continue
        xs.append(r["prompt_tokens"] - (r.get("cached_tokens") or 0))
        ys.append(1000.0 * r["ttft_s"])
    n = len(xs)
    if n < 2:
        raise ValueError("fewer than two answered requests with a time to first token")
    mx, my = sum(xs) / n, sum(ys) / n
    sxx = sum((x - mx) ** 2 for x in xs)
    if sxx == 0:
        raise ValueError("every request computed the same number of tokens: no slope")
    return sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sxx, n


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("results")
    p.add_argument("--tokens-per-chunk", type=int, required=True, help="the engine's block size (vLLM: --block-size)")
    p.add_argument("--json", action="store_true")
    a = p.parse_args(argv)
    with open(a.results) as f:
        rows = [json.loads(line) for line in f if line.strip()]
    slope, n = slope_ms_per_token(rows)
    out = {"requests": n, "ms_per_token_computed": round(slope, 4), "tokens_per_chunk": a.tokens_per_chunk,
           "gpu_compute_ms_per_chunk": round(slope * a.tokens_per_chunk, 3)}
    if a.json:
        print(json.dumps(out))
    else:
        print(f"{n:,} requests: time to first token rises by {slope:.3f} ms for each token the GPU computes, "
              f"{out['gpu_compute_ms_per_chunk']:.2f} ms for a chunk of {a.tokens_per_chunk} tokens")
        print(f"  -> fhr3 replay --gpu-compute-ms-per-chunk {out['gpu_compute_ms_per_chunk']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
