"""Cut a small test fixture out of a raw event dump recorded on a staging engine.

Keeps the event frames up to a cut-off time with their token IDs removed (the collector does not
read them unless prompt-shape analysis is on, and they are nine tenths of the bytes), and writes
them gzipped next to a JSON file with everything a test needs: the deployment, the tenant keys
used for the run (test keys), the salts, and the requests that were sent in that time.

    python3 scripts/make_event_fixture.py --events events.jsonl --trace trace.jsonl --requests 600 \\
        --deployment deployment.json --keys keys.json --salt t-1=salt-of-t-1 --note "vLLM v0.34.0 ..." \\
        --out fixtures/vllm_v0340
"""

from __future__ import annotations

import argparse
import base64
import gzip
import json
import sys

import msgspec


def strip_tokens(payload: bytes) -> bytes:
    batch = msgspec.msgpack.decode(payload)
    for event in batch[1]:
        if isinstance(event, dict) and "token_ids" in event:
            event["token_ids"] = []
        elif isinstance(event, list):                      # array-like encoding: leave as it is
            pass
    return msgspec.msgpack.encode(batch)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--events", required=True)
    p.add_argument("--trace", required=True)
    p.add_argument("--requests", type=int, required=True,
                   help="keep about the first N requests of the trace: the count is lowered to the nearest "
                        "pause in the trace, so that the requests kept and the ones after are apart in time")
    p.add_argument("--pause-s", type=float, default=2.5, help="what counts as a pause")
    p.add_argument("--margin-s", type=float, default=20.0, help="events kept after the last request was sent")
    p.add_argument("--start-epoch", type=float, default=None,
                   help="when the replay was started, if the recording has events from before it (a smoke "
                        "test, say). Those are kept; the cut-off counts from the first frame after this time")
    p.add_argument("--deployment", required=True)
    p.add_argument("--keys", required=True)
    p.add_argument("--salt", action="append", default=[], metavar="TENANT=SALT")
    p.add_argument("--tokens-per-chunk", type=int, default=16)
    p.add_argument("--tail-slack", type=int, default=1)
    p.add_argument("--note", default="")
    p.add_argument("--out", required=True, help="path prefix: writes <out>.events.jsonl.gz and <out>.json.gz")
    a = p.parse_args(argv)

    every = [json.loads(line) for line in open(a.trace) if line.strip()]
    while a.requests > 1 and every[a.requests]["ts"] - every[a.requests - 1]["ts"] < a.pause_s:
        a.requests -= 1
    span = every[a.requests - 1]["ts"] - every[0]["ts"]
    # The first N requests are complete in the kept events. Those sent during the margin are
    # listed too, because their events are in the recording, some of them cut short.
    reqs = [r for r in every if r["ts"] - every[0]["ts"] <= span + a.margin_s + 2.0]
    rows, first_t, run_t = [], None, None
    with open(a.events) as f:
        for line in f:
            try:
                row = json.loads(line)
            except ValueError:
                break                                         # a last line cut short
            if first_t is None:
                first_t = row["t"]
            if run_t is None and (a.start_epoch is None or row["t"] >= a.start_epoch):
                run_t = row["t"]                              # the first request's events
            if run_t is not None and row["t"] - run_t > span + a.margin_s:
                break
            row["payload"] = base64.b64encode(strip_tokens(base64.b64decode(row["payload"]))).decode()
            row["t"] = round(row["t"] - first_t, 4)           # relative time: nothing about when it ran
            rows.append(row)
    with gzip.open(a.out + ".events.jsonl.gz", "wt", compresslevel=9) as f:
        for row in rows:
            f.write(json.dumps(row, separators=(",", ":")) + "\n")
    meta = {"note": a.note, "deployment": json.load(open(a.deployment)), "keys": json.load(open(a.keys)),
            "salts": dict(s.split("=", 1) for s in a.salt), "tokens_per_chunk": a.tokens_per_chunk,
            "tail_slack": a.tail_slack, "settled": a.requests, "run_started_at": round(run_t - first_t, 4),
            "requests": reqs}
    with gzip.open(a.out + ".json.gz", "wt", compresslevel=9) as f:
        json.dump(meta, f, separators=(",", ":"))
    print(f"{len(rows)} frames over {rows[-1]['t']:.0f} s, {len(reqs)} requests, the first {a.requests} complete")
    return 0


if __name__ == "__main__":
    sys.exit(main())
