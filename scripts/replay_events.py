"""Run the collector again, offline, over raw engine events recorded on a staging engine.

``FHR3_EVENT_DUMP_PATH`` makes a collector write every event frame it receives. This script
feeds such a dump through the collector's code with the dump's own clock, so a change to the
collector can be checked against real engine behaviour without the engine. It writes the capture
the collector would have written, and prints what it would have sent to the analyzer in total.

The dump holds raw block hashes and salts. Use it on staging traffic only.

    python3 scripts/replay_events.py --events events.jsonl --deployment deployment.json \\
        --keys keys.json --capture-out capture.jsonl [--tail-slack 1]
"""

from __future__ import annotations

import argparse
import base64
import collections
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))

from fhr3.collector.service import Collector, CollectorConfig  # noqa: E402
from fhr3.ids import DeploymentSpec  # noqa: E402
from fhr3.records import batch_decoder  # noqa: E402


class _Clock:
    def __init__(self) -> None:
        self.t = 0.0

    def __call__(self) -> float:
        return self.t


class _Sink:
    """Stands in for the analyzer: keeps what was sent."""

    def __init__(self) -> None:
        self.sent: list[bytes] = []

    def send(self, body: bytes) -> bool:
        self.sent.append(body)
        return True


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--events", required=True)
    p.add_argument("--deployment", required=True)
    p.add_argument("--keys", required=True)
    p.add_argument("--capture-out", required=True)
    p.add_argument("--k-sessions", type=int, default=20)
    p.add_argument("--turn-gap-s", type=float, default=5.0)
    p.add_argument("--run-link-s", type=float, default=2.0)
    p.add_argument("--tail-slack", type=int, default=0)
    p.add_argument("--flush-s", type=float, default=5.0)
    a = p.parse_args(argv)

    if os.path.exists(a.capture_out):
        os.remove(a.capture_out)
    spec = DeploymentSpec.from_dict(json.load(open(a.deployment)))
    clock, sink = _Clock(), _Sink()
    cfg = CollectorConfig(deployment=spec, replica="offline", analyzer_url="http://offline", keys_path=a.keys,
                          replay_base_port=None, k_sessions=a.k_sessions, turn_gap_s=a.turn_gap_s,
                          run_link_s=a.run_link_s, tail_slack=a.tail_slack, capture_path=a.capture_out)
    c = Collector(cfg, forwarder=sink, clock=clock)
    frames, next_flush = 0, None
    with open(a.events) as f:
        for line in f:
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except ValueError:
                break                                       # a last line cut short by copying a live file
            clock.t = row["t"]
            if next_flush is None:
                next_flush = clock.t + a.flush_s
            while clock.t >= next_flush:
                now, clock.t = clock.t, next_flush
                c.flush()
                clock.t, next_flush = now, next_flush + a.flush_s
            c.handle(row["rank"], row["seq"], base64.b64decode(row["payload"]), replaying=row.get("replaying", False))
            frames += 1
    clock.t += 3600.0                                       # long enough for every turn to end
    c.flush(final=True)
    c._capture.close()

    total: collections.Counter = collections.Counter()
    templates: set = set()
    for body in sink.sent:
        b = batch_decoder.decode(body)
        templates.update(t.id for t in b.templates)
        for app in b.apps:
            total["turn_ends"] += app.turn_ends
            total["returns"] += sum(app.returned)
            total["tok_first"] += app.tok_first
            total["tok_reused"] += app.tok_reused
            total["tok_reloaded"] += app.tok_reloaded
            total["tok_recomputed"] += app.tok_recomputed
        if b.tier is not None:
            total["gpu_computed_chunks"] += b.tier.gpu_computed_chunks
            total["host_stored_chunks"] += b.tier.host_stored_chunks
            total["events_dropped"] += b.tier.events_dropped
            total["restarts"] += b.tier.restarts
    lines = sum(1 for _ in open(a.capture_out))
    print(json.dumps({"frames": frames, "record_batches": len(sink.sent), "capture_lines": lines,
                      "template_chunks_named": len(templates), **total}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
