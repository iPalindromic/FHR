"""Lose engine events on purpose, to test the collector's gap recovery against a real engine.

Sits between the engine's event publisher and the collector::

    engine PUB --connects--> [this: SUB bound on --listen-port]
                             [this: PUB] --connects--> collector SUB bound on --collector-port

Every event batch is passed on unchanged, except until the time written in the file given by
``--drop-file`` (seconds since the epoch): batches before that time are thrown away. The collector
then sees a hole in the sequence numbers and asks the engine's replay socket, which this script
does not touch, for what it missed. A hole ends by itself; there is nothing to clean up.

A staging tool: run it in the engine's pod, point the engine's ``endpoint`` at ``--listen-port``
and the collector's ``FHR3_EVENTS_PORT`` at ``--collector-port``.

    python3 scripts/event_dropper.py --listen-port 5557 --collector-port 5559 \\
        --drop-file /work/drop --stats /work/dropper.json
    echo $(( $(date +%s) + 20 )) > /work/drop          # a 20-second hole, from now
"""

from __future__ import annotations

import argparse
import json
import os
import signal
import sys
import time


def main(argv: list[str] | None = None) -> int:
    import zmq

    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--listen-port", type=int, default=5557, help="where the engine's publisher connects")
    p.add_argument("--collector-port", type=int, default=5559, help="where the collector is bound")
    p.add_argument("--ranks", type=int, default=1, help="data-parallel ranks: one pair of ports each")
    p.add_argument("--drop-file", required=True,
                   help="batches are dropped until the time written in this file (seconds since the epoch)")
    p.add_argument("--stats", help="write counts here whenever dropping starts or stops, and at exit")
    a = p.parse_args(argv)

    ctx = zmq.Context.instance()
    pairs = []
    poller = zmq.Poller()
    for rank in range(a.ranks):
        sub = ctx.socket(zmq.SUB)
        sub.setsockopt(zmq.RCVHWM, 100_000)
        sub.setsockopt_string(zmq.SUBSCRIBE, "")
        sub.bind(f"tcp://{a.host}:{a.listen_port + rank}")
        pub = ctx.socket(zmq.PUB)
        pub.setsockopt(zmq.SNDHWM, 100_000)
        pub.connect(f"tcp://{a.host}:{a.collector_port + rank}")
        poller.register(sub, zmq.POLLIN)
        pairs.append((sub, pub))
    forward = {sub: pub for sub, pub in pairs}
    stats = {"forwarded": 0, "dropped": 0, "holes": 0, "started_at": time.time()}
    stop = []
    signal.signal(signal.SIGTERM, lambda *_: stop.append(1))
    signal.signal(signal.SIGINT, lambda *_: stop.append(1))

    def save() -> None:
        if a.stats:
            tmp = a.stats + ".tmp"
            with open(tmp, "w") as f:
                json.dump(dict(stats, written_at=time.time()), f)
            os.replace(tmp, a.stats)

    def drop_until() -> float:
        try:
            with open(a.drop_file) as f:
                return float(f.read().strip() or 0.0)
        except (OSError, ValueError):
            return 0.0                                   # no file, or not a time: drop nothing

    dropping = False
    save()
    while not stop:
        for sub, _ in poller.poll(200):
            frames = sub.recv_multipart()
            now_dropping = time.time() < drop_until()
            if now_dropping != dropping:
                dropping = now_dropping
                stats["holes"] += dropping
                save()
            if dropping:
                stats["dropped"] += 1
            else:
                forward[sub].send_multipart(frames)
                stats["forwarded"] += 1
    save()
    print(json.dumps(stats))
    return 0


if __name__ == "__main__":
    sys.exit(main())
