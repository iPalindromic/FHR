"""What FHR's adapter does to a deployment's traffic, without a server: routing and derived sessions.

Runs the seven applications of ``live_enterprise.py`` against a stand-in server (answers are
made-up text, the clock runs sixty times faster) and passes every request through the adapter's
own session deriver and route keyer. It does this three times at once: with one copy of the
adapter, and with each request reaching one of two or of four copies at random, as behind a
load balancer. A router with session affinity is stood in for by a hash of the route key.

    python scripts/sim_adapter_copies.py [--seconds 2400] [--load 3.0] [--own-keys]
                                         [--report-instructions-words N] [--requests-only]

It prints, for each number of copies:

* how often a session's next request reached the server its last one went to;
* each server's share of the requests, and of the text that nobody had sent before (the text
  that has to be processed wherever it goes);
* how many sessions the adapter knew under more than one ID.

``--own-keys`` gives every copy a hash key of its own instead of one that the copies share.
``--requests-only`` switches off the count of new text in the routing rule.
``--report-instructions-words`` gives the report application instructions of that
length: an application with few requests and much new text in each.

It measures where requests go, not what a server reuses: for that, run the group test
(``make_group_live.py``).
"""
import argparse
import collections
import hashlib
import json
import os
import random
import sys
import threading
import time as real_time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "src"))
import live_enterprise as le  # noqa: E402
import fhr3.affinity as affinity  # noqa: E402
from fhr3.adapter.derive import SessionDeriver  # noqa: E402
from fhr3.adapter.route import RouteKeyer, request_text  # noqa: E402

SCALE, SERVERS, SEED = 60.0, 4, 51
T0 = real_time.time()


class FastTime:
    """The driver's clock, running SCALE times faster."""

    @staticmethod
    def time():
        return T0 + (real_time.time() - T0) * SCALE

    @staticmethod
    def sleep(s):
        real_time.sleep(max(0.0, s) / SCALE)

    strftime = staticmethod(real_time.strftime)


class Setup:
    """One deployment of the adapter: ``copies`` of it, each request reaching one at random."""

    def __init__(self, copies: int, own_keys: bool):
        shared = hashlib.blake2b(b"shared", digest_size=16).digest()
        self.copies = [(SessionDeriver(key=None if own_keys else shared), RouteKeyer(None if own_keys else shared))
                       for _ in range(copies)]
        self.rng = random.Random(copies)
        self.rows = []                     # (driver's session, application, derived ID, server)

    def take(self, app: str, sid: str, body: dict) -> None:
        deriver, keyer = self.rng.choice(self.copies)
        derived = deriver.identify(body, le.TENANT[app], app)
        key, _own = keyer.key(body, le.TENANT[app])
        server = int.from_bytes(hashlib.blake2b(key.encode(), digest_size=8).digest(), "big") % SERVERS
        self.rows.append((sid, app, derived, server))


class StandIn:
    """Takes the place of ``live_enterprise.Server``: records the request, answers with made-up text."""
    cooperate = "none"

    def __init__(self, setups: dict):
        self.setups, self.lock = setups, threading.Lock()
        self.seen, self.new = set(), []    # every beginning sent so far; per request, the blocks that were new

    def call(self, app, sid, path, body, done=False):
        body = dict(body, model="served")
        with self.lock:
            self.new.append(self._new_blocks(body))
            for setup in self.setups.values():
                setup.take(app, sid, body)
        rng = random.Random(f"answer:{sid}:{len(json.dumps(body))}")
        FastTime.sleep(1.5)
        return {"sent": FastTime.time(), "text": le.paragraph(rng, rng.randint(2, 5)), "ttft_s": 0.2, "latency_s": 1.5,
                "prompt_tokens": 1, "completion_tokens": 1, "cached_tokens": 0}

    def _new_blocks(self, body: dict) -> int:
        data = request_text(body).encode()
        h, marks = hashlib.blake2b(digest_size=8), []
        for i in range(0, len(data), 256):
            h.update(data[i:i + 256])
            marks.append(h.copy().digest())
        known = 0
        while known < len(marks) and marks[known] in self.seen:
            known += 1
        self.seen.update(marks[known:])
        return len(marks) - known


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--seconds", type=float, default=2400.0)
    p.add_argument("--load", type=float, default=3.0)
    p.add_argument("--own-keys", action="store_true")
    p.add_argument("--requests-only", action="store_true")
    p.add_argument("--report-instructions-words", type=int, default=0)
    a = p.parse_args(argv)
    le.time = FastTime
    if a.report_instructions_words > 0:
        le.SYSTEM["report-summary"] = le._fixed("sys:report", a.report_instructions_words,
                                                le.SYSTEM["report-summary"] + " Follow these rules.")
    if a.requests_only:
        affinity.MIN_HEAVY = 10 ** 12
    setups = {n: Setup(n, a.own_keys) for n in (1, 2, 4)}
    server = StandIn(setups)
    start = FastTime.time() + 1.0
    run = le.Run(server, os.devnull, start + a.seconds, 1.0)
    threads = []
    for t, app, sid in le.arrivals(SEED, a.seconds, a.load, list(le.RATES)):
        delay = start + t - FastTime.time()
        if delay > 0:
            FastTime.sleep(delay)
        th = threading.Thread(target=le.APPS[app], args=(run, sid, random.Random(f"{SEED}:{sid}")), daemon=True)
        th.start()
        threads.append(th)
    deadline = real_time.time() + 240.0 / SCALE + 5
    for th in threads:
        th.join(max(0.0, deadline - real_time.time()))

    print(f"{a.seconds:.0f} s at load {a.load}: {len(setups[1].rows):,} requests; hash keys {'of their own' if a.own_keys else 'shared'}; "
          f"routing counts {'requests only' if a.requests_only else 'requests and new text'}")
    for copies, setup in setups.items():
        last, stays, follow = {}, 0, 0
        ids = collections.defaultdict(set)
        per, work = collections.Counter(), collections.Counter()
        split_by = collections.Counter()
        for (sid, app, derived, srv), blocks in zip(setup.rows, server.new):
            per[srv] += 1
            work[srv] += blocks
            ids[sid].add(derived)
            if sid in last:
                follow += 1
                stays += last[sid] == srv
            last[sid] = srv
        app_of = {sid: app for sid, app, _d, _s in setup.rows}
        for sid, found in ids.items():
            if len(found) > 1:
                split_by[app_of[sid]] += 1
        print(f"copies {copies}: next request on the same server {100 * stays / follow:5.1f}% | requests by server "
              f"{[round(100 * per[i] / sum(per.values())) for i in range(SERVERS)]} | new text by server "
              f"{[round(100 * work[i] / sum(work.values())) for i in range(SERVERS)]} | sessions under more than one ID "
              f"{sum(split_by.values()):,} of {len(ids):,} {dict(split_by) if split_by else ''}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
