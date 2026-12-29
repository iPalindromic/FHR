"""FHR's routing beside the routing rules of the open-source vLLM router, without a server.

The question an operator asks is not "FHR or round-robin" but "FHR or the cache-aware routing I
already have". The vLLM production-stack router (the strategies SageMaker HyperPod's inference
operator names ``prefixaware`` and ``kvaware`` are its) has prefix-aware, KV-aware and
load-aware rules. This script passes the group test's traffic (``live_enterprise.py``, against a
stand-in server, the clock sped up) through each rule and through FHR's, and reports for each:

* reuse: the share of prompt text the chosen server had already processed. No server forgets
  anything here, so this is what the rule's placement allows, not what a server's memory holds;
* how evenly requests, and the text that has to be processed, fall on the four servers;
* how often a session's next request reaches the server its last one went to.

The router's rules are written here from its source (vllm-router 0.1.15, ``routing_logic.py``
and ``prefix/hashtrie.py``), with the simplifications named beside each. They are a guide to
which tests on real servers are worth making, not a substitute for them.

    python scripts/sim_routing_rules.py [--seconds 2400] [--load 3.0] [--apps a,b] [--report-instructions-words N] [--as-text]

``--as-text`` sends every chat request as a text-completion request with the same tokens (see
``live_enterprise.py``): the traffic the router's KV-aware rule can read.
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
from fhr3.adapter.route import RouteKeyer, request_text  # noqa: E402

SCALE, N, SEED = 20.0, 4, 51
BLOCK = 256                 # bytes: the unit reuse is counted in here (about 64 tokens)
TOKEN_BYTES = 4             # bytes of text to a token, roughly
T0 = real_time.time()


class FastTime:
    @staticmethod
    def time():
        return T0 + (real_time.time() - T0) * SCALE

    @staticmethod
    def sleep(s):
        real_time.sleep(max(0.0, s) / SCALE)

    strftime = staticmethod(real_time.strftime)


class Rule:
    """A routing rule and the servers behind it: what each has processed and how busy it is."""
    name = ""

    def __init__(self):
        self.held = [set() for _ in range(N)]       # beginnings (block marks) each server has processed
        self.inflight, self.count, self.work = [0] * N, [0] * N, [0] * N
        self.reused = self.total = self.stays = self.follow = 0
        self.last = {}
        self.rng = random.Random(7)

    def choose(self, body: dict, text: str, marks: list) -> int:
        raise NotImplementedError

    def least_busy(self) -> int:
        """The router's fallback where it has no cache information: the least loaded server."""
        return min(range(N), key=lambda i: (self.inflight[i], self.count[i]))

    def matched(self, marks: list) -> list:
        """Per server, how many of the request's blocks from the start it has processed."""
        out = []
        for held in self.held:
            lo, hi = 0, len(marks)
            while lo < hi:                          # a held beginning means every shorter one is held
                mid = (lo + hi + 1) // 2
                if marks[mid - 1] in held:
                    lo = mid
                else:
                    hi = mid - 1
            out.append(lo)
        return out

    def take(self, sid: str, body: dict, text: str, marks: list) -> int:
        s = self.choose(body, text, marks)
        known = self.matched(marks)[s]
        self.reused += known
        self.total += len(marks)
        self.work[s] += len(marks) - known
        self.held[s].update(marks[known:])
        self.count[s] += 1
        self.inflight[s] += 1
        if sid in self.last:
            self.follow += 1
            self.stays += self.last[sid] == s
        self.last[sid] = s
        return s


class InTurn(Rule):
    name = "In turn (round-robin)"

    def __init__(self):
        super().__init__()
        self.i = -1

    def choose(self, body, text, marks):
        self.i = (self.i + 1) % N
        return self.i


class LeastBusy(Rule):
    name = "Least busy server"

    def choose(self, body, text, marks):
        return self.least_busy()


class PrefixAware(Rule):
    """The router's ``prefixaware``: a trie of 128-character chunks; each node remembers the servers
    that were sent a request passing through it. A request goes to one of the servers at its
    deepest matching node. With ``min_match`` characters set, a shorter match goes to the least
    busy server instead. The router never forgets a placement."""

    def __init__(self, min_match: int = 0, copies: int = 1):
        super().__init__()
        self.min_match = min_match
        self.name = ("Router's prefix-aware" + (f", match of at least {min_match:,} characters" if min_match else " (as shipped)")
                     + (f", {copies} copies of the router" if copies > 1 else ""))
        # The trie lives in the router's memory: every copy of the router has its own.
        self.roots = [{"c": {}, "e": set()} for _ in range(copies)]

    def _chunks(self, text):
        return [hash(text[i:i + 128]) for i in range(0, len(text), 128)]

    def choose(self, body, text, marks):
        chunks = self._chunks(text)
        root = self.rng.choice(self.roots)
        node, length, selected = root, 0, set(range(N))
        for c in chunks:
            node = node["c"].get(c)
            if node is None or not (node["e"] & selected):
                break
            length += 128
            selected = node["e"] & selected
        s = self.least_busy() if length < self.min_match else self.rng.choice(sorted(selected))
        node = root
        node["e"].add(s)
        for c in chunks:
            node = node["c"].setdefault(c, {"c": {}, "e": set()})
            node["e"].add(s)
        return s


class KvAware(Rule):
    """The router's ``kvaware``: ask which server holds the longest cached beginning of the prompt
    and send the request there, unless that beginning is more than ``threshold`` tokens short of
    the whole prompt; then, and when nobody holds anything, fall back (to the least busy server
    here: unchanged applications send no session key). In the router as released the prompt of a
    chat request is not read (its source says so), so every chat request takes the fallback;
    ``reads_chat`` shows the rule as it would be if it were. The cache is asked in chunks of 256
    tokens, as LMCache keeps it. Simplification: a server's cache is everything it has processed."""

    def __init__(self, reads_chat: bool, threshold: int = 2000):
        super().__init__()
        self.reads_chat, self.threshold = reads_chat, threshold
        self.name = "Router's KV-aware" + (" if it read chat requests" if reads_chat else " (as released: reads text prompts only)")

    def tokens(self, body, marks):
        prompt = len(marks) * BLOCK // TOKEN_BYTES
        held = [m * BLOCK // TOKEN_BYTES // 256 * 256 for m in self.matched(marks)]
        return prompt, held

    def choose(self, body, text, marks):
        if "messages" in body and not self.reads_chat:
            return self.least_busy()
        prompt, held = self.tokens(body, marks)
        best = max(range(N), key=lambda i: held[i])
        if held[best] == 0 or held[best] < max(prompt - self.threshold, 0):
            return self.least_busy()
        return best


class LoadAware(KvAware):
    """The router's ``loadaware``: score = cached share of the prompt - beta x relative load, where
    relative load is (in flight here - fleet mean) / max(1, fleet mean); the highest score wins."""

    def __init__(self, reads_chat: bool, beta: float = 1.0):
        super().__init__(reads_chat)
        self.beta = beta
        self.name = "Router's load-aware" + (" if it read chat requests" if reads_chat else " (as released: reads text prompts only)")

    def choose(self, body, text, marks):
        if "messages" in body and not self.reads_chat:
            return self.least_busy()
        prompt, held = self.tokens(body, marks)
        if not any(held):
            return self.least_busy()
        mean = sum(self.inflight) / N
        return max(range(N), key=lambda i: held[i] / max(1, prompt) - self.beta * (self.inflight[i] - mean) / max(1.0, mean))


class Fhr(Rule):
    name = "FHR's route key, router on session affinity"

    def __init__(self):
        super().__init__()
        self.keyer = RouteKeyer(hashlib.blake2b(b"shared", digest_size=16).digest())

    def choose(self, body, text, marks):
        key, _own = self.keyer.key(body, None)
        return int.from_bytes(hashlib.blake2b(key.encode(), digest_size=8).digest(), "big") % N


class StandIn:
    cooperate = "none"

    def __init__(self, rules):
        self.rules, self.lock, self.n = rules, threading.Lock(), 0

    def call(self, app, sid, path, body, done=False):
        body = dict(body, model="served")
        text = request_text(body)
        data = text.encode()
        h, marks = hashlib.blake2b(digest_size=8), []
        for i in range(0, len(data), BLOCK):
            h.update(data[i:i + BLOCK])
            marks.append(h.copy().digest())
        with self.lock:
            self.n += 1
            sent = [rule.take(sid, body, text, marks) for rule in self.rules]
        FastTime.sleep(1.5)
        with self.lock:
            for rule, s in zip(self.rules, sent):
                rule.inflight[s] -= 1
        rng = random.Random(f"answer:{sid}:{len(json.dumps(body))}")
        return {"sent": FastTime.time(), "text": le.paragraph(rng, rng.randint(2, 5)), "ttft_s": 0.2, "latency_s": 1.5,
                "prompt_tokens": 1, "completion_tokens": 1, "cached_tokens": 0}


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--seconds", type=float, default=2400.0)
    p.add_argument("--load", type=float, default=3.0)
    p.add_argument("--apps", default=",".join(le.RATES))
    p.add_argument("--report-instructions-words", type=int, default=0)
    p.add_argument("--chat-instructions-words", type=int, default=0,
                   help="give the chat assistant instructions of this many words (650 by default): a threshold tuned for one length is wrong for another")
    p.add_argument("--as-text", action="store_true", help="every chat request as a text-completion request with the same tokens")
    a = p.parse_args(argv)
    le.time = FastTime
    if a.report_instructions_words > 0:
        le.SYSTEM["report-summary"] = le._fixed("sys:report", a.report_instructions_words, le.SYSTEM["report-summary"] + " Follow these rules.")
    if a.chat_instructions_words > 0:
        le.SYSTEM["assistant-chat"] = le._fixed("sys:assistant", a.chat_instructions_words, "You are the company's employee assistant. Answer in one short paragraph. "
                                                "Follow these rules and use this reference material.")
    rules = [InTurn(), PrefixAware(), PrefixAware(4096), PrefixAware(8192), PrefixAware(copies=2), PrefixAware(4096, copies=2),
             KvAware(False), KvAware(True), LoadAware(False), LoadAware(True), Fhr()]
    server = StandIn(rules)
    server.as_text = a.as_text
    start = FastTime.time() + 1.0
    run = le.Run(server, os.devnull, start + a.seconds, 1.0)
    threads = []
    for t, app, sid in le.arrivals(SEED, a.seconds, a.load, [x for x in a.apps.split(",") if x]):
        delay = start + t - FastTime.time()
        if delay > 0:
            FastTime.sleep(delay)
        th = threading.Thread(target=le.APPS[app], args=(run, sid, random.Random(f"{SEED}:{sid}")), daemon=True)
        th.start()
        threads.append(th)
    deadline = real_time.time() + 240.0 / SCALE + 5
    for th in threads:
        th.join(max(0.0, deadline - real_time.time()))
    print(f"{a.seconds:.0f} s at load {a.load}, applications {a.apps}{', chat requests sent as text prompts' if a.as_text else ''}: "
          f"{server.n:,} requests, {N} servers; no server forgets anything")
    print(f"{'routing rule':66} {'reuse':>6} {'busiest server: requests':>25} {'new text':>9} {'next request on same server':>28}")
    for r in rules:
        print(f"{r.name:66} {100 * r.reused / r.total:5.1f}% {100 * max(r.count) / sum(r.count):24.0f}% {100 * max(r.work) / sum(r.work):8.0f}% "
              f"{100 * r.stays / max(1, r.follow):27.1f}%")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
