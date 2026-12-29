"""Build a trace of several applications that share one deployment.

The Mooncake traces are one application each. Some of what FHR does only shows in a mix: telling
applications apart by their templates, learning that one of them never continues a conversation,
and finding a prompt whose shared text cannot be reused because something varies before it.
This script constructs such a mix. It is an invention, not a recording: the proportions below
are choices, so a result on this trace says that a mechanism works, not how much it is worth
on anybody's traffic.

Four applications, in two tenants:

``support-chat``   a 640-token system prompt, then a conversation. The chance of another turn
                   after each turn is that of the Mooncake conversation trace.
``ticket-triage``  a 400-token template and one ticket. Never continues.
``hr-assistant``   a line that differs per conversation (a date, a name), then 800 tokens of
                   policy that are the same for everyone. The policy can never be reused.
``agent``          a 480-token template, a task, then 3 to 8 tool steps a few seconds apart.

The output is the trace format of ``fhr3.sim.trace`` with two more fields that
``live_driver.py`` reads: ``content`` (an ID of each chunk's own text) and ``app``.

``--fix-shape`` writes the same traffic after the HR team has acted on FHR's prompt-shape report:
the varying line comes after the policy. Every other request is unchanged, chunk for chunk.

    python3 scripts/make_app_trace.py --out apps.jsonl [--seconds 3600] [--mark agent,support-chat]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import sys

MAX_CHUNKS = 250                       # a 4,096-token context holds 256 chunks of 16 tokens

# Chance of a further turn after turn 1, 2, 3, ...: the conversation trace's own (26%, 37%, 48%, 56%, then 60%).
CHAT_CONTINUE = (0.26, 0.37, 0.48, 0.56, 0.60)

APPS = {
    #                 tenant  sessions/s  template chunks
    "support-chat":  ("t-1", 1.00, 40),
    "ticket-triage": ("t-1", 0.80, 25),
    "hr-assistant":  ("t-2", 0.30, 50),
    "agent":         ("t-2", 0.10, 30),
}


def cid(*parts: str) -> str:
    return hashlib.blake2b("|".join(parts).encode(), digest_size=16).hexdigest()


class Conversation:
    """One session's prompt as it grows: content IDs, and the prefix IDs that follow from them."""

    def __init__(self) -> None:
        self.content: list[str] = []
        self.chain: list[str] = []

    def add(self, content_ids: list[str]) -> None:
        for c in content_ids:
            self.chain.append(cid(self.chain[-1] if self.chain else "", c))
            self.content.append(c)


def lognormal(rng: random.Random, median: float, sigma: float, lo: float, hi: float) -> float:
    return min(hi, max(lo, median * math.exp(rng.gauss(0.0, sigma))))


def session_turns(app: str, sid: str, start: float, rng: random.Random,
                  fix_shape: bool = False) -> list[tuple[float, list[str]]]:
    """(time, content IDs added by that turn) for every turn of one session."""
    template = [cid("template", app, str(j)) for j in range(APPS[app][2])]
    own = lambda turn, n: [cid("own", sid, str(turn), str(j)) for j in range(n)]       # noqa: E731
    if app == "support-chat":
        turns, t, n = [(start, template + own(1, rng.randint(4, 24)))], start, 1
        while rng.random() < CHAT_CONTINUE[min(n, len(CHAT_CONTINUE)) - 1] and n < 12:
            t += lognormal(rng, 100.0, 1.0, 5.0, 1500.0)
            n += 1
            turns.append((t, own(n, rng.randint(3, 16))))
        return turns
    if app == "ticket-triage":
        return [(start, template + own(1, rng.randint(6, 20)))]
    if app == "hr-assistant":
        # The varying line comes first, so the policy after it has a different prefix every time.
        first = template + own(0, 1) if fix_shape else own(0, 1) + template
        turns, t, n = [(start, first + own(1, rng.randint(2, 8)))], start, 1
        while rng.random() < 0.30 and n < 8:
            t += lognormal(rng, 60.0, 0.8, 5.0, 900.0)
            n += 1
            turns.append((t, own(n, rng.randint(3, 12))))
        return turns
    if app == "agent":
        turns, t = [(start, template + own(1, rng.randint(4, 12)))], start
        for n in range(2, 2 + rng.randint(3, 8)):
            t += rng.uniform(3.0, 15.0)
            turns.append((t, own(n, rng.randint(5, 20))))
        return turns
    raise ValueError(app)


def build(seconds: float, seed: int, mark: frozenset[str], fix_shape: bool = False) -> list[dict]:
    rng = random.Random(seed)
    out: list[dict] = []
    for app, (tenant, rate, _) in APPS.items():
        t, n = 0.0, 0
        while True:
            t += rng.expovariate(rate)
            if t >= seconds:
                break
            sid = f"{app}-{n}"
            n += 1
            conv, turns = Conversation(), session_turns(app, sid, t, rng, fix_shape)
            for k, (ts, added) in enumerate(turns, start=1):
                conv.add(added)
                if ts >= seconds or len(conv.chain) > MAX_CHUNKS:
                    break                                   # cut off by the end of the trace: no ending is said
                signal = {"session": sid, "turn": k, "tenant": tenant, "v": 1}
                if app in mark and k == len(turns):
                    signal["done"] = True
                out.append({"ts": round(ts, 3), "tenant": tenant, "app": app, "session": sid, "turn": k,
                            "chain": list(conv.chain), "content": list(conv.content), "signal": signal})
    out.sort(key=lambda r: r["ts"])
    return out


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--out", required=True)
    p.add_argument("--seconds", type=float, default=3600.0)
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--mark", default="", help="comma-separated applications that say when a conversation ends")
    p.add_argument("--fix-shape", action="store_true",
                   help="hr-assistant puts its varying line after the shared policy instead of before it")
    a = p.parse_args(argv)
    mark = frozenset(m for m in a.mark.split(",") if m)
    if mark - set(APPS):
        raise SystemExit(f"--mark: unknown application(s) {sorted(mark - set(APPS))}")
    reqs = build(a.seconds, a.seed, mark, a.fix_shape)
    with open(a.out, "w") as f:
        for r in reqs:
            f.write(json.dumps(r) + "\n")
    summary: dict = {}
    for r in reqs:
        s = summary.setdefault(r["app"], {"requests": 0, "sessions": set(), "chunks": 0})
        s["requests"] += 1
        s["sessions"].add(r["session"])
        s["chunks"] += len(r["chain"])
    print(json.dumps({app: {"requests": s["requests"], "sessions": len(s["sessions"]), "prompt_chunks": s["chunks"]}
                      for app, s in summary.items()} | {"requests": len(reqs)}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
