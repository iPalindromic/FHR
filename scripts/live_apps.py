"""Four small applications that use a model server the way real ones do.

``live_driver.py`` replays a recording: synthetic tokens, one output token, endings marked with
hindsight. This script is the other kind of test. The prompts are text, the model's answers are
generated and go back into the next request, and each application says only what its own code
can know at the time, through FHR's client library (``fhr3.adapter.client``):

``support-chat``   a support policy as the system prompt, then a conversation with a user who
                   thinks between turns. The application learns that the conversation is over
                   only if the user closes the window, afterwards: it calls ``close``.
``agent``          a system prompt that describes tools, a task, then model calls with tool calls
                   between them. Before a tool call it says how long that tool usually takes; on
                   its last call it says it is done.
``ticket-triage``  one request per ticket, never continued: ``one_off``.
``hr-assistant``   not adapted to FHR at all, and its prompt starts with the date and the
                   employee's name, in front of a policy that is the same for everyone.

The users and the tools are simulated; the requests, the text and the answers are real. With
``--fhr off`` the same applications run without the client library, as they would today.

One JSON line is written per request: tokens sent, tokens served from the cache, time to the
first token, time to the last. Standard library only.

    python3 live_apps.py --engine vllm --url http://127.0.0.1:8000 --model served --fhr on \\
        --salt t-1=salt-of-t-1 --salt t-2=salt-of-t-2 --seconds 3600 --out results.jsonl
"""

from __future__ import annotations

import argparse
import http.client
import json
import math
import os
import random
import sys
import threading
import time
import urllib.parse

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))

from fhr3.adapter.client import FhrSession, one_off  # noqa: E402

# Chance of a further turn after turn 1, 2, 3, ...: as in the Mooncake conversation trace.
CHAT_CONTINUE = (0.26, 0.37, 0.48, 0.56, 0.60)
CLOSES_WINDOW = 0.5                     # share of chat users who close the window when they leave
TOOLS = {"search_orders": 3.0, "query_inventory": 6.0, "run_report": 20.0}     # usual seconds per call
RATES = {"support-chat": 0.45, "ticket-triage": 0.35, "hr-assistant": 0.10, "agent": 0.045}     # sessions a second
TENANT = {"support-chat": "t-1", "ticket-triage": "t-1", "hr-assistant": "t-2", "agent": "t-2"}

ITEMS = ["running shoes", "a winter jacket", "wireless headphones", "a coffee grinder", "a standing desk", "a backpack",
         "a phone case", "a desk lamp", "a yoga mat", "a water bottle", "a keyboard", "a monitor arm", "hiking boots",
         "a rain coat", "a blender", "a bike helmet", "a suitcase", "a tablet stand", "a space heater", "a tent"]
TOPICS = ["parental leave", "remote work", "travel expenses", "sick leave", "training budget", "overtime", "relocation",
          "equipment purchases", "public holidays", "performance reviews", "notice periods", "health insurance"]


def support_policy() -> str:
    lines = ["You are the support assistant for Northwind Outfitters. Answer only from the policy below, "
             "in at most three sentences, and say so when the policy does not cover a question."]
    for i, item in enumerate(ITEMS):
        thing = item.removeprefix("a ")
        lines.append(f"Returns of {thing} are accepted within {30 + 5 * (i % 4)} days of delivery when the item is unused "
                     f"and in its original packaging; after that a store credit of {50 - 10 * (i % 3)} percent applies.")
        lines.append(f"A defect in {thing} reported within {12 + 6 * (i % 3)} months is repaired or replaced free of charge, "
                     f"and shipping both ways is paid by Northwind.")
    return " ".join(lines)


def hr_policy() -> str:
    lines = ["You are the HR assistant of Contoso Manufacturing. Answer from the handbook below in at most three sentences."]
    for i, topic in enumerate(TOPICS):
        lines.append(f"On {topic}: requests are made in the staff portal at least {5 + 5 * (i % 4)} working days ahead, "
                     f"are approved by the line manager, and are answered within {2 + i % 3} working days.")
        lines.append(f"Exceptions to the rules on {topic} need the written agreement of the department head and are "
                     f"reviewed every {6 + 6 * (i % 2)} months by the HR business partner.")
        lines.append(f"Questions about {topic} that the handbook does not settle go to hr-help@contoso.example with the "
                     f"employee number and the cost centre.")
    return " ".join(lines)


def agent_prompt() -> str:
    lines = ["You are an operations agent for a warehouse. You work in steps. In each step either name one tool to "
             "call with its arguments, or give the final answer. Keep each step under sixty words."]
    for tool, seconds in TOOLS.items():
        lines.append(f"Tool {tool}: takes a JSON object of filters and returns matching records as JSON. It usually "
                     f"answers in about {seconds:.0f} seconds. Call it as CALL {tool} followed by the JSON object.")
    for i in range(14):
        lines.append(f"Rule {i + 1}: before changing stock level {i + 1}, check the open orders for that level, state "
                     f"the quantity you found, and never reserve more than {40 + 5 * i} units in one step.")
    return " ".join(lines)


def triage_prompt() -> str:
    lines = ["Classify the support ticket below. Reply with one line: the category, then the urgency from 1 to 4."]
    for i, cat in enumerate(["billing", "shipping", "returns", "defects", "account access", "product question"]):
        lines.append(f"Category {cat}: tickets that mention {cat} or its usual words; urgency {1 + i % 4} unless the "
                     f"customer reports a safety problem, a double charge, or a delivery more than {7 + i} days late.")
    return " ".join(lines)


SYSTEM = {"support-chat": support_policy(), "agent": agent_prompt(), "ticket-triage": triage_prompt()}
HR_POLICY = hr_policy()


class Server:
    """One model server and how to call it. Thread-safe: every call opens its own connection."""

    def __init__(self, a: argparse.Namespace) -> None:
        self.engine, self.model, self.fhr = a.engine, a.model, a.fhr == "on"
        self.base = a.url.rstrip("/")
        u = urllib.parse.urlsplit(self.base)
        self.host, self.port = u.hostname, u.port or 80
        self.salts = dict(s.split("=", 1) for s in a.salt)
        self.timeout = a.timeout_s

    def body(self, messages: list, max_tokens: int, tenant: str) -> dict:
        b = {"model": self.model, "messages": messages, "max_tokens": max_tokens, "temperature": 0,
             "stream": True, "stream_options": {"include_usage": True}}
        if self.salts.get(tenant):
            b["cache_salt"] = self.salts[tenant]
        return b

    def call(self, body: dict) -> dict:
        """Send one chat request; read the stream. Returns the text and what the engine reports."""
        sent = time.time()
        out = {"sent": sent, "text": "", "ttft_s": None}
        conn = http.client.HTTPConnection(self.host, self.port, timeout=self.timeout)
        try:
            conn.request("POST", "/v1/chat/completions", json.dumps(body), {"Content-Type": "application/json"})
            resp = conn.getresponse()
            if resp.status != 200:
                return dict(out, error=f"HTTP {resp.status}", detail=resp.read(300).decode("utf-8", "replace"))
            parts = []
            for raw in resp:
                line = raw.decode("utf-8", "replace").strip()
                if not line.startswith("data:"):
                    continue
                data = line[5:].strip()
                if data == "[DONE]":
                    break
                chunk = json.loads(data)
                for choice in chunk.get("choices") or ():
                    piece = (choice.get("delta") or {}).get("content")
                    if piece:
                        if out["ttft_s"] is None:
                            out["ttft_s"] = round(time.time() - sent, 4)
                        parts.append(piece)
                if chunk.get("usage"):
                    usage = chunk["usage"]
                    out.update(prompt_tokens=usage.get("prompt_tokens"), completion_tokens=usage.get("completion_tokens"),
                               cached_tokens=int((usage.get("prompt_tokens_details") or {}).get("cached_tokens") or 0))
            out["text"] = "".join(parts)
            out["latency_s"] = round(time.time() - sent, 4)
            if "prompt_tokens" not in out:
                out["error"] = "no usage in the stream"
            return out
        except Exception as e:                                # one line per request, always
            return dict(out, error=e.__class__.__name__)
        finally:
            conn.close()


class Run:
    def __init__(self, server: Server, out_path: str, end: float, pace: float = 1.0) -> None:
        self.server, self.end, self.pace = server, end, pace
        self.closes = CLOSES_WINDOW
        self.chat_tokens = 96
        self.out = open(out_path, "w", buffering=1)
        self.lock = threading.Lock()
        self.n = self.errors = self.prompt = self.cached = self.pings = 0

    def record(self, app: str, sid: str, turn: int, res: dict, ping: bool = False) -> None:
        rec = {"app": app, "session": sid, "turn": turn, "sent": round(res["sent"], 3)}
        rec.update({k: res[k] for k in ("prompt_tokens", "cached_tokens", "completion_tokens", "ttft_s", "latency_s",
                                        "error", "detail") if res.get(k) is not None})
        if ping:
            rec["ping"] = True
        with self.lock:
            self.out.write(json.dumps(rec) + "\n")
            if ping:
                self.pings += 1
            elif "error" in rec:
                self.n += 1
                self.errors += 1
            else:
                self.n += 1
                self.prompt += rec["prompt_tokens"]
                self.cached += rec["cached_tokens"]

    def pause(self, seconds: float) -> bool:
        """Wait; False if the run ends first (the session then just stops, as a user who never came back)."""
        seconds *= self.pace
        if time.time() + seconds >= self.end:
            return False
        time.sleep(seconds)
        return True


def lognormal(rng: random.Random, median: float, sigma: float, lo: float, hi: float) -> float:
    return min(hi, max(lo, median * math.exp(rng.gauss(0.0, sigma))))


def support_chat(run: Run, sid: str, rng: random.Random) -> None:
    srv = run.server
    session = FhrSession(srv.engine, session_id=sid, tenant="t-1")
    messages = [{"role": "system", "content": SYSTEM["support-chat"]}]
    turn, last = 0, None
    while True:
        turn += 1
        item = rng.choice(ITEMS)
        messages.append({"role": "user", "content": rng.choice([
            f"I bought {item} {rng.randint(3, 70)} days ago and want to send it back. Is that possible?",
            f"My order with {item} arrived damaged. What happens now, and who pays for shipping?",
            f"Can I swap {item} for a different size or colour instead of a refund?",
            f"The zip on {item} broke after {rng.randint(2, 30)} months. Is that covered?"])})
        body = srv.body(messages, run.chat_tokens, "t-1")
        if srv.fhr:
            body = session.annotate(body, expires_s=900)       # the application's own idle timeout
        res = srv.call(body)
        run.record("support-chat", sid, turn, res)
        if "error" in res:
            return
        last = body
        messages.append({"role": "assistant", "content": res["text"]})
        if turn >= 12 or rng.random() >= CHAT_CONTINUE[min(turn, len(CHAT_CONTINUE)) - 1]:
            break
        if not run.pause(lognormal(rng, 100.0, 1.0, 5.0, 1500.0)):
            return
    # The user has what they came for. Half of them close the window, a little later.
    if srv.fhr and rng.random() < run.closes and run.pause(rng.uniform(2.0, 20.0)):
        sent = time.time()
        ok = session.close(srv.base, last_body=last)
        run.record("support-chat", sid, turn + 1, {"sent": sent, "latency_s": round(time.time() - sent, 4),
                                                   **({} if ok else {"error": "close refused"})}, ping=True)


def agent(run: Run, sid: str, rng: random.Random) -> None:
    srv = run.server
    session = FhrSession(srv.engine, session_id=sid, tenant="t-2")
    level = rng.randint(1, 14)
    messages = [{"role": "system", "content": SYSTEM["agent"]},
                {"role": "user", "content": f"Task: reserve {rng.randint(5, 60)} units at stock level {level} for order "
                                            f"{rng.randint(10000, 99999)}, following the rules. Start with your first step."}]
    steps = rng.randint(3, 8)
    for step in range(1, steps + 1):
        final = step == steps
        tool = rng.choice(list(TOOLS))
        body = srv.body(messages, 128 if final else 64, "t-2")
        if srv.fhr:
            # What an agent framework knows: which tool comes next and how long it usually takes; or that it is done.
            body = (session.annotate(body, done=True) if final
                    else session.annotate(body, expected_return_s=TOOLS[tool], expires_s=4 * TOOLS[tool] + 60))
        res = srv.call(body)
        run.record("agent", sid, step, res)
        if "error" in res or final:
            break
        messages.append({"role": "assistant", "content": res["text"]})
        if not run.pause(TOOLS[tool] * rng.uniform(0.6, 1.6)):          # the tool runs
            return
        records = [{"order": rng.randint(10000, 99999), "level": level, "units": rng.randint(1, 80),
                    "status": rng.choice(["open", "picked", "held"])} for _ in range(rng.randint(2, 6))]
        messages.append({"role": "user", "content": f"Result of {tool}: " + json.dumps({"ok": True, "records": records})
                         + (" Give the final answer now." if step == steps - 1 else " Continue with the next step.")})
    if srv.fhr and srv.engine == "sglang":
        session.close(srv.base)                              # SGLang takes "done" as a call


def ticket_triage(run: Run, sid: str, rng: random.Random) -> None:
    srv = run.server
    item = rng.choice(ITEMS)
    ticket = rng.choice([
        f"I was charged twice for {item} on order {rng.randint(10000, 99999)}. Please refund one of the payments.",
        f"My parcel with {item} has not moved for {rng.randint(4, 15)} days according to the tracking page.",
        f"I cannot log in since I changed my e-mail address, and I need the invoice for {item}.",
        f"Does {item} come with a spare part kit, and how long is the warranty?"])
    body = srv.body([{"role": "system", "content": SYSTEM["ticket-triage"]}, {"role": "user", "content": ticket}], 12, "t-1")
    if srv.fhr:
        body = one_off(srv.engine, body)
    run.record("ticket-triage", sid, 1, srv.call(body))


def hr_assistant(run: Run, sid: str, rng: random.Random) -> None:
    """Not adapted to FHR, and written the way such prompts often are: the varying line first."""
    srv = run.server
    name = rng.choice(["Ana", "Ben", "Chen", "Dita", "Emeka", "Farah", "Goran", "Hana"]) + f" (employee {rng.randint(1000, 9999)})"
    system = f"Today is {rng.randint(1, 28)} November. You are helping {name}. " + HR_POLICY
    messages = [{"role": "system", "content": system}]
    turn = 0
    while True:
        turn += 1
        topic = rng.choice(TOPICS)
        messages.append({"role": "user", "content": rng.choice([
            f"How do I apply for {topic}, and how long does approval take?",
            f"Who decides on an exception for {topic} in my case?",
            f"What do I need to send if the handbook does not answer my question on {topic}?"])})
        res = srv.call(srv.body(messages, 96, "t-2"))
        run.record("hr-assistant", sid, turn, res)
        if "error" in res or turn >= 8 or rng.random() >= 0.30:
            return
        messages.append({"role": "assistant", "content": res["text"]})
        if not run.pause(lognormal(rng, 60.0, 0.8, 5.0, 900.0)):
            return


APPS = {"support-chat": support_chat, "agent": agent, "ticket-triage": ticket_triage, "hr-assistant": hr_assistant}


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--engine", choices=["vllm", "sglang"], required=True)
    p.add_argument("--url", default="http://127.0.0.1:8000")
    p.add_argument("--model", required=True)
    p.add_argument("--fhr", choices=["on", "off"], required=True, help="whether the applications use FHR's client library")
    p.add_argument("--salt", action="append", default=[], metavar="TENANT=SALT")
    p.add_argument("--seconds", type=float, default=3600.0)
    p.add_argument("--load", type=float, default=1.0, help="multiplies every application's arrival rate")
    p.add_argument("--apps", default=",".join(RATES), help="comma-separated applications to run (default: all four)")
    p.add_argument("--closes", type=float, default=CLOSES_WINDOW,
                   help="share of chat users who close the window when they leave, which is how the chat learns of an ending")
    p.add_argument("--long-answers", action="store_true",
                   help="the support chat answers in eight to ten sentences (up to 320 tokens) instead of three: each "
                        "turn then adds about five times as much to the conversation, as a chat assistant's answers do")
    p.add_argument("--pace", type=float, default=1.0, help="multiplies every think time and tool time (for tests)")
    p.add_argument("--seed", type=int, default=11)
    p.add_argument("--timeout-s", type=float, default=300.0)
    p.add_argument("--out", required=True)
    a = p.parse_args(argv)

    start = time.time() + 1.0
    run = Run(Server(a), a.out, start + a.seconds, a.pace)
    run.closes = a.closes
    if a.long_answers:
        short = "in at most three sentences"
        assert short in SYSTEM["support-chat"]
        SYSTEM["support-chat"] = SYSTEM["support-chat"].replace(short, "in detail, in eight to ten sentences")
        run.chat_tokens = 320
    chosen = [x for x in a.apps.split(",") if x]
    if set(chosen) - set(RATES):
        raise SystemExit(f"--apps: unknown application(s) {sorted(set(chosen) - set(RATES))}")
    # Every session's arrival time and its own random stream are fixed by the seed, so that servers
    # compared with each other meet the same users. What a user sees after that depends on the answers.
    arrivals = []
    for app, rate in RATES.items():
        if app not in chosen:
            continue
        rng, t, n = random.Random(f"{a.seed}:{app}"), 0.0, 0
        while True:
            t += rng.expovariate(rate * a.load)
            if t >= a.seconds:
                break
            arrivals.append((t, app, f"{app}-{a.seed}-{n}"))          # the seed is in the ID: a second run is other users
            n += 1
    arrivals.sort()
    threads, last_report = [], time.time()
    for t, app, sid in arrivals:
        delay = start + t - time.time()
        if delay > 0:
            time.sleep(delay)
        th = threading.Thread(target=APPS[app], args=(run, sid, random.Random(f"{a.seed}:{sid}")), daemon=True)
        th.start()
        threads.append(th)
        if time.time() - last_report >= 60.0:
            last_report = time.time()
            with run.lock:
                share = run.cached / run.prompt if run.prompt else 0.0
                print(f"{time.strftime('%H:%M:%S')} sessions {len(threads)}/{len(arrivals)} done {run.n} errors {run.errors} "
                      f"cached share {share:.4f}", flush=True)
    deadline = run.end + 120.0
    for th in threads:
        th.join(max(0.0, deadline - time.time()))
    with run.lock:
        share = run.cached / run.prompt if run.prompt else 0.0
        print(json.dumps({"requests": run.n, "errors": run.errors, "prompt_tokens": run.prompt, "cached_tokens": run.cached,
                          "cached_share": round(share, 5), "close_calls": run.pings, "sessions": len(arrivals),
                          "wall_s": round(time.time() - start, 1)}), flush=True)
    return 0 if run.errors == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
