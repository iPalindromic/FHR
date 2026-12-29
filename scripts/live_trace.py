"""Replay a recorded production trace against a live endpoint, request by request, at the recorded times.

    python3 live_trace.py --url http://router:8000 --model qwen25-7b --trace TRACE.jsonl --out results.jsonl
                          [--start-s 0] [--seconds 2400] [--keep 0.5] [--speed 1.0] [--max-input-tokens 8000]

The trace is in the format of Alibaba's Qwen-Bailian usage traces (github.com/alibaba-edu/qwen-bailian-usagetraces-anon):
one request per line with its arrival time, its input and output length in tokens, and the salted hash of every
16-token block of its input. The trace holds no text. A prompt is rebuilt from the block hashes: each hash becomes
the same sixteen words wherever it occurs, so two requests share a beginning in the replay exactly where they
shared one in production, and a KV cache hits and misses as it did there. Answers are asked to be as long as the
recorded ones.

Nothing is sent that an unchanged application would not send: no session ID, no application name, no mark that a
conversation has ended. The request is a plain text completion, because the recorded blocks are of the prompt as
the model saw it (after the chat template).

``--keep F`` keeps a share F of the conversations, drawn with a fixed seed and not chosen: the trace was recorded
on a cluster far larger than a test group, and this is how the same service looks with fewer users. A kept
conversation keeps all its requests and their times.

It writes one line per request (what the trace said, what the endpoint did) and, at the end, one line of totals.
"""
import argparse
import asyncio
import json
import random
import sys
import time

import aiohttp

# Common words that are one token each, with the space before them, in the tokenizers of current models.
WORDS = ("the of and to in is that for it as was with be by on not he this are or his from at which but have an had they you were "
         "their one all we can her has there been if more when will would who so no out up into than them only its time new some "
         "could these two may then do first any my now such like our over man me even most made after also did many before must "
         "through back years where much your way well down should because each just those people how too little state good very make "
         "world still own see men work long get here between both life being under never day same another know while last might us "
         "great old year off come since against go came right used take three small set place end put home read hand large add land "
         "need house picture try again animal point mother near build self earth father head stand page country found answer school "
         "grow study learn plant cover food sun four thought let keep eye door city tree cross start story saw far sea draw left late "
         "run press close night real few open seem together next white children begin got walk example paper group always music "
         "mark often letter until mile river car feet care second book carry took science eat room friend began idea fish mountain "
         "stop once base hear horse cut sure watch color face wood main enough plain girl usual young ready above ever red list "
         "though feel talk bird soon body dog family direct leave song measure product black short class wind question happen "
         "complete ship area half rock order fire south problem piece told knew pass top whole king space heard best hour better "
         "true during hundred five remember step early hold west ground interest reach fast sing listen six table travel less "
         "morning ten simple several toward war lay pattern slow center love person money serve appear road map rain rule pull cold "
         "notice voice unit power town fine certain fly fall lead cry dark machine note wait plan figure star box field rest "
         "correct able pound done beauty drive stood contain front teach week final gave green quick develop ocean warm free minute "
         "strong special mind behind clear tail produce fact street inch nothing course stay wheel full force blue object decide "
         "surface deep moon island foot system busy test record boat common gold possible plane dry wonder laugh thousand ago ran "
         "check game shape hot miss brought heat snow bring yes distant fill east paint language among").split()


def text_of(block: int) -> str:
    """The sixteen words that stand for one recorded block: the same for the same hash, wherever it occurs."""
    rng = random.Random(block * 2654435761 % (1 << 32) + 17)
    return " " + " ".join(rng.choice(WORDS) for _ in range(16))


def load(path: str, start_s: float, seconds: float, keep: float, seed: int, max_input: int) -> tuple[list, dict]:
    rows = [json.loads(line) for line in open(path) if line.strip()]
    rows.sort(key=lambda r: r["timestamp"])
    root: dict = {}
    for r in rows:
        par = r["parent_chat_id"]
        root[r["chat_id"]] = root.get(par, par) if par != -1 else r["chat_id"]
    told = {"requests_in_trace": len(rows)}
    rows = [r for r in rows if start_s <= r["timestamp"] < start_s + seconds]
    told["requests_in_window"] = len(rows)
    if keep < 1.0:
        rng = random.Random(seed)
        kept = {c for c in sorted({root[r["chat_id"]] for r in rows}) if rng.random() < keep}
        rows = [r for r in rows if root[r["chat_id"]] in kept]
    told["requests_after_keep"] = len(rows)
    if max_input:
        long = {root[r["chat_id"]] for r in rows if r["input_length"] > max_input}       # a conversation that outgrows the model's context is left out whole
        rows = [r for r in rows if root[r["chat_id"]] not in long]
    told["requests_sent"] = len(rows)
    told["conversations"] = len({root[r["chat_id"]] for r in rows})
    for r in rows:
        r["conversation"] = root[r["chat_id"]]
    return rows, told


async def one(session: aiohttp.ClientSession, a, r: dict, t0: float, out, totals: dict) -> None:
    delay = t0 + (r["timestamp"] - a.start_s) / a.speed - time.time()
    if delay > 0:
        await asyncio.sleep(delay)
    want = max(1, min(r["output_length"], a.max_output_tokens))
    body = {"model": a.model, "prompt": "".join(text_of(h) for h in r["hash_ids"]), "max_tokens": want, "min_tokens": want,
            "temperature": 0.0, "stream": True, "stream_options": {"include_usage": True}}
    if a.ignore_eos:
        body["ignore_eos"] = True
    sent = time.time()
    # "app" and "session" are what the trace calls type and conversation: the summary script of the group tests reads them
    row = {"app": str(r.get("type") or "trace"), "session": f"c{r['conversation']}", "chat_id": r["chat_id"], "turn": r["turn"], "trace_ts": r["timestamp"],
           "trace_input_tokens": r["input_length"], "trace_output_tokens": r["output_length"], "sent": round(sent, 3),
           "late_s": round(max(0.0, -delay), 3)}
    try:
        async with session.post(a.url + "/v1/completions", json=body) as resp:
            if resp.status != 200:
                row["error"] = f"HTTP {resp.status}"
                await resp.read()
            else:
                first = None
                async for raw in resp.content:
                    line = raw.strip()
                    if not line.startswith(b"data:"):
                        continue
                    data = line[5:].strip()
                    if data == b"[DONE]":
                        break
                    chunk = json.loads(data)
                    for choice in chunk.get("choices") or ():
                        if first is None and (choice.get("text") or (choice.get("delta") or {}).get("content")):
                            first = time.time()
                    usage = chunk.get("usage")
                    if usage:
                        row["prompt_tokens"] = usage.get("prompt_tokens", 0)
                        row["completion_tokens"] = usage.get("completion_tokens", 0)
                        row["cached_tokens"] = (usage.get("prompt_tokens_details") or {}).get("cached_tokens") or 0
                row["latency_s"] = round(time.time() - sent, 4)
                row["ttft_s"] = round((first or time.time()) - sent, 4)
                if "prompt_tokens" not in row:
                    row["error"] = "no usage in the response"
    except (aiohttp.ClientError, asyncio.TimeoutError, ValueError, OSError) as e:
        row["error"] = type(e).__name__
        row["latency_s"] = round(time.time() - sent, 4)
    totals["requests"] += 1
    if "error" in row:
        totals["errors"] += 1
    else:
        totals["prompt_tokens"] += row["prompt_tokens"]
        totals["cached_tokens"] += row["cached_tokens"]
        totals["completion_tokens"] += row["completion_tokens"]
    out.write(json.dumps(row) + "\n")


async def report(totals: dict, n: int) -> None:
    while True:
        await asyncio.sleep(60.0)
        share = totals["cached_tokens"] / totals["prompt_tokens"] if totals["prompt_tokens"] else 0.0
        print(f"{time.strftime('%H:%M:%S')} requests {totals['requests']}/{n} errors {totals['errors']} reused {share:.4f}", flush=True)


async def main_async(a) -> int:
    rows, told = load(a.trace, a.start_s, a.seconds, a.keep, a.seed, a.max_input_tokens)
    print(json.dumps(dict(told, trace=a.trace.split("/")[-1], start_s=a.start_s, seconds=a.seconds, keep=a.keep, speed=a.speed)), flush=True)
    totals = {"requests": 0, "errors": 0, "prompt_tokens": 0, "cached_tokens": 0, "completion_tokens": 0}
    timeout = aiohttp.ClientTimeout(total=None, sock_connect=30, sock_read=a.timeout_s)
    connector = aiohttp.TCPConnector(limit=0)
    with open(a.out, "w") as out:
        async with aiohttp.ClientSession(timeout=timeout, connector=connector) as session:
            t0 = time.time() + 2.0
            ticker = asyncio.create_task(report(totals, len(rows)))
            await asyncio.gather(*(one(session, a, r, t0, out, totals) for r in rows))
            ticker.cancel()
    share = totals["cached_tokens"] / totals["prompt_tokens"] if totals["prompt_tokens"] else 0.0
    print(json.dumps(dict(totals, cached_share=round(share, 5), sessions=told["conversations"], wall_s=round(time.time() - t0, 1))), flush=True)
    return 0


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--url", default="")
    p.add_argument("--model", default="")
    p.add_argument("--trace", required=True)
    p.add_argument("--out", default="")
    p.add_argument("--cut-to", default="", help="write the chosen part of the trace to this file (times starting at 0) and send nothing: "
                                                "a full trace is too large to carry into a pod, its chosen part is not")
    p.add_argument("--start-s", type=float, default=0.0, help="where in the trace to begin")
    p.add_argument("--seconds", type=float, default=2400.0, help="how much of the trace to replay")
    p.add_argument("--keep", type=float, default=1.0, help="share of the conversations kept (a seeded draw)")
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--speed", type=float, default=1.0, help="1.0 replays at the recorded times")
    p.add_argument("--max-input-tokens", type=int, default=0, help="leave out conversations with a longer request (the model's context); 0: none")
    p.add_argument("--max-output-tokens", type=int, default=4096)
    p.add_argument("--ignore-eos", action="store_true", help="also send ignore_eos, for servers that need it to reach the recorded answer length")
    p.add_argument("--timeout-s", type=float, default=600.0)
    a = p.parse_args(argv)
    if a.cut_to:
        rows, told = load(a.trace, a.start_s, a.seconds, a.keep, a.seed, a.max_input_tokens)
        with open(a.cut_to, "w") as f:
            for r in rows:
                r = dict(r, timestamp=round(r["timestamp"] - a.start_s, 3))
                r.pop("conversation", None)
                f.write(json.dumps(r, separators=(",", ":")) + "\n")
        told.update(input_tokens=sum(r["input_length"] for r in rows), output_tokens=sum(r["output_length"] for r in rows),
                    requests_a_second=round(len(rows) / a.seconds, 2), wrote=a.cut_to)
        print(json.dumps(told))
        return 0
    if not (a.url and a.model and a.out):
        p.error("--url, --model and --out are needed to replay")
    return asyncio.run(main_async(a))


if __name__ == "__main__":
    sys.exit(main())
