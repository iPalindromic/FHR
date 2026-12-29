"""Request traces: hashed chains only, never text.

One JSON object per line::

    {"ts": 12.5, "tenant": "t-04", "session": "<id>", "turn": 3, "chain": ["<hex>", ...],
     "signal": {"done": true}, "max_offload_tokens": 1024}

``chain`` lists the prefix IDs of the prompt's chunks from the first. ``session``, ``turn``,
``signal`` and ``max_offload_tokens`` are optional. The collector's capture writes this format.

A richer capture may add, per request, what the deployment did with it (without these the replay
cannot place a request where it was served, let requests overlap, or be checked against what the
engine reported)::

    {"pod": "g-2", "output_tokens": 180, "ttft_s": 0.31, "duration_s": 5.2, "cached_tokens": 768,
     "pieces": [<one value per 128 characters of the prompt text>, ...]}

``pod`` names the pod that served the request: the replay then places it there ("replay as
routed"). ``ttft_s`` and ``duration_s`` are the seconds to the first token and to the end of the
answer: with them requests overlap in the replay as they did live. ``output_tokens`` is the length
of the answer, which takes GPU room while it is generated. ``cached_tokens`` is what the engine
reported as served from cache, kept for comparison only; a request served wholly from cache is a
row like any other. ``pieces`` is the prompt as a router that reads text sees it. All are optional.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from typing import Iterable, Iterator

from ..signals import Signal, from_dict


@dataclass(slots=True)
class Request:
    ts: float
    chain: list
    tenant: str = ""
    session: str | None = None
    turn: int | None = None
    signal: Signal | None = None
    max_offload_tokens: int | None = None
    app: str | None = None             # a label for the application, as the adapter would write it
    pod: str | None = None             # the pod that served it, when the capture says so
    output_tokens: int | None = None   # tokens of the answer
    ttft_s: float | None = None        # seconds from arrival to the first token
    duration_s: float | None = None    # seconds from arrival to the end of the answer
    cached_tokens: int | None = None   # prompt tokens the engine reported as served from cache
    pieces: list | None = None         # the prompt as a text router sees it: one value per 128 characters


OUTCOME_FIELDS = ("pod", "output_tokens", "ttft_s", "duration_s", "cached_tokens", "pieces")


def run_times(req: Request, prompt_ms: float = 0.0, output_ms_per_token: float = 0.0) -> tuple[float, float]:
    """Seconds from a request's arrival to its first token and to its end.

    What the trace recorded is used where it did. Otherwise the first token comes after
    ``prompt_ms`` (the replay's estimate of the prompt-processing time) and the end after the
    answer's tokens at ``output_ms_per_token`` each. With nothing recorded and nothing estimated
    both are zero: the request is over before the next one arrives.
    """
    ttft = req.ttft_s if req.ttft_s is not None else prompt_ms / 1000.0
    if req.duration_s is not None:
        return min(ttft, req.duration_s), req.duration_s
    return ttft, ttft + (req.output_tokens or 0) * output_ms_per_token / 1000.0


def read_trace(path: str) -> Iterator[Request]:
    with open(path) as f:
        for line in f:
            if not line.strip():
                continue
            d = json.loads(line)
            yield Request(
                ts=float(d["ts"]), chain=[bytes.fromhex(x) for x in d["chain"]], tenant=d.get("tenant", ""),
                session=d.get("session"), turn=d.get("turn"), signal=from_dict(d.get("signal")),
                max_offload_tokens=d.get("max_offload_tokens"), app=d.get("app"),
                **{k: d[k] for k in OUTCOME_FIELDS if d.get(k) is not None},
            )


def write_trace(path: str, reqs: Iterable[Request]) -> None:
    with open(path, "w") as f:
        for r in reqs:
            d = {"ts": r.ts, "tenant": r.tenant, "chain": [c.hex() for c in r.chain]}
            if r.session is not None:
                d["session"] = r.session
            if r.turn is not None:
                d["turn"] = r.turn
            if r.signal is not None:
                d["signal"] = r.signal.to_dict()
            if r.max_offload_tokens is not None:
                d["max_offload_tokens"] = r.max_offload_tokens
            if r.app is not None:
                d["app"] = r.app
            for k in OUTCOME_FIELDS:
                if getattr(r, k) is not None:
                    d[k] = getattr(r, k)
            f.write(json.dumps(d) + "\n")


def from_mooncake(path: str) -> list[Request]:
    """Mooncake FAST'25 trace (``timestamp`` in ms, ``hash_ids`` per 512-token block) to requests."""
    out = []
    with open(path) as f:
        for line in f:
            d = json.loads(line)
            chain = [hashlib.blake2b(str(h).encode(), digest_size=16).digest() for h in d["hash_ids"]]
            out.append(Request(ts=d["timestamp"] / 1000.0, chain=chain, tenant="t"))
    return out


def infer_sessions(reqs: list[Request], tail_slack: int = 1, overwrite: bool = False) -> None:
    """Fill in ``session`` and ``turn`` from prefix lineage, for traces that carry no session IDs.

    A request continues the earlier request whose chain it covers except for at most that
    chain's last ``tail_slack`` chunks (a trace's last chunk is often a partial block that
    changes when the conversation continues). Anything else starts a new session.
    """
    intro: dict[bytes, int] = {}
    chain_len: list[int] = []
    sess: list[str] = []
    turns: dict[str, int] = {}
    for i, r in enumerate(reqs):
        deepest = -1
        for j in range(len(r.chain) - 1, -1, -1):
            if r.chain[j] in intro:
                deepest = j
                break
        p = intro[r.chain[deepest]] if deepest >= 0 else None
        sid = sess[p] if (p is not None and deepest + 1 >= chain_len[p] - tail_slack) else f"s{i}"
        if r.session is not None and not overwrite:
            sid = r.session
        sess.append(sid)
        chain_len.append(len(r.chain))
        for h in r.chain:
            intro.setdefault(h, i)
        turns[sid] = turns.get(sid, 0) + 1
        r.session = sid
        if r.turn is None or overwrite:
            r.turn = turns[sid]


def mark_done(reqs: list[Request]) -> None:
    """Put an exact end-of-session signal on each session's last request.

    This is what a client that knows when its task ends would send. On a recorded trace it uses
    the future, so results with it are an upper bound for lifecycle signals.
    """
    last: dict[str, int] = {}
    for i, r in enumerate(reqs):
        if r.session is not None:
            last[r.session] = i
    for i, r in enumerate(reqs):
        if r.session is None:
            continue
        base = r.signal or Signal()
        r.signal = Signal(session=r.session, turn=r.turn, tenant=base.tenant or (r.tenant or None),
                          done=(last[r.session] == i), ephemeral=base.ephemeral,
                          expected_return_s=base.expected_return_s, expires_s=base.expires_s,
                          keep_tokens=base.keep_tokens)
