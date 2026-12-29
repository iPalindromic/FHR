"""When the adapter leaves a request's name off, so that the router behind it places the request by load.

In front of NVIDIA Dynamo the adapter names FHR's route key (or the conversation) as the request's
session, and Dynamo's session affinity keeps a session on the worker that first served it. In Dynamo
1.4, which SageMaker HyperPod deploys, that affinity is hard: a named request goes to its session's
worker whatever that worker is doing. (Later Dynamo versions add a soft mode, in which the worker is
a preference; where that is available it does what this module does, inside the router.)

What hard affinity costs: requests that are sent while earlier requests with the same key are still
waiting for their first token all go to the one worker the key is bound to and wait there in a row,
while other workers have room. The tail of the time to first token rises.

So the adapter keeps count, for each name, of the prompt work it has sent under that name that has
not produced a first token yet. A request is named as usual unless that work is more than
``limit`` prompt tokens. Then the request goes on without a name, and Dynamo's own router places it by
the KV blocks each worker holds and by each worker's load, as it places every request without FHR.
The name's place in Dynamo's table is not touched: the next request that finds the way clear is named
again and goes to the same worker.

What counts as waiting:

* a streamed request, from the moment it is forwarded until the first piece of the answer that
  carries a token arrives (the response's headers and keep-alive comments do not count);
* a request that is not streamed has no such moment, since its whole answer arrives at once. It
  counts for as long as its prompt would take to process at ``ASSUMED_PREFILL_TOKENS_PER_S`` plus
  ``NOT_STREAMED_SLACK_S``, or until it ends, whichever is first.

Requests are measured in prompt tokens, worked out from the size of the request body. The number of
bytes per token is learned from the answers that report their prompt tokens (``usage``), and is
``DEFAULT_BYTES_PER_TOKEN`` until one has.

The adapter sees only its own requests. It does not know which worker a name is bound to or how busy
that worker is with other names, so this bounds the queue a name can build behind itself and nothing
else.

The trade: a request that yields may be placed on a worker that does not hold its KV blocks, so
yielding gives up a part of the name's saving in prompt tokens for a shorter tail of the time to
first token. Dynamo's own router knows the KV blocks and the load of every worker, which the adapter
does not: under Dynamo, set its router's weights first. Of --router-prefill-load-scale and
--router-kv-overlap-score-credit, raise the scale and leave the credit at 1: a credit above 1 hides
a worker's queue from the router.

Nothing here does I/O or keeps request text. State exists only for requests in flight.
"""

from __future__ import annotations

import json
import time
from collections.abc import Callable

DEFAULT_BYTES_PER_TOKEN = 4.0           # English text; replaced by what the server's answers report
ASSUMED_PREFILL_TOKENS_PER_S = 2000.0   # for requests that are not streamed: a low estimate of a GPU's prompt speed
NOT_STREAMED_SLACK_S = 1.0
_LEARN = 0.05                           # weight of one answer in the running bytes-per-token figure
_MIN_RATIO, _MAX_RATIO = 1.0, 16.0


class Ticket:
    """One request sent under a name, for as long as it counts as waiting."""

    __slots__ = ("name", "tokens", "until")

    def __init__(self, name: str, tokens: float, until: float | None) -> None:
        self.name = name
        self.tokens = tokens
        self.until = until      # None: until its first token arrives; a time: until then at the latest


class NameBacklog:
    """Per name, the prompt tokens of requests sent under it that are still waiting for a first token."""

    def __init__(self, limit_tokens: int, clock: Callable[[], float] = time.monotonic) -> None:
        self.limit = limit_tokens
        self._clock = clock
        self._waiting: dict[str, list[Ticket]] = {}
        self.bytes_per_token = DEFAULT_BYTES_PER_TOKEN
        self.named = 0          # requests sent with their name
        self.yielded = 0        # requests sent without it, because requests of the same name were waiting

    def __len__(self) -> int:
        return len(self._waiting)

    def waiting_tokens(self, name: str) -> float:
        """Prompt tokens sent under ``name`` that have not produced a first token yet."""
        tickets = self._waiting.get(name)
        if not tickets:
            return 0.0
        now = self._clock()
        live = [t for t in tickets if t.until is None or t.until > now]
        if len(live) != len(tickets):
            if live:
                self._waiting[name] = live
            else:
                del self._waiting[name]
        return sum(t.tokens for t in live)

    def admit(self, name: str, body_bytes: int, streamed: bool) -> Ticket | None:
        """Whether a request is sent under its name. A ticket: yes. None: no, it yields.

        The request's own size is not counted against it: a request that finds nothing waiting is
        named however long it is.
        """
        if self.limit > 0 and self.waiting_tokens(name) > self.limit:
            self.yielded += 1
            return None
        tokens = max(1.0, body_bytes / self.bytes_per_token)
        until = None if streamed else self._clock() + NOT_STREAMED_SLACK_S + tokens / ASSUMED_PREFILL_TOKENS_PER_S
        ticket = Ticket(name, tokens, until)
        self._waiting.setdefault(name, []).append(ticket)
        self.named += 1
        return ticket

    def started(self, ticket: Ticket) -> None:
        """The request's first token has arrived, or the request has ended: it waits no longer."""
        tickets = self._waiting.get(ticket.name)
        if not tickets:
            return
        for i, other in enumerate(tickets):
            if other is ticket:
                del tickets[i]
                break
        if not tickets:
            del self._waiting[ticket.name]

    def learn(self, body_bytes: int, prompt_tokens: int) -> None:
        """An answer reported how many prompt tokens a body of this size was."""
        if body_bytes <= 0 or prompt_tokens <= 0:
            return
        ratio = min(_MAX_RATIO, max(_MIN_RATIO, body_bytes / prompt_tokens))
        self.bytes_per_token += _LEARN * (ratio - self.bytes_per_token)


def carries_a_token(chunk: bytes) -> bool:
    """Whether a piece of an answer shows that the server has produced something.

    A streamed answer (server-sent events) can begin with pieces that carry nothing of the model:
    keep-alive comments, or an event that only names the role. Such a piece says the request was
    accepted, not that its prompt has been processed. Anything this cannot read counts as a token:
    in doubt a request stops counting as waiting, and later requests keep their name.
    """
    for line in chunk.split(b"\n"):
        line = line.strip()
        if not line or line.startswith(b":"):
            continue
        if not line.startswith(b"data:"):
            if line.startswith((b"event:", b"id:", b"retry:")):
                continue
            return True                             # not an event stream: the answer itself
        data = line[5:].strip()
        if data == b"[DONE]":
            return True
        try:
            event = json.loads(data)
        except (ValueError, RecursionError):
            return True
        if not isinstance(event, dict) or event.get("error") is not None or not isinstance(event.get("choices"), list):
            return True
        for choice in event["choices"]:
            if not isinstance(choice, dict):
                return True
            if choice.get("text") or choice.get("finish_reason") is not None:
                return True
            delta = choice.get("delta")
            if isinstance(delta, dict) and any(value for field, value in delta.items() if field != "role"):
                return True
    return False
