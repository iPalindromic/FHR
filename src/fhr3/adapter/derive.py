"""Work out which requests belong to one conversation when nothing in the request says so.

An application that was not written for FHR sends no session ID, and the operator's gateway may
not add one. FHR's cache policy needs to know which requests belong together, or it can only
order what it keeps by age. This module supplies that from the request alone.

It relies on how chat and agent applications work: every request repeats the conversation so
far and adds to it. So all requests of a conversation begin with the same messages, and those
messages name it.

**Chat requests.** The session ID is a keyed hash of the conversation's opening: the messages
before the model's first answer, which is the whole of a first request. Nothing has to be
remembered to give a later request the same ID, so the ID does not depend on which copy of the
adapter a request passes through, or on the adapter having been running when the conversation
began. (With a table of each conversation's latest request and a random ID made up for it, two
copies of the adapter would know one conversation under two IDs, a restart would forget every
conversation in progress, and the cache policy would take text used under two IDs for text
shared between conversations.)

One thing is remembered: which beginnings are shared by many conversations. An application may
open every conversation with the same messages (worked examples, or a first message sent by a
button). Named by that opening, all its conversations would be one session. So the deriver counts
the different continuations that follow each beginning; a beginning followed by ``COMMON_AT``
different ones is shared, and a request is named by its first message past the deepest shared
beginning, if that lies beyond its opening. Copies of the adapter learn this separately and
agree as soon as each has seen that many conversations.

What this does not tell apart: two users who open with the same words, when nothing says who
the user is. They are one session until ``COMMON_AT`` conversations have opened that way. The
text they share is the same, so nothing wrong is reused; the policy sees one session that is
used a little more often. Where the request names its end user (the API's ``user`` field, or
the gateway's user header), that is part of what is hashed and they are two sessions.

**Text prompts** (the completions API) have no message boundaries. There are two ways to name them
(``text_ids``):

``continuation`` (the default)
    A prompt continues an earlier one only if it begins with the whole of it, and for that the
    deriver keeps a table of each conversation's latest prompt, per copy of the adapter. Requests
    that merely share a template, such as one-off jobs with the same instructions, are separate
    conversations; the cache policy sees the shared part as text used by many sessions. Its
    faults: a code-completion conversation splits whenever the developer moves within the file
    (the next prompt no longer begins with the whole of the last), and two copies of the adapter
    count more conversations than one does, because each knows only the prompts it has seen.

``beginning``
    The same rule as for chat, on blocks of ``BLOCK_CHARS`` characters instead of messages: the ID
    is a keyed hash of the first block past the deepest beginning that many conversations share.
    Nothing is remembered about a conversation, so every copy of the adapter gives the same ID,
    and prompts that share that block are one conversation whether or not one contains the other.

Either way a prompt is hashed once, block after block, each hash continuing the last. (Hashing
every beginning of a prompt from its start takes time that grows with the square of the prompt's
length, on the adapter's one event loop, where every other stream waits.)

Nothing but keyed hashes is kept, and the ID is one. No prompt text is stored or logged.
"""

from __future__ import annotations

import hashlib
import json
import secrets
import time
from collections import OrderedDict, deque
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

ID_PREFIX = "d-"            # derived IDs are told apart from the ones applications send
BLOCK_CHARS = 256           # a text prompt is hashed at every multiple of this length
COMMON_AT = 8               # a beginning that this many different continuations follow is shared by conversations
WATCH_MESSAGES = 64         # messages from the start of a request that are watched for it
WATCH_BLOCKS = 512          # and blocks of a text prompt (131,000 characters), with text_ids "beginning"
TEXT_IDS = ("continuation", "beginning")
DEFAULT_MAX_TIPS = 200_000
DEFAULT_IDLE_S = 7200.0     # a conversation nobody continued for this long is forgotten


@dataclass
class DeriverStats:
    requests: int = 0       # requests given a derived ID
    started: int = 0        # of those, first requests of a conversation (a chat request with no answer in it yet)
    continued: int = 0      # of those, requests that continued a conversation
    skipped: int = 0        # bodies with nothing to derive from


def chat_turn(body: dict[str, Any]) -> int:
    """Which turn of its conversation a chat request is: one more than the answers it contains.

    0 for anything else. Read from the request, so every copy of the adapter says the same.
    """
    messages = body.get("messages")
    if not isinstance(messages, list) or not messages:
        return 0
    return 1 + sum(1 for m in messages if isinstance(m, dict) and m.get("role") == "assistant")


class SessionDeriver:
    """Gives every generation request the ID of the conversation it belongs to."""

    def __init__(
        self,
        max_tips: int = DEFAULT_MAX_TIPS,
        idle_s: float = DEFAULT_IDLE_S,
        clock: Callable[[], float] = time.monotonic,
        key: bytes | None = None,
        text_ids: str = "continuation",
    ) -> None:
        if text_ids not in TEXT_IDS:
            raise ValueError(f"text_ids must be one of {TEXT_IDS}")
        self._text_ids = text_ids
        self._key = key or secrets.token_bytes(16)
        self._max = max(1, int(max_tips))
        self._idle_s = float(idle_s)
        self._clock = clock
        # tip -> conversations whose latest request ended there, oldest first. Each entry is
        # (session ID, time, length of a text prompt or 0, hash of the whole text prompt).
        self._tips: OrderedDict[bytes, deque[tuple[str, float, int, bytes]]] = OrderedDict()
        self._size = 0
        # Chat: beginning -> what followed it. One continuation as it is, a few as a set, and
        # True once COMMON_AT different ones have: the beginning is shared by conversations.
        self._next: OrderedDict[bytes, Any] = OrderedDict()
        self.stats = DeriverStats()

    def __len__(self) -> int:
        """Entries held: text prompts' latest requests, and chat beginnings watched."""
        return self._size + len(self._next)

    def identify(self, body: dict[str, Any], tenant: str | None, app: str | None, user: str | None = None) -> str | None:
        """The session ID for a request body; None if the body has nothing to go by.

        ``user`` is the end user, where the request or the gateway names one. Two users who open
        with the same words are then two sessions from their first request. Without it they are
        one until ``COMMON_AT`` conversations have opened that way (see above).
        """
        within = [tenant, app, body.get("model")] + ([user] if user else [])     # no user: nothing is added to the hash
        scope = self._hash(b"scope", json.dumps(within, default=str).encode())
        messages = body.get("messages")
        if isinstance(messages, list) and messages:
            session_id = self._chat(scope, messages)
        elif isinstance(body.get("prompt"), str) and body["prompt"]:
            session_id = self._text(scope, body["prompt"])
        else:
            self.stats.skipped += 1
            return None
        self.stats.requests += 1
        return session_id

    # -- chat: one hash per message, each covering everything before it -----------------------
    def _chat(self, scope: bytes, messages: list[Any]) -> str:
        marks, answered_at, state = [], None, scope
        for index, message in enumerate(messages):
            state = self._hash(state, json.dumps(message, sort_keys=True, separators=(",", ":"), default=str).encode())
            marks.append(state)
            if answered_at is None and isinstance(message, dict) and message.get("role") in ("assistant", "tool"):
                answered_at = index
        last = len(marks) - 1
        opening = last if answered_at is None else max(0, answered_at - 1)
        shared = -1                                         # the deepest beginning many conversations share
        for index in range(min(last, WATCH_MESSAGES)):
            if self._followed(marks[index], marks[index + 1]):
                shared = index
        if answered_at is None:
            self.stats.started += 1
        else:
            self.stats.continued += 1
        return ID_PREFIX + marks[min(last, max(opening, shared + 1))].hex()[:20]

    def _followed(self, mark: bytes, by: bytes) -> bool:
        """Note that ``by`` followed the beginning ``mark``. True if the beginning is shared."""
        seen = self._next.get(mark)
        if seen is None:
            self._next[mark] = by
            while len(self._next) > self._max:
                self._next.popitem(last=False)
            return False
        self._next.move_to_end(mark)
        if seen is True:
            return True
        if isinstance(seen, bytes):
            if seen == by:
                return False
            seen = self._next[mark] = {seen, by}
        else:
            seen.add(by)
        if len(seen) < COMMON_AT:
            return False
        self._next[mark] = True
        return True

    # -- text: one hash per block, each continuing the last ------------------------------------
    def _text(self, scope: bytes, prompt: str) -> str:
        data = prompt.encode("utf-8", "surrogatepass")
        running = hashlib.blake2b(key=self._key, digest_size=16)
        running.update(scope + b"text")
        states, marks = [running.copy()], []                # the hash after each whole block, and its value
        for end in range(BLOCK_CHARS, len(data) + 1, BLOCK_CHARS):
            running.update(data[end - BLOCK_CHARS:end])
            states.append(running.copy())
            marks.append(running.digest())

        def upto(length: int) -> bytes:
            """The hash of the prompt's first ``length`` bytes: from the last whole block before it."""
            block = length // BLOCK_CHARS
            h = states[block].copy()
            h.update(data[block * BLOCK_CHARS:length])
            h.update(b"end")
            return h.digest()

        whole = upto(len(data))
        if self._text_ids == "beginning":
            return self._text_by_beginning(marks, whole)
        now = self._clock()
        for mark in reversed(marks):
            waiting = self._tips.get(mark)
            if not waiting:
                continue
            for index, (_sid, _ts, length, digest) in enumerate(waiting):
                if 0 < length < len(data) and upto(length) == digest:
                    session_id = self._take(mark, waiting, index)
                    return self._remember(marks[-1] if marks else whole, session_id, now, len(data), whole, continued=True)
        return self._remember(marks[-1] if marks else whole, ID_PREFIX + secrets.token_hex(10), now, len(data), whole,
                              continued=False)

    def _text_by_beginning(self, marks: list[bytes], whole: bytes) -> str:
        """Name a text prompt by its first block past the deepest beginning many conversations share.

        A prompt shorter than one block is named by all of itself. Whether the request starts a
        conversation is judged by whether its name was seen before, which is all that can be known
        without remembering conversations.
        """
        if not marks:
            self.stats.started += 1
            return ID_PREFIX + whole.hex()[:20]
        last = len(marks) - 1
        watched = min(last, WATCH_BLOCKS)
        known = [mark in self._next for mark in marks[:watched + 1]]
        shared = -1
        for index in range(watched):
            if self._followed(marks[index], marks[index + 1]):
                shared = index
        chosen = min(last, shared + 1)
        if chosen < len(known) and known[chosen]:
            self.stats.continued += 1
        else:
            self.stats.started += 1
        return ID_PREFIX + marks[chosen].hex()[:20]

    # -- the table ------------------------------------------------------------------------------
    def _hash(self, *parts: bytes) -> bytes:
        h = hashlib.blake2b(key=self._key, digest_size=16)
        for part in parts:
            h.update(len(part).to_bytes(8, "big"))
            h.update(part)
        return h.digest()

    def _take(self, mark: bytes, waiting: deque, index: int) -> str:
        session_id = waiting[index][0]
        del waiting[index]
        self._size -= 1
        if not waiting:
            del self._tips[mark]
        return session_id

    def _remember(self, tip: bytes, session_id: str, now: float, length: int, digest: bytes, continued: bool) -> str:
        self._tips.setdefault(tip, deque()).append((session_id, now, length, digest))
        self._tips.move_to_end(tip)
        self._size += 1
        if continued:
            self.stats.continued += 1
        else:
            self.stats.started += 1
        self._trim(now)
        return session_id

    def _trim(self, now: float) -> None:
        """Forget text prompts nobody continued for ``idle_s``, and the oldest beyond the bound."""
        while self._tips:
            tip, waiting = next(iter(self._tips.items()))
            if self._size <= self._max and now - waiting[-1][1] < self._idle_s:
                break
            self._size -= len(waiting)
            del self._tips[tip]
