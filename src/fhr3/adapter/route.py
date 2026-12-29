"""The route key the adapter puts on a request for the router behind it (fhr3.affinity).

The router's job is to send requests that can reuse each other's work to the same server. It
cannot tell which those are from the opening of a request, because every request of an
application opens with the same instructions. The adapter sees every request of the deployment,
so it can count which beginnings are too common to route on, and name each request by its
shortest beginning that is not. A router set to session affinity on that name then does the
right thing.

The request's text is taken the way routers take it: the contents of the messages in order, or
the text prompt. It is hashed in blocks with a key. Only hashes are kept, and the key that goes
on the request is one of them. Every copy of the adapter in front of one router must use the
same hash key, or the copies name the same text differently and its requests are spread over as
many servers as there are copies; the adapter therefore derives the key from its configuration
(``hash_key`` if set, otherwise the deployment's name and upstream address).
"""

from __future__ import annotations

import hashlib
import secrets
from typing import Any

from fhr3.affinity import DEFAULT_MAX_SHARE, MAX_DEPTH, RouteHints

BLOCK_BYTES = 256


def request_parts(body: dict[str, Any]) -> list[str]:
    """The texts a request's cached prefix is made from, in order: one per message, or the prompt."""
    messages = body.get("messages")
    if isinstance(messages, list):
        parts = []
        for message in messages:
            content = message.get("content") if isinstance(message, dict) else None
            if isinstance(content, str):
                parts.append(content)
            elif isinstance(content, list):
                parts.append(" ".join(part.get("text", "") for part in content
                                      if isinstance(part, dict) and isinstance(part.get("text"), str)))
        return parts
    prompt = body.get("prompt")
    return [prompt] if isinstance(prompt, str) else []


def request_text(body: dict[str, Any]) -> str:
    """The same as one text, the way routers take it."""
    return "\n".join(request_parts(body))


class RouteKeyer:
    """Names each request by the first piece of text past its application's shared opening."""

    def __init__(self, key: bytes | None = None, max_share: float = DEFAULT_MAX_SHARE) -> None:
        self._key = key or secrets.token_bytes(16)
        self.hints = RouteHints(max_share)
        self.keyed = 0

    def session_key(self, session_id: str, tenant: str | None, model: Any) -> str:
        """The route key of a request too short to be named by its text: its session's.

        A session ID is the same on every turn and, when derived, in every copy of the adapter,
        so the requests of a conversation that stays under one block share this key.
        """
        h = hashlib.blake2b(key=self._key, digest_size=16)
        h.update((tenant or "").encode() + b"\0" + str(model).encode() + b"\0session\0" + session_id.encode("utf-8", "surrogatepass"))
        return h.hexdigest()

    def key(self, body: dict[str, Any], tenant: str | None) -> tuple[str | None, bool]:
        """The route key, and whether the request had enough text of its own to be routed on.

        A request shorter than one block (a session's "done" mark is one character) gets a key
        of its own; the caller sends it where its session's earlier requests went instead.

        The beginnings a request can be named by end at every block boundary and at the end of
        every message. The message ends matter for a conversation's first request: its text
        stops at the end of the user's first message, usually short of a block boundary. Named
        by block boundaries alone, it could only be given a name of its own, and the second
        request, named by the block that the first answer completes, would go to another server,
        away from the one that holds its conversation. The end of the first message is a
        beginning both requests have.
        """
        pieces = [part.encode("utf-8", "surrogatepass") for part in request_parts(body)]
        data = b"\n".join(pieces)
        if not data:
            return None, False
        h = hashlib.blake2b(key=self._key, digest_size=16)
        h.update((tenant or "").encode() + b"\0" + str(body.get("model")).encode() + b"\0")
        self.keyed += 1
        if len(data) < BLOCK_BYTES:                     # shorter than a block: its own key
            h.update(data)
            return h.hexdigest(), False
        cuts, at = set(range(BLOCK_BYTES, len(data) + 1, BLOCK_BYTES)), 0
        for piece in pieces:
            at += len(piece)
            if at >= BLOCK_BYTES:                       # the end of this message; within the first block
                cuts.add(at)                            # it would name requests by a line of instructions
            at += 1                                     # the line break that joins it to the next
        cuts = sorted(cuts)[:MAX_DEPTH]
        if cuts[-1] != len(data):
            # The last mark is the whole text. If every beginning of a request is too common to
            # route on, it is keyed by all of its text and spread like the rest, and does not
            # join every other short request of its application on one server.
            cuts.append(len(data))
        marks, done = [], 0
        for cut in cuts:
            h.update(data[done:cut])
            done = cut
            marks.append(h.copy().digest())
        return marks[self.hints.depth(tenant, marks)].hex(), True
