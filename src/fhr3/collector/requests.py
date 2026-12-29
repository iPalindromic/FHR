"""Join the store events of one request into one run.

An engine stores a long prompt's blocks over several scheduling steps, so one request reaches
the collector as several store events, each starting where the previous one ended, a fraction of
a second apart.

Deciding the session event by event gets a returning session wrong. When a session comes back
after its history was evicted, the first events re-store the start and the middle of that
history, far from the session's tail, where they look like other sessions sharing a prefix. Only
the last event reaches the tail and shows whose request it was. So events are held until the
request has been quiet for ``link_s``, and are then handed on as one run.

Events that name their session are held too. SGLang puts the session ID on the events of what a
request computes, but not on the events of what it loads back from the host tier first
(v0.5.23). Passed on separately, the named part would overtake the unnamed part, which would
then look like another session.
"""

from __future__ import annotations

from collections import OrderedDict

from .classify import Chunk


class RequestGrouper:
    def __init__(self, link_s: float = 2.0, max_pending: int = 50_000):
        self.link_s = link_s
        self._max = max_pending
        # Last chunk of a request still arriving -> [chunks so far, time of its latest event].
        # Kept in the order of the latest event, so the quiet ones are at the front.
        self._pending: OrderedDict[bytes, list] = OrderedDict()

    def __len__(self) -> int:
        return len(self._pending)

    def add(self, run: list[Chunk]) -> list[list[Chunk]]:
        """Take one store event. Returns the requests that are complete now, oldest first."""
        done = self.take(run[0].ts)
        if run[0].tenant is None:
            done.append(run)                               # not counted: nothing to wait for
            return done
        parent = run[0].parent
        held = self._pending.pop(parent, None) if parent is not None else None
        if held is not None:
            held[0].extend(run)                            # the same request, one step later
            held[1] = run[-1].ts
        else:
            held = [list(run), run[-1].ts]
        tail = run[-1].raw
        other = self._pending.pop(tail, None)
        if other is not None:                              # two requests ending on the same chunk: keep both
            done.append(other[0])
        self._pending[tail] = held
        while len(self._pending) > self._max:
            done.append(self._pending.popitem(last=False)[1][0])
        return done

    def take(self, now: float, everything: bool = False) -> list[list[Chunk]]:
        """The requests that have been quiet for ``link_s`` (all of them with ``everything``)."""
        done = []
        while self._pending:
            tail = next(iter(self._pending))
            if not everything and now - self._pending[tail][1] <= self.link_s:
                break
            done.append(self._pending.pop(tail)[0])
        done.sort(key=lambda run: run[0].ts)               # account requests in the order they started
        return done
