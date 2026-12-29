"""What the adapter learns by itself about when conversations come back.

The adapter is the one place that sees every request of every server with its conversation and its
application. Without ``learn_returns`` it turns none of that into a signal: how long to hold a
conversation's history comes from the analyzer's profile document, and without an analyzer from one
fixed number (``default_expires_s``). The analyzer in turn learns slowly (a one-day half-life: a
change of behaviour takes about two days to show) and sees only conversations that come back to the
same server.

``ReturnLearner`` keeps, for each application and kind of request, how often a request was followed
by another of the same conversation and after how long. From that the adapter writes two things:

``expires_s``
    How long to hold the conversation's history: one and a half times the gap within which nine in
    ten of the returns came. On SGLang this is when the adapter closes the session, after which its
    KV blocks are among the first to be evicted. It takes the place of the fixed default; what the
    client or the analyzer's profile says still wins.

``expected_return_s``
    Only where the evidence is strong: at least ``STRONG_SHARE`` of such requests were followed by
    another. FHR's policy inside vLLM then holds the conversation's own KV blocks until the expiry.
    That is the case of an agent between two tool calls, which comes back in about a second. A
    conversation that may or may not come back gets no such mark: the policy's own model of how
    often KV blocks are needed again decides, as it did before.

What is deliberately not done by default: marking an application one-off because its conversations do
not come back. In API traffic conversations may never come back while much of the prompt is still
reusable, between different requests that begin alike. A rule that stops storing a request's text
because its conversation ends gives that reuse away. FHR's policy inside vLLM decides what to store
from how often KV blocks were needed again. The mark can be switched on (``learn_one_off``) for
deployments whose requests share nothing beyond their instructions; it then follows the same two
numbers as the analyzer's (at least ``one_off_min`` first requests, fewer than ``one_off_below``
of them followed by another), and ``one_off_first_turn_only`` applies to it as to the analyzer's.

How it counts. A request that ends is one observation of its class. A later request of the same
conversation makes it a return, with the time between the two. The share that returns is therefore
a little low for the most recent requests, whose return has not come yet; that errs toward giving no
mark. Two speeds are kept, a half-life of 30 minutes and one of a day: the fast one is used once it
has seen enough, so that a change shows within the hour and a quiet application does not lose
everything it had learned. A class with too little of its own borrows from all applications.

A class is the application (the gateway's name for it, or the label the adapter makes from how its
prompts begin) and the kind of request: a conversation's first, a later one, or one that returns a
tool's result. Nothing but these counts is kept; no text, and no conversation once it has ended.
"""

from __future__ import annotations

import time
from collections import OrderedDict
from collections.abc import Callable
from dataclasses import dataclass

from fhr3 import signals

FIRST, LATER, TOOL = "1", "n", "t"      # kinds of request
GAP_EDGES = (0.5, 1.0, 2.0, 4.0, 8.0, 15.0, 30.0, 60.0, 120.0, 300.0, 600.0, 1200.0, 2400.0, signals.MAX_EXPIRES_S)
FAST_HALF_LIFE_S = 1800.0
SLOW_HALF_LIFE_S = 86400.0
MIN_SAMPLES = 30.0          # requests of a class that must have ended before anything is said about it
MIN_RETURNS = 10.0          # and returns before their timing is used
STRONG_SHARE = 0.8          # the share that must have returned for a hold to be asked for
HOLD_MARGIN = 1.5
MIN_EXPIRES_S = 5.0
DEFAULT_MAX_CLASSES = 4096
DEFAULT_MAX_WAITING = 200_000


@dataclass(frozen=True)
class Learned:
    """What is known about one class of request. The zero value means "nothing known"."""

    expires_s: float | None = None
    expected_return_s: float | None = None
    one_off: bool = False
    share: float | None = None          # of such requests, the share that was followed by another
    samples: float = 0.0


NOTHING = Learned()


class _Counts:
    """Ended requests, returns and their gaps for one class at one half-life, fading with time."""

    __slots__ = ("half_life", "ended", "returned", "gaps", "at")

    def __init__(self, half_life: float, now: float) -> None:
        self.half_life = half_life
        self.ended = self.returned = 0.0
        self.gaps = [0.0] * (len(GAP_EDGES) + 1)
        self.at = now

    def fade(self, now: float) -> None:
        if now <= self.at:
            return
        keep = 0.5 ** ((now - self.at) / self.half_life)
        self.ended *= keep
        self.returned *= keep
        self.gaps = [g * keep for g in self.gaps]
        self.at = now

    def gap_within(self, share: float) -> float:
        """The gap within which ``share`` of the returns came (the upper edge of its bucket)."""
        want, seen = share * self.returned, 0.0
        for edge, count in zip(GAP_EDGES, self.gaps):
            seen += count
            if seen >= want:
                return edge
        return signals.MAX_EXPIRES_S


class ReturnLearner:
    """Per application and kind of request: how often a request is followed by another, and how soon."""

    def __init__(self, clock: Callable[[], float] = time.time, *, one_off: bool = False, one_off_below: float = 0.10,
                 one_off_min: int = 100, max_classes: int = DEFAULT_MAX_CLASSES, max_waiting: int = DEFAULT_MAX_WAITING) -> None:
        self._clock = clock
        self._one_off, self._one_off_below, self._one_off_min = one_off, one_off_below, float(one_off_min)
        self._max_classes, self._max_waiting = max_classes, max_waiting
        self._classes: OrderedDict[tuple, tuple[_Counts, _Counts]] = OrderedDict()
        # conversation -> (when its last request ended, that request's class): waiting to see whether it returns
        self._waiting: OrderedDict[str, tuple[float, tuple]] = OrderedDict()
        self.observed = 0           # requests that ended and were counted
        self.returns = 0            # of those, followed by another request of their conversation

    def __len__(self) -> int:
        return len(self._classes)

    def arrived(self, session_id: str) -> None:
        """A request of this conversation has arrived: if its last one was waiting, that one returned."""
        waited = self._waiting.pop(session_id, None)
        if waited is None:
            return
        ended_at, cls = waited
        now = self._clock()
        gap = max(0.0, now - ended_at)
        if gap > signals.MAX_EXPIRES_S:
            return                  # back after longer than anything is ever held: not a return that could be served
        index = next((i for i, edge in enumerate(GAP_EDGES) if gap <= edge), len(GAP_EDGES))
        self.returns += 1
        for cls_ in (cls, ("", cls[1])):
            for counts in self._counts(cls_, now):
                counts.returned += 1.0
                counts.gaps[index] += 1.0

    def ended(self, session_id: str, cls: tuple) -> None:
        """A request of class ``cls`` has ended, however it ended."""
        now = self._clock()
        self.observed += 1
        for cls_ in (cls, ("", cls[1])):
            for counts in self._counts(cls_, now):
                counts.ended += 1.0
        self._waiting[session_id] = (now, cls)
        self._waiting.move_to_end(session_id)
        while len(self._waiting) > self._max_waiting:
            self._waiting.popitem(last=False)

    def lookup(self, cls: tuple) -> Learned:
        """What to say about a request of class ``cls`` that is arriving now."""
        now = self._clock()
        for cls_ in (cls, ("", cls[1])):
            pair = self._classes.get(cls_)
            if pair is None:
                continue
            for counts in pair:                         # the fast count first, once it has seen enough
                counts.fade(now)
                if counts.ended >= MIN_SAMPLES:
                    return self._say(counts, own=cls_ is cls, first=cls[1] == FIRST)
        return NOTHING

    def _say(self, counts: _Counts, own: bool, first: bool) -> Learned:
        share = min(1.0, counts.returned / counts.ended)
        expires = expected = None
        if counts.returned >= MIN_RETURNS:
            expires = min(signals.MAX_EXPIRES_S, max(MIN_EXPIRES_S, HOLD_MARGIN * counts.gap_within(0.9)))
            if share >= STRONG_SHARE:
                expected = counts.gap_within(0.5)
        # The one-off mark is a finding about one application's first requests, never borrowed from the others.
        one_off = (self._one_off and own and first and counts.ended >= self._one_off_min and share < self._one_off_below)
        return Learned(expires, expected, one_off, share, counts.ended)

    def _counts(self, cls: tuple, now: float) -> tuple[_Counts, _Counts]:
        pair = self._classes.get(cls)
        if pair is None:
            pair = self._classes[cls] = (_Counts(FAST_HALF_LIFE_S, now), _Counts(SLOW_HALF_LIFE_S, now))
            while len(self._classes) > self._max_classes:
                self._classes.popitem(last=False)
        else:
            self._classes.move_to_end(cls)
            for counts in pair:
                counts.fade(now)
        return pair


def kind_of(body: dict, turn: int, answered: bool, last_finish: str | None) -> str:
    """The kind of a request: a conversation's first, a later one, or one that returns a tool's result.

    A request returns a tool's result when its last message is one, or when the model's last answer in
    this conversation ended by calling a tool. Such a request is part of an agent's loop: the next one
    follows within seconds, far sooner than a person's next message.
    """
    messages = body.get("messages")
    last = messages[-1] if isinstance(messages, list) and messages else None
    if (isinstance(last, dict) and last.get("role") in ("tool", "function")) or last_finish in ("tool_calls", "function_call"):
        return TOOL
    return LATER if (answered or turn >= 2) else FIRST
