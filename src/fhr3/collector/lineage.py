"""Rebuild sessions from the chunk stream and aggregate what leaves the pod.

Each GPU store event is a run of consecutive chunks. A run joins the session named by the
event's session ID (per tenant) when there is one. Otherwise it continues the session whose tail
it extends or re-stores; a run that branches off earlier starts a new session. A chunk becomes a
template chunk when a second live session uses it, and a session counts as a user of every chunk
before its own, even when those were served from cache and produced no event.

A session's application is the deepest chunk on its chain that at least ``k`` sessions share.
Applications that share only the start of their prompts are therefore told apart, and a session
with no such chunk is pooled with the others of its tenant.

A session's turns are separated by idle time (``turn_gap_s``). When a session comes back after a
gap, that is one observed return for its application and turn count; a session that stays idle
is counted as at risk in each idle-age bucket it reaches. Those counts, by application and turn
count, are the return model's data, and they are all the collector exports about private chunks.

Limits of working from hashes alone, which an explicit session ID removes:

* The engines' events carry no request boundary. A request that stores nothing for longer than
  ``turn_gap_s`` (slow generation, or an engine that stores the generated part only when the
  request ends) is read as two turns. Set the gap above the slowest such pause; returns quicker
  than the gap are then merged into one turn, which only affects the first idle-age bucket.
* A returning turn is recognised when it goes on from the session's tail. A turn that departs
  earlier is read as a new session on a shared prefix: a conversation edited at an earlier
  message, or one whose chat template rewrites history (reasoning text dropped from earlier
  turns, say). ``tail_slack`` lets a returning turn replace that many chunks of the tail. An
  engine reports full blocks only, so the right value there is 0. A trace whose last chunk is a
  partial block (the Mooncake traces) needs 1 when it is replayed through an engine. Do not
  raise it otherwise: "the template plus one chunk" followed by "the template plus another" is
  then read as one session, and an application of short prompts collapses into one.
* A session that returns after it was forgotten (idle past the last bucket) is taken to be the
  same conversation, so it is not counted as another user of its own chunks.

What is left to gain, and why. The counts above leave out every chunk two sessions share until
twenty do, and say nothing about why a chunk was computed. Most of what they leave out is a
conversation that came back and was read as a second session. So every chunk a request
uses is also counted, under the request's application, in one of three classes (private to one
session, shared by a few, template: ``k`` sessions or more) and by how it was obtained. A chunk
that was computed is counted by cause as well: new, computed elsewhere in the fleet before, or
lost here (``classify.LOST_CAUSES``), and a lost one by how long it had been idle when it was
needed again. Limits of these counts:

* A request's cached beginning produces no event. It is counted as served from GPU memory once
  per turn, from the depth at which the turn's first stored chunk sits; a request that stores
  nothing at all (everything cached, an answer shorter than a chunk) is not seen.
* The engines store the answer they generate in chunks like the prompt's, and no event says
  which is which. "Computed" therefore includes generated tokens, in whole chunks.
* Idle time runs from the last request known to have used the chunk. That needs the chunk to be
  remembered here (8 bytes more for each of at most ``max_chunks``); if it is not, the idle
  time is "not known".
* Requests of one session less than ``turn_gap_s`` apart are one turn, so the cached beginning
  of the second is not counted again.

What this costs is small: a little more work for each chunk here, one more reference on each
remembered chunk, and one row of counts per application in each batch sent.
"""

from __future__ import annotations

import time
from bisect import bisect_right
from collections import OrderedDict, deque
from dataclasses import dataclass, field
from typing import Callable

import msgspec

from ..buckets import EDGES, bucket, turn_class
from ..records import AppDelta, RecordBatch, TemplateDelta, zeros
from .classify import (ELSEWHERE, FIRST, HOST_EVICTED, LOST_CAUSES, NEVER_STORED, RECOMPUTE, RELOAD, REUSE, Chunk)

IDLE_FORGET_S = EDGES[-2] * 2 + 160.0     # past the last bucket: nothing more to learn
_MAX_WALK = 100_000                       # chunks followed up one chain before giving up

# -- what is left to gain: the layout of one application's counts ------------------------------
# Tokens, in one flat list: CLASSES x KINDS, then three single counts, then LOST_CAUSES x idle.
CLASSES = ("private", "few", "template")  # sessions that share the chunk: one, two to k-1, k or more
KINDS = (FIRST, REUSE, RELOAD, RECOMPUTE)
IDLE_EDGES = (60.0, 300.0, 900.0, 3600.0)  # seconds: under 1 minute, 1 to 5, 5 to 15, 15 to 60, over 60
IDLE_UNKNOWN = len(IDLE_EDGES) + 1        # the chunk's last use was not remembered
N_IDLE = IDLE_UNKNOWN + 1
G_UNCLASSED = len(CLASSES) * len(KINDS)   # served from GPU memory by chunks no longer remembered here
G_ELSEWHERE = G_UNCLASSED + 1             # of the first-computed: the fleet had computed it before
G_UNTESTED = G_UNCLASSED + 2              # of the first-computed: there was no fleet filter to ask
G_LOST = G_UNCLASSED + 3                  # the recomputed, by cause and idle time
G_WIDTH = G_LOST + len(LOST_CAUSES) * N_IDLE
_CAUSE_ROW = {cause: G_LOST + i * N_IDLE for i, cause in enumerate(LOST_CAUSES)}
_FEW, _TEMPLATE = (CLASSES.index(name) * len(KINDS) for name in ("few", "template"))   # where a class's four counts start
_REUSED, _RELOADED, _RECOMPUTED = (KINDS.index(kind) for kind in (REUSE, RELOAD, RECOMPUTE))


# -- what a collector sends about it -------------------------------------------------------------
# These three belong with the other records in ``fhr3.records``. They are optional additions to
# ``RecordBatch``: an analyzer that does not know them skips them, and this analyzer reads a
# batch without them as "nothing reported".

class GainDelta(msgspec.Struct, array_like=True, omit_defaults=True, gc=False):
    """Tokens in every chunk one application's requests used since the last batch. Counts only."""

    tenant: str
    root: bytes | None              # the application's chunk, as in AppDelta; None = no chunk shared by k sessions
    by_class: list[int] = []        # CLASSES x KINDS, class by class: first, reused, reloaded, recomputed
    unclassed: int = 0              # served from GPU memory by chunks whose class is no longer known
    elsewhere: int = 0              # of the first-computed: computed elsewhere in the fleet before
    untested: int = 0               # of the first-computed: not tested against the fleet (no filter)
    lost: list[int] = []            # the recomputed: LOST_CAUSES x idle-time buckets, cause by cause

    @classmethod
    def of(cls, tenant: str, root: bytes | None, g: list[int]) -> "GainDelta":
        lost = g[G_LOST:]
        return cls(tenant, root, g[:G_UNCLASSED] if any(g[:G_UNCLASSED]) else [], g[G_UNCLASSED], g[G_ELSEWHERE],
                   g[G_UNTESTED], lost if any(lost) else [])

    def counts(self) -> list[int] | None:
        """The flat layout above, or None if this was written with a layout this code does not know."""
        by_class = self.by_class or [0] * G_UNCLASSED
        lost = self.lost or [0] * (G_WIDTH - G_LOST)
        if len(by_class) != G_UNCLASSED or len(lost) != G_WIDTH - G_LOST:
            return None
        return by_class + [self.unclassed, self.elsewhere, self.untested] + lost


class PodDelta(msgspec.Struct, omit_defaults=True, gc=False):
    """What the report is checked against: the pod's own counts since the last batch."""

    unattributed_chunks: int = 0    # computed chunks no application could be charged with (Classifier.take_unattributed)
    engine_read: bool = False       # the engine's own counters cover this window (now or in a later batch)
    engine_prompt_tokens: int = 0   # from the engine's /metrics: prompt tokens received ...
    engine_cached_tokens: int = 0   # ... of which served from cache
    engine_generated_tokens: int = 0
    engine_requests: int = 0
    refusals_published: bool = False  # FHR's cache policy names the chunks it declines to store


class GainRecordBatch(RecordBatch):
    gain: list[GainDelta] = []
    pod: PodDelta | None = None     # None: a collector from before these counts existed


gain_batch_decoder = msgspec.msgpack.Decoder(GainRecordBatch)


class _C:
    """What the collector remembers about one chunk."""

    __slots__ = ("owner", "seen", "nsess", "depth", "parent", "tenant", "root", "uses", "losses", "reloads", "dirty",
                 "last")

    def __init__(self, owner, depth, parent, tenant, root, last=None):
        self.owner = owner              # session key while private; None once a template chunk
        self.seen: set | None = {owner}
        self.nsess = 1
        self.depth, self.parent, self.tenant, self.root = depth, parent, tenant, root
        self.uses = self.losses = self.reloads = 0
        self.dirty = False
        self.last = last                # when a request last used it: the event's own time, one float per batch


class _S:
    __slots__ = ("tenant", "root", "anchor", "turns", "last", "start", "adv", "tail", "tail_depth", "open", "gain",
                 "reported", "unstored")

    def __init__(self, tenant, root, ts):
        self.tenant, self.root = tenant, root
        self.anchor: bytes | None = None    # a chunk at or below the session's application
        self.turns = 0
        self.last = self.start = ts
        self.adv = -1                   # highest idle-age bucket already counted at risk
        self.tail: bytes | None = None
        self.tail_depth = -1
        self.open = False               # a turn is in progress
        # Of that turn. ``gain``: every chunk it used (G_WIDTH counts; None until there is one). The
        # private row's first, reloaded and recomputed cells are the private tokens of the older
        # rows. Its reused cell also holds what was served from cache without an event, so the
        # private tokens the engine reported as reused are kept apart, and so are those of the
        # recomputed ones that the engine had never written below the GPU.
        self.gain: list[int] | None = None
        self.reported = 0
        self.unstored = 0


@dataclass
class _A:
    turn_ends: int = 0
    at_risk: list = field(default_factory=zeros)
    returned: list = field(default_factory=zeros)
    tok_first: int = 0
    tok_reused: int = 0
    tok_reloaded: int = 0
    tok_recomputed: int = 0
    tok_unstored: int = 0


@dataclass(slots=True)
class Turn:
    """One finished turn, for the replay capture. Raw hashes: never leaves the collector as is."""

    ts: float
    tenant: str
    session: str
    turn: int
    chain: list           # raw hashes from the prompt's first chunk to the deepest chunk touched


class Lineage:
    def __init__(
        self,
        tokens_per_chunk: int,
        k_sessions: int = 20,
        turn_gap_s: float = 5.0,
        max_chunks: int = 2_000_000,
        max_sessions: int = 500_000,
        tail_slack: int = 0,
        run_link_s: float = 0.25,
        on_turn: Callable[[Turn], None] | None = None,
        on_close: Callable[[str, int, bytes | None], None] | None = None,
        clock: Callable[[], float] = time.time,
    ):
        self.tpc = tokens_per_chunk
        self.k = max(2, k_sessions)
        self.turn_gap = turn_gap_s
        self.tail_slack = tail_slack
        self.run_link = run_link_s
        self._recent: OrderedDict[bytes, tuple[str, float]] = OrderedDict()   # run tail -> (session, ts)
        self._chunks: OrderedDict[bytes, _C] = OrderedDict()                  # least recently used first
        self._sess: OrderedDict[str, _S] = OrderedDict()
        self._apps: dict[tuple, _A] = {}            # (tenant, anchor chunk, turn class) -> counts
        self._open: deque[str] = deque()            # sessions with a turn in progress
        self._dirty: dict[bytes, _C] = {}
        self._gain: dict[tuple, list[int]] = {}     # (tenant, anchor chunk) -> G_WIDTH counts
        self._gain_out: dict[tuple, list[int]] = {}  # (tenant, application ID): named by take(), handed over by take_gain()
        self._max_chunks, self._max_sessions = max_chunks, max_sessions
        self._on_turn = on_turn
        self._on_close = on_close                   # (session key, turn number, anchor chunk)
        self._clock = clock
        self._n = 0
        self._aged = 0.0
        self.turns_seen = 0

    # -- helpers ---------------------------------------------------------------
    def _app(self, s: _S, turns: int) -> _A:
        key = (s.tenant, s.anchor, turn_class(turns))
        a = self._apps.get(key)
        if a is None:
            a = self._apps[key] = _A()
        return a

    def _advance(self, s: _S, to: int) -> None:
        if to > s.adv:
            a = self._app(s, s.turns)
            for b in range(s.adv + 1, to + 1):
                a.at_risk[b] += 1
            s.adv = to

    def _session_key(self, run: list[Chunk]) -> str:
        first = run[0]
        # A request's events do not all name the session (SGLang: not the ones for KV loaded
        # back from the host tier), so any chunk of the run may be the one that does.
        named = first.session or next((c.session for c in run if c.session), None)
        if named:
            return f"x:{first.tenant}:{named}"               # the same ID in two tenants is two sessions
        # One request can store its chunks in several events (chunked prefill): a run that
        # starts where a run ended a moment ago belongs to the same request.
        if first.parent is not None:
            link = self._recent.get(first.parent)
            if link is not None and first.ts - link[1] <= self.run_link:
                return link[0]
        # Continuation: the run extends a session's tail, or re-stores chunks at its tail.
        if first.parent is not None:
            p = self._chunks.get(first.parent)
            if p is not None and p.owner is not None:
                s = self._sess.get(p.owner)
                if s is not None and p.depth >= s.tail_depth - self.tail_slack:
                    return p.owner
        for c in reversed(run):
            ci = self._chunks.get(c.raw)
            if ci is not None and ci.owner is not None:
                s = self._sess.get(ci.owner)
                if s is not None and ci.depth >= s.tail_depth - self.tail_slack:
                    return ci.owner
                break
        self._n += 1
        return f"l:{self._n}"

    def _join(self, ci: _C, key: str) -> bool:
        """Session ``key`` used the chunk. True if that made it one more session of the chunk."""
        if ci.owner is not None and ci.owner != key:
            if ci.owner in self._sess:
                ci.owner = None                          # a second live session: a template chunk
            else:
                # Its only session was forgotten. This is that conversation resumed, not
                # another user of the chunk: hand it over instead of counting twice.
                if ci.seen is not None:
                    ci.seen.discard(ci.owner)
                ci.owner = key
        if ci.seen is not None and key not in ci.seen:
            ci.seen.add(key)
            ci.nsess = len(ci.seen)
            if ci.nsess >= self.k:
                ci.seen = None                           # enough to know; stop tracking who
            return True
        return False

    def _use_ancestors(self, first: Chunk, key: str, s: _S, new_turn: bool) -> None:
        """The session used every chunk before its own. Count it, and count a use per turn.

        Those chunks were served from GPU memory, which neither engine reports, so this is also
        where they are counted as reused: once per turn, or when the session first meets them.
        """
        raw, steps, left = first.parent, 0, first.depth
        g = s.gain
        if g is None:
            g = s.gain = [0] * G_WIDTH
        while raw is not None and steps < _MAX_WALK:
            ci = self._chunks.get(raw)
            if ci is None:
                break
            self._chunks.move_to_end(raw)                # in use: a template that stays cached is never stored again
            added = self._join(ci, key)
            ci.last = first.ts
            if new_turn or added:
                g[self._row(ci) + _REUSED] += self.tpc
            if ci.owner is None and new_turn:
                ci.uses += 1
                if not ci.dirty:
                    ci.dirty = True; self._dirty[raw] = ci
            if not added and not new_turn:
                return                                   # nothing above this point changes either
            raw, steps, left = ci.parent, steps + 1, left - 1
        if new_turn and raw is not None and left > 0:    # the rest of the chain is no longer remembered
            g[G_UNCLASSED] += left * self.tpc

    def _row(self, ci: _C) -> int:
        """Where the counts of the chunk's class start: private, shared by a few, or template."""
        return 0 if ci.owner is not None else (_TEMPLATE if ci.nsess >= self.k else _FEW)

    def _chain(self, tail: bytes) -> list | None:
        out, raw = [], tail
        while raw is not None:
            ci = self._chunks.get(raw)
            if ci is None or len(out) > _MAX_WALK:
                return None
            out.append(raw)
            if ci.depth == 0:
                out.reverse()
                return out
            raw = ci.parent
        return None

    def _settle(self, key: str, s: _S) -> None:
        """Fix the session's anchor as well as it can be known, and book the turn's tokens under it.

        The anchor is the deepest chunk on the session's chain that another session has used too,
        or the session's own deepest chunk while there is none. The application is found from it
        when records are taken: the first chunk at or above it that k sessions share.
        """
        cur = self._chunks.get(s.anchor) if s.anchor is not None else None
        if cur is None or cur.owner == key:              # not known yet, or still the session's own
            raw, steps, shared = s.tail, 0, None
            while raw is not None and steps < _MAX_WALK:
                ci = self._chunks.get(raw)
                if ci is None:
                    break
                if ci.owner != key:
                    shared = raw
                    break
                raw, steps = ci.parent, steps + 1
            s.anchor = shared if shared is not None else s.tail
        turn = s.gain
        if turn is None:
            return
        if turn[0] or s.reported or turn[_RELOADED] or turn[_RECOMPUTED]:      # private tokens: the older rows
            a = self._app(s, s.turns)
            a.tok_first += turn[0]; a.tok_reused += s.reported
            a.tok_reloaded += turn[_RELOADED]; a.tok_recomputed += turn[_RECOMPUTED]; a.tok_unstored += s.unstored
            s.reported = s.unstored = 0
        g = self._gain.get((s.tenant, s.anchor))
        if g is None:
            self._gain[(s.tenant, s.anchor)] = turn
        else:
            for i, n in enumerate(turn):
                if n:
                    g[i] += n
        s.gain = None

    def _close_turn(self, key: str, s: _S) -> None:
        s.open = False
        self._settle(key, s)
        self._app(s, s.turns).turn_ends += 1
        self.turns_seen += 1
        if self._on_close is not None:
            self._on_close(key, s.turns, s.anchor)
        if self._on_turn is not None and s.tail is not None:
            chain = self._chain(s.tail)
            if chain:
                self._on_turn(Turn(s.start, s.tenant, key, s.turns, chain))

    # -- input -----------------------------------------------------------------
    def observe_run(self, run: list[Chunk]) -> tuple[str, int, bytes | None] | None:
        """Account one store event.

        Returns (session key, turn number, first chunk of the session's prompts or None if that
        was not seen), or None if the run is not counted.
        """
        c = run[0]
        if c.tenant is None:
            return None
        key = self._session_key(run)
        s = self._sess.get(key)
        if s is None:
            root = c.raw if c.depth == 0 else None
            if root is None and c.parent is not None:
                p = self._chunks.get(c.parent)
                root = p.root if p is not None else None
            s = self._sess[key] = _S(c.tenant, root, c.ts)
            if len(self._sess) > self._max_sessions:
                old_key, old = self._sess.popitem(last=False)
                if old.open:
                    self._close_turn(old_key, old)
        else:
            self._sess.move_to_end(key)
        new_turn = False
        if s.turns == 0:
            s.turns, s.start, s.open, new_turn = 1, c.ts, True, True
            self._open.append(key)
        elif c.ts - s.last > self.turn_gap:
            if s.open:
                self._close_turn(key, s)
            b = bucket(c.ts - s.last)                    # the session came back: one return
            self._advance(s, b)
            self._app(s, s.turns).returned[b] += 1
            s.turns += 1
            s.adv, s.start, s.open, new_turn = -1, c.ts, True, True
            self._open.append(key)
        s.last = max(s.last, run[-1].ts)                 # a request's events can span several scheduling steps
        self._use_ancestors(c, key, s, new_turn)
        for c in run:
            self._observe_chunk(c, key, s)
        if not s.open:
            # Events that arrive after sweep() closed the turn (the collector's clock ran ahead of the
            # engine's). Their tokens are booked now: left for the next turn, they would be lost with
            # a session that never comes back.
            self._settle(key, s)
        self._recent[run[-1].raw] = (key, c.ts)
        self._recent.move_to_end(run[-1].raw)
        while self._recent and c.ts - next(iter(self._recent.values()))[1] > self.run_link:
            self._recent.popitem(last=False)
        return key, s.turns, s.root

    def _observe_chunk(self, c: Chunk, key: str, s: _S) -> None:
        ci = self._chunks.get(c.raw)
        last = None
        if ci is None:
            ci = self._chunks[c.raw] = _C(key, c.depth, c.parent, c.tenant, s.root if c.depth != 0 else c.raw, c.ts)
            if len(self._chunks) > self._max_chunks:
                old, _ = self._chunks.popitem(last=False)
                self._dirty.pop(old, None)
        else:
            self._chunks.move_to_end(c.raw)
            self._join(ci, key)
            last, ci.last = ci.last, c.ts
        # Every chunk is counted, whoever shares it: by class and by how it was obtained, a computed
        # one by why. This runs for each chunk an engine stores, so it calls nothing it can do itself.
        g, kind, tpc = s.gain, c.kind, self.tpc
        if g is None:
            g = s.gain = [0] * G_WIDTH
        if ci.owner is None:                             # shared: by a few sessions, or a template
            row = _TEMPLATE if ci.nsess >= self.k else _FEW
            ci.uses += 1
            ci.losses += kind == RECOMPUTE
            ci.reloads += kind == RELOAD
            if not ci.dirty:
                ci.dirty = True
                self._dirty[c.raw] = ci
        else:
            row = 0                                      # private
        if kind == FIRST:
            g[row] += tpc
            if c.cause == ELSEWHERE:
                g[G_ELSEWHERE] += tpc
            elif c.cause is None:
                g[G_UNTESTED] += tpc
        elif kind == REUSE:
            g[row + _REUSED] += tpc
            if row == 0:
                s.reported += tpc
        elif kind == RELOAD:
            g[row + _RELOADED] += tpc
        else:
            g[row + _RECOMPUTED] += tpc
            # A chunk that did not come from the classifier has no cause, only the older mark.
            cause = c.cause or (NEVER_STORED if c.unstored else HOST_EVICTED)
            g[_CAUSE_ROW[cause] + (IDLE_UNKNOWN if last is None else bisect_right(IDLE_EDGES, c.ts - last))] += tpc
            if row == 0 and c.unstored:
                s.unstored += tpc
        if c.depth >= s.tail_depth:
            s.tail, s.tail_depth = c.raw, c.depth

    def sweep(self, now: float | None = None) -> None:
        """Close turns that have gone idle, and age idle sessions through the buckets."""
        now = self._clock() if now is None else now
        still: deque[str] = deque()
        listed: set[str] = set()
        for key in self._open:                           # every open turn: one long request must not hide the rest
            s = self._sess.get(key)
            if s is None or not s.open or key in listed:
                continue
            if now - s.last > self.turn_gap:
                self._close_turn(key, s)
            else:
                still.append(key); listed.add(key)
        self._open = still
        if now - self._aged < EDGES[1]:
            return
        self._aged = now
        gone = []
        for key, s in self._sess.items():
            if s.open:
                continue
            age = now - s.last
            self._advance(s, bucket(age))
            if age > IDLE_FORGET_S:
                gone.append(key)
        for key in gone:
            del self._sess[key]

    # -- output ----------------------------------------------------------------
    def exportable(self, tenant: str, raw: bytes | None, id_fn) -> bytes | None:
        """Prefix ID of a chunk if enough sessions share it to name it outside the pod, else None."""
        if raw is None:
            return None
        ci = self._chunks.get(raw)
        return id_fn(tenant, raw) if ci is not None and ci.nsess >= self.k else None

    def application(self, tenant: str, raw: bytes | None, id_fn) -> bytes | None:
        """Prefix ID of the application a chunk belongs to: the first chunk at or above it that
        at least k sessions share. None if there is none, or the chain is no longer known."""
        steps = 0
        while raw is not None and steps < _MAX_WALK:
            ci = self._chunks.get(raw)
            if ci is None:
                return None
            if ci.nsess >= self.k:
                return id_fn(tenant, raw)
            raw, steps = ci.parent, steps + 1
        return None

    def take(self, id_fn: Callable[[str, bytes], bytes | None]) -> tuple[list[TemplateDelta], list[AppDelta]]:
        """Deltas since the last call. ``id_fn(tenant, raw)`` returns the prefix ID or None."""
        for key in self._open:                           # turns in progress: book what they have so far
            s = self._sess.get(key)
            if s is not None and s.open and s.gain is not None:
                self._settle(key, s)

        templates = []
        for raw, ci in list(self._dirty.items()):
            if ci.nsess < self.k:
                continue                                 # not yet shared widely enough to name
            pid = id_fn(ci.tenant, raw)
            if pid is not None:
                templates.append(TemplateDelta(
                    id=pid, tenant=ci.tenant, depth=ci.depth, parent=self.exportable(ci.tenant, ci.parent, id_fn),
                    root=self.exportable(ci.tenant, ci.root, id_fn), sessions=ci.nsess,
                    uses=ci.uses, losses=ci.losses, reloads=ci.reloads,
                ))
            ci.uses = ci.losses = ci.reloads = 0
            ci.dirty = False
            del self._dirty[raw]

        named: dict[tuple, bytes | None] = {}
        merged: dict[tuple, _A] = {}
        for (tenant, anchor, turn), a in self._apps.items():
            if (tenant, anchor) not in named:
                named[(tenant, anchor)] = self.application(tenant, anchor, id_fn)
            k = (tenant, named[(tenant, anchor)], turn)
            m = merged.get(k)
            if m is None:
                merged[k] = a
            else:                                        # several anchors of one application, or the pool
                m.turn_ends += a.turn_ends
                m.at_risk = [x + y for x, y in zip(m.at_risk, a.at_risk)]
                m.returned = [x + y for x, y in zip(m.returned, a.returned)]
                m.tok_first += a.tok_first; m.tok_reused += a.tok_reused
                m.tok_reloaded += a.tok_reloaded; m.tok_recomputed += a.tok_recomputed
                m.tok_unstored += a.tok_unstored
        self._apps = {}
        for (tenant, anchor), g in self._gain.items():   # the same names for what is left to gain
            if (tenant, anchor) not in named:
                named[(tenant, anchor)] = self.application(tenant, anchor, id_fn)
            k = (tenant, named[(tenant, anchor)])
            m = self._gain_out.get(k)
            self._gain_out[k] = g if m is None else [x + y for x, y in zip(m, g)]
        self._gain = {}
        apps = [
            AppDelta(tenant=t, root=r, turn=turn, turn_ends=a.turn_ends, at_risk=a.at_risk, returned=a.returned,
                     tok_first=a.tok_first, tok_reused=a.tok_reused, tok_reloaded=a.tok_reloaded,
                     tok_recomputed=a.tok_recomputed, tok_unstored=a.tok_unstored)
            for (t, r, turn), a in merged.items()
            if a.turn_ends or any(a.at_risk) or any(a.returned) or a.tok_first or a.tok_reused or a.tok_reloaded or a.tok_recomputed
        ]
        return templates, apps

    def take_gain(self) -> list[GainDelta]:
        """What is left to gain, per application, since the last call: the rows ``take`` prepared
        (it names the applications, so call it first)."""
        out, self._gain_out = self._gain_out, {}
        return [GainDelta.of(tenant, root, g) for (tenant, root), g in out.items() if any(g)]
