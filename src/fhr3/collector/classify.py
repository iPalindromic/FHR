"""Classify every chunk an engine stores on the GPU: first store, reuse, reload or recomputation.

Neither engine's ``BlockStored`` says whether a chunk was newly computed. The classifier keeps
the state a cache-aware router keeps, per (rank, KV cache group): which hashes are resident on
the GPU, in host memory and in storage, and which GPU hashes were removed recently.

A GPU store of a hash that is already GPU-resident is a reuse report (vLLM emits those only for
requests in "full" report mode; SGLang never does). Otherwise the chunk was loaded from a lower
tier (reload), computed again after this replica lost it (recomputation), or is new (first).

A recomputed chunk also carries why this pod no longer had it, because each cause has its own
remedy: a store FHR's own policy refused, for one, must not read as "never stored", which comes
with advice to change a vLLM setting. The cause names what happened in the lowest tier the pod
has, because that is the tier whose remedy applies:

* ``host`` / ``storage``: that tier held the chunk and evicted it. More room there, or a better
  order of eviction, keeps it. GPU memory dropped its copy too, before or after: that is what a
  lower tier is for, so it is not the cause.
* ``refused``: FHR's cache policy declined to copy it to host memory. The engine publishes no
  event for a store that did not happen, so this is known only for the chunks the policy names
  in its stats file (``mark_refused``). Until it does, such a chunk reads as ``never_stored``.
* ``never_stored``: the pod has a lower tier and the engine never wrote the chunk there (vLLM
  writes only prompts by default, not the answers it generates). A setting fixes it.
* ``gpu``: evicted from GPU memory on a pod with no lower tier in use (Dynamo's pods as HyperPod
  creates them). A host tier, or more GPU room, keeps it.
* ``reset``: the engine restarted or its cache was cleared. No cache setting avoids that.

Every eviction is remembered with its time and tier, as one ``(time, tier)`` pair per event
batch that all chunks removed in the batch share, so the time costs no memory per chunk.
"""

from __future__ import annotations

import time
from collections import OrderedDict
from dataclasses import dataclass, field
from typing import Callable

from ..events import TIER_GPU, TIER_HOST, TIER_STORAGE, Batch, Cleared, Removed, Stored
from ..ids import DeploymentSpec, KeyRing, canonical_hash

FIRST, REUSE, RELOAD, RECOMPUTE = "first", "reuse", "reload", "recompute"

# Why a chunk was computed. A chunk that is first on this pod is NEW, or was computed ELSEWHERE in
# the fleet before; the collector's service decides that from the fleet's filter, and leaves the
# cause None when it has no filter to ask. A recomputed chunk has one of LOST_CAUSES.
NEW, ELSEWHERE = "new", "elsewhere"
GPU_EVICTED, HOST_EVICTED, STORAGE_EVICTED = TIER_GPU, TIER_HOST, TIER_STORAGE
REFUSED, NEVER_STORED, RESET = "refused", "never_stored", "reset"
LOST_CAUSES = (GPU_EVICTED, HOST_EVICTED, STORAGE_EVICTED, REFUSED, NEVER_STORED, RESET)


@dataclass(slots=True)
class Chunk:
    """One GPU-stored chunk, classified. Lives only inside the collector."""

    kind: str
    ts: float
    raw: bytes
    parent: bytes | None
    tenant: str | None
    depth: int                      # 0 = first chunk of a prompt; -1 = start of chain not seen
    session: str | None = None
    tokens: list | None = None
    unstored: bool = False          # recomputed, and the engine had never written it to host memory or storage
    #                                 (not set for a store FHR's policy is known to have declined: see ``cause``)
    cause: str | None = None        # why it was computed: NEW or ELSEWHERE (first), one of LOST_CAUSES (recomputed)
    evicted_at: float | None = None  # recomputed: when the eviction the cause names took place


class _BoundedSet:
    """The ``cap`` keys added last, each with a note: for a removed chunk, ``(time, tier)``."""

    __slots__ = ("_d", "_cap")

    def __init__(self, cap: int):
        self._d: OrderedDict[bytes, tuple | None] = OrderedDict()
        self._cap = cap

    def add(self, k: bytes, note: tuple | None = None) -> None:
        self._d[k] = note
        self._d.move_to_end(k)
        if len(self._d) > self._cap:
            self._d.popitem(last=False)

    def get(self, k: bytes) -> tuple | None:
        return self._d.get(k)

    def discard(self, k: bytes) -> None:
        self._d.pop(k, None)

    def pop(self, k: bytes) -> tuple | None:
        """Forget the key; its note, or None if it was not there."""
        return self._d.pop(k, None)

    def __contains__(self, k: bytes) -> bool:
        return k in self._d

    def clear(self) -> None:
        self._d.clear()


@dataclass
class _Scope:
    gpu: set = field(default_factory=set)
    host: set = field(default_factory=set)
    storage: set = field(default_factory=set)
    removed: _BoundedSet = field(default_factory=lambda: _BoundedSet(2_000_000))
    lower_removed: _BoundedSet = field(default_factory=lambda: _BoundedSet(2_000_000))   # discarded from host or storage
    lower_seen: bool = False        # a store on host memory or storage was seen: this rank has a lower tier in use


class Classifier:
    def __init__(
        self,
        spec: DeploymentSpec,
        keyring_fn: Callable[[], KeyRing],
        hash_form: str = "int64",
        meta_capacity: int = 4_000_000,
        removed_capacity: int = 2_000_000,
        refill_window_s: float = 600.0,
        clock: Callable[[], float] = time.time,
        refused_capacity: int = 250_000,
    ):
        self.spec = spec
        self._keyring_fn = keyring_fn
        self.hash_form = hash_form
        self._removed_cap = removed_capacity
        self._scopes: dict[tuple[int, int], _Scope] = {}
        self._meta: OrderedDict[bytes, tuple[str | None, int]] = OrderedDict()   # raw -> (tenant, depth)
        self._meta_cap = meta_capacity
        self._refill_window = refill_window_s
        self._degraded_until: dict[int, float] = {}          # per rank
        self._clock = clock
        self._refused = _BoundedSet(refused_capacity)        # chunks FHR's policy declined to store; empty unless it says
        self._refusals = False                               # it has named some: only then is the set looked at per chunk
        self._marks: tuple[float, dict[str, tuple]] = (0.0, {})   # the (time, tier) pairs of the batch in hand
        self.gpu_computed = 0
        self.host_stored = 0
        self.storage_stored = 0
        self.unattributed = 0                                # computed chunks that were not passed on in a run

    def _scope(self, rank: int, group: int) -> _Scope:
        s = self._scopes.get((rank, group))
        if s is None:
            s = self._scopes[(rank, group)] = _Scope(removed=_BoundedSet(self._removed_cap))
        return s

    def _remember(self, raw: bytes, tenant: str | None, depth: int) -> None:
        self._meta[raw] = (tenant, depth)
        self._meta.move_to_end(raw)
        if len(self._meta) > self._meta_cap:
            self._meta.popitem(last=False)

    def _mark(self, ts: float, tier: str) -> tuple:
        """The ``(time, tier)`` note for a chunk removed now. One pair per batch and tier, shared
        by every chunk removed in the batch: vLLM publishes one event per evicted block, and a
        pair of its own for each would add 56 bytes to every remembered chunk."""
        if self._marks[0] != ts:
            self._marks = (ts, {})
        mark = self._marks[1].get(tier)
        if mark is None:
            mark = self._marks[1][tier] = (ts, tier)
        return mark

    def _lost(self, rank: int | None, tiers: tuple, ts: float | None = None) -> None:
        """This rank's (or every rank's) resident sets for ``tiers`` are gone. What was on the
        GPU counts as removed, so computing it again is a recomputation."""
        mark = self._mark(self._clock() if ts is None else ts, RESET)
        for (r, _group), s in self._scopes.items():
            if rank is not None and r != rank:
                continue
            if "gpu" in tiers:
                for raw in s.gpu:
                    s.removed.add(raw, mark)
                s.gpu.clear()
            if "host" in tiers:
                for raw in s.host:                           # it had been written there: not "never stored"
                    s.lower_removed.add(raw, mark)
                s.host.clear()
            if "storage" in tiers:
                for raw in s.storage:
                    s.lower_removed.add(raw, mark)
                s.storage.clear()

    def mark_gap(self, rank: int | None = None) -> None:
        """Events were lost and replay could not fill the gap: what is resident is no longer
        known. Output pauses for that rank (every rank if None) until a refill window has
        passed or the engine reports its cache cleared."""
        for (r, _group), s in self._scopes.items():
            if rank is None or r == rank:
                s.gpu.clear(); s.host.clear(); s.storage.clear(); s.removed.clear(); s.lower_removed.clear()
        until = self._clock() + self._refill_window
        for r in ({r for r, _ in self._scopes} | {0}) if rank is None else {rank}:
            self._degraded_until[r] = until

    def mark_restart(self, rank: int | None = None) -> None:
        """The engine restarted: GPU and host memory are empty. Storage survives a restart."""
        self._lost(rank, ("gpu", "host"))
        if rank is None:
            self._degraded_until.clear()
        else:
            self._degraded_until.pop(rank, None)

    def mark_refused(self, hashes) -> None:
        """FHR's cache policy declined to copy these chunks to host memory (block hashes as the
        policy holds them, or already canonical). Kept until each is computed again or written
        to host memory after all; at most ``refused_capacity`` of them, the oldest forgotten."""
        for h in hashes:
            self._refused.add(canonical_hash(h, self.hash_form))
            self._refusals = True

    def is_degraded(self, rank: int) -> bool:
        return self._clock() < self._degraded_until.get(rank, 0.0)

    @property
    def degraded(self) -> bool:
        now = self._clock()
        return any(now < t for t in self._degraded_until.values())

    def take_counters(self) -> tuple[int, int, int]:
        out = (self.gpu_computed, self.host_stored, self.storage_stored)
        self.gpu_computed = self.host_stored = self.storage_stored = 0
        return out

    def take_unattributed(self) -> int:
        """Of the computed chunks counted by ``take_counters``, those that no run carried: chunks
        with no tenant (a salt nobody mapped, a chain whose start was not seen), chunks deeper
        than ``max_depth``, and everything computed while a rank was paused after lost events.
        Nothing downstream can count them, so they are what a report built from runs is short of."""
        out, self.unattributed = self.unattributed, 0
        return out

    def process(self, batch: Batch) -> list[list[Chunk]]:
        """Return one run of consecutive chunks per GPU store event. Nothing is returned for
        events seen while the rank is paused after a gap."""
        out: list[list[Chunk]] = []
        for e in batch.events:
            if isinstance(e, Stored):
                run = self._stored(e, batch.ts, batch.rank)
                if not run:
                    continue
                if self.is_degraded(batch.rank):
                    self.unattributed += sum(c.kind in (FIRST, RECOMPUTE) for c in run)
                else:
                    out.append(run)
            elif isinstance(e, Removed):
                self._removed(e, batch.rank, batch.ts)
            elif isinstance(e, Cleared):
                self._lost(batch.rank, ("gpu",), batch.ts)   # this rank's GPU cache was reset
                self._degraded_until.pop(batch.rank, None)   # and its state is known again
        return out

    def _stored(self, e: Stored, ts: float, rank: int) -> list[Chunk]:
        scope = self._scope(rank, e.group)
        raws = [canonical_hash(h, self.hash_form) for h in e.hashes]
        if e.tier == TIER_HOST or e.tier == TIER_STORAGE:
            scope.lower_seen = True
            if e.tier == TIER_HOST:
                scope.host.update(raws); self.host_stored += len(raws)
            else:
                scope.storage.update(raws); self.storage_stored += len(raws)
            if self._refusals:                               # stored after all: no longer a refusal
                for raw in raws:
                    self._refused.discard(raw)
            return []

        parent = canonical_hash(e.parent, self.hash_form) if e.parent is not None else None
        if parent is None:
            tenant, depth = self._keyring_fn().tenant_for_salt(e.salt), 0
        else:
            pm = self._meta.get(parent)
            if pm is not None:
                # A template that stays cached is never stored again; being built on is a use.
                self._meta.move_to_end(parent)
                tenant, depth = pm[0], (pm[1] + 1 if pm[1] >= 0 else -1)
            else:
                tenant, depth = None, -1                   # the start of this chain was not seen
            if e.salt_known:                               # SGLang: the salt is on every event
                tenant = self._keyring_fn().tenant_for_salt(e.salt)
        tpc = self.spec.tokens_per_chunk
        run: list[Chunk] = []
        for i, raw in enumerate(raws):
            unstored, cause, evicted_at = False, None, None
            if raw in scope.gpu:
                kind = REUSE
            elif raw in scope.host or raw in scope.storage:
                kind = RELOAD
            elif raw in scope.removed:
                kind = RECOMPUTE
                # Lost from the GPU with no copy below. Either a lower tier held it and discarded
                # it (room, or the order of eviction), or the engine never wrote it there: vLLM
                # by default writes only prompts, not the answers it generates, and it skips
                # blocks under store_threshold. The two call for different settings.
                below = scope.lower_removed.pop(raw)
                if below is not None:                      # a lower tier held it and let it go
                    evicted_at, cause = below
                else:
                    cause, evicted_at = self._why_never_below(scope, raw)
                    unstored = cause != REFUSED            # a store FHR's policy declined is not the engine's doing
                if self._refusals:
                    self._refused.discard(raw)             # a refusal explains one loss, not the next
            else:
                kind = FIRST
            if kind in (FIRST, RECOMPUTE):
                self.gpu_computed += 1
            scope.gpu.add(raw); scope.removed.discard(raw)
            self._remember(raw, tenant, depth)
            if tenant is not None and depth <= self.spec.max_depth:
                toks = e.tokens[i * tpc:(i + 1) * tpc] if e.tokens is not None else None
                run.append(Chunk(kind, ts, raw, parent, tenant, depth, e.session, toks, unstored, cause, evicted_at))
            elif kind in (FIRST, RECOMPUTE):
                self.unattributed += 1
            parent = raw
            depth = depth + 1 if depth >= 0 else -1
        return run

    def _why_never_below(self, scope: _Scope, raw: bytes) -> tuple[str, float | None]:
        """Why a chunk that GPU memory lost had no copy in a lower tier and never had one, and when
        GPU memory lost it (see the module's opening for the rule)."""
        gone = scope.removed.get(raw)
        when, how = gone if gone is not None else (None, GPU_EVICTED)
        if how == RESET:
            return RESET, when
        if raw in self._refused:
            return REFUSED, when
        if scope.lower_seen or self.spec.host_bytes > 0 or self.spec.storage_bytes > 0:
            return NEVER_STORED, when
        return GPU_EVICTED, when

    def _removed(self, e: Removed, rank: int, ts: float | None = None) -> None:
        scope = self._scope(rank, e.group)
        raws = [canonical_hash(h, self.hash_form) for h in e.hashes]
        # The batch's pair for this tier, without a call: vLLM sends one event per evicted block.
        mark = self._marks[1].get(e.tier) if self._marks[0] == ts else None
        if mark is None:
            mark = self._mark(self._clock() if ts is None else ts, e.tier)
        if e.tier == TIER_GPU:
            for r in raws:
                scope.gpu.discard(r); scope.removed.add(r, mark)
        elif e.tier == TIER_HOST:
            scope.host.difference_update(raws)
            for r in raws:
                scope.lower_removed.add(r, mark)
        else:
            scope.storage.difference_update(raws)
            for r in raws:
                scope.lower_removed.add(r, mark)
