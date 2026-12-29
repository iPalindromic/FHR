"""ReuseAwarePolicy: a vLLM CPU-tier ``CachePolicy`` that keeps the chunks most likely to be loaded again.

Load it through vLLM's documented out-of-tree path::

    --kv-transfer-config '{"kv_connector": "OffloadingConnector", "kv_role": "kv_both",
      "kv_connector_extra_config": {"cpu_bytes_to_use": <bytes>, "offload_prompt_only": false,
        "eviction_policy": "ReuseAwarePolicy",
        "cache_policy_module_path": "fhr3.policy.vllm_reuse_policy"}}'

Why it exists (FHR 3.1). ``ReturnAwarePolicy`` asks whether a *conversation* will come back. Much reuse
is not that: in API traffic every request stands alone, and what is reused is a beginning that many
different requests share. A policy that orders by conversations has nothing to go on there. This policy
asks the question the tier is there to answer:
**how likely is this chunk to be loaded from host memory again, by any request, and how soon?**

The rules:

1. Every chunk has a class: the application it came from (a label the adapter writes; none is fine),
   and whether it lies in the part of the prompt that requests of that application share, or beyond
   it. Beyond it, the turn number is part of the class as well.
2. The shared part is learned, not declared: for each application the policy watches how deep the
   first request of a conversation reuses what earlier conversations left. A chunk that a second
   conversation used is shared whatever its depth.
3. For each class the policy learns, by idle age, how often a chunk was needed from host memory
   again. "Needed" is a load from this tier, or a store of a chunk this tier had evicted (it keeps a
   list of what it evicted, as ARC does, so that evicting too early is noticed and not reinforced).
   A class with little data borrows from its parent: the same part and turn without the application.
4. A chunk's score is the best rate of loads it can still earn per second held (``ReturnModel``).
5. Victims are the lowest-scoring chunks that no other held chunk depends on: a chunk is only
   usable if every chunk before it is held, so eviction eats chains from their ends.
6. New chunks are not stored if they score below everything they would displace (``evict`` returns
   None and vLLM skips the store).
7. Signals override the model for a conversation's own chunks: ``done`` and ``ephemeral`` release
   them, ``keep_tokens`` releases what lies beyond, ``expected_return_s`` holds them until then.
8. If choosing victims fails, the oldest chunks go: the tier never stops taking stores.

Signals arrive in ``ReqContext.kv_transfer_params["fhr"]`` (see ``fhr3.signals``). vLLM builds the policy
with ``cache_capacity`` only, so settings come from ``FHR3_POLICY_*`` environment variables.
"""

from __future__ import annotations

import heapq
import json
import logging
import os
import threading
import time
from collections import OrderedDict, deque
from collections.abc import Iterable, Sequence
from dataclasses import dataclass

from .._compat import ensure_vllm

ensure_vllm()

from vllm.v1.kv_offload.cpu.policies.base import CachePolicy, ChunkStatus  # noqa: E402

from .. import signals  # noqa: E402
from ..buckets import EDGES, NB, WIDTH, bucket, turn_class  # noqa: E402
from .refusals import Refusals  # noqa: E402
from .return_model import ReturnModel  # noqa: E402

_log = logging.getLogger(__name__)

HOLD = 1.0e6            # an explicit hold ranks above every learned score
GRACE_S = 5.0
SHARED, OWN = "s", "o"


@dataclass
class ReuseSettings:
    refresh_s: float = 10.0
    ghost_factor: float = 2.0               # evicted chunks remembered, as a multiple of the tier's size
    ghost_horizon_s: float = 3840.0         # and for how long
    depth_window: int = 64                  # first requests per application the shared depth is taken from
    min_depth_obs: int = 5
    max_apps: int = 4096
    half_life_s: float = 3600.0             # what was learned an hour ago weighs half
    min_class_support: float = 20.0         # an application's own class is used once it has seen this many chunks
    age_budget: int = 5000                  # chunks aged per refresh, to bound work on the scheduler thread
    stats_path: str = ""
    # Rule 6: a store is refused when making room for it would evict a chunk that is worth more. Right where host
    # memory is the last place a chunk can be: what it does not keep is lost. Wrong where a tier lies behind host
    # memory (vLLM's TieringOffloadingSpec): vLLM brings a chunk back from that tier through host memory, by the same
    # call as a store, and a refusal there makes the pod compute a chunk it holds on disk, and the rest of the prompt
    # with it. Set False (the environment's FHR3_POLICY_REFUSE_STORES=0) wherever a tier is configured behind host
    # memory.
    refuse_stores: bool = True

    @classmethod
    def from_env(cls) -> "ReuseSettings":
        e = os.environ
        return cls(
            refresh_s=float(e.get("FHR3_POLICY_REFRESH_S", cls.refresh_s)),
            ghost_factor=max(0.0, float(e.get("FHR3_POLICY_GHOST_FACTOR", cls.ghost_factor))),
            half_life_s=max(60.0, float(e.get("FHR3_POLICY_HALF_LIFE_S", cls.half_life_s))),
            stats_path=e.get("FHR3_POLICY_STATS_PATH", "/run/fhr3/policy_stats.json"),
            refuse_stores=e.get("FHR3_POLICY_REFUSE_STORES", "1").strip().lower() not in ("0", "false", "no", "off"),
        )


class ReuseModel(ReturnModel):
    """``ReturnModel`` with a chain of parents per class, and forgetting.

    Classes are tuples: ``("s", app)`` for the shared part, ``("o", app, turn)`` beyond it. The
    parent drops the application: ``("s",)`` and ``("o", turn)``, then ``("o",)``, then everything.
    """

    GRID = 2
    EVIDENCE = 10.0                         # chunks that must have reached an idle age before its own rate is trusted

    def __init__(self, prior_weight: float = 10.0, half_life_s: float = 3600.0, min_support: float = 20.0):
        super().__init__(prior_weight)
        self.half_life_s, self.min_support = half_life_s, min_support
        self._decayed_at: float | None = None
        self._haz: dict = {}

    @staticmethod
    def parent(cls):
        if cls is None or len(cls) == 1:
            return None
        return (cls[0],) + tuple(cls[2:])

    def advance(self, cls, frm: int, to: int) -> None:
        if to <= frm:
            return
        c = cls
        while True:
            a = self.ar[c]
            for b in range(frm + 1, to + 1):
                a[b] += 1.0
            if c is None:
                return
            c = self.parent(c)

    def returned(self, cls, b: int) -> None:
        c = cls
        while True:
            self.rt[c][b] += 1.0
            if c is None:
                return
            c = self.parent(c)

    def hazard(self, cls, b: int) -> float:
        key = (cls, b)
        h = self._haz.get(key)
        if h is None:
            if cls is None:
                h = (self.rt[None][b] + 0.5) / (self.ar[None][b] + 2.0)
                if b > 0 and self.ar[None][b] < self.EVIDENCE:
                    # An idle age nobody has reached yet says nothing. Left at the starting guess it would
                    # read as likelier, per second, than younger ages already seen to be quiet, and a
                    # chunk would gain value by growing old. Without evidence the rate does not rise with age.
                    h = min(h, self.hazard(None, b - 1) * WIDTH[b] / WIDTH[b - 1])
            else:
                h = min(0.999, (self.rt[cls][b] + self.m * self.hazard(self.parent(cls), b)) / (self.ar[cls][b] + self.m))
            self._haz[key] = h
        return h

    def effective(self, cls):
        """The class to score with: an application's own class once it has data, else its parent."""
        while cls is not None and len(cls) > 1 and isinstance(cls[1], str) and self.ar[cls][0] < self.min_support:
            cls = self.parent(cls)
        return cls

    def invalidate(self) -> None:
        self._table = {}
        self._haz = {}

    def score(self, cls, age: float) -> float:
        cls = self.effective(cls)
        t = self._table.get(cls)
        if t is None:
            g = self.GRID
            t = self._table[cls] = [self.index(cls, EDGES[b] + WIDTH[b] * i / g) for b in range(NB) for i in range(g)]
        b = bucket(age)
        i = min(self.GRID - 1, int((age - EDGES[b]) / WIDTH[b] * self.GRID)) if age >= EDGES[b] else 0
        return t[b * self.GRID + i]

    def decay(self, now: float) -> None:
        """Let old evidence fade, and drop classes that have none left."""
        if self._decayed_at is None:
            self._decayed_at = now
            return
        dt = now - self._decayed_at
        if dt < 60.0:
            return
        f = 0.5 ** (dt / self.half_life_s)
        self._decayed_at = now
        for table in (self.ar, self.rt):
            for cls in list(table):
                row = table[cls]
                for b in range(NB):
                    row[b] *= f
                if cls is not None and len(cls) > 1 and row[0] < 0.5 and table is self.ar:
                    del self.ar[cls]
                    self.rt.pop(cls, None)


class _Chunk:
    __slots__ = ("status", "cls", "app", "last", "adv", "owner", "pos", "parent", "kids", "shared", "seq")

    def __init__(self, status, cls, app, now, owner, pos):
        self.status, self.cls, self.app, self.last, self.adv = status, cls, app, now, -1
        self.owner, self.pos, self.parent, self.kids, self.shared, self.seq = owner, pos, None, 0, cls[0] == SHARED, -1


class _Sess:
    __slots__ = ("turns", "last", "app", "done", "keep", "expect_at", "expires_at")

    def __init__(self, now: float):
        self.turns, self.last, self.app, self.done, self.keep = 0, now, None, False, None
        self.expect_at = self.expires_at = None


class _Req:
    """Per-request state kept on the ReqContext, so each request is accounted once."""

    def __init__(self, sid: str, app, tc: int, first: bool):
        self.sid, self.app, self.tc, self.first = sid, app, tc, first
        self.bypos: dict = {}               # token position -> key, for every chunk the request touched
        self.pending: dict = {}             # key -> (position, was it evicted from here before)
        self.told = 0                       # how many of ``pending`` were looked at when a store was last refused
        self.finished = False


class _Stats(threading.Thread):
    """Writes the policy's counters to a file, off the scheduler thread."""

    def __init__(self, policy: "ReuseAwarePolicy", every_s: float = 30.0):
        super().__init__(daemon=True, name="fhr3-policy")
        self.policy, self.every_s = policy, every_s
        self._stop_ev = threading.Event()

    def run(self) -> None:
        while not self._stop_ev.wait(self.every_s):
            self.once()

    def once(self) -> None:
        path = self.policy.settings.stats_path
        if not path:
            return
        try:
            tmp = path + ".tmp"
            with open(tmp, "w") as f:
                json.dump(dict(self.policy.stats, written_at=time.time(), refused=self.policy.refusals.published()), f)
            os.replace(tmp, path)
        except (OSError, ValueError):
            pass


class ReuseAwarePolicy(CachePolicy):
    def __init__(self, cache_capacity: int, settings: ReuseSettings | None = None, clock=time.time,
                 model: ReuseModel | None = None, background: bool | None = None):
        super().__init__(cache_capacity)
        self.settings = settings or ReuseSettings.from_env()
        self._clock = clock
        self.model = model or ReuseModel(half_life_s=self.settings.half_life_s, min_support=self.settings.min_class_support)
        self.res: dict = {}                         # key -> _Chunk held in the tier
        self.ghost: OrderedDict = OrderedDict()     # key -> _Chunk evicted from it, oldest first
        self.evictable: set = set()
        self.sess: dict[str, _Sess] = {}
        self.track: deque = deque()                 # keys still being aged for the model (held and evicted)
        self.depth: OrderedDict = OrderedDict()     # application -> [deque of reuse depths of first requests, shared depth]
        self.heap: list = []
        self.built = -1e18
        self.cur: _Req | None = None
        self.tpc = 0                                # tokens per chunk, read off the positions vLLM gives
        self._seq = 0
        self.refusals = Refusals()                  # the chunks of refused stores, named for the collector
        self.stats = {"requests": 0, "stores_skipped": 0, "evicted": 0, "loads": 0, "evicted_then_needed": 0,
                      "released_evicted": 0, "sessions": 0, "shared_chunks": 0, "classes": 0, "applications": 0,
                      "done_marks": 0, "errors": 0, "evict_calls": 0, "evict_seconds": 0.0, "policy": "reuse",
                      "refuse_stores": int(self.settings.refuse_stores)}
        if background is None:
            background = settings is None
        self._bg = _Stats(self) if background else None
        if self._bg is not None:
            self._bg.start()

    # -- classes ---------------------------------------------------------------
    def _shared_depth(self, app) -> int:
        d = self.depth.get(app)
        return d[1] if d is not None else 0

    def _class(self, app, tc: int, pos, shared: bool):
        if shared or (pos is not None and pos <= self._shared_depth(app)):
            return (SHARED, app) if app is not None else (SHARED,)
        return (OWN, app, tc) if app is not None else (OWN, tc)

    def _observe_depth(self, app, depth: int) -> None:
        d = self.depth.get(app)
        if d is None:
            d = self.depth[app] = [deque(maxlen=self.settings.depth_window), 0]
            while len(self.depth) > self.settings.max_apps:
                self.depth.popitem(last=False)
        else:
            self.depth.move_to_end(app)
        d[0].append(depth)
        seen = sorted(x for x in d[0] if x > 0)
        d[1] = seen[len(seen) // 2] if len(seen) >= self.settings.min_depth_obs else 0

    # -- learning --------------------------------------------------------------
    def _spell_ends(self, c: _Chunk, now: float, needed: bool) -> None:
        """A chunk's idle spell is over: it was needed again, or it is forgotten."""
        b = bucket(now - c.last)
        if b > c.adv:
            self.model.advance(c.cls, c.adv, b)
            c.adv = b
        if needed:
            self.model.returned(c.cls, b)

    # -- scoring ---------------------------------------------------------------
    def _score(self, c: _Chunk, now: float) -> float:
        if not c.shared:
            s = self.sess.get(c.owner)
            if s is not None:
                if s.done or (s.keep is not None and (c.pos or 0) > s.keep):
                    return 0.0
                if s.expect_at is not None and s.expires_at is not None and now < s.expires_at:
                    remaining = s.expect_at - now
                    return HOLD + 1.0 / ((remaining if remaining >= 0 else -remaining + (s.expect_at - s.last)) + GRACE_S)
        return self.model.score(c.cls, now - c.last)

    def _push(self, key, c: _Chunk, now: float) -> None:
        self._seq += 1
        c.seq = self._seq
        heapq.heappush(self.heap, (self._score(c, now), c.last, -(c.pos or 0), self._seq, key))

    def _refresh(self, now: float) -> None:
        st, cfg = self.stats, self.settings
        self.model.decay(now)
        self.model.invalidate()
        horizon = cfg.ghost_horizon_s
        for _ in range(min(cfg.age_budget, len(self.track))):           # age chunks, a bounded number
            k = self.track.popleft()
            c = self.res.get(k) or self.ghost.get(k)
            if c is None:
                continue
            age = now - c.last
            b = bucket(age)
            if b > c.adv:
                self.model.advance(c.cls, c.adv, b)
                c.adv = b
            if c.status is None and age > horizon:                      # evicted long ago: it teaches nothing more
                self.ghost.pop(k, None)
                continue
            self.track.append(k)
        for sid in [x for x, s in self.sess.items() if now - s.last > horizon]:
            del self.sess[sid]
        self.heap = []
        shared = 0
        for k, c in self.res.items():
            shared += c.shared
            if c.kids == 0 and k in self.evictable:
                self._seq += 1
                c.seq = self._seq
                self.heap.append((self._score(c, now), c.last, -(c.pos or 0), self._seq, k))
        heapq.heapify(self.heap)
        self.built = now
        st["sessions"], st["shared_chunks"], st["classes"], st["applications"] = len(self.sess), shared, len(self.model.ar), len(self.depth)

    # -- requests --------------------------------------------------------------
    def _begin(self, ctx) -> _Req:
        r = ctx.get_state(_Req)
        if r is not None:
            self.cur = r
            return r
        now = self._clock()
        if now - self.built >= self.settings.refresh_s:
            self._refresh(now)
        sig = signals.parse(ctx.kv_transfer_params)
        sid = (sig.session if sig is not None else None) or "req:" + str(ctx.req_id)
        self.stats["requests"] += 1
        s = self.sess.get(sid)
        first = s is None
        if first:
            s = self.sess[sid] = _Sess(now)
        s.turns = sig.turn if (sig is not None and sig.turn) else s.turns + 1
        s.last = now
        if sig is not None:
            s.app = sig.app or s.app
            if sig.done is True or sig.ephemeral:
                if not s.done:
                    self.stats["done_marks"] += 1
                s.done = True
            elif s.done:
                s.done = False                                          # it came back after all
            s.keep = sig.keep_tokens
            if sig.holds and sig.expected_return_s is not None:
                exp = sig.expires_s if sig.expires_s is not None else min(
                    signals.MAX_EXPIRES_S, max(60.0, 4.0 * sig.expected_return_s))
                s.expires_at, s.expect_at = now + exp, now + sig.expected_return_s
            else:
                s.expires_at = s.expect_at = None
        r = _Req(sid, s.app, turn_class(s.turns), first or s.turns <= 1)
        ctx.set_state(r)
        self.cur = r
        return r

    def _note(self, r: _Req, keys: Iterable, ctx) -> None:
        for k in keys:
            p = ctx.get_offload_key_position(k)
            if p is not None:
                r.bypos[p] = k
                if not self.tpc or p < self.tpc:
                    self.tpc = p

    # -- CachePolicy -----------------------------------------------------------
    def get(self, key) -> ChunkStatus | None:
        c = self.res.get(key)
        return c.status if c is not None else None

    def on_store_miss(self, keys: Iterable, req_context) -> None:
        try:
            keys = list(keys)
            r = self._begin(req_context)
            self._note(r, keys, req_context)
            now = self._clock()
            for k in keys:
                g = self.ghost.get(k)
                if g is not None and k not in r.pending:
                    # This tier let the chunk go (or refused it), and here it is needed again. That is counted
                    # whether or not the chunk is stored this time: otherwise a class whose chunks are refused
                    # would never be seen to be needed, and would go on being refused.
                    self._spell_ends(g, now, needed=True)
                    self.stats["evicted_then_needed"] += 1
                    g.last, g.adv = now, -1
                    g.shared = g.shared or g.owner != r.sid
                r.pending[k] = (req_context.get_offload_key_position(k), g is not None)
        except Exception:
            self._failed("on_store_miss")

    def on_request_access(self, keys: Iterable, req_context) -> None:
        try:
            self._note(self._begin(req_context), keys, req_context)
        except Exception:
            self._failed("on_request_access")

    def touch(self, keys: Iterable, req_context) -> None:
        """vLLM up to 0.33 reports the KV chunks a request reads through this method, and its policy interface makes
        it mandatory (NVIDIA Dynamo 1.7.1's workers carry vLLM 0.33.0). vLLM 0.34 reports the same reads through
        on_request_access and has no ``touch``. The policy treats both alike, so it loads in either."""
        self.on_request_access(keys, req_context)

    def insert(self, key, chunk: ChunkStatus, req_context) -> None:
        try:
            r = self._begin(req_context)
            now = self._clock()
            pos = req_context.get_offload_key_position(key)
            if pos is not None:
                r.bypos[pos] = key
            g = self.ghost.pop(key, None)
            shared = False
            if g is not None:                                           # evicted from here, and needed again (counted in on_store_miss)
                shared = g.shared or g.owner != r.sid
            c = _Chunk(chunk, self._class(r.app, r.tc, pos, shared), r.app, now, r.sid, pos)
            self.res[key] = c
            if g is None:
                self.track.append(key)
            if pos is not None and self.tpc:
                pk = r.bypos.get(pos - self.tpc)
                p = self.res.get(pk) if pk is not None else None
                if p is not None:
                    c.parent = pk
                    p.kids += 1
            if chunk.ref_cnt == 0:
                self.evictable.add(key)
                self._push(key, c, now)
        except Exception:
            self._failed("insert")
            self.res.setdefault(key, _Chunk(chunk, (OWN, 1), None, self._clock(), "?", None))

    def _drop(self, key) -> _Chunk | None:
        c = self.res.pop(key, None)
        if c is None:
            return None
        self.evictable.discard(key)
        p = self.res.get(c.parent) if c.parent is not None else None
        if p is not None and p.kids > 0:
            p.kids -= 1
        return c

    def remove(self, key) -> None:
        self._drop(key)

    def on_request_finished(self, key_groups: Sequence[Sequence], insertion_only_keys: set, reused_keys: set,
                            req_context) -> None:
        try:
            r = self._begin(req_context)
            now = self._clock()
            self._note(r, (k for g in key_groups for k in g), req_context)
            for k in reused_keys:
                c = self.res.get(k)
                if c is None:
                    continue
                self._spell_ends(c, now, needed=True)                   # loaded from this tier: what it is kept for
                self.stats["loads"] += 1
                c.last, c.adv = now, -1
                if c.owner != r.sid and not c.shared:
                    c.shared = True
                c.cls = self._class(c.app, r.tc, c.pos, c.shared) if c.shared else c.cls
                if c.kids == 0 and k in self.evictable:
                    self._push(k, c, now)
            if r.first and not r.finished and self.tpc:
                # How deep did this conversation's first request reuse what others left? Chunks it had to
                # store again because this tier had evicted them count as reused: the text was shared.
                new = sorted(p for p, was_here in r.pending.values() if p is not None and not was_here)
                if new:
                    self._observe_depth(r.app, new[0] - self.tpc)
                elif r.bypos:
                    self._observe_depth(r.app, max(r.bypos))
            r.finished = True
        except Exception:
            self._failed("on_request_finished")

    def mark_evictable(self, key) -> None:
        c = self.res.get(key)
        if c is not None:
            self.evictable.add(key)
            if c.kids == 0:
                self._push(key, c, self._clock())

    def mark_non_evictable(self, key) -> None:
        self.evictable.discard(key)

    def clear(self) -> None:
        self.res.clear(); self.ghost.clear(); self.evictable.clear(); self.track.clear()
        self.heap = []

    def _failed(self, where: str) -> None:
        self.stats["errors"] += 1
        if self.stats["errors"] <= 5:
            _log.exception("cache policy: %s failed; the request is served without it", where)

    # -- eviction --------------------------------------------------------------
    def _incoming(self, r: _Req | None, now: float) -> float:
        """The best score among the chunks the current request is about to store."""
        if r is None:
            return float("inf")
        s = self.sess.get(r.sid)
        best = -1.0
        for pos, was_here in r.pending.values():
            cls = self._class(r.app, r.tc, pos, was_here)
            if cls[0] == OWN and s is not None and (s.done or (s.keep is not None and (pos or 0) > s.keep)):
                sc = 0.0
            else:
                sc = self.model.score(cls, 0.0)
            best = max(best, sc)
        return best if best >= 0.0 else float("inf")

    def evict(self, n: int, protected: set):
        """Choose ``n`` victims, or None when the store should be skipped.

        vLLM calls this from its scheduler, where an exception ends the engine and every request with it.
        If choosing by score fails, the oldest chunks are taken, so the tier keeps taking stores.
        """
        t0 = time.perf_counter()
        try:
            return self._evict(n, protected)
        except Exception:
            self._failed("evict")
            try:
                return self._evict_oldest(n, protected)
            except Exception:
                return None
        finally:
            self.stats["evict_calls"] += 1
            self.stats["evict_seconds"] += time.perf_counter() - t0

    def _take(self, picked: list) -> list:
        now = self._clock()
        limit = int(self.settings.ghost_factor * self.cache_capacity)
        out = []
        for k in picked:
            c = self.res.get(k)
            if c is None:
                continue
            pk = c.parent
            self._drop(k)
            out.append((k, c.status))
            if self._score(c, now) == 0.0:
                self.stats["released_evicted"] += 1
            if limit > 0:
                c.status, c.parent, c.kids = None, None, 0
                self.ghost[k] = c                                       # remembered, so that needing it again is noticed
                while len(self.ghost) > limit:
                    _old, g = self.ghost.popitem(last=False)
                    self._spell_ends(g, now, needed=False)
            else:
                self._spell_ends(c, now, needed=False)
            p = self.res.get(pk) if pk is not None else None
            if p is not None and p.kids == 0 and pk in self.evictable:  # its last dependant left: it can go next
                self._push(pk, p, now)
        self.stats["evicted"] += len(out)
        return out

    def _evict(self, n: int, protected: set):
        if n == 0:
            return []
        now = self._clock()
        if now - self.built >= self.settings.refresh_s:
            self._refresh(now)
        incoming = self._incoming(self.cur, now)
        refuse = self.settings.refuse_stores                            # off where a tier lies behind host memory
        picked: list = []
        taken: set = set()
        back: list = []
        gone: dict = {}                                                 # parent -> dependants picked in this call
        ok = True
        while len(picked) < n:
            if not self.heap:
                ok = False
                break
            entry = heapq.heappop(self.heap)
            score, _last, _negpos, seq, k = entry
            c = self.res.get(k)
            if c is None or c.seq != seq or k in taken:
                continue
            if k not in self.evictable or c.kids - gone.get(k, 0) > 0:
                continue                                                # it will be pushed again when that changes
            if k in protected or getattr(c.status, "retained", False):
                back.append(entry)
                continue
            if refuse and score > incoming:                             # rule 6: do not displace what is worth more
                back.append(entry)
                ok = False
                break
            picked.append(k); taken.add(k)
            pk = c.parent
            p = self.res.get(pk) if pk is not None else None
            if p is not None:
                gone[pk] = gone.get(pk, 0) + 1
                if p.kids - gone[pk] <= 0 and pk in self.evictable and pk not in taken:
                    self._seq += 1
                    p.seq = self._seq
                    heapq.heappush(self.heap, (self._score(p, now), p.last, -(p.pos or 0), self._seq, pk))
        for e in back:
            heapq.heappush(self.heap, e)
        if not ok or len(picked) < n:
            for k in picked:                                            # nothing was changed: make them findable again
                c = self.res[k]
                self._push(k, c, now)
            self.stats["stores_skipped"] += 1
            self._remember_refused(self.cur, now)
            self._name_refused(self.cur)
            return None
        return self._take(picked)

    def _name_refused(self, r: _Req | None) -> None:
        """Name the chunks of this refused store for the collector (policy/refusals.py), each once a request."""
        if r is None:
            return
        fresh = list(r.pending)[r.told:]
        r.told = len(r.pending)
        self.refusals.add(k for k in fresh if k not in self.res)

    def _remember_refused(self, r: _Req | None, now: float) -> None:
        """Chunks that were not stored are remembered like evicted ones, so that needing them later is noticed."""
        limit = int(self.settings.ghost_factor * self.cache_capacity)
        if r is None or limit <= 0:
            return
        for k, (pos, was_here) in r.pending.items():
            if was_here or k in self.res or k in self.ghost:
                continue
            c = _Chunk(None, self._class(r.app, r.tc, pos, False), r.app, now, r.sid, pos)
            self.ghost[k] = c
            self.track.append(k)
        while len(self.ghost) > limit:
            _old, g = self.ghost.popitem(last=False)
            self._spell_ends(g, now, needed=False)

    def _evict_oldest(self, n: int, protected: set):
        """The fall-back order: the chunks unused longest, a chain's end before what it hangs on."""
        picked: list = []
        taken: set = set()
        gone: dict = {}
        while len(picked) < n:
            best = None
            for k, c in self.res.items():
                if k in taken or k not in self.evictable or k in protected or c.kids - gone.get(k, 0) > 0:
                    continue
                cand = (c.last, -(c.pos or 0))
                if best is None or cand < best[0]:
                    best = (cand, k)
            if best is None:
                return None
            k = best[1]
            picked.append(k); taken.add(k)
            pk = self.res[k].parent
            if pk is not None:
                gone[pk] = gone.get(pk, 0) + 1
        return self._take(picked)
