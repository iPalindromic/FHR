"""ReturnAwarePolicy: a vLLM CPU-tier ``CachePolicy`` that orders eviction by session state.

Load it through vLLM's documented out-of-tree path::

    --kv-transfer-config '{"kv_connector": "OffloadingConnector", "kv_role": "kv_both",
      "kv_connector_extra_config": {"cpu_bytes_to_use": <bytes>, "offload_prompt_only": false,
        "eviction_policy": "ReturnAwarePolicy",
        "cache_policy_module_path": "fhr3.policy.vllm_return_policy"}}'

The rules:

1. Every cached chunk belongs to a session, or is a template chunk (used by two sessions).
2. A session is scored by the hits it can still earn per chunk-second (``ReturnModel``).
3. The lowest-scoring session is evicted first, deepest chunk first.
4. New chunks are not stored if they score lower than everything they would displace:
   ``evict`` returns None and vLLM skips the store, as it does today when no room is found.
5. Signals set the class or override the model. ``done`` and ``ephemeral`` release a session's
   chunks first; ``expected_return_s`` holds it, ranked by nearness of the expected return;
   ``expires_s`` releases it when it runs out; ``keep_tokens`` releases what lies beyond.
6. Template chunks are evicted last, least recently used first, and only those that requests use
   less often than the incoming session is expected to return; never one a request used in the
   last moments. One that no session has used for ``template_idle_s`` (five minutes) is released
   like the chunks of an ended session.
7. Nothing is exempt: a hold is a place in the order, not a reservation, and so is a template's.
8. Chunks held on an explicit signal may take at most a share of the tier per tenant.
9. If too few requests carry session identity, order by idle age only and skip no stores.

Signals arrive in ``ReqContext.kv_transfer_params["fhr"]`` (see ``fhr3.signals``). vLLM builds the
policy with ``cache_capacity`` only, so settings come from ``FHR3_POLICY_*`` environment variables.
"""

from __future__ import annotations

import heapq
import logging
import json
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
from ..buckets import NB, bucket, turn_class  # noqa: E402
from .refusals import Refusals  # noqa: E402
from .return_model import ReturnModel  # noqa: E402

_log = logging.getLogger(__name__)

HOLD = 1.0e6            # explicit holds rank above every learned score
GRACE_S = 5.0
FORGET_S = 4000.0       # idle sessions older than this teach nothing more


@dataclass
class PolicySettings:
    refresh_s: float = 10.0
    signal_share: float = 0.5
    min_identity_share: float = 0.5
    identity_window: int = 200
    age_budget: int = 5000                  # idle sessions aged per refresh, to bound work on the scheduler thread
    template_idle_s: float = 300.0          # a shared chunk nobody has used for this long is no longer protected
    priors_path: str = ""
    stats_path: str = ""

    @classmethod
    def from_env(cls) -> "PolicySettings":
        e = os.environ
        return cls(
            refresh_s=float(e.get("FHR3_POLICY_REFRESH_S", cls.refresh_s)),
            signal_share=min(1.0, max(0.0, float(e.get("FHR3_POLICY_SIGNAL_SHARE", cls.signal_share)))),
            min_identity_share=float(e.get("FHR3_POLICY_MIN_IDENTITY_SHARE", cls.min_identity_share)),
            template_idle_s=max(0.0, float(e.get("FHR3_POLICY_TEMPLATE_IDLE_S", cls.template_idle_s))),
            priors_path=e.get("FHR3_POLICY_PRIORS_PATH", "/run/fhr3/return_table.json"),
            stats_path=e.get("FHR3_POLICY_STATS_PATH", "/run/fhr3/policy_stats.json"),
        )


class _Sess:
    __slots__ = ("turns", "last", "cls", "adv", "keys", "ver", "tenant", "expect_at", "expires_at",
                 "held", "over", "done", "keep")

    def __init__(self, now: float):
        self.turns, self.last, self.cls, self.adv = 0, now, (1,), -1
        self.keys: list = []
        self.ver = 0
        self.tenant = None
        self.expect_at = self.expires_at = None
        self.held = self.over = self.done = False
        self.keep = None


class _Req:
    """Per-request state kept on the ReqContext, so each request is accounted once."""

    def __init__(self, sid: str):
        self.sid = sid


class _Background(threading.Thread):
    """Reads the analyzer's return table and writes policy counters, off the scheduler thread."""

    def __init__(self, policy: "ReturnAwarePolicy", every_s: float = 30.0):
        super().__init__(daemon=True, name="fhr3-policy")
        self.policy, self.every_s, self._mtime = policy, every_s, -1.0
        self._stop_ev = threading.Event()

    def run(self) -> None:
        while not self._stop_ev.wait(self.every_s):
            self.once()

    def once(self) -> None:
        s = self.policy.settings
        try:
            if s.priors_path and os.path.exists(s.priors_path):
                m = os.stat(s.priors_path).st_mtime
                if m != self._mtime:
                    with open(s.priors_path) as f:
                        doc = json.load(f)
                    if doc.get("expires_at", 0) > time.time():
                        self.policy.pending_priors = doc.get("classes")       # picked up at the next refresh
                    self._mtime = m
            if s.stats_path:
                tmp = s.stats_path + ".tmp"
                with open(tmp, "w") as f:
                    json.dump(dict(self.policy.stats, written_at=time.time(), refused=self.policy.refusals.published()), f)
                os.replace(tmp, s.stats_path)
        except (OSError, ValueError):
            pass


class ReturnAwarePolicy(CachePolicy):
    def __init__(self, cache_capacity: int, settings: PolicySettings | None = None, clock=time.time,
                 model: ReturnModel | None = None, background: bool | None = None):
        super().__init__(cache_capacity)
        self.settings = settings or PolicySettings.from_env()
        self._clock = clock
        self.model = model or ReturnModel()
        self.chunks: dict = {}
        self.evictable: set = set()
        self.owner: dict = {}                         # private key -> session
        self.pos: dict = {}                           # key -> end token position in its request
        self.tpl: OrderedDict = OrderedDict()         # template key -> time of last use, least recently used first
        self.sess: dict[str, _Sess] = {}
        self.cached: set = set()                      # sessions that own at least one cached chunk
        self.open: deque = deque()                    # sessions still being aged for the model
        self.tpl_use: dict = {}                       # template key -> [since, requests that used it, last such request]
        self.rel: set = set()                         # released keys: evicted before anything else
        self.released: deque = deque()
        self.heap: list = []
        self.built = -1e18
        self.cur: str | None = None
        self.identity: deque = deque(maxlen=self.settings.identity_window)
        self.degraded = False
        self.pending_priors: dict | None = None
        self.refusals = Refusals()                    # the chunks of refused stores, named for the collector
        self._miss: tuple = ()                        # the keys of the store being prepared
        self.stats = {"requests": 0, "stores_skipped": 0, "evicted": 0, "released_evicted": 0,
                      "returns_after_done": 0, "held_chunks": 0, "over_budget_sessions": 0,
                      "sessions": 0, "templates": 0, "templates_aged": 0, "templates_evicted": 0, "done_marks": 0,
                      "degraded": False}
        if background is None:
            background = settings is None
        self._bg = _Background(self) if background else None
        if self._bg is not None:
            self._bg.start()

    # -- scoring ---------------------------------------------------------------
    def _score(self, sid: str, now: float) -> float:
        s = self.sess[sid]
        age = now - s.last
        b = bucket(age)
        if b > s.adv:
            self.model.advance(s.cls, s.adv, b)
            s.adv = b
        if self.degraded:
            return -age                               # rule 9: oldest first, like LRU
        if s.done:
            return 0.0
        if s.held and not s.over and s.expect_at is not None and s.expires_at is not None and now < s.expires_at:
            remaining = s.expect_at - now
            if remaining >= 0:
                return HOLD + 1.0 / (remaining + GRACE_S)
            return HOLD + 1.0 / (-remaining + (s.expect_at - s.last) + GRACE_S)   # overdue: fading
        return self.model.score(s.cls, age)

    def _push(self, sid: str, now: float) -> None:
        s = self.sess[sid]
        s.ver += 1
        heapq.heappush(self.heap, (self._score(sid, now), s.ver, sid))

    def _release(self, sid: str, beyond: int | None = None) -> None:
        """Queue a session's chunks for eviction: all of them, or those past a token position."""
        s = self.sess[sid]
        keep = []
        for k in s.keys:
            if k not in self.chunks or self.owner.get(k) != sid:
                continue
            if beyond is None or (self.pos.get(k) or 0) > beyond:
                if k not in self.rel:
                    self.rel.add(k); self.released.append(k)
            else:
                keep.append(k)
        s.keys = keep
        if not keep:
            self.cached.discard(sid)

    def _refresh(self, now: float) -> None:
        st, cfg = self.stats, self.settings
        if self.pending_priors is not None:
            self.model.load_priors(self.pending_priors)
            self.pending_priors = None
        self.model.invalidate()
        if len(self.identity) >= min(50, cfg.identity_window):
            self.degraded = sum(self.identity) / len(self.identity) < cfg.min_identity_share
        for _ in range(min(cfg.age_budget, len(self.open))):        # age idle sessions, a bounded number
            sid = self.open.popleft()
            s = self.sess.get(sid)
            if s is None:
                continue
            age = now - s.last
            b = bucket(age)
            if b > s.adv:
                self.model.advance(s.cls, s.adv, b); s.adv = b
            if age > FORGET_S and b >= NB - 1:
                if not s.keys:
                    del self.sess[sid]
                continue
            self.open.append(sid)
        # A chunk two sessions used is protected as a template, but only while it stays in use.
        # Real users open conversations with the same words by chance; without this, every such
        # coincidence would hold its chunks for good, and in time they would fill the tier.
        while self.tpl:
            k = next(iter(self.tpl))
            if now - (self.tpl[k] or 0.0) < cfg.template_idle_s:
                break
            del self.tpl[k]
            self.tpl_use.pop(k, None)
            st["templates_aged"] += 1
            if k in self.chunks and k not in self.rel:
                self.rel.add(k); self.released.append(k)
        held: dict = {}
        for sid in list(self.cached):
            s = self.sess[sid]
            if s.expires_at is not None and now >= s.expires_at and not s.done:
                s.done, s.held = True, False                        # the hold ran out: release
                self._release(sid)
                continue
            s.over = False
            if s.held:
                held.setdefault(s.tenant, []).append(sid)
        budget = cfg.signal_share * self.cache_capacity
        st["held_chunks"] = st["over_budget_sessions"] = 0
        for sids in held.values():                                  # rule 8, per tenant
            total = sum(len(self.sess[x].keys) for x in sids)
            st["held_chunks"] += total
            if total <= budget:
                continue
            far = sorted(sids, key=lambda x: self.sess[x].expect_at or float("inf"), reverse=True)
            for x in far:                                           # farthest expected return yields first
                if total <= budget:
                    break
                self.sess[x].over = True
                total -= len(self.sess[x].keys)
                st["over_budget_sessions"] += 1
        self.heap = []
        for sid in self.cached:
            s = self.sess[sid]
            s.ver += 1
            self.heap.append((self._score(sid, now), s.ver, sid))
        heapq.heapify(self.heap)
        self.built = now
        st["sessions"], st["templates"], st["degraded"] = len(self.sess), len(self.tpl), self.degraded

    # -- requests --------------------------------------------------------------
    def _begin(self, ctx, keys: Iterable = (), bare: bool = False) -> str:
        r = ctx.get_state(_Req)
        if r is not None:
            # evict() is told nothing about the request it makes room for: it is the request whose
            # call came last. Set only on a request's first call, a request that began before
            # another and stored after it would be compared with the other's score.
            self.cur = r.sid
            return r.sid
        now = self._clock()
        if now - self.built >= self.settings.refresh_s:
            self._refresh(now)
        sig = signals.parse(ctx.kv_transfer_params)
        sid = sig.session if sig is not None else None
        self.identity.append(sid is not None)
        self.stats["requests"] += 1
        if sid is None:                                             # infer from the chunks it reuses
            for k in keys:
                o = self.owner.get(k)
                if o is not None and k in self.chunks:
                    sid = o
                    break
        if sid is None:
            sid = "req:" + ctx.req_id
        s = self.sess.get(sid)
        # A request with no chunk of its own that says "done" is the client library's close: word
        # that a session has ended, not the session coming back. Counted as a return, it would
        # teach the model that every session returns within seconds of its last turn.
        mark = bare and s is not None and sig is not None and sig.done is True
        if s is None:
            s = self.sess[sid] = _Sess(now)
            self.open.append(sid)
        elif mark:
            b = bucket(now - s.last)
            if b > s.adv:                                           # idle until now, and it did not return
                self.model.advance(s.cls, s.adv, b)
                s.adv = b
        else:
            b = bucket(now - s.last)
            self.model.advance(s.cls, s.adv, b)
            self.model.returned(s.cls, b)
            if s.done:
                self.stats["returns_after_done"] += 1
                s.done = False
        if not mark:
            s.turns = (sig.turn if sig is not None and sig.turn else s.turns + 1)
            s.last, s.adv = now, -1
        tc = turn_class(s.turns)
        if sig is None:
            s.cls = (tc,)
        else:
            s.tenant = sig.tenant or s.tenant
            if sig.done is True or sig.ephemeral:
                s.cls, s.done = ("done",), True
                self.stats["done_marks"] += 1
            elif sig.done is False:
                s.cls = ("live", tc)
            else:
                s.cls = (tc,)
            # An expected return is an explicit hold. An expiry alone is only a release deadline
            # (the adapter adds one by default from the application's profile): the session keeps
            # its learned score until then and is released after.
            s.held = sig.holds and sig.expected_return_s is not None
            if sig.holds:
                exp = sig.expires_s if sig.expires_s is not None else min(
                    signals.MAX_EXPIRES_S, max(60.0, 4.0 * sig.expected_return_s))
                s.expires_at = now + exp
                s.expect_at = now + sig.expected_return_s if sig.expected_return_s is not None else None
            else:
                s.expires_at = s.expect_at = None
            s.keep = sig.keep_tokens
        if s.done:
            self._release(sid)
        elif s.keep is not None:
            self._release(sid, beyond=s.keep)
        self._push(sid, now)
        ctx.set_state(_Req(sid))
        self.cur = sid
        return sid

    def _tpl_rate(self, k, now: float) -> float:
        """How often a template chunk is used: requests a second since it became one. A session's
        score is in the same unit (hits its chunks can still earn per chunk-second), so the two
        can be compared (rule 7)."""
        use = self.tpl_use.get(k)
        if use is None:
            return float("inf")
        return use[1] / (now - use[0] + GRACE_S)

    def _touch(self, keys: Iterable, sid: str, req=None) -> None:
        s = self.sess[sid]
        resort = False
        now = self._clock()
        for k in keys:
            if k not in self.chunks:
                continue
            if k in self.tpl:
                self.tpl[k] = now
                self.tpl.move_to_end(k)
                use = self.tpl_use.get(k)
                if use is not None and (req is None or use[2] is not req):   # one request counts once
                    use[1] += 1; use[2] = req
                continue
            o = self.owner.get(k)
            if o is not None and o != sid:                          # a second session used it
                del self.owner[k]
                self.rel.discard(k)
                self.tpl[k] = now
                self.tpl_use[k] = [now, 2, req]
            elif o is None and k in self.rel:                       # an aged template is in use again
                self.rel.discard(k)
                self.tpl[k] = now
                self.tpl_use[k] = [now, 2, req]
            elif o == sid and k in self.rel and not s.done:         # came back for what was released
                self.rel.discard(k)
                s.keys.append(k); self.cached.add(sid); resort = True
        if resort:
            s.keys.sort(key=lambda k: self.pos.get(k) or 0)

    # -- CachePolicy -----------------------------------------------------------
    def get(self, key) -> ChunkStatus | None:
        return self.chunks.get(key)

    def insert(self, key, chunk: ChunkStatus, req_context) -> None:
        sid = self._begin(req_context)
        s = self.sess[sid]
        self.chunks[key] = chunk
        p = req_context.get_offload_key_position(key)
        self.pos[key] = p
        self.owner[key] = sid
        if s.done or (s.keep is not None and (p or 0) > s.keep):
            self.rel.add(key); self.released.append(key)            # stored only because room was free
        else:
            s.keys.append(key)
            self.cached.add(sid)
        if chunk.ref_cnt == 0:
            self.evictable.add(key)

    def remove(self, key) -> None:
        self.chunks.pop(key, None)
        self.evictable.discard(key)
        self.owner.pop(key, None); self.pos.pop(key, None)
        self.tpl.pop(key, None); self.tpl_use.pop(key, None); self.rel.discard(key)

    def on_store_miss(self, keys: Iterable, req_context) -> None:
        self._miss = tuple(keys)                      # vLLM asks for room for these next (evict)
        self._begin(req_context)

    def on_request_access(self, keys: Iterable, req_context) -> None:
        keys = list(keys)
        sid = self._begin(req_context, keys)
        self._touch(keys, sid, req_context.get_state(_Req))

    def on_request_finished(self, key_groups: Sequence[Sequence], insertion_only_keys: set, reused_keys: set,
                            req_context) -> None:
        keys = [k for g in key_groups for k in g]
        sid = self._begin(req_context, keys, bare=not keys and not reused_keys)
        self._touch(reused_keys, sid, req_context.get_state(_Req))

    def mark_evictable(self, key) -> None:
        if key in self.chunks:
            self.evictable.add(key)

    def mark_non_evictable(self, key) -> None:
        self.evictable.discard(key)

    def clear(self) -> None:
        self.chunks.clear(); self.evictable.clear(); self.owner.clear(); self.pos.clear()
        self.tpl.clear(); self.tpl_use.clear(); self.rel.clear(); self.released.clear(); self.cached.clear()
        for s in self.sess.values():
            s.keys = []
        self.heap = []

    def _ok(self, k, protected: set) -> bool:
        return k in self.chunks and k in self.evictable and k not in protected

    def evict(self, n: int, protected: set):
        """Choose ``n`` victims, or None when the store should be skipped.

        vLLM calls this from its scheduler, where an exception ends the engine and every request
        with it. Whatever goes wrong in here, the answer is "no victims": vLLM then skips that
        store and carries on.
        """
        try:
            return self._evict(n, protected)
        except Exception:
            self.stats["errors"] = self.stats.get("errors", 0) + 1
            if self.stats["errors"] <= 5:
                _log.exception("cache policy: choosing victims failed; this store is skipped")
            return None

    def _evict(self, n: int, protected: set):
        if n == 0:
            return []
        now = self._clock()
        if now - self.built >= self.settings.refresh_s:
            self._refresh(now)
        picked: list = []                                           # (key, session or None)
        taken: set = set()
        # 1. Released chunks go first. Nothing is changed until enough victims are found.
        #    A chunk can be in the queue twice: its session was marked done, came back (requests of
        #    one session overtake each other under load), and was marked done again. Taking it
        #    twice would raise inside vLLM's scheduler, so every victim is taken once, and only
        #    if the chunk is still here.
        for k in self.released:
            if len(picked) == n:
                break
            if k in taken or k not in self.rel or k not in self.chunks:
                continue
            if self._ok(k, protected) and not getattr(self.chunks[k], "retained", False):
                picked.append((k, self.owner.get(k))); taken.add(k)
        # 2. Then the deepest chunks of the lowest-scoring sessions, unless the incoming chunks
        #    score lower still (rule 4).
        cur = self.cur
        compare = not self.degraded and cur in self.sess
        incoming = self._score(cur, now) if compare else float("inf")
        popped, seen = [], set()
        while self.heap and len(picked) < n:
            entry = heapq.heappop(self.heap)
            score, ver, sid = entry
            s = self.sess.get(sid)
            if s is None or ver != s.ver:
                continue
            popped.append(entry)
            if sid in seen:
                continue
            seen.add(sid)
            if compare and (sid == cur or score > incoming):
                break
            for k in reversed(s.keys):
                if len(picked) == n:
                    break
                if k in taken or k not in self.chunks or self.owner.get(k) != sid or not self._ok(k, protected):
                    continue
                if getattr(self.chunks[k], "retained", False):
                    continue                                        # vLLM lease: prefer other victims
                picked.append((k, sid)); taken.add(k)
        for e in popped:
            heapq.heappush(self.heap, e)
        # 3. Template chunks last, least recently used first. While a comparison applies (rule 4), a
        #    template is a victim only if requests use it less often than the incoming session is
        #    expected to come back, and never if a request used it a moment ago. Without this rule
        #    a template in use would be no victim at all and the store would be skipped: a tier
        #    holding mostly templates would take no conversations' chunks until the templates aged out.
        if len(picked) < n:
            limit = float("inf")
            if compare:                                             # a hold outranks sessions, not templates
                c = self.sess[cur]
                limit = min(incoming, self.model.score(c.cls, now - c.last))
            for k in self.tpl:
                if len(picked) == n:
                    break
                if k in taken or k not in self.chunks or not self._ok(k, protected):
                    continue
                if compare and (now - (self.tpl[k] or 0.0) < GRACE_S or self._tpl_rate(k, now) > limit):
                    continue
                picked.append((k, None)); taken.add(k)
        if len(picked) < n:
            self.stats["stores_skipped"] += 1
            self.refusals.add(k for k in self._miss if k not in self.chunks)
            self._miss = ()
            return None
        out = []
        touched = set()
        for k, sid in picked:
            out.append((k, self.chunks.pop(k)))
            self.evictable.discard(k); self.pos.pop(k, None)
            if k in self.rel:
                self.rel.discard(k); self.stats["released_evicted"] += 1
            if k in self.tpl:
                del self.tpl[k]
                self.tpl_use.pop(k, None)
                self.stats["templates_evicted"] += 1
            else:
                self.owner.pop(k, None)
                if sid is not None:
                    touched.add(sid)
        while self.released and self.released[0] not in self.rel:
            self.released.popleft()
        for sid in touched:
            s = self.sess.get(sid)
            if s is not None:
                s.keys = [k for k in s.keys if k in self.chunks and self.owner.get(k) == sid]
                if not s.keys:
                    self.cached.discard(sid)
        self.stats["evicted"] += len(out)
        return out
