"""A first model of SGLang's cache tiers (radix tree with HiCache), for the replay.

**Not validated against live SGLang.** It follows SGLang's documented behaviour and its source
at commit ``69de3ef``; the configurator marks every result from it as unvalidated until a canary
confirms the prediction.

What it models, per replica:

* a radix tree over chunks (pages). Device (L1) eviction takes device leaves only, so a chain
  is trimmed from its tail; host (L2) eviction takes leaves that are no longer on the device;
* the three write policies. ``write_through`` copies a page to the host when it is first stored,
  ``write_through_selective`` on its second use while it is still on the device, ``write_back``
  only when the device evicts it. A host copy of a page that is still on the device cannot be
  evicted, so host copies of device pages use host capacity;
* storage (L3) behind the host: a page reaches it when it gets a host copy; a request prefetches
  from it only if the hit is at least ``prefetch_threshold_tokens`` long;
* the session radix cache: pages on the path of an open session are evicted after all others,
  and a session is closed by a ``done`` signal or when its ``expires_s`` runs out.

Eviction order within a tier is least recently used.

A request's effect on the tiers is settled when it arrives. What a router can see of a pod's
running requests (``fhr3.sim.routers.PodLoad``) is kept for as long as the request runs, so the
router models work with SGLang pods too; pages are not held against eviction while a request
runs, and an answer takes no room.
"""

from __future__ import annotations

import heapq
from collections import OrderedDict, deque

from .routers import PodLoad
from .trace import Request, run_times

WRITE_POLICIES = ("write_through", "write_through_selective", "write_back")


class _Node:
    __slots__ = ("parent", "dev", "host", "last", "hits", "refs", "kids", "dev_kids")

    def __init__(self, parent):
        self.parent = parent
        self.dev = self.host = False
        self.last = 0.0
        self.hits = 0
        self.refs = 0
        self.kids = 0           # children that exist in the tree (device or host)
        self.dev_kids = 0       # children that are on the device


class _Flight:
    """One request while it runs: only what the routers' view of the pod needs."""

    __slots__ = ("req", "fresh", "first_at", "end_at")

    def __init__(self, req: Request, fresh: int, first_at: float, end_at: float):
        self.req, self.fresh, self.first_at, self.end_at = req, fresh, first_at, end_at


class SglangReplica(PodLoad):
    def __init__(self, name: str, cfg, env, storage: OrderedDict | None, result_factory):
        super().__init__()
        self.name, self.cfg, self.env = name, cfg, env
        self.policy = cfg.write_policy or ("write_through_selective" if cfg.admission_threshold >= 2 else "write_through")
        if self.policy not in WRITE_POLICIES:
            raise ValueError(f"write_policy must be one of {WRITE_POLICIES}")
        self.threshold = 1 if self.policy == "write_through" else 2
        self.nodes: dict = {}
        self.dev_used = self.host_used = 0
        self.dev_heap: list = []
        self.host_heap: list = []
        self.storage = storage
        self.seen: set = set()
        self.requests = 0
        self.res = result_factory(name)
        self.stores_skipped = 0
        self.sess_path: dict = {}
        self.sess_exp: dict = {}
        self._load: deque = deque()
        self._load_sum = 0
        self._seq = 0

    # -- routing support (same interface as the vLLM replica) --------------------
    def add_load(self, ts: float, chunks: int) -> None:
        self._load.append((ts, chunks)); self._load_sum += chunks

    def recent_load(self, now: float) -> int:
        while self._load and self._load[0][0] < now - 2.0:
            self._load_sum -= self._load.popleft()[1]
        return self._load_sum

    def cached_prefix(self, chain: list) -> int:
        n = 0
        for c in chain:
            node = self.nodes.get(c)
            if node is None or not (node.dev or node.host):
                break
            n += 1
        return n

    def gpu_prefix(self, chain: list) -> int:
        """Leading pages of ``chain`` that are on the device."""
        n = 0
        for c in chain:
            node = self.nodes.get(c)
            if node is None or not node.dev:
                break
            n += 1
        return n

    def lower_prefix(self, chain: list, start: int) -> tuple[int, int]:
        """After the first ``start`` pages of ``chain``: how many of the following ones this pod holds in host memory
        only, as far as they go without a gap; SGLang has no storage tier here, so the second figure is 0. What a
        router that is told about host memory sees (NVIDIA Dynamo with SGLang's hierarchical cache and KV events)."""
        host = 0
        for c in chain[start:]:
            node = self.nodes.get(c)
            if node is None or not (node.dev or node.host):
                break
            host += 0 if node.dev else 1
        return host, 0

    # -- eviction ----------------------------------------------------------------
    def _key(self, node: _Node) -> tuple:
        return (node.refs > 0, node.refs, node.last)

    def _push_dev(self, c, node: _Node) -> None:
        if node.dev and node.dev_kids == 0:
            self._seq += 1
            heapq.heappush(self.dev_heap, (self._key(node), self._seq, c))

    def _push_host(self, c, node: _Node) -> None:
        if node.host and not node.dev and node.kids == 0:
            self._seq += 1
            heapq.heappush(self.host_heap, (self._key(node), self._seq, c))

    def _delete(self, c, node: _Node) -> None:
        del self.nodes[c]
        p = self.nodes.get(node.parent) if node.parent is not None else None
        if p is not None:
            p.kids -= 1
            self._push_host(node.parent, p)

    def _evict_host(self) -> bool:
        while self.host_heap:
            key, _, c = heapq.heappop(self.host_heap)
            node = self.nodes.get(c)
            if node is None or not node.host or node.dev or node.kids or self._key(node) != key:
                continue
            node.host = False
            self.host_used -= 1
            self._delete(c, node)
            return True
        return False

    def _backup(self, c, node: _Node) -> bool:
        """Give the page a host copy, and write it to storage if there is any."""
        if self.cfg.host_chunks <= 0:
            return False
        if self.host_used >= self.cfg.host_chunks and not self._evict_host():
            return False
        node.host = True
        self.host_used += 1
        if self.storage is not None:
            if c in self.storage:
                self.storage.move_to_end(c)
            else:
                self.storage[c] = None
                self._writes += 1
                while len(self.storage) > self.cfg.storage_chunks:
                    self.storage.popitem(last=False)
        return True

    def _evict_dev(self, lock: set) -> bool:
        skipped = []
        done = False
        while self.dev_heap:
            entry = heapq.heappop(self.dev_heap)
            key, _, c = entry
            node = self.nodes.get(c)
            if node is None or not node.dev or node.dev_kids or self._key(node) != key:
                continue
            if c in lock:
                skipped.append(entry)
                continue
            node.dev = False
            self.dev_used -= 1
            p = self.nodes.get(node.parent) if node.parent is not None else None
            if p is not None:
                p.dev_kids -= 1
                self._push_dev(node.parent, p)
            if not node.host and self.policy == "write_back":
                self._backup(c, node)
            if node.host:
                self._push_host(c, node)                 # now host-only
            elif node.kids == 0:
                self._delete(c, node)
            done = True
            break
        for e in skipped:
            heapq.heappush(self.dev_heap, e)
        return done

    # -- sessions ----------------------------------------------------------------
    def _unref(self, sid: str) -> None:
        for c in self.sess_path.pop(sid, ()):
            node = self.nodes.get(c)
            if node is not None and node.refs > 0:
                node.refs -= 1
                self._push_dev(c, node); self._push_host(c, node)
        self.sess_exp.pop(sid, None)

    def _session(self, req: Request, cached: list) -> None:
        sig = req.signal
        now = req.ts
        for sid in [s for s, t in self.sess_exp.items() if t <= now]:
            self._unref(sid)                             # the adapter closes a session at its expiry
        sid = req.session
        if sid is None or (sig is not None and sig.ephemeral):
            return
        self._unref(sid)
        if sig is not None and sig.done is True:
            return                                       # the adapter called /close_session
        for c in cached:
            node = self.nodes[c]
            node.refs += 1
            # The eviction queues hold each page under its old reference count, and an entry
            # whose key no longer matches is skipped: queue it again under the new one, or an
            # open session's pages could never be evicted at all, only "last".
            self._push_dev(c, node); self._push_host(c, node)
        self.sess_path[sid] = cached
        if sig is not None and sig.expires_s is not None:
            self.sess_exp[sid] = now + sig.expires_s

    # -- one request ---------------------------------------------------------------
    def arrive(self, i: int, req: Request, total) -> _Flight:
        fresh = len(req.chain) - self.gpu_prefix(req.chain)
        before = self.res.prompt_ms
        self.serve(i, req, total)
        self.began(req.chain, fresh)
        ttft, dur = run_times(req, self.res.prompt_ms - before, self.cfg.output_ms_per_token)
        return _Flight(req, fresh, req.ts + ttft, req.ts + dur)

    def first_token(self, f: _Flight) -> None:
        self.prefilled(f.fresh)

    def finish(self, f: _Flight) -> None:
        self.ended(f.req.chain)

    def serve(self, i: int, req: Request, total) -> None:
        cfg, tpc, chain, n = self.cfg, self.cfg.tokens_per_chunk, req.chain, len(req.chain)
        self.requests += 1
        self._writes = 0
        d = 0
        while d < n and (node := self.nodes.get(chain[d])) is not None and node.dev:
            d += 1
        h = d
        while h < n and (node := self.nodes.get(chain[h])) is not None and node.host:
            h += 1
        s = h
        if self.storage is not None:
            while s < n and chain[s] in self.storage:
                s += 1
            if (s - h) * tpc < cfg.prefetch_threshold_tokens:
                s = h                                    # too short a hit to be worth a prefetch
            for c in chain[h:s]:
                self.storage.move_to_end(c)
        recomputed = sum(1 for c in chain[s:] if c in self.seen) * tpc
        lock = set(chain)
        cached = list(chain[:d])
        for idx in range(d, n):                          # bring the rest onto the device, in order
            c = chain[idx]
            if self.dev_used >= cfg.gpu_chunks and not self._evict_dev(lock):
                self.stores_skipped += 1
                break                                    # no room: the tail is computed but not kept
            node = self.nodes.get(c)
            if node is None:
                parent = chain[idx - 1] if idx else None
                node = self.nodes[c] = _Node(parent)
                if parent is not None:
                    self.nodes[parent].kids += 1
            node.dev = True
            self.dev_used += 1
            if node.parent is not None:
                self.nodes[node.parent].dev_kids += 1
            if h <= idx < s and not node.host:
                self._backup(c, node)                    # a prefetch lands in host memory first
            cached.append(c)
        for c in cached:                                 # the request used these pages
            node = self.nodes[c]
            node.last = req.ts
            if self.policy != "write_back":
                node.hits += 1
                if not node.host and node.hits >= self.threshold:
                    self._backup(c, node)
        if cached:
            self._push_dev(cached[-1], self.nodes[cached[-1]])
        if cfg.session_cache and cfg.signals != "none":
            self._session(req, cached)
        self.seen.update(chain)
        ms = ((n - s) * cfg.gpu_compute_ms_per_chunk + (h - d) * cfg.host_load_ms_per_chunk
              + (s - h) * cfg.storage_fetch_ms_per_chunk)
        for res in (total, self.res):
            res.prompt_ms += ms
            res.recorded_cached_tokens += req.cached_tokens or 0
            res.requests += 1
            res.prompt_tokens += n * tpc
            res.gpu_hit_tokens += d * tpc
            res.host_hit_tokens += (h - d) * tpc
            res.storage_hit_tokens += (s - h) * tpc
            res.computed_tokens += (n - s) * tpc
            res.recomputed_tokens += recomputed
            res.storage_writes += self._writes
