"""The tier model and the replay loop.

One replica is modelled as:

* a GPU prefix cache: LRU over chunks, freed tail-first, as vLLM's free-block queue does. A
  request holds its chunks while it runs (they cannot be evicted). The chunks it computes can be
  reused by others from the moment it is scheduled, as in vLLM, which enters a chunk in its table
  when it gives it room. Its answer takes room chunk by chunk as it is generated, and when the
  request ends the answer's chunks are the first of its chunks to be evicted;
* a host tier: a policy from the registry (``fhr3.sim.policies``: vLLM's own LRU or ARC code,
  FHR's policies), driven the way vLLM's CPU offload manager drives a policy: lookups and loads
  for the chunks after the GPU hit, then the request's prompt offered to the store, with the
  admission threshold's offer tracker, eviction, insert and completion, and the request reported
  to the policy when it ends;
* an optional storage tier behind the host tier: per replica or shared by the fleet, bounded,
  least recently used first. A storage hit is promoted through the host tier.

A fleet is several replicas behind a router (``fhr3.sim.routers``). A trace row that names the
pod which served it is placed there instead ("replay as routed"). Everything a policy sees comes
from the past.

**What a request offers to host memory.** vLLM's scheduler offers the request's whole prompt at
its first step, not only the chunks it had to compute: a chunk the request found in GPU memory
and that host memory also holds counts as used by the request, and one host memory no longer
holds is stored again. For vLLM's LRU order and the admission threshold it makes little
difference whether the whole prompt or only the computed chunks are offered. For ARC it does:
ARC keeps a chunk longer once a second request has used it, and with the computed chunks only
it never learns of the uses GPU memory served, so it behaves like LRU. ``host_offer="computed"``
offers the computed chunks only, to show the difference.

**Time.** A trace that carries each request's time to first token and duration is replayed with
requests overlapping as they did. Without them, ``gpu_compute_ms_per_chunk``,
``host_load_ms_per_chunk``, ``storage_fetch_ms_per_chunk`` and ``output_ms_per_token`` estimate
them; left at zero (the default) requests are processed one at a time. The same three
per-chunk times give ``SimResult.prompt_ms``, an estimate of the prompt-processing time: a
storage hit is then no longer free.

Not modelled: a request waiting for GPU room, for a queue in the pod or for another request's
copy to host memory; a prompt computed over several scheduler steps; an answer's chunks being
reused by the conversation's next turn (unless the trace's chains hold them); a request that
would not fit in GPU memory beside the running ones (it is given the room).
"""

from __future__ import annotations

import heapq
import random
from collections import OrderedDict, deque
from dataclasses import asdict, dataclass, field
from typing import Iterable

from .._compat import ensure_vllm

ensure_vllm()

from vllm.v1.kv_offload.base import ReqContext, make_offload_key  # noqa: E402
from vllm.v1.kv_offload.cpu.policies.base import ChunkStatus  # noqa: E402

from .. import signals  # noqa: E402
from .policies import BOUND, make_policy, policy_names  # noqa: E402
from .routers import AFFINITIES, PodLoad, make_router, router_names  # noqa: E402
from .trace import Request, run_times  # noqa: E402

ROUTINGS = router_names()
HOST_POLICIES = policy_names()
HOST_OFFERS = ("prompt", "computed")
LOAD_WINDOW_S = 2.0


@dataclass
class SimConfig:
    gpu_chunks: int
    host_chunks: int
    tokens_per_chunk: int = 64
    host_policy: str = "lru"              # a name from fhr3.sim.policies: lru, arc, return, reuse, bound
    admission_threshold: int = 0          # 0 or 1: store everything. 2: store on the second request that offers the chunk
    max_tracker_size: int = 64_000
    storage_chunks: int = 0               # per replica; the fleet's total when shared; one node's total with storage_group
    storage_shared: bool = False
    # A fleet on several nodes (FHR 3.2, in trial): with storage_shared, the replicas are taken in groups of this many (a node)
    # and each group shares one store of storage_chunks; a replica cannot read another node's store. 0: one store for the fleet.
    storage_group: int = 0
    # routing "dynamo-kv" with a disk weight: which replicas the router credits with a chunk that lies in a shared store.
    # "store": every replica that can read the store (what a router told about a shared store would do).
    # "writer": only the replica that wrote it (NVIDIA Dynamo 1.7.1 with vLLM's file tier: a disk block counts for the
    # worker that published it).
    router_disk_sees: str = "store"
    storage_write: str = "all"            # "all" | "second" (second computation anywhere in the fleet)
    # What leaves a full storage tier first. "used": the chunk unused longest. "written": the chunk written longest ago,
    # however often it was read since. That is what FHR's store manager does on a volume that keeps no access times
    # (most do not: noatime or relatime), where a file's modification time is all it has (fhr3.storemgr).
    storage_order: str = "used"
    # "read" (FHR 3.2, in trial): as "used", but a chunk that no request has needed since it was written counts as idle
    # ``storage_unread_weight`` times longer than it is. Most chunks written are never read back, so they go first; a
    # chunk that has been read back once is kept longer. With a weight of 1 this is "used" exactly.
    storage_unread_weight: float = 2.0
    second_window_s: float = 3600.0
    replicas: int = 1
    routing: str = "roundrobin"           # a name from fhr3.sim.routers
    ranks: int = 1                        # engine cores per replica (vLLM data parallel), each with its own caches
    affinity_chunks: int = 2              # chunks hashed by prefix routing
    signals: str = "none"                 # "none" | "identity" (session and turn) | "full"
    refresh_s: float = 5.0                # how often fleet-level knowledge reaches the replicas
    policy_refresh_s: float = 10.0
    seed: int = 5
    name: str = ""
    engine: str = "vllm"                  # which tier model: "vllm" (validated) or "sglang" (not yet)
    write_policy: str | None = None       # SGLang only; default follows admission_threshold
    prefetch_threshold_tokens: int = 256  # SGLang only: shortest storage hit worth a prefetch
    session_cache: bool = False           # SGLang only: --enable-session-radix-cache
    host_offer: str = "prompt"            # vLLM: what a request offers to host memory: its whole "prompt", or the "computed" chunks only
    replay_as_routed: bool = True         # a trace row that names its pod is placed there, not by the router model
    gpu_compute_ms_per_chunk: float = 0.0     # time per chunk computed on the GPU ...
    host_load_ms_per_chunk: float = 0.0       # ... loaded from host memory ...
    storage_fetch_ms_per_chunk: float = 0.0   # ... fetched from storage. 0: not estimated
    output_ms_per_token: float = 0.0      # time per token of the answer, for traces without durations
    prefix_min_match_chars: int = 0       # routing "prefixaware": the vLLM router's --prefix-min-match-length
    chars_per_token: float = 4.0          # routing "prefixaware": for traces without the router's own pieces
    prefill_load_scale: float = 1.0       # routing "dynamo-kv": --router-prefill-load-scale
    overlap_credit: float = 1.0           # routing "dynamo-kv": --router-kv-overlap-score-credit
    overlap_credit_decay: float = 0.0     # routing "dynamo-kv": --router-kv-overlap-score-credit-decay (0: off, as shipped)
    router_affinity: str = "none"         # routing "dynamo-kv": "none" | "session" | "hinted" (FHR's routing key)
    # routing "dynamo-kv": what a chunk in a worker's host memory, and in its storage tier, counts against one in GPU
    # memory (--router-host-cache-hit-weight, --router-disk-cache-hit-weight). 0 and 0: the router sees GPU memory only.
    router_host_hit_weight: float = 0.0
    router_disk_hit_weight: float = 0.0
    # FHR 3.1's policy refuses a store that would evict chunks worth more (its rule 6). None: as a deployment is to be set,
    # which is on where host memory is the last tier and off where a storage tier lies behind it (FHR3_POLICY_REFUSE_STORES).
    policy_refuses_stores: bool | None = None
    kv_dtype: str = ""                    # "" as deployed | "fp8": vLLM's 8-bit KV cache. Not simulated: it only says that the
                                          # row's chunk counts stand for half the bytes each (fhr3.sim.matrix)

    def __post_init__(self) -> None:
        if self.routing not in router_names():
            raise ValueError(f"routing must be one of {router_names()}")
        if self.host_policy not in policy_names():
            raise ValueError(f"host_policy must be one of {policy_names()}")
        if self.storage_write not in ("all", "second"):
            raise ValueError("storage_write must be 'all' or 'second'")
        if self.signals not in ("none", "identity", "full"):
            raise ValueError("signals must be 'none', 'identity' or 'full'")
        if self.engine not in ("vllm", "sglang"):
            raise ValueError("engine must be 'vllm' or 'sglang'")
        if self.ranks < 1 or self.replicas < 1:
            raise ValueError("replicas and ranks must be at least 1")
        if self.engine == "sglang" and self.host_policy in ("return", "reuse"):
            raise ValueError("the return-aware policy is a vLLM plug-in; on SGLang use session_cache")
        if self.host_offer not in HOST_OFFERS:
            raise ValueError(f"host_offer must be one of {HOST_OFFERS}")
        if self.router_disk_sees not in ("store", "writer"):
            raise ValueError("router_disk_sees must be 'store' or 'writer'")
        if self.storage_order not in ("used", "written", "read"):
            raise ValueError("storage_order must be 'used', 'written' or 'read'")
        if self.kv_dtype not in ("", "fp8"):
            raise ValueError("kv_dtype must be '' (as deployed) or 'fp8'")
        if self.router_affinity not in AFFINITIES:
            raise ValueError(f"router_affinity must be one of {AFFINITIES}")
        if min(self.gpu_compute_ms_per_chunk, self.host_load_ms_per_chunk, self.storage_fetch_ms_per_chunk,
               self.output_ms_per_token, self.chars_per_token, self.prefix_min_match_chars) < 0:
            raise ValueError("times, chars_per_token and prefix_min_match_chars cannot be negative")


class _ReadAwareStore(OrderedDict):
    """A storage tier for ``storage_order = "read"``: every chunk, least recently used first, with the time it was last
    used; and beside it, in the same order, the chunks no request has needed since they were written.

    What is deleted when the tier is full: the chunk unused longest, unless a never-read chunk has been idle for at least
    that long divided by ``weight`` (then that one goes). A chunk written by a request that is not the first of its
    conversation (``multi_write``) starts as read: its conversation has already come back once.
    """

    def __init__(self, weight: float, now) -> None:
        super().__init__()
        self.unread: OrderedDict = OrderedDict()
        self.weight, self.now, self.multi_write = max(1.0, weight), now, False

    def __setitem__(self, key, value) -> None:
        new = key not in self
        OrderedDict.__setitem__(self, key, self.now())
        if new and not self.multi_write:
            self.unread[key] = None

    def move_to_end(self, key, last: bool = True) -> None:
        OrderedDict.move_to_end(self, key, last)
        OrderedDict.__setitem__(self, key, self.now())
        self.unread.pop(key, None)

    def popitem(self, last: bool = False):
        now = self.now()
        victim = oldest = next(iter(self))
        if self.unread and oldest not in self.unread:
            u = next(iter(self.unread))
            if (now - self[u]) * self.weight >= now - self[oldest]:
                victim = u
        self.unread.pop(victim, None)
        return victim, OrderedDict.pop(self, victim)


@dataclass
class SimResult:
    name: str = ""
    requests: int = 0
    prompt_tokens: int = 0
    gpu_hit_tokens: int = 0
    host_hit_tokens: int = 0
    storage_hit_tokens: int = 0
    computed_tokens: int = 0
    recomputed_tokens: int = 0            # computed again on a replica that had computed them before
    stores_skipped: int = 0
    storage_writes: int = 0               # chunks
    room_hit_tokens: int = 0              # host_policy "bound" only: served from the pod's one room of GPU and host memory
    prompt_ms: float = 0.0                # estimated prompt-processing time, from the per-chunk times (0 if none are set)
    recorded_cached_tokens: int = 0       # what the trace says the engine served from cache, where it says so
    per_replica: list = field(default_factory=list)
    placement: list = field(default_factory=list)     # per request, the index of the pod it was sent to
    pod_names: list = field(default_factory=list)     # replay as routed: the trace's name for each pod index

    @property
    def cached_tokens(self) -> int:
        return self.gpu_hit_tokens + self.host_hit_tokens + self.storage_hit_tokens + self.room_hit_tokens

    @property
    def cached_share(self) -> float:
        return self.cached_tokens / self.prompt_tokens if self.prompt_tokens else 0.0

    def as_dict(self) -> dict:
        d = asdict(self)
        for k in ("per_replica", "placement", "pod_names"):
            d.pop(k)
        d["cached_share"] = round(self.cached_share, 5)
        return d


def pod_shares(res: SimResult, ranks: int = 1, of: str = "prompt_tokens") -> list[float]:
    """Each pod's share of the prompt tokens (or of another counter). A pod of several cores counts as one."""
    per = [sum(getattr(core, of) for core in res.per_replica[p:p + ranks]) for p in range(0, len(res.per_replica), ranks)]
    total = sum(per)
    return [x / total if total else 0.0 for x in per]


class _Env:
    """What every replica shares: the clock."""

    def __init__(self):
        self.now = 0.0


@dataclass
class _Access:
    """One request's view of the host tier, as vLLM's manager tracks it."""

    seen: set = field(default_factory=set)
    order: list = field(default_factory=list)
    inserted: set = field(default_factory=set)
    reused: set = field(default_factory=set)
    store_miss: set = field(default_factory=set)
    counted: set = field(default_factory=set)

    def record(self, policy, keys, ctx, reused=()):
        new = [k for k in keys if k not in self.seen]
        self.seen.update(new)
        self.order.extend(new)
        if new:
            policy.on_request_access(new, ctx)
        self.reused.update(k for k in reused if k not in self.inserted)

    def finish(self, policy, ctx):
        policy.on_request_finished((tuple(self.order),), self.inserted - self.reused, set(self.reused), ctx)


class _Manager:
    """The parts of vLLM's ``CPUOffloadingManager`` that decide what is stored."""

    def __init__(self, policy, num_chunks: int, threshold: int, max_tracker: int):
        self.policy = policy
        self.num_chunks = num_chunks
        self.allocated = 0
        self.free: list[int] = []
        self.evictable = 0
        self.threshold = threshold
        self.max_tracker = max_tracker
        self.counts: OrderedDict | None = OrderedDict() if threshold >= 2 else None
        self.stores_skipped = 0

    def _free_chunks(self) -> int:
        return len(self.free) + self.num_chunks - self.allocated

    def _record_offers(self, keys: list) -> None:
        counts = self.counts
        protected = set()
        for k in keys:
            if k in counts:
                counts.move_to_end(k)
                counts[k] += 1
                protected.add(k)
        unprotected = len(counts) - len(protected)
        for k in keys:
            if k in counts:
                continue
            if len(counts) >= self.max_tracker:
                if unprotected == 0:
                    continue
                counts.popitem(last=False)
                unprotected -= 1
            counts[k] = 1

    def ready(self, key) -> bool:
        c = self.policy.get(key)
        return c is not None and c.is_ready

    def load(self, keys: list, ctx, access: _Access) -> None:
        access.record(self.policy, keys, ctx, reused=keys)

    def store(self, keys: list, ctx, access: _Access) -> list:
        """Offer chunks and complete the copy at once. Returns the keys actually stored."""
        stored = self.prepare_store(keys, ctx, access)
        self.complete_store(stored)
        return stored

    def prepare_store(self, keys: list, ctx, access: _Access) -> list:
        """Offer chunks. Returns the keys given a place; they can be read once ``complete_store`` ran."""
        if self.counts is not None:
            self._record_offers([k for k in keys if k not in access.counted])
            access.counted.update(keys)
        to_store = [k for k in keys if self.policy.get(k) is None]
        existing = [k for k in keys if self.ready(k)]
        if existing:
            access.record(self.policy, existing, ctx, reused=existing)
        if self.counts is not None:
            to_store = [k for k in to_store if self.counts.get(k, 0) >= self.threshold]
        if to_store:
            misses = [k for k in to_store if k not in access.store_miss]
            if misses:
                self.policy.on_store_miss(misses, ctx)
                access.store_miss.update(misses)
        wanted = set(to_store)
        access.record(self.policy, [k for k in keys if k in wanted], ctx)
        if not to_store:
            return []
        storable = self._free_chunks() + self.evictable
        if len(to_store) > storable:
            to_store = to_store[:storable]
        need = len(to_store) - self._free_chunks()
        if need > 0:
            if need > self.evictable:
                self.stores_skipped += 1
                return []
            evicted = self.policy.evict(need, set(keys))
            if evicted is None:
                self.stores_skipped += 1
                return []
            self.evictable -= len(evicted)
            for _, chunk in evicted:
                self.free.append(chunk.chunk_id)
        for k in to_store:
            if self.free:
                cid = self.free.pop()
            else:
                cid = self.allocated
                self.allocated += 1
            self.policy.insert(k, ChunkStatus(cid), ctx)
            access.inserted.add(k)
        return to_store

    def complete_store(self, keys: list) -> None:
        """The copy to host memory completed: the chunks can be read, and evicted."""
        for k in keys:
            chunk = self.policy.get(k)
            if chunk is not None and not chunk.is_ready:
                chunk.ref_cnt = 0
                self.evictable += 1
                self.policy.mark_evictable(k)


class _FleetSeen:
    """Chunks computed anywhere in the fleet, as known at the last refresh."""

    def __init__(self, window_s: float):
        self.window = window_s
        self.last: dict = {}
        self.now = 0.0

    def publish(self, computed: list, now: float) -> None:
        for b, ts in computed:
            self.last[b] = ts
        self.now = now
        if len(self.last) > 2_000_000:
            self.last = {b: t for b, t in self.last.items() if now - t <= self.window}

    def seen(self, b) -> bool:
        t = self.last.get(b)
        return t is not None and self.now - t <= self.window


def _key(chunk_id: bytes):
    return make_offload_key(chunk_id, 0)


class _Flight:
    """One request while it runs on a replica: what it holds, and what is still owed to it."""

    __slots__ = ("req", "ctx", "access", "fresh", "stored", "out_chunks", "outs", "seq", "first_at", "end_at")

    def __init__(self, req: Request, ctx, access, fresh: int, stored: list, out_chunks: int, outs, seq: int,
                 first_at: float, end_at: float):
        self.req, self.ctx, self.access, self.fresh, self.stored = req, ctx, access, fresh, stored
        self.out_chunks, self.outs, self.seq, self.first_at, self.end_at = out_chunks, outs, seq, first_at, end_at

    def answer_chunks(self, now: float) -> int:
        """Chunks of the answer generated by ``now``: the first with the first token, the last at the end."""
        span = self.end_at - self.first_at
        if span <= 0.0 or now >= self.end_at:
            return self.out_chunks
        return min(self.out_chunks, int((now - self.first_at) / span * self.out_chunks) + 1)


class _Replica(PodLoad):
    def __init__(self, name: str, cfg: SimConfig, env: _Env, storage: OrderedDict | None, fleet: _FleetSeen | None):
        super().__init__()
        self.name, self.cfg, self.env, self.fleet = name, cfg, env, fleet
        self.policy = make_policy(cfg.host_policy, cfg.host_chunks, cfg, lambda: env.now)
        self.mgr = _Manager(self.policy, cfg.host_chunks, cfg.admission_threshold, cfg.max_tracker_size)
        self.gpu: OrderedDict = OrderedDict()               # chunks no running request holds, least recently freed first
        self.held: dict = {}                                 # chunk -> running requests that hold it
        self.answering: dict = {}                            # running requests that generate an answer, by their number
        self.seen: set = set()
        self.storage = storage
        self.wrote: set = set()                              # chunks this replica itself wrote to the store
        self.writer_only = cfg.router_disk_sees == "writer"
        self.by_use = cfg.storage_order != "written"
        self.computed_since: list = []
        self.requests = 0
        self.res = SimResult(name)
        self._load: deque = deque()
        self._load_sum = 0

    # -- cache-aware routing support -------------------------------------------
    def add_load(self, ts: float, chunks: int) -> None:
        self._load.append((ts, chunks))
        self._load_sum += chunks

    def recent_load(self, now: float) -> int:
        while self._load and self._load[0][0] < now - LOAD_WINDOW_S:
            self._load_sum -= self._load.popleft()[1]
        return self._load_sum

    def gpu_prefix(self, chain: list) -> int:
        """Leading chunks of ``chain`` that are in GPU memory and computed."""
        g, n, gpu, held = 0, len(chain), self.gpu, self.held
        while g < n and (chain[g] in gpu or chain[g] in held):
            g += 1
        return g

    def cached_prefix(self, chain: list) -> int:
        c, n = self.gpu_prefix(chain), len(chain)
        while c < n and self.mgr.ready(_key(chain[c])):
            c += 1
        return c

    def lower_prefix(self, chain: list, start: int) -> tuple[int, int]:
        """After the first ``start`` chunks of ``chain``: how many of the following ones this pod holds in host memory
        and how many in its storage tier, as far as they go without a gap. What a router that is told about the tiers
        behind GPU memory sees (NVIDIA Dynamo from 1.3 for host memory, from 1.5.1 for vLLM's file tier)."""
        host = disk = 0
        i, n, storage = start, len(chain), self.storage
        while i < n:
            b = chain[i]
            if self.mgr.ready(_key(b)):
                host += 1
            elif storage is not None and b in storage and (not self.writer_only or b in self.wrote):
                disk += 1
            elif not (b in self.gpu or b in self.held):
                break
            i += 1
        return host, disk

    # -- GPU memory --------------------------------------------------------------
    def _make_room(self) -> None:
        """Evict the chunks freed longest ago until the running requests' chunks and answers fit."""
        gpu = self.gpu
        if not gpu:
            return
        over = len(gpu) + len(self.held) - self.cfg.gpu_chunks
        if self.answering:
            now = self.env.now
            over += sum(f.answer_chunks(now) for f in self.answering.values())
        while over > 0 and gpu:
            gpu.popitem(last=False)
            over -= 1

    def _take(self, chain: list) -> None:
        """The request takes hold of its chunks: those in GPU memory, and room for the rest."""
        gpu, held = self.gpu, self.held
        for b in chain:
            if b in held:
                held[b] += 1
            else:
                gpu.pop(b, None)
                held[b] = 1
        self._make_room()

    def _release(self, f: _Flight) -> None:
        """The request ended: its chunks are free again, the answer's first to go, then the prompt's tail."""
        gpu, held = self.gpu, self.held
        if self.answering.pop(f.seq, None) is not None:
            for j in range(f.out_chunks):
                gpu[(self.name, f.seq, j)] = None
        for b in reversed(f.req.chain):                       # head ends most recent: freed tail-first
            if held[b] > 1:
                held[b] -= 1
            else:
                del held[b]
                gpu[b] = None
        self._make_room()

    # -- one request -----------------------------------------------------------
    def _context(self, i: int, req: Request) -> ReqContext:
        cfg = self.cfg
        params = None
        if cfg.signals != "none" and req.session is not None:
            sig = req.signal if (cfg.signals == "full" and req.signal is not None) else None
            if sig is None or sig.session is None:
                base = sig or signals.Signal()
                sig = signals.Signal(session=req.session, turn=req.turn, tenant=base.tenant or (req.tenant or None),
                                     done=base.done, ephemeral=base.ephemeral,
                                     expected_return_s=base.expected_return_s, expires_s=base.expires_s,
                                     keep_tokens=base.keep_tokens, app=base.app or req.app)
            params = signals.attach(None, sig)
        return ReqContext(req_id=f"{self.name}-r{i}", kv_transfer_params=params)

    def _offer(self, req: Request, keys: list, computed_from: int) -> list:
        """The chunks the request offers to host memory (see the module's note on ``host_offer``)."""
        cfg = self.cfg
        start = 0 if cfg.host_offer == "prompt" else computed_from
        if cfg.signals == "full" and req.max_offload_tokens is not None:
            tpc = cfg.tokens_per_chunk
            return [k for pos, k in enumerate(keys) if pos >= start and (pos + 1) * tpc <= req.max_offload_tokens]
        return keys[start:] if start else keys

    def arrive(self, i: int, req: Request, total: SimResult) -> _Flight:
        """The request is scheduled: what it finds in each tier is settled, and its store is prepared."""
        cfg = self.cfg
        tpc = cfg.tokens_per_chunk
        ctx = self._context(i, req)
        keys = [_key(b) for b in req.chain]
        for pos, k in enumerate(keys):
            ctx.set_offload_key_position(k, (pos + 1) * tpc)
        access = _Access()
        n = len(req.chain)
        self.requests += 1
        outs = (total, self.res)

        if self.answering:
            self._make_room()                                 # answers have grown since the last look
        g = self.gpu_prefix(req.chain)
        c = g
        while c < n and self.mgr.ready(keys[c]):
            c += 1
        if c > g:
            self.mgr.load(keys[g:c], ctx, access)
        s = c
        if self.storage is not None:
            # vLLM brings a chunk back from a storage tier through host memory, one chunk at a call (0.34.0,
            # tiering/manager.py, _initiate_promotion): it asks the host tier for room as for a store. If the host tier
            # gives none, the chunk counts as not held, and with it everything after it in the prompt. A policy that
            # refuses such room therefore makes the pod compute chunks its store holds.
            promoted: list = []
            while s < n and req.chain[s] in self.storage:
                if not self.mgr.prepare_store([keys[s]], ctx, access):
                    break
                if self.by_use:
                    self.storage.move_to_end(req.chain[s])
                promoted.append(keys[s])
                s += 1
            if promoted:
                self.mgr.complete_store(promoted)
        recomputed = sum(1 for b in req.chain[s:] if b in self.seen) * tpc
        ms = ((n - s) * cfg.gpu_compute_ms_per_chunk + (c - g) * cfg.host_load_ms_per_chunk
              + (s - c) * cfg.storage_fetch_ms_per_chunk)
        for res in outs:
            res.requests += 1
            res.prompt_tokens += n * tpc
            res.gpu_hit_tokens += g * tpc
            res.host_hit_tokens += (c - g) * tpc
            res.storage_hit_tokens += (s - c) * tpc
            res.computed_tokens += (n - s) * tpc
            res.recomputed_tokens += recomputed
            res.prompt_ms += ms
            res.recorded_cached_tokens += req.cached_tokens or 0
        offer = self._offer(req, keys, s)
        stored = self.mgr.prepare_store(offer, ctx, access) if offer else []
        if self.fleet is not None:
            self.computed_since.extend((b, req.ts) for b in req.chain[s:])
        self.seen.update(req.chain)
        self._take(req.chain)
        self.began(req.chain, n - g)
        ttft, dur = run_times(req, ms, cfg.output_ms_per_token)
        return _Flight(req, ctx, access, n - g, stored, -(-(req.output_tokens or 0) // tpc), outs, self.requests,
                       req.ts + ttft, req.ts + dur)

    def first_token(self, f: _Flight) -> None:
        """The prompt is computed: the copies to host memory complete, and the answer starts to take room."""
        if f.stored:
            self.mgr.complete_store(f.stored)
            if self.storage is not None:
                if isinstance(self.storage, _ReadAwareStore):
                    self.storage.multi_write = (getattr(f.req, "turn", None) or 1) >= 2
                self._write_storage(f.stored, f.outs)
        if f.out_chunks:
            self.answering[f.seq] = f
            self._make_room()
        self.prefilled(f.fresh)

    def finish(self, f: _Flight) -> None:
        """The answer ended: the policy hears of the request, and GPU memory has its chunks back."""
        f.access.finish(self.policy, f.ctx)
        self._release(f)
        self.ended(f.req.chain)

    def serve(self, i: int, req: Request, total: SimResult) -> None:
        """One request from start to end, with nothing else in between."""
        f = self.arrive(i, req, total)
        self.first_token(f)
        self.finish(f)

    def _write_storage(self, stored_keys: list, outs) -> None:
        second = self.cfg.storage_write == "second"
        for k in stored_keys:
            b = bytes(k[:-4])
            if second and not self.fleet.seen(b):
                continue
            if b in self.storage:
                if self.by_use:
                    self.storage.move_to_end(b)
                continue
            self.storage[b] = None
            if self.writer_only:
                self.wrote.add(b)
            for res in outs:
                res.storage_writes += 1
            while len(self.storage) > self.cfg.storage_chunks:
                self.storage.popitem(last=False)


class _Pod:
    """A replica with several engine cores, as the router sees it: one address.

    Routing chooses the replica; vLLM then gives the request to one of its cores without regard
    to what that core has cached. Modelled as taking the cores in turn, which is what vLLM's
    least-loaded choice comes to under steady traffic.
    """

    def __init__(self, cores: list) -> None:
        self.cores, self._turn = cores, 0

    @property
    def requests(self) -> int:
        return sum(c.requests for c in self.cores)

    @property
    def inflight(self) -> int:
        return sum(c.inflight for c in self.cores)

    @property
    def prefill_chunks(self) -> int:
        return sum(c.prefill_chunks for c in self.cores)

    def cached_prefix(self, chain: list) -> int:
        return max(c.cached_prefix(chain) for c in self.cores)

    def gpu_prefix(self, chain: list) -> int:
        return max(c.gpu_prefix(chain) for c in self.cores)

    def lower_prefix(self, chain: list, start: int) -> tuple[int, int]:
        return max((c.lower_prefix(chain, start) for c in self.cores), key=sum)

    def in_use_with(self, chain: list) -> int:
        cores = self.cores
        return sum(len(c.in_use) for c in cores) + sum(1 for b in chain if not any(b in c.in_use for c in cores))

    def recent_load(self, now: float) -> int:
        return sum(c.recent_load(now) for c in self.cores)

    def add_load(self, ts: float, chunks: int) -> None:
        self.cores[self._turn % len(self.cores)].add_load(ts, chunks)

    def take(self):
        core = self.cores[self._turn % len(self.cores)]
        self._turn += 1
        return core


def _named_pod(req: Request, names: dict, pods: int) -> int:
    """Replay as routed: the index of the pod the trace row names, in order of first appearance."""
    idx = names.setdefault(req.pod, len(names))
    if idx >= pods:
        raise ValueError(f"the trace names more pods than the configuration's {pods}: {sorted(names)}")
    return idx


def _to_bound(res: SimResult, cfg: SimConfig, reqs: list) -> None:
    """Replace a replay's figures by the fewest tokens its pods could have computed (``pod_bound``)."""
    from ..analyzer.ceiling import pod_bound

    tpc, cores = cfg.tokens_per_chunk, len(res.per_replica)
    b = pod_bound(reqs, res.placement, cfg.replicas, cfg.ranks * (cfg.gpu_chunks + cfg.host_chunks))
    per = [SimResult(f"r{k}") for k in range(cores)]
    for p, pod in enumerate(b["pods"]):                       # a pod's figures stand on its first core
        r = per[p * cfg.ranks]
        r.requests, r.prompt_tokens = pod["requests"], pod["prompt_chunks"] * tpc
        r.computed_tokens, r.room_hit_tokens = pod["computed_chunks"] * tpc, pod["hit_chunks"] * tpc
        r.recomputed_tokens = (pod["computed_chunks"] - pod["new_chunks"]) * tpc
        r.prompt_ms = pod["computed_chunks"] * cfg.gpu_compute_ms_per_chunk
    res.per_replica = per
    res.gpu_hit_tokens = res.host_hit_tokens = res.storage_hit_tokens = res.stores_skipped = res.storage_writes = 0
    for name in ("computed_tokens", "room_hit_tokens", "recomputed_tokens", "prompt_ms"):
        setattr(res, name, sum(getattr(r, name) for r in per))


def simulate(trace: Iterable[Request], cfg: SimConfig) -> SimResult:
    """Replay ``trace`` through ``cfg.replicas`` replicas of ``cfg.ranks`` engine cores each.

    Requests are taken in the trace's order, which must be the order of their arrival times.
    """
    res = SimResult(cfg.name)
    env = _Env()
    new_store = (lambda: _ReadAwareStore(cfg.storage_unread_weight, lambda: env.now)) if cfg.storage_order == "read" else OrderedDict
    stores: dict = {}                                         # shared stores: one for the fleet, or one a node
    fleet = _FleetSeen(cfg.second_window_s) if (cfg.storage_chunks > 0 and cfg.storage_write == "second") else None
    def store(k: int = 0):
        if cfg.storage_chunks <= 0:
            return None
        if not cfg.storage_shared:
            return new_store()
        node = (k // cfg.ranks) // cfg.storage_group if cfg.storage_group > 0 else 0
        if node not in stores:
            stores[node] = new_store()
        return stores[node]

    if cfg.engine == "sglang":
        from .sglang import SglangReplica

        reps = [SglangReplica(f"r{k}", cfg, env, store(k), SimResult) for k in range(cfg.replicas * cfg.ranks)]
    else:
        reps = [_Replica(f"r{k}", cfg, env, store(k), fleet) for k in range(cfg.replicas * cfg.ranks)]
    pods = reps if cfg.ranks == 1 else [_Pod(reps[p * cfg.ranks:(p + 1) * cfg.ranks]) for p in range(cfg.replicas)]
    router = make_router(cfg, random.Random(cfg.seed)) if len(pods) > 1 else None
    if router is not None and router.track_in_use:
        for r in reps:
            r.track_in_use = True
    names: dict = {}
    kept: list | None = [] if cfg.host_policy == BOUND else None
    events: list = []                                         # (time, order, 0 first token | 1 end, replica, flight)
    order = 0
    published = None

    def due(until: float) -> None:
        while events and events[0][0] <= until:
            env.now, _, ended, rep, f = heapq.heappop(events)
            if ended:
                rep.finish(f)
            else:
                rep.first_token(f)

    for i, req in enumerate(trace):
        due(req.ts)
        env.now = req.ts
        if fleet is not None:
            if published is None:
                published = req.ts
            if req.ts - published >= cfg.refresh_s:
                for r in reps:
                    fleet.publish(r.computed_since, req.ts)
                    r.computed_since = []
                published = req.ts
        forced = _named_pod(req, names, len(pods)) if (cfg.replay_as_routed and req.pod is not None) else None
        idx = (forced or 0) if router is None else router.place(i, req, pods, forced)
        res.placement.append(idx)
        if kept is not None:
            kept.append(req)
        target = pods[idx] if cfg.ranks == 1 else pods[idx].take()
        f = target.arrive(i, req, res)
        if f.first_at <= req.ts:
            target.first_token(f)
        else:
            order += 1
            heapq.heappush(events, (f.first_at, order, 0, target, f))
        if f.end_at <= req.ts:
            target.finish(f)
        else:
            order += 1
            heapq.heappush(events, (f.end_at, order, 1, target, f))
    due(float("inf"))
    res.stores_skipped = sum(r.stores_skipped if cfg.engine == "sglang" else r.mgr.stores_skipped for r in reps)
    res.per_replica = [r.res for r in reps]
    res.pod_names = sorted(names, key=names.get)
    if kept is not None:
        _to_bound(res, cfg, kept)
    return res
