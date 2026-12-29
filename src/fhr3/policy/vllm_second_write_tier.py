"""SecondWriteTier: FHR's storage tier for vLLM. It wraps one of vLLM's own and decides three things.

vLLM's storage tiers (``fs``, a directory; ``obj``, a bucket) write every chunk the host tier
stores, ask the store whether it holds a chunk every time one is looked up, and fetch whatever
they find. This out-of-tree secondary tier wraps one of them. Reading and writing KV stays with the
wrapped tier; this one decides:

1. **What is written** (``"write"``, default ``"second"``). For a model with large KV, writing
   every chunk is a lot of bytes. With ``"second"`` a store goes through only for chunks the
   fleet has computed before, as told by the filter the analyzer publishes and the collector
   sidecar keeps on a file. That leaves out the chunks nobody asks for twice, which would never
   be read back; the price is that a chunk is computed twice before it can be fetched. ``"all"``
   needs no filter and writes every chunk the host tier stores. Under either, stores are
   declined for requests whose lifecycle signal says ``done`` or ``ephemeral``.

2. **Whether the store holds a chunk** (``"index"``, default off). On a shared file system a
   lookup can take longer than the GPU takes to compute the chunk again. With the index on, a
   lookup is answered from memory and never reaches the file system: "here" for a chunk named
   in the store's manifest, "not here" for any other. A pod that starts reads the manifest once
   and can fetch what the other pods wrote. See ``fhr3.storemgr.index`` for the manifest and
   its rules. A chunk the index already names is not written again.

3. **Whether to fetch at all** (``"gpu_compute_ms_per_chunk"``, default off). The tier times
   every fetch. Given the GPU's time to compute one chunk, it answers "not here" while fetching is
   the slower of the two, and lets one request through every ``guard_probe_s`` seconds to find out
   whether the store has become fast again. See ``fhr3.storemgr.guard``.

Configure it through vLLM's documented out-of-tree tier path. Only ``inner`` is required::

    "secondary_tiers": [{
        "type": "SecondWriteTier", "module_path": "fhr3.policy.vllm_second_write_tier",
        "inner": {"type": "fs", "root_dir": "/mnt/fhr3-kv"},
        "write": "second",
        "index": true, "index_ttl_s": 79200,
        "gpu_compute_ms_per_chunk": 4.0}]

``TierSettings`` lists every key and its default. With the defaults the index and the guard are
off: every lookup goes to the wrapped tier and every hit is fetched.

**What it cannot do: larger objects.** The wrapped tier is handed chunks, the unit of vLLM's host
tier, and writes one object for each. How many 16-token GPU blocks make a chunk is vLLM's setting
``blocks_per_chunk`` in ``kv_connector_extra_config`` (default 1; 16 gives 256-token objects), and
it applies to the host tier as well. This tier is the same for any value of it.

**It fails open.** With no filter, an expired filter or no filter key, every chunk is written,
which is vLLM's stock behaviour. A manifest that cannot be read leaves the index empty and the
chunks are computed. A fetch that fails is computed by vLLM, and the index forgets the chunk.

**Counters.** ``TierFront.counters`` is written every ten seconds to the file named by
``FHR3_TIER_STATS_PATH`` (default ``/run/fhr3/tier_stats.json``; empty for none), as the cache
policies write theirs.

**vLLM versions.** With its default settings the class works with the tier interface of the
v0.34.0 release and with ``main`` at ``607ebf6``. They differ in two places, both handled here:
the base class's constructor arguments, and how a tier declines a request's stores (v0.34.0 has
no ``SecondaryTierRequestContext``, so stores for such a request are dropped when they are
submitted). Run ``tests/test_second_write_live.py`` in the vLLM image after every upgrade.

**What the index and the guard rely on in vLLM.** They are tested here against a stand-in for
the wrapped tier. Three things they rely on can only be confirmed in the image, on a canary:
the wrapped tier fetches a chunk it was never asked to look up (with the index on it is not
asked); a fetch of an object that is gone comes back as a failed job and vLLM computes the chunk;
store jobs and fetch jobs are numbered from one counter (``job_id_clashes`` counts the contrary).
"""

from __future__ import annotations

import collections
import dataclasses
import inspect
import json
import logging
import os
import threading
import time
from dataclasses import dataclass
from typing import Any, Callable, Mapping

from .. import signals
from ..bloom import Bloom
from ..ids import DeploymentSpec, KeyRing, canonical_hash, prefix_id
from ..storemgr.guard import FetchGuard
from ..storemgr.index import DEFAULT_MAX_ENTRIES, INDEX_DIR_NAME, StoreIndex

log = logging.getLogger(__name__)

WRITE_CHOICES = ("second", "all")

#: Jobs whose result never arrives are forgotten once this many are being waited for.
MAX_JOBS_REMEMBERED = 10_000

#: Seconds between two runs of each regular task (see ``make_front``).
FILTER_RELOAD_S = 30.0
INDEX_FLUSH_S = 1.0
STATS_WRITE_S = 10.0
MARK_USED_FLUSH_S = 1.0          # how often the time stamps of the chunks used since are refreshed (off the engine's thread)
MARK_USED_REMEMBER = 262_144     # chunks whose last refresh is remembered, so that one file is not touched again at once
MARK_USED_BACKLOG = 1_000_000    # uses waiting for a refresh; beyond it new ones are dropped and counted

#: Where the counters are written unless ``FHR3_TIER_STATS_PATH`` says otherwise.
DEFAULT_STATS_PATH = "/run/fhr3/tier_stats.json"


class SeenFilter:
    """The fleet's "computed before" filter, as the storage tier sees it inside the engine."""

    def __init__(self, path: str, keys_path: str, fingerprint: bytes, hash_form: str = "int64", clock=time.time):
        self.path, self.keys_path, self.fp, self.hash_form, self._clock = path, keys_path, fingerprint, hash_form, clock
        self._bloom: Bloom | None = None
        self._expires = 0.0
        self._key: bytes | None = None
        self._mtimes = (-1.0, -1.0)

    def reload(self) -> None:
        """Re-read the filter and the key if either file changed. Called off the scheduler thread."""
        try:
            m = (os.stat(self.path).st_mtime, os.stat(self.keys_path).st_mtime)
            if m == self._mtimes:
                return
            with open(self.path) as f:
                doc = json.load(f)
            bloom, expires = Bloom.from_doc(doc), float(doc.get("expires_at", 0))
            key = KeyRing.load(self.keys_path).filter_key
            self._bloom, self._expires, self._key, self._mtimes = bloom, expires, key, m
        except (OSError, ValueError, KeyError):
            return                                  # keep what we have; it expires on its own

    @property
    def usable(self) -> bool:
        return self._bloom is not None and self._key is not None and self._clock() < self._expires

    def seen(self, offload_key: bytes) -> bool:
        """True if the fleet computed this chunk before, or if that cannot be known (fail open)."""
        if not self.usable:
            return True
        raw = canonical_hash(bytes(offload_key[:-4]), self.hash_form)
        return prefix_id(self._key, self.fp, raw) in self._bloom


def split_store(keys, chunk_ids, keep) -> tuple[list, list]:
    """The keys and chunk slots of a store job that ``keep(key)`` lets through, in order."""
    ks, cs = [], []
    for k, c in zip(keys, chunk_ids):
        if keep(k):
            ks.append(k)
            cs.append(c)
    return ks, cs


def declines_stores(kv_transfer_params) -> bool:
    """True for a request whose signal says its chunks are not worth writing to storage."""
    sig = signals.parse(kv_transfer_params)
    return sig is not None and (sig.done is True or sig.ephemeral)


def deployment_fingerprint(env: Mapping[str, str] | None = None) -> bytes:
    """The fingerprint of the deployment this engine belongs to, from ``FHR3_DEPLOYMENT_FILE``."""
    e = os.environ if env is None else env
    if not e.get("FHR3_DEPLOYMENT_FILE"):
        raise ValueError('SecondWriteTier needs FHR3_DEPLOYMENT_FILE for "write": "second" and for "index": true: '
                         "the deployment JSON says which chunks are comparable")
    with open(e["FHR3_DEPLOYMENT_FILE"]) as f:
        return DeploymentSpec.from_dict(json.load(f)).fingerprint()


def filter_from_env(env: Mapping[str, str] | None = None) -> SeenFilter:
    e = os.environ if env is None else env
    return SeenFilter(e.get("FHR3_SEEN_FILTER_PATH", "/run/fhr3/seen_filter.json"),
                      e.get("FHR3_KEYS_PATH", "/var/run/secrets/fhr3/keys.json"), deployment_fingerprint(e),
                      e.get("FHR3_HASH_FORM", "int64"))


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


@dataclass(frozen=True)
class TierSettings:
    """FHR's keys in the tier's entry of ``secondary_tiers``, beside ``type``, ``module_path`` and ``inner``."""

    write: str = "second"
    """``"second"``: write a chunk only once the fleet has computed it before. ``"all"``: write
    every chunk the host tier stores, as vLLM's own tiers do."""
    index: bool = False
    """Answer lookups from the in-memory index of the store's manifest. Every pod that writes to
    the store must have this on, or what it writes is not found."""
    index_dir: str | None = None
    """Where the manifest is kept. Default: ``<inner root_dir>/.fhr3-index``. Required with the
    index when the wrapped tier has no ``root_dir`` (an object store): any directory every pod
    mounts. The deployment's fingerprint is added as a sub-directory."""
    index_refresh_s: float = 5.0
    """Seconds between two readings of what the other pods added to the manifest."""
    index_ttl_s: float | None = None
    """Stop naming a chunk this long after it was written. Null: never. Set it below the store
    manager's effective time-to-live (its ``ttl_s``, which it raises to one day unless access times
    are reliable), so that the index lets go of a chunk before the store manager deletes it."""
    index_max_chunks: int = DEFAULT_MAX_ENTRIES
    """The most chunks the index names; beyond it the ones written longest ago are dropped. It
    bounds the engine's memory: about 135 bytes a chunk, so 135 MB at the default. Set it to the
    store's budget in bytes over the bytes of one chunk, with some room."""
    gpu_compute_ms_per_chunk: float | None = None
    """Milliseconds the GPU takes to compute one chunk again under load
    (``scripts/gpu_compute_speed.py``). Null: fetch whatever the store holds."""
    guard_probe_s: float = 30.0
    """While fetching is slower than computing, let one request fetch this often, to measure again."""
    guard_window: int = 32
    """The fetch time compared with the GPU's is taken over this many of the latest fetches."""
    mark_used: bool = True
    """Refresh a chunk file's time stamp when the chunk is used (FHR 3.2). vLLM's file tier never deletes; FHR's store
    manager deletes the files with the oldest time stamp first. Without this that is the chunk WRITTEN longest ago, even
    if it was read a minute ago; with it, the chunk UNUSED longest (least recently used), across every engine that
    shares the store. Needs a wrapped tier that keeps one file per chunk (``fs``); otherwise it stays off."""
    mark_used_every_s: float = 60.0
    """A chunk's file is refreshed at most this often, however often the chunk is used."""

    def __post_init__(self) -> None:
        self._require(self.write in WRITE_CHOICES, "write", '"second" or "all"')
        self._require(isinstance(self.index, bool), "index", "true or false")
        self._require(self.index_dir is None or (isinstance(self.index_dir, str) and os.path.isabs(self.index_dir)),
                      "index_dir", "the absolute path of a directory")
        self._require(_is_number(self.index_refresh_s) and self.index_refresh_s > 0, "index_refresh_s",
                      "a positive number of seconds")
        self._require(self.index_ttl_s is None or (_is_number(self.index_ttl_s) and self.index_ttl_s > 0),
                      "index_ttl_s", "a positive number of seconds, or null for no limit")
        self._require(isinstance(self.index_max_chunks, int) and not isinstance(self.index_max_chunks, bool)
                      and self.index_max_chunks >= 1, "index_max_chunks", "a whole number, 1 or more")
        self._require(self.gpu_compute_ms_per_chunk is None
                      or (_is_number(self.gpu_compute_ms_per_chunk) and self.gpu_compute_ms_per_chunk > 0),
                      "gpu_compute_ms_per_chunk", "a positive number of milliseconds, or null for no guard")
        self._require(_is_number(self.guard_probe_s) and self.guard_probe_s > 0, "guard_probe_s",
                      "a positive number of seconds")
        self._require(isinstance(self.guard_window, int) and not isinstance(self.guard_window, bool)
                      and self.guard_window >= 1, "guard_window", "a whole number, 1 or more")
        self._require(isinstance(self.mark_used, bool), "mark_used", "true or false")
        self._require(_is_number(self.mark_used_every_s) and self.mark_used_every_s >= 0, "mark_used_every_s",
                      "a number of seconds, 0 or more")

    def _require(self, ok: bool, name: str, expected: str) -> None:
        if not ok:
            raise ValueError(f"SecondWriteTier: {name} must be {expected}, got {getattr(self, name)!r}")

    @classmethod
    def take(cls, config: dict) -> "TierSettings":
        """Remove FHR's keys from a tier's configuration and return them, validated.

        What is left in ``config`` belongs to vLLM's base class (``access_mode`` and the like).
        """
        names = [f.name for f in dataclasses.fields(cls)]
        return cls(**{name: config.pop(name) for name in names if name in config})

    @property
    def answers_lookups(self) -> bool:
        """True if the tier itself may answer a lookup, without the wrapped tier."""
        return self.index or self.gpu_compute_ms_per_chunk is not None


def index_directory(settings: TierSettings, inner: Mapping[str, Any], fingerprint: bytes) -> str:
    """Where this deployment's manifest is kept.

    One directory per deployment fingerprint: two deployments that share a store (the old model
    and the new one during a rollout) hash the same text to the same chunk keys, and neither may
    take the other's objects for its own.
    """
    base = settings.index_dir
    if base is None:
        root = inner.get("root_dir")
        if not isinstance(root, str) or not root:
            raise ValueError('SecondWriteTier: "index": true needs "index_dir" when the wrapped tier has no '
                             '"root_dir": the absolute path of a directory that every pod mounts')
        base = os.path.join(root, INDEX_DIR_NAME)
    return os.path.join(base, fingerprint.hex())


def write_counters(path: str, counters: Mapping[str, Any]) -> None:
    """Write the counters to ``path`` whole, so that a reader never sees half a file."""
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(dict(counters, written_at=time.time()), f)
    os.replace(tmp, path)


class TierFront:
    """Everything this tier decides, around any object with vLLM's tier methods. Needs no vLLM.

    ``hit`` and ``miss`` are the answers to give to a lookup (vLLM's ``LookupResult.HIT`` and
    ``MISS``). ``done(job_id)`` makes the result of a store job with nothing left to write, and
    ``narrow(job, keys, chunk_ids)`` a copy of a store job with only those chunks.

    ``keep(key)`` is the write filter: None writes every chunk. Without ``index`` every lookup goes
    to the wrapped tier; without a ``guard`` that has the GPU's figure every hit is fetched.

    Called from the engine's scheduler thread; ``counters`` may be read from another.
    """

    def __init__(self, inner: Any, *, hit: Any = None, miss: Any = None,
                 done: Callable[[Any], Any] | None = None, narrow: Callable[[Any, list, list], Any] | None = None,
                 keep: Callable[[bytes], bool] | None = None, index: StoreIndex | None = None,
                 guard: FetchGuard | None = None, clock: Callable[[], float] = time.monotonic,
                 path_of: Callable[[Any], str] | None = None, mark_used_every_s: float = 60.0,
                 utime: Callable[[str], None] | None = None) -> None:
        self._inner, self._hit, self._miss, self._done_job, self._narrow = inner, hit, miss, done, narrow
        # Last use, for a store that is deleted by time stamp (see TierSettings.mark_used). ``path_of`` gives a chunk's
        # file; None: nothing is marked. Uses are noted on the engine's thread (one list append) and the files are
        # touched by ``flush_used`` on the background thread.
        self._path_of, self._mark_every = path_of, mark_used_every_s
        self._utime = utime if utime is not None else (lambda path: os.utime(path, None))
        self._used_in: list = []
        self._used_at: "collections.OrderedDict[Any, float]" = collections.OrderedDict()
        self._keep = keep
        self.index = index
        self.guard = guard if guard is not None else FetchGuard()
        self._clock = clock
        self._done: list = []
        self._storing: dict[Any, list] = {}             # store job -> the keys it writes
        self._loading: dict[Any, tuple[float, list]] = {}       # load job -> when asked, the keys
        self.stats = {"lookups": 0, "index_hits": 0, "index_misses": 0, "store_lookups": 0, "guard_refused": 0,
                      "fetches": 0, "fetched_chunks": 0, "fetched_bytes": 0, "fetch_ms_total": 0.0,
                      "fetch_failures": 0, "written": 0, "skipped": 0, "already_stored": 0, "chore_errors": 0,
                      "job_id_clashes": 0, "used_marked": 0, "used_missing": 0, "used_errors": 0, "used_dropped": 0}

    # ---- lookups

    def lookup(self, key, req_context):
        """Is this chunk in the store, and worth fetching? Reads memory unless the index is off."""
        stats = self.stats
        stats["lookups"] += 1
        if self.index is not None and key not in self.index:
            stats["index_misses"] += 1
            return self._miss
        if not self.guard.allows(getattr(req_context, "req_id", None)):
            stats["guard_refused"] += 1
            return self._miss
        if self.index is not None:
            stats["index_hits"] += 1
            self.note_used((key,))                      # a request needs it: it is not the one to delete next
            return self._hit
        stats["store_lookups"] += 1
        return self._inner.lookup(key, req_context)

    # ---- last use

    def touch(self, keys, req_context) -> None:
        """vLLM 0.33 tells every tier which chunks a request used, wherever they were served from (0.34 does not)."""
        self.note_used(keys)
        inner_touch = getattr(self._inner, "touch", None)
        if inner_touch is not None:
            inner_touch(keys, req_context)

    def note_used(self, keys) -> None:
        """Remember that these chunks were used; their files are touched later, off this thread."""
        if self._path_of is None:
            return
        if len(self._used_in) >= MARK_USED_BACKLOG:
            self.stats["used_dropped"] += len(keys)
            return
        self._used_in.extend(keys)

    def flush_used(self) -> int:
        """Refresh the time stamp of every chunk file used since the last call (a chore of the background thread).

        A file that is gone was deleted to make room: nothing to do, the next fetch of it fails and vLLM computes the
        chunk. Any other error is counted and the file left alone; the store manager then sees its older time stamp.
        """
        if self._path_of is None:
            return 0
        batch, self._used_in = self._used_in, []        # appends that race this line land in ``batch``: not lost
        now, done, stats, seen_at = self._clock(), 0, self.stats, self._used_at
        for key in dict.fromkeys(batch):
            last = seen_at.get(key)
            if last is not None and now - last < self._mark_every:
                continue
            if self.index is not None and key not in self.index:
                continue                                # not in the store (yet): no file to mark
            try:
                self._utime(self._path_of(key))
                stats["used_marked"] += 1
                done += 1
            except FileNotFoundError:
                stats["used_missing"] += 1
            except Exception:                           # noqa: BLE001 - a path that cannot be built, a read-only store
                stats["used_errors"] += 1
            seen_at[key] = now
            seen_at.move_to_end(key)
        while len(seen_at) > MARK_USED_REMEMBER:
            seen_at.popitem(last=False)
        return done

    # ---- stores

    def submit_store(self, job) -> None:
        keys = list(job.keys)
        ks, cs = keys, list(job.chunk_ids)
        if self.index is not None:                      # what the store holds is not written again
            ks, cs = split_store(ks, cs, lambda key: key not in self.index)
            self.stats["already_stored"] += len(keys) - len(ks)
            if len(ks) != len(keys):                    # offered again: in use, so not the next to delete
                kept = set(ks)
                self.note_used([k for k in keys if k not in kept])
        params = getattr(getattr(job, "req_context", None), "kv_transfer_params", None)
        if declines_stores(params):
            ks, cs = [], []
        elif self._keep is not None:
            ks, cs = split_store(ks, cs, self._keep)
        self.stats["skipped"] += len(keys) - len(ks)
        self.stats["written"] += len(ks)
        if not ks:                                      # nothing to write: finish the job at once
            self._done.append(self._done_job(job.job_id))
            return
        if len(ks) != len(keys):
            job = self._narrow(job, ks, cs)
        self._check_unique(job.job_id, self._loading)
        _remember(self._storing, job.job_id, ks)
        self._inner.submit_store(job)

    # ---- fetches

    def submit_load(self, job) -> None:
        self._check_unique(job.job_id, self._storing)
        _remember(self._loading, job.job_id, (self._clock(), list(job.keys)))
        self._inner.submit_load(job)

    def get_finished_jobs(self) -> list:
        out, self._done = self._done, []
        for result in self._inner.get_finished_jobs():
            self._account(result)
            out.append(result)
        return out

    def has_pending_work(self) -> bool:
        return bool(self._done) or self._inner.has_pending_work()

    def _check_unique(self, job_id, others: dict) -> None:
        """Results name their job by number only, so a store and a fetch must never share one.

        vLLM numbers both from one counter. If a version did not, fetch times and the index would
        be wrong without any error: say so, once in the log and always in the counters.
        """
        if job_id in others:
            self.stats["job_id_clashes"] += 1
            if self.stats["job_id_clashes"] == 1:
                log.error("storage tier: a store job and a fetch job have the same number (%r); fetch times and "
                          "the index cannot be trusted on this vLLM version: turn the index and the guard off", job_id)

    def _account(self, result) -> None:
        """Time a finished fetch; tell the index what a finished store wrote."""
        load = self._loading.pop(result.job_id, None)
        if load is not None:
            asked, keys = load
            if result.success:
                self._fetched(len(keys), 1000.0 * (self._clock() - asked), getattr(result, "transfer_bytes", 0))
                self.note_used(keys)                    # read back: the least likely to be deleted next
            else:
                self.stats["fetch_failures"] += 1
                if self.index is not None:
                    self.index.discard(keys)            # gone, or unreadable: computed from now on
            return
        keys = self._storing.pop(result.job_id, None)
        if keys is not None and result.success and self.index is not None:
            self.index.add(keys)

    def _fetched(self, chunks: int, ms: float, size) -> None:
        stats, guard = self.stats, self.guard
        stats["fetches"] += 1
        stats["fetched_chunks"] += chunks
        stats["fetched_bytes"] += size if isinstance(size, int) else 0
        stats["fetch_ms_total"] += ms
        was_open = guard.open
        guard.fetched(chunks, ms)
        if guard.open != was_open:                      # at most one line per probe interval
            log.warning("storage tier: a chunk comes back in %.1f ms and the GPU computes one in %.1f ms: %s",
                        guard.fetch_ms_per_chunk, guard.gpu_ms_per_chunk,
                        "fetching again" if guard.open else
                        f"chunks are computed, and one request is fetched every {guard.probe_every_s:g} s to measure again")

    # ---- for the operator

    def counters(self) -> dict:
        """Every counter of the tier, as written to the counters file.

        ``index_hits`` and ``index_misses`` are the lookups answered from memory; ``store_lookups``
        went to the wrapped tier, which asks the store. ``guard_refused`` are lookups answered "not
        here" because fetching is slower than computing: with the index on they are chunks the
        store holds. ``fetch_ms_per_chunk`` is the guard's moving figure; ``fetch_ms_total`` over
        ``fetched_chunks`` is the average since the engine started. ``written`` chunks were passed
        on to be written; ``skipped`` were not, of which ``already_stored`` because the index
        names them.
        """
        guard, index = self.guard, self.index
        moving = guard.fetch_ms_per_chunk
        out = dict(self.stats, fetch_ms_total=round(self.stats["fetch_ms_total"], 3),
                   fetch_ms_per_chunk=None if moving is None else round(moving, 3),
                   guard_on=int(guard.enabled), guard_open=int(guard.open),
                   gpu_compute_ms_per_chunk=guard.gpu_ms_per_chunk,
                   guard_closed=guard.stats["closed"], guard_reopened=guard.stats["reopened"],
                   guard_probes=guard.stats["probes"], index_on=int(index is not None),
                   mark_used_on=int(self._path_of is not None))
        if index is not None:
            out.update(index_entries=len(index),
                       **{f"index_{name}": value for name, value in index.stats.items()})
        return out

    def close(self) -> None:
        """Put what is still queued into the manifest. Called when the engine stops."""
        if self.index is not None:
            self.index.flush()


def _remember(jobs: dict, job_id, value) -> None:
    """Note a job that is under way, forgetting the oldest if too many never finished."""
    if len(jobs) >= MAX_JOBS_REMEMBERED:
        del jobs[next(iter(jobs))]
    jobs[job_id] = value


Chore = tuple[float, Callable[[], Any]]
"""Something to do regularly, off the scheduler thread: ``(seconds apart, what to run)``."""


def make_front(inner_tier: Any, inner: Mapping[str, Any], settings: TierSettings,
               env: Mapping[str, str] | None = None, **answers: Any) -> tuple[TierFront, list[Chore]]:
    """Build the front for one tier from its settings and the engine's environment, and its chores.

    The manifest is read once, here, so that the pod can fetch what others wrote from its first
    request on. ``answers`` are ``TierFront``'s ``hit``, ``miss``, ``done`` and ``narrow``.
    """
    e = os.environ if env is None else env
    chores: list[Chore] = []
    keep = None
    if settings.write == "second":
        seen = filter_from_env(e)
        seen.reload()
        keep = seen.seen
        chores.append((FILTER_RELOAD_S, seen.reload))
    index = None
    if settings.index:
        index = StoreIndex(index_directory(settings, inner, deployment_fingerprint(e)), ttl_s=settings.index_ttl_s,
                           max_entries=settings.index_max_chunks)
        index.refresh()
        chores += [(INDEX_FLUSH_S, index.flush), (settings.index_refresh_s, index.refresh)]
    guard = FetchGuard(settings.gpu_compute_ms_per_chunk, settings.guard_probe_s, settings.guard_window)
    # One file per chunk is what vLLM's ``fs`` tier keeps, and it names it through its ``file_mapper``.
    path_of = getattr(getattr(inner_tier, "file_mapper", None), "get_file_name", None) if settings.mark_used else None
    front = TierFront(inner_tier, keep=keep, index=index, guard=guard, path_of=path_of,
                      mark_used_every_s=settings.mark_used_every_s, **answers)
    if path_of is not None:
        chores.append((MARK_USED_FLUSH_S, front.flush_used))
    stats_path = e.get("FHR3_TIER_STATS_PATH", DEFAULT_STATS_PATH)

    def publish() -> None:
        try:
            write_counters(stats_path, front.counters())
        except OSError:
            pass                                        # nowhere to write them: the tier works without

    if stats_path:
        chores.append((STATS_WRITE_S, publish))
    log.info("storage tier: write %s; index %s; guard %s; last use marked on the files %s; counters %s", settings.write,
             f"on, {len(index)} chunks named in {index.directory}" if index is not None else "off",
             f"on, the GPU computes a chunk in {guard.gpu_ms_per_chunk:g} ms" if guard.enabled else "off",
             "yes" if path_of is not None else ("no (the wrapped tier keeps no file per chunk)" if settings.mark_used else "no (mark_used is off)"),
             stats_path or "not written")
    return front, chores


class Background(threading.Thread):
    """Runs the tier's chores beside the scheduler: each one when it is due, none of them fatal."""

    def __init__(self, front: TierFront, chores: list[Chore], clock: Callable[[], float] = time.monotonic):
        super().__init__(daemon=True, name="fhr3-storage-tier")
        self.front, self._clock = front, clock
        self._due = [[0.0, every_s, run] for every_s, run in chores]
        self._stop_ev = threading.Event()

    def once(self) -> float:
        """Run what is due. Returns the seconds until something is due again."""
        now = self._clock()
        for chore in self._due:
            if now >= chore[0]:
                chore[0] = now + chore[1]
                try:
                    chore[2]()
                except Exception:                       # a chore that fails must not stop the others
                    self.front.stats["chore_errors"] += 1
                    if self.front.stats["chore_errors"] <= 5:
                        log.exception("storage tier: a background task failed; it is tried again later")
        if not self._due:
            return 60.0
        return max(0.05, min(chore[0] for chore in self._due) - self._clock())

    def run(self) -> None:
        while not self._stop_ev.wait(self.once()):
            pass

    def stop(self) -> None:
        self._stop_ev.set()


try:                                                    # only inside a vLLM installation
    import numpy as np
    from vllm.v1.kv_offload.tiering.base import JobResult, SecondaryTierManager
    from vllm.v1.kv_offload.tiering.factory import SecondaryTierFactory
except ImportError:                                     # pragma: no cover - the vendored copy has no tiering
    SecondaryTierManager = None                         # type: ignore[assignment,misc]
try:                                                    # after v0.34.0: a tier can decline stores up front
    from vllm.v1.kv_offload.tiering.base import SecondaryTierRequestContext
except ImportError:                                     # pragma: no cover - v0.34.0 and the vendored copy
    SecondaryTierRequestContext = None                  # type: ignore[assignment,misc]
try:                                                    # the answers a tier gives to a lookup
    from vllm.v1.kv_offload.base import LookupResult
except ImportError:                                     # pragma: no cover - the vendored stand-in has none
    LookupResult = None                                 # type: ignore[assignment,misc]

if SecondaryTierManager is not None:                    # pragma: no cover - needs a vLLM installation

    def _narrowed(job_metadata, keys: list, chunk_ids: list):
        ids = np.asarray(chunk_ids, dtype=np.asarray(job_metadata.chunk_ids).dtype)
        return dataclasses.replace(job_metadata, keys=keys, chunk_ids=ids)

    def _nothing_written(job_id):
        return JobResult(job_id=job_id, success=True, transfer_bytes=0)

    class SecondWriteTier(SecondaryTierManager):
        def __init__(self, offloading_spec, primary_kv_view, tier_type, backpressure_detector=None,
                     inner: dict | None = None, **extra):
            if not inner or "type" not in inner:
                raise ValueError('SecondWriteTier needs "inner": the tier it wraps, for example {"type": "fs", ...}')
            settings = TierSettings.take(extra)
            if settings.answers_lookups and LookupResult is None:
                raise ValueError("SecondWriteTier: this vLLM has no vllm.v1.kv_offload.base.LookupResult, which "
                                 '"index" and "gpu_compute_ms_per_chunk" answer lookups with; leave both out')
            # The base class takes more arguments on newer vLLM (access_mode): pass on what it knows.
            known = inspect.signature(SecondaryTierManager.__init__).parameters
            super().__init__(offloading_spec, primary_kv_view, tier_type, backpressure_detector,
                             **{k: v for k, v in extra.items() if k in known})
            self._inner = SecondaryTierFactory.create_secondary_tier(dict(inner), primary_kv_view, offloading_spec)
            self.locality = self._inner.locality
            # Report hits and events as the wrapped tier would.
            self.medium = self._inner.medium
            if hasattr(self._inner, "cache_hit_source"):
                self.cache_hit_source = self._inner.cache_hit_source
            self._front, chores = make_front(
                self._inner, inner, settings, hit=getattr(LookupResult, "HIT", None),
                miss=getattr(LookupResult, "MISS", None), done=_nothing_written, narrow=_narrowed)
            self._background = Background(self._front, chores)
            self._background.start()

        medium = None

        @property
        def written(self) -> int:
            return self._front.stats["written"]

        @property
        def skipped(self) -> int:
            return self._front.stats["skipped"]

        def lookup(self, key, req_context):
            return self._front.lookup(key, req_context)

        def submit_store(self, job_metadata) -> None:
            self._front.submit_store(job_metadata)

        def submit_load(self, job_metadata) -> None:
            self._front.submit_load(job_metadata)

        def get_finished_jobs(self):
            return self._front.get_finished_jobs()

        def has_pending_work(self) -> bool:
            return self._front.has_pending_work()

        def take_events(self):
            return self._inner.take_events()

        def touch(self, keys, req_context) -> None:     # vLLM 0.33 calls this; 0.34 has no such method on a tier
            self._front.touch(keys, req_context)

        def on_new_request(self, req_context):
            ctx = self._inner.on_new_request(req_context)
            if SecondaryTierRequestContext is not None and declines_stores(req_context.kv_transfer_params):
                ctx = SecondaryTierRequestContext(policy=ctx.policy, receives_stores=False)
            return ctx                                  # on v0.34.0 submit_store drops them instead

        def on_request_finished(self, req_context) -> None:
            self._inner.on_request_finished(req_context)

        def serve_external_requests(self, parent) -> None:
            self._inner.serve_external_requests(parent)

        def on_schedule_end(self, context) -> None:
            self._inner.on_schedule_end(context)

        def drain_jobs(self) -> None:
            self._inner.drain_jobs()

        def shutdown(self) -> None:
            self._background.stop()
            self._front.close()
            self._inner.shutdown()

        def get_stats(self):
            return self._inner.get_stats()
