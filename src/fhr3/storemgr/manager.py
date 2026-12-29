"""Decide what to delete, then delete it.

``plan`` is the whole policy: a pure function from a listing, a configuration and a time to
an ordered list of deletions. ``StoreManager.run_once`` lists the store, plans, carries the
plan out through the backend and reports what happened. Keeping the two apart lets every
policy be tested without a filesystem.

The policies, in the order their deletions are carried out when ``max_delete_per_run`` cuts
a run short:

1. ``purge``   everything under a ``purge_prefixes`` entry (tenant offboarding)
2. ``config``  every top-level configuration that is not in ``keep_configs`` and has been
               idle for ``config_grace_s``
3. ``age``     objects not used within the effective time-to-live
4. ``size``    least recently used objects, once what the first three leave behind exceeds
               ``max_bytes``, until it is down to ``max_bytes * low_watermark``

An object is counted under the first policy that claims it. No policy deletes an object
used within ``min_age_s``.

Two kinds of file in a store are not KV and are treated apart (``is_config_record``,
``is_index_record``): the record an engine writes once per configuration, and the manifest that
FHR's storage tier keeps of what the store holds (``index``).
"""

from __future__ import annotations

import dataclasses
import json
import logging
import random
import re
import time
from collections import Counter
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Callable, Iterable, Sequence

from .backends import Backend, DeleteResult, ObjectInfo
from .config import StoreConfig
from .index import INDEX_DIR_NAME

log = logging.getLogger(__name__)

#: A run that fails on every object would otherwise put every key in its report.
MAX_REPORTED_ERRORS = 20

#: A part found at more than this many times its share of the budget means the manager is behind.
#: Between two visits a part grows by what the engines wrote to it, so some excess is normal.
BEHIND_FILL = 1.5

# vLLM writes one directory per rank beside the configuration's own: <model>_<digest>_r<rank>.
# The digest is hexadecimal, so a trailing _r<digits> can only be a rank.
_RANK_SUFFIX = re.compile(r"_r\d+$")


class Reason(str, Enum):
    """Why an object is deleted. Declared in the order the policies take precedence."""

    PURGE = "purge"
    CONFIG = "config"
    AGE = "age"
    SIZE = "size"


@dataclass(frozen=True)
class Deletion:
    obj: ObjectInfo
    reason: Reason


@dataclass(frozen=True)
class Plan:
    """What one run should delete, in order, and what it deliberately leaves."""

    objects: int
    total_bytes: int
    deletions: tuple[Deletion, ...]
    skipped_recent: int
    """Objects that purge, configuration change or ageing claimed, kept by ``min_age_s``."""
    deferred: int
    """Deletions left for the next run by ``max_delete_per_run``."""


@dataclass(frozen=True)
class Report:
    """What one run did. In a dry run, what it would have done."""

    started_at: float
    dry_run: bool
    objects_before: int
    bytes_before: int
    objects_after: int
    bytes_after: int
    deleted_objects: dict[str, int]
    """Objects deleted, by reason. Every reason is present, so the shape never changes."""
    deleted_bytes: dict[str, int]
    missing: int
    """Planned deletions that were already gone. Not an error."""
    skipped_recent: int
    """``Plan.skipped_recent`` plus the objects that were used between listing and deletion."""
    deferred: int
    dirs_removed: int
    effective_ttl_s: float | None
    """The time-to-live applied, which is ``ttl_s`` raised to its floor. None: no ageing."""
    scanned_fraction: float
    """Share of the store this run examined (1 over ``scan_shards``). Object and byte counts
    are of that share; divide by it to estimate the store."""
    part_fill: float | None
    """``bytes_before`` over this part's share of ``max_bytes``: 1.0 is exactly on budget.
    None without a size budget, or when the listing failed."""
    behind: bool
    """True when the part examined held more than ``BEHIND_FILL`` times its share: the engines
    are writing faster than this manager deletes, or its runs are too far apart, and the store
    as a whole is over its budget by about that factor."""
    error_count: int
    errors: tuple[str, ...]
    """The first ``MAX_REPORTED_ERRORS`` errors; ``error_count`` counts all of them."""
    stopped: bool = False
    """True when the process was asked to stop before this run had done all it planned. The
    deletions it did not try are counted in ``deferred``; directories that its deletions
    emptied may be left."""
    deletions: tuple[Deletion, ...] = field(default=(), repr=False)
    """The objects deleted (dry run: that would be). Not in ``to_dict``: it can be long."""

    def to_dict(self) -> dict[str, Any]:
        return {f.name: getattr(self, f.name)
                for f in dataclasses.fields(self) if f.name != "deletions"}

    def to_json(self) -> str:
        """The report as one line of JSON."""
        return json.dumps(self.to_dict(), separators=(",", ":"))


def config_name(key: str) -> str | None:
    """The configuration a key belongs to, or None for a file directly under the root.

    A configuration is its top-level directory and its per-rank siblings: both
    ``<model>_<digest>/`` and ``<model>_<digest>_r<rank>/`` belong to ``<model>_<digest>``.
    The manifest's directory is not a configuration: it describes all of them.
    """
    top, slash, _ = key.partition("/")
    return _RANK_SUFFIX.sub("", top) if slash and top != INDEX_DIR_NAME else None


def is_config_record(key: str) -> bool:
    """True for ``<configuration>/config.json``, the record an engine writes once on first start.

    It is not KV and nothing rewrites it, so it goes only when its whole configuration goes
    (a purge, or a configuration change), never for being old or to make room.
    """
    top, slash, rest = key.partition("/")
    return bool(slash) and rest == "config.json"


def is_index_record(key: str) -> bool:
    """True for a file of the manifest that FHR's storage tier keeps (``index``).

    A manifest segment says which objects the store holds. It is deleted by age exactly as they
    are: a segment was last written when the newest object it names was, so once the segment is
    past the time-to-live, so is every object in it. It is never deleted to make room, which
    would hide objects that are still there from every pod that starts afterwards, and never as
    part of a configuration, which it is not.
    """
    return INDEX_DIR_NAME in key.split("/")[:-1]


def is_kv(key: str) -> bool:
    """True for an object that holds KV: neither a configuration record nor a manifest file."""
    return not is_config_record(key) and not is_index_record(key)


def stale_configs(objects: Iterable[ObjectInfo], config: StoreConfig,
                  now: float) -> frozenset[str]:
    """Configurations to delete: not kept, and with nothing used within the grace period.

    The newest object speaks for the whole configuration, so that replicas still running
    the old configuration during a rollout keep all of it, not only its recent objects.
    """
    if not config.keep_configs:
        return frozenset()
    keep = {_RANK_SUFFIX.sub("", name) for name in config.keep_configs}
    newest: dict[str, float] = {}
    for obj in objects:
        name = config_name(obj.key)
        if name is not None and name not in keep:
            newest[name] = max(newest.get(name, obj.last_used), obj.last_used)
    return frozenset(name for name, used in newest.items() if now - used > config.config_grace_s)


def plan(objects: Iterable[ObjectInfo], config: StoreConfig, now: float, fraction: float = 1.0) -> Plan:
    """Apply every policy to a listing. Pure: the same inputs give the same plan.

    ``fraction`` is the share of the store the listing covers (one part in ``scan_shards``):
    the size budget is applied to the listing in that proportion.
    """
    ordered = sorted(objects, key=lambda obj: (obj.last_used, obj.key))     # least recent first
    total = sum(obj.size for obj in ordered)
    stale = stale_configs(ordered, config, now)
    claimed: dict[Reason, list[Deletion]] = {reason: [] for reason in Reason}
    unclaimed: list[ObjectInfo] = []
    skipped = 0
    for obj in ordered:
        reason = _claim(obj, config, stale, now)
        if reason is None:
            unclaimed.append(obj)
        elif _is_recent(obj, config, now):
            skipped += 1
        else:
            claimed[reason].append(Deletion(obj, reason))
    left = total - sum(d.obj.size for group in claimed.values() for d in group)
    evictable = [obj for obj in unclaimed if is_kv(obj.key)]
    claimed[Reason.SIZE] = _over_budget(evictable, left, config, now, fraction)
    wanted = [d for reason in Reason for d in claimed[reason]]
    allowed = wanted[:config.max_delete_per_run]
    return Plan(objects=len(ordered), total_bytes=total, deletions=tuple(allowed),
                skipped_recent=skipped, deferred=len(wanted) - len(allowed))


def _claim(obj: ObjectInfo, config: StoreConfig, stale: frozenset[str],
           now: float) -> Reason | None:
    """The policies that judge an object on its own: purge, configuration change and age."""
    if any(_is_under(obj.key, prefix) for prefix in config.purge_prefixes):
        return Reason.PURGE
    if config_name(obj.key) in stale:
        return Reason.CONFIG
    ttl = config.effective_ttl_s
    if ttl is not None and now - obj.last_used > ttl and not is_config_record(obj.key):
        return Reason.AGE
    return None


def _is_under(key: str, prefix: str) -> bool:
    """True if ``key`` is ``prefix`` or inside it. Whole path components only, so purging
    ``tenant-a`` leaves ``tenant-ab`` alone."""
    return key == prefix or key.startswith(prefix + "/")


def _is_recent(obj: ObjectInfo, config: StoreConfig, now: float) -> bool:
    """True if the object may still be being written, or was only just used.

    An object dated in the future (clock skew between writers and the manager) counts as
    recent: its age cannot be known, so it is kept.
    """
    return now - obj.last_used < config.min_age_s


def _over_budget(lru: Sequence[ObjectInfo], total: int, config: StoreConfig,
                 now: float, fraction: float = 1.0) -> list[Deletion]:
    """The size policy: nothing until the budget is exceeded, then down to the low watermark.

    ``lru`` is least recently used first; ``total`` is the store's size once the other
    policies' deletions are done.
    """
    if config.max_bytes is None or total <= config.max_bytes * fraction:
        return []
    target = config.max_bytes * fraction * config.low_watermark
    out: list[Deletion] = []
    for obj in lru:
        # Stop at the first recent object: everything after it is more recent still.
        if total <= target or _is_recent(obj, config, now):
            break
        out.append(Deletion(obj, Reason.SIZE))
        total -= obj.size
    return out


def _tried(result: DeleteResult) -> set[str]:
    """The keys a deletion was attempted for, whatever came of it."""
    return set(result.deleted).union(result.missing, result.changed, (key for key, _ in result.errors))


class StoreManager:
    """Keeps one store within its configured limits. Call ``run_once`` on a schedule."""

    def __init__(self, config: StoreConfig, backend: Backend,
                 clock: Callable[[], float] = time.time,
                 choose_shard: Callable[[int], int] = random.randrange) -> None:
        self._config = config
        self._backend = backend
        self._clock = clock
        self._choose_shard = choose_shard
        self._next_shard: int | None = None

    def _shard(self, shards: int) -> int:
        """The part to examine now: a random first one, then each in turn.

        Taking the parts in turn bounds how long any one waits (a random choice each run leaves
        some part unvisited for several times that long). The random start keeps a manager that
        is restarted often, or run once from a schedule, from always examining the same part.
        """
        if self._next_shard is None or self._next_shard >= shards:
            self._next_shard = self._choose_shard(shards) % shards
        shard = self._next_shard
        self._next_shard = (shard + 1) % shards
        return shard

    def run_once(self) -> Report:
        """List, plan, delete, report. A fault in the store is reported, not raised.

        If the process is asked to stop while the store is listed, ``StopAsked`` is raised
        (it is not an ``Exception``): nothing was deleted and there is nothing to report. If
        it is asked to stop later and that cuts the run short (deletions not tried, or emptied
        directories not removed), the report is of what was done until then, with ``stopped``
        true. A stop that comes when the work is done, or in a dry run after the listing,
        changes nothing in the report.
        """
        now = self._clock()
        shards = self._config.scan_shards if hasattr(self._backend, "SHARD_DEPTH") else 1
        try:
            if shards > 1:
                listing = list(self._backend.list(shard=(self._shard(shards), shards)))
            else:
                listing = list(self._backend.list())
        except Exception as exc:    # each backend raises its own kind; none may stop a schedule
            # Delete nothing without a full listing: the store's size and each
            # configuration's newest object would both be guesses.
            nothing = Plan(objects=0, total_bytes=0, deletions=(), skipped_recent=0, deferred=0)
            failure = DeleteResult(errors=[("list", f"{type(exc).__name__}: {exc}")])
            return self._report(now, nothing, failure, dirs_removed=0, listed=False)
        planned = plan(listing, self._config, now, fraction=1.0 / shards)
        result, dirs_removed = self._execute(planned.deletions)
        report = self._report(now, planned, result, dirs_removed, shards)
        if report.behind:
            log.warning(
                "the part of the store examined holds %.1f times its share of the budget (about %d bytes "
                "in the whole store against max_bytes %d): deletions are not keeping up with writes. Raise "
                "workers or max_ops_per_s, run more often, write less (write on second computation), or "
                "raise max_bytes", report.part_fill, round(report.bytes_before * shards), self._config.max_bytes)
        return report

    def _execute(self, deletions: Sequence[Deletion]) -> tuple[DeleteResult, int]:
        """Carry out the plan; in a dry run, pretend every deletion succeeded."""
        verb = "would delete" if self._config.dry_run else "delete"
        for d in deletions:
            log.debug("%s %s (%s, %d bytes)", verb, d.obj.key, d.reason.value, d.obj.size)
        if self._config.dry_run:
            return DeleteResult(deleted=[d.obj.key for d in deletions]), 0
        result = self._backend.delete([d.obj for d in deletions])
        if result.stopped:
            # The run's report then counts what was deleted until the stop. What those deletions
            # emptied is left: removing it is not worth holding the process.
            log.warning("asked to stop during the deletions: %d of the %d planned were tried; the "
                        "others are left for a later run%s", len(_tried(result)), len(deletions),
                        "; the directories that were emptied were not removed"
                        if hasattr(self._backend, "SHARD_DEPTH") else "")
            return result, 0
        dirs_removed = self._backend.remove_empty_dirs(result.deleted + result.missing)
        if getattr(self._backend, "left_directories", False):
            result.stopped = True
            log.warning("asked to stop while the directories that the deletions emptied were being "
                        "removed: %d were removed; a later run does not come back to the others",
                        dirs_removed)
        return result, dirs_removed

    def _report(self, now: float, planned: Plan, result: DeleteResult,
                dirs_removed: int, shards: int = 1, listed: bool = True) -> Report:
        budget = self._config.max_bytes
        fill = planned.total_bytes * shards / budget if (listed and budget) else None
        deleted_keys = set(result.deleted)
        gone_keys = deleted_keys.union(result.missing)
        deleted = tuple(d for d in planned.deletions if d.obj.key in deleted_keys)
        tried = _tried(result)
        untried = sum(1 for d in planned.deletions if d.obj.key not in tried) if result.stopped else 0
        count: Counter[Reason] = Counter()
        size: Counter[Reason] = Counter()
        for d in deleted:
            count[d.reason] += 1
            size[d.reason] += d.obj.size
        return Report(
            started_at=now,
            dry_run=self._config.dry_run,
            objects_before=planned.objects,
            bytes_before=planned.total_bytes,
            objects_after=planned.objects - len(gone_keys),
            bytes_after=planned.total_bytes
            - sum(d.obj.size for d in planned.deletions if d.obj.key in gone_keys),
            deleted_objects={reason.value: count[reason] for reason in Reason},
            deleted_bytes={reason.value: size[reason] for reason in Reason},
            missing=len(result.missing),
            skipped_recent=planned.skipped_recent + len(result.changed),
            deferred=planned.deferred + untried,
            dirs_removed=dirs_removed,
            effective_ttl_s=self._config.effective_ttl_s,
            scanned_fraction=1.0 / shards,
            part_fill=None if fill is None else round(fill, 3),
            behind=fill is not None and fill > BEHIND_FILL,
            error_count=len(result.errors),
            errors=tuple(f"{key}: {why}" for key, why in result.errors[:MAX_REPORTED_ERRORS]),
            stopped=result.stopped,
            deletions=deleted,
        )
