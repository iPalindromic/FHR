"""Configuration of the store manager: one JSON file per managed store.

Example for a vLLM ``fs`` tier on a shared volume::

    {
      "backend": "fs",
      "root": "/mnt/kv-store/prod/tenant-a",
      "max_bytes": 2000000000000,
      "low_watermark": 0.9,
      "ttl_s": 172800,
      "keep_configs": ["meta-llama_Llama-3.1-70B-Instruct_3f9a1c2b"],
      "config_grace_s": 86400,
      "purge_prefixes": [],
      "atime_reliable": false,
      "min_age_s": 300,
      "max_delete_per_run": 100000,
      "dry_run": false
    }

For an S3-compatible ``obj`` tier set ``"backend": "s3"`` and, in place of ``root``, give
``"bucket"`` and optionally ``"prefix"`` and ``"endpoint_url"``.

Each policy has its own switch: ``max_bytes`` null turns the size budget off, ``ttl_s`` null
turns ageing off, an empty ``keep_configs`` turns configuration cleanup off, and an empty
``purge_prefixes`` turns tenant offboarding off. With every switch off a run only measures.

Validation is strict (unknown fields and wrong types are errors) because a misspelt field in
the configuration of a deleting job either disables a policy silently or deletes the wrong
thing.
"""

from __future__ import annotations

import dataclasses
import difflib
import json
import math
import os
from dataclasses import dataclass
from typing import Any

BACKENDS = ("fs", "s3")
_BACKEND_CHOICES = " or ".join(repr(name) for name in BACKENDS)

#: The time-to-live is floored at one hour.
MIN_TTL_S = 3600.0
#: Floor when the last-used time is really the write time (see ``uses_write_time``). A day
#: keeps an object that is read constantly from being rewritten more than once a day.
MIN_TTL_WRITE_TIME_S = 86400.0


class ConfigError(ValueError):
    """The store manager's configuration is unusable. The message says which field and why."""


@dataclass(frozen=True)
class StoreConfig:
    """Where the store is and which policies apply to it. Validated on construction."""

    backend: str
    """``"fs"`` for a directory tree, ``"s3"`` for an S3-compatible bucket."""
    root: str | None = None
    """fs: absolute path of the directory to manage. Nothing outside it is touched."""
    bucket: str | None = None
    """s3: bucket name."""
    prefix: str = ""
    """s3: key prefix to manage, treated as a directory (``a/b`` means ``a/b/``)."""
    endpoint_url: str | None = None
    """s3: endpoint of an S3-compatible service; null for AWS."""
    max_bytes: int | None = None
    """Size budget in bytes; null turns the size policy off."""
    low_watermark: float = 0.9
    """Once over budget, delete down to ``max_bytes * low_watermark`` so that the next few
    writes do not put the store straight back over."""
    ttl_s: float | None = None
    """Delete objects not used for this long; null turns ageing off. Raised to the floor
    (``effective_ttl_s``) when set below it."""
    keep_configs: tuple[str, ...] = ()
    """Names of the current configurations (``<model>_<digest>``). Every other top-level
    configuration is deleted after ``config_grace_s``. Empty turns the policy off."""
    config_grace_s: float = 86400.0
    """How long a configuration outside ``keep_configs`` may sit idle before it is deleted,
    so replicas still running the old configuration during a rollout keep their store."""
    purge_prefixes: tuple[str, ...] = ()
    """Sub-paths of the store to delete entirely (tenant offboarding)."""
    atime_reliable: bool = False
    """fs: True if the volume updates access times on every read (``strictatime``)."""
    min_age_s: float = 300.0
    """Never delete an object written or used more recently than this."""
    max_delete_per_run: int = 100_000
    """Upper bound on deletions in one run; the rest is left for the next run."""
    workers: int = 32
    """fs: threads used to list and delete. Each waits on the filesystem, so more is faster
    on a network volume until the volume's metadata server is the limit."""
    scan_shards: int = 1
    """fs: examine one part in this many of the store per run, a different part each run,
    and hold that part to its share of ``max_bytes``. A full listing costs several metadata
    operations per object; on a volume that the engines are writing to, that load competes
    with them. vLLM names directories by hash, so any part is a fair sample of the whole."""
    max_ops_per_s: float | None = None
    """fs: upper bound on the manager's own filesystem operations per second (directory
    reads, stats, deletes). None: no limit. Set it to a small share of the volume's metadata
    capacity."""
    dry_run: bool = False
    """Plan and report, delete nothing."""

    def __post_init__(self) -> None:
        _check_location(self)
        _check_policies(self)
        _set(self, "keep_configs", _config_names(self.keep_configs))
        _set(self, "purge_prefixes", _purge_prefixes(self.purge_prefixes))

    @property
    def uses_write_time(self) -> bool:
        """True when an object's last-used time is its write time, not its last read.

        That is always so on S3, which records only LastModified, and on a filesystem unless
        the operator vouches for access times.
        """
        return not self.atime_reliable

    @property
    def effective_ttl_s(self) -> float | None:
        """The time-to-live after the floor is applied, or None when ageing is off.

        The floor is raised rather than the value rejected because ``ttl_s`` is typically
        derived from measured return gaps, which know nothing about how the store's volume
        records access.
        """
        if self.ttl_s is None:
            return None
        return max(float(self.ttl_s), MIN_TTL_WRITE_TIME_S if self.uses_write_time else MIN_TTL_S)


_FIELDS = tuple(f.name for f in dataclasses.fields(StoreConfig))


def from_dict(data: Any) -> StoreConfig:
    """Build a StoreConfig from parsed JSON, rejecting unknown and missing fields."""
    if not isinstance(data, dict):
        raise ConfigError(f"the configuration must be a JSON object, got {type(data).__name__}")
    for name in data:
        if name not in _FIELDS:
            raise ConfigError(f"unknown field {name!r}{_suggestion(name)}")
    if "backend" not in data:
        raise ConfigError(f"missing field 'backend': {_BACKEND_CHOICES}")
    return StoreConfig(**data)


def load(path: str | os.PathLike[str]) -> StoreConfig:
    """Read and validate a JSON configuration file."""
    try:
        with open(path, encoding="utf-8") as handle:
            data = json.load(handle)
    except OSError as exc:
        raise ConfigError(f"cannot read configuration {os.fspath(path)!r}: {exc.strerror}") from exc
    except ValueError as exc:       # malformed JSON, or bytes that are not UTF-8
        raise ConfigError(f"configuration {os.fspath(path)!r} is not valid JSON: {exc}") from exc
    return from_dict(data)


def _suggestion(name: str) -> str:
    close = difflib.get_close_matches(name, _FIELDS, n=1)
    return f"; did you mean {close[0]!r}?" if close else f"; valid fields: {', '.join(_FIELDS)}"


def _set(config: StoreConfig, name: str, value: Any) -> None:
    object.__setattr__(config, name, value)      # the dataclass is frozen; this normalises once


def _require(ok: bool, field: str, expected: str, got: Any) -> None:
    """Raise an error that names the field, says what it takes and shows what it was given."""
    if not ok:
        raise ConfigError(f"{field} must be {expected}, got {got!r}")


def _is_number(value: Any) -> bool:
    """A finite JSON number. ``True`` is not a number even though Python says it is an int."""
    return _is_int(value) or (isinstance(value, float) and math.isfinite(value))


def _is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_text(value: Any) -> bool:
    return isinstance(value, str) and value != ""


def _check_location(c: StoreConfig) -> None:
    _require(c.backend in BACKENDS, "backend", _BACKEND_CHOICES, c.backend)
    _require(isinstance(c.atime_reliable, bool), "atime_reliable", "true or false",
             c.atime_reliable)
    if c.backend == "fs":
        _check_fs_location(c)
    else:
        _check_s3_location(c)


def _check_fs_location(c: StoreConfig) -> None:
    _require(_is_text(c.root) and os.path.isabs(c.root), "root",
             "the absolute path of the store directory", c.root)
    # No store is the whole filesystem, and the slip would be an expensive one.
    path = os.path.normpath(c.root)
    _require(os.path.dirname(path) != path, "root", "a directory, not the filesystem root", c.root)
    for name in ("bucket", "prefix", "endpoint_url"):
        _require(not getattr(c, name), name, "left out: it belongs to backend 's3'",
                 getattr(c, name))


def _check_s3_location(c: StoreConfig) -> None:
    _require(_is_text(c.bucket), "bucket", "the name of the bucket", c.bucket)
    _require(isinstance(c.prefix, str), "prefix", "a string", c.prefix)
    _require(c.endpoint_url is None or _is_text(c.endpoint_url), "endpoint_url",
             "a URL, or null for AWS", c.endpoint_url)
    _require(c.root is None, "root", "left out: it belongs to backend 'fs'", c.root)
    _require(not c.atime_reliable, "atime_reliable",
             "false with backend 's3', which records LastModified and nothing else",
             c.atime_reliable)


def _check_policies(c: StoreConfig) -> None:
    _require(c.max_bytes is None or (_is_int(c.max_bytes) and c.max_bytes > 0), "max_bytes",
             "a positive whole number of bytes, or null for no budget", c.max_bytes)
    _require(_is_number(c.low_watermark) and 0 < c.low_watermark <= 1, "low_watermark",
             "a fraction of max_bytes, above 0 and at most 1", c.low_watermark)
    _require(c.ttl_s is None or (_is_number(c.ttl_s) and c.ttl_s > 0), "ttl_s",
             "a positive number of seconds, or null for no ageing", c.ttl_s)
    _require(_is_number(c.config_grace_s) and c.config_grace_s >= 0, "config_grace_s",
             "a number of seconds, 0 or more", c.config_grace_s)
    _require(_is_number(c.min_age_s) and c.min_age_s >= 0, "min_age_s",
             "a number of seconds, 0 or more", c.min_age_s)
    _require(_is_int(c.max_delete_per_run) and c.max_delete_per_run >= 1, "max_delete_per_run",
             "a whole number, 1 or more", c.max_delete_per_run)
    _require(_is_int(c.workers) and c.workers >= 1, "workers", "a whole number, 1 or more", c.workers)
    _require(_is_int(c.scan_shards) and 1 <= c.scan_shards <= 4096, "scan_shards",
             "a whole number from 1 to 4096", c.scan_shards)
    _require(c.max_ops_per_s is None or (_is_number(c.max_ops_per_s) and c.max_ops_per_s > 0), "max_ops_per_s",
             "a positive number, or null for no limit", c.max_ops_per_s)
    _require(isinstance(c.dry_run, bool), "dry_run", "true or false", c.dry_run)


def _strings(value: Any, field: str) -> list[str]:
    _require(isinstance(value, (list, tuple)) and all(isinstance(v, str) for v in value),
             field, "a list of strings", value)
    return list(value)


def _config_names(value: Any) -> tuple[str, ...]:
    names = _strings(value, "keep_configs")
    for name in names:
        _require(name not in ("", ".", "..") and "/" not in name, "each keep_configs entry",
                 "a top-level directory name such as 'model_3f9a1c2b'", name)
    return tuple(names)


def _purge_prefixes(value: Any) -> tuple[str, ...]:
    return tuple(_purge_prefix(p) for p in _strings(value, "purge_prefixes"))


def _purge_prefix(value: str) -> str:
    """Normalise one purge prefix, refusing any that could name the root or leave it."""
    field = "each purge_prefixes entry"
    _require(not value.startswith("/"), field, "relative to the store root, not absolute", value)
    parts = value.rstrip("/").split("/")
    _require(".." not in parts, field, "free of '..'", value)
    _require("" not in parts and "." not in parts, field,
             "a sub-path of the store such as 'tenant-a'", value)
    return "/".join(parts)
