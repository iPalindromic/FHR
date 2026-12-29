"""Tests for fhr3.storemgr: configuration, planning, both backends, the manager and the CLI.

The planner is tested on plain ``ObjectInfo`` lists. The filesystem backend runs on
``tmp_path`` with times set by ``os.utime``. The S3 backend runs against ``FakeS3``, an
in-memory stand-in for a boto3 client; nothing here touches the network.
"""

from __future__ import annotations

import json
import logging
import os
import random
import subprocess
import sys
import time
import types
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import pytest

from fhr3.storemgr import (
    ConfigError,
    DeleteResult,
    FsBackend,
    ObjectInfo,
    Reason,
    Report,
    S3Backend,
    StoreConfig,
    StoreManager,
    cli,
    config as config_module,
    from_dict,
    load,
    make_backend,
    plan,
)
from fhr3.storemgr.manager import MAX_REPORTED_ERRORS, config_name

NOW = 1_800_000_000.0
MINUTE = 60
HOUR = 3600
DAY = 86400


# ---------------------------------------------------------------- helpers


def cfg(**overrides: Any) -> StoreConfig:
    return StoreConfig(**{"backend": "fs", "root": "/store", **overrides})


def obj(key: str, size: int = 10, age: float = 2 * DAY) -> ObjectInfo:
    return ObjectInfo(key, size, NOW - age)


def planned(objects: list[ObjectInfo], **overrides: Any) -> list[tuple[str, str]]:
    """The plan as ``(key, reason)`` pairs, in order."""
    return [(d.obj.key, d.reason.value) for d in plan(objects, cfg(**overrides), NOW).deletions]


def put(root: Path, key: str, size: int = 10, age: float = 2 * DAY,
        read_age: float | None = None, now: float = NOW) -> Path:
    """Create an object written ``age`` seconds ago and last read ``read_age`` seconds ago."""
    path = root / key
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"k" * size)
    os.utime(path, (now - (age if read_age is None else read_age), now - age))
    return path


def fs_manager(root: Path, **overrides: Any) -> StoreManager:
    config = StoreConfig(**{"backend": "fs", "root": str(root), **overrides})
    return StoreManager(config, make_backend(config), clock=lambda: NOW)


def files(root: Path) -> set[str]:
    return {p.relative_to(root).as_posix() for p in root.rglob("*") if p.is_file()}


def dirs(root: Path) -> set[str]:
    return {p.relative_to(root).as_posix() for p in root.rglob("*") if p.is_dir()}


@pytest.fixture
def store(tmp_path: Path) -> Path:
    root = tmp_path / "store"
    root.mkdir()
    return root


class FakeS3:
    """The two boto3 client calls the backend uses, over a dict."""

    def __init__(self, page_size: int = 1000) -> None:
        self.objects: dict[str, tuple[int, datetime]] = {}
        self.page_size = page_size
        self.list_calls: list[dict[str, Any]] = []
        self.delete_calls: list[list[str]] = []
        self.denied: set[str] = set()
        self.failing_calls: set[int] = set()

    def put(self, key: str, size: int = 10, age: float = 2 * DAY) -> None:
        self.objects[key] = (size, datetime.fromtimestamp(NOW - age, tz=timezone.utc))

    def list_objects_v2(self, *, Bucket: str, Prefix: str = "",
                        ContinuationToken: str | None = None) -> dict[str, Any]:
        self.list_calls.append({"Bucket": Bucket, "Prefix": Prefix, "Token": ContinuationToken})
        keys = sorted(k for k in self.objects if k.startswith(Prefix))
        start = int(ContinuationToken or 0)
        page = keys[start:start + self.page_size]
        response: dict[str, Any] = {"IsTruncated": start + len(page) < len(keys)}
        if page:                                    # like S3, no "Contents" on an empty page
            response["Contents"] = [
                {"Key": k, "Size": self.objects[k][0], "LastModified": self.objects[k][1]}
                for k in page]
        if response["IsTruncated"]:
            response["NextContinuationToken"] = str(start + len(page))
        return response

    def delete_objects(self, *, Bucket: str, Delete: dict[str, Any]) -> dict[str, Any]:
        keys = [entry["Key"] for entry in Delete["Objects"]]
        self.delete_calls.append(keys)
        if len(self.delete_calls) in self.failing_calls:
            raise ConnectionError("connection reset")
        errors = [{"Key": k, "Code": "AccessDenied", "Message": "Access Denied"}
                  for k in keys if k in self.denied]
        for key in keys:
            if key not in self.denied:
                self.objects.pop(key, None)         # like S3, an absent key is not an error
        return {"Errors": errors} if errors else {}


# ---------------------------------------------------------------- configuration


def test_config_defaults_match_the_design():
    config = cfg()
    assert config.max_bytes is None and config.ttl_s is None
    assert config.keep_configs == () and config.purge_prefixes == ()
    assert config.low_watermark == 0.9
    assert config.config_grace_s == DAY
    assert config.atime_reliable is False
    assert config.min_age_s == 300
    assert config.max_delete_per_run == 100_000
    assert config.dry_run is False


def test_config_load_reads_json(tmp_path: Path):
    path = tmp_path / "store.json"
    path.write_text(json.dumps({
        "backend": "fs", "root": "/mnt/kv", "max_bytes": 1000, "ttl_s": 7200,
        "keep_configs": ["m_abc"], "purge_prefixes": ["tenant-a/"], "dry_run": True}))
    config = load(path)
    assert config.root == "/mnt/kv"
    assert config.max_bytes == 1000
    assert config.keep_configs == ("m_abc",)
    assert config.purge_prefixes == ("tenant-a",)       # normalised: no trailing slash
    assert config.dry_run is True


def test_config_example_in_the_docstring_is_valid():
    doc = config_module.__doc__
    example, _ = json.JSONDecoder().raw_decode(doc[doc.index("{"):])
    config = from_dict(example)
    assert config.backend == "fs" and config.max_bytes == 2_000_000_000_000
    assert set(example) >= {"max_bytes", "ttl_s", "keep_configs", "purge_prefixes"}


def test_config_s3():
    config = from_dict({"backend": "s3", "bucket": "kv", "prefix": "prod/a",
                        "endpoint_url": "http://minio:9000"})
    assert (config.bucket, config.prefix) == ("kv", "prod/a")
    assert config.endpoint_url == "http://minio:9000"


@pytest.mark.parametrize("data, fragment", [
    ([], "must be a JSON object"),
    ({"root": "/s"}, "missing field 'backend'"),
    ({"backend": "gcs"}, "backend must be 'fs' or 's3'"),
    ({"backend": "fs"}, "root must be the absolute path"),
    ({"backend": "fs", "root": "relative/dir"}, "root must be the absolute path"),
    ({"backend": "fs", "root": "/"}, "not the filesystem root"),
    ({"backend": "fs", "root": "/s", "bucket": "b"}, "bucket must be left out"),
    ({"backend": "s3"}, "bucket must be the name of the bucket"),
    ({"backend": "s3", "bucket": "b", "root": "/s"}, "root must be left out"),
    ({"backend": "s3", "bucket": "b", "atime_reliable": True}, "LastModified"),
    ({"backend": "fs", "root": "/s", "max_byte": 5}, "did you mean 'max_bytes'"),
    ({"backend": "fs", "root": "/s", "colour": 5}, "valid fields: backend, root"),
    ({"backend": "fs", "root": "/s", "max_bytes": 0}, "max_bytes must be a positive whole number"),
    ({"backend": "fs", "root": "/s", "max_bytes": 1.5}, "max_bytes must be"),
    ({"backend": "fs", "root": "/s", "max_bytes": True}, "max_bytes must be"),
    ({"backend": "fs", "root": "/s", "max_bytes": "1GB"}, "got '1GB'"),
    ({"backend": "fs", "root": "/s", "low_watermark": 0}, "low_watermark must be"),
    ({"backend": "fs", "root": "/s", "low_watermark": 1.1}, "low_watermark must be"),
    ({"backend": "fs", "root": "/s", "ttl_s": 0}, "ttl_s must be a positive number"),
    ({"backend": "fs", "root": "/s", "ttl_s": float("nan")}, "ttl_s must be"),
    ({"backend": "fs", "root": "/s", "config_grace_s": -1}, "config_grace_s must be"),
    ({"backend": "fs", "root": "/s", "min_age_s": -1}, "min_age_s must be"),
    ({"backend": "fs", "root": "/s", "max_delete_per_run": 0}, "max_delete_per_run must be"),
    ({"backend": "fs", "root": "/s", "dry_run": "yes"}, "dry_run must be true or false"),
    ({"backend": "fs", "root": "/s", "atime_reliable": 1}, "atime_reliable must be true or false"),
    ({"backend": "fs", "root": "/s", "keep_configs": "m_abc"}, "keep_configs must be a list"),
    ({"backend": "fs", "root": "/s", "keep_configs": ["a/b"]}, "top-level directory name"),
    ({"backend": "fs", "root": "/s", "keep_configs": [".."]}, "top-level directory name"),
    ({"backend": "fs", "root": "/s", "purge_prefixes": [5]}, "purge_prefixes must be a list"),
])
def test_config_rejects_with_a_helpful_message(data: Any, fragment: str):
    with pytest.raises(ConfigError) as error:
        from_dict(data)
    assert fragment in str(error.value)


@pytest.mark.parametrize("prefix, fragment", [
    ("/etc", "not absolute"),
    ("../other-store", "free of '..'"),
    ("tenant-a/../../etc", "free of '..'"),
    ("tenant-a/..", "free of '..'"),
    ("", "a sub-path of the store"),            # would purge the whole store
    (".", "a sub-path of the store"),
    ("a//b", "a sub-path of the store"),
])
def test_config_rejects_purge_prefixes_that_leave_or_name_the_root(prefix: str, fragment: str):
    with pytest.raises(ConfigError) as error:
        cfg(purge_prefixes=[prefix])
    assert fragment in str(error.value) and repr(prefix) in str(error.value)


def test_config_load_reports_unreadable_and_malformed_files(tmp_path: Path):
    with pytest.raises(ConfigError, match="cannot read configuration"):
        load(tmp_path / "absent.json")
    bad = tmp_path / "bad.json"
    bad.write_text("{not json")
    with pytest.raises(ConfigError, match="not valid JSON"):
        load(bad)


def test_ttl_floor_is_one_hour_when_access_times_are_reliable():
    assert cfg(atime_reliable=True, ttl_s=60).effective_ttl_s == HOUR
    assert cfg(atime_reliable=True, ttl_s=2 * HOUR).effective_ttl_s == 2 * HOUR


def test_ttl_floor_is_one_day_when_only_write_times_are_known():
    assert cfg(ttl_s=2 * HOUR).effective_ttl_s == DAY
    assert cfg(ttl_s=3 * DAY).effective_ttl_s == 3 * DAY
    assert StoreConfig(backend="s3", bucket="b", ttl_s=2 * HOUR).effective_ttl_s == DAY


def test_ttl_off_has_no_effective_value():
    assert cfg().effective_ttl_s is None


# ---------------------------------------------------------------- planning: size


def test_nothing_is_planned_when_every_policy_is_off():
    result = plan([obj("a.bin", age=400 * DAY), obj("b.bin")], cfg(), NOW)
    assert result.deletions == ()
    assert (result.objects, result.total_bytes) == (2, 20)


def test_size_budget_deletes_least_recently_used_down_to_the_low_watermark():
    objects = [obj(f"m_1_r0/{i:02d}.bin", size=10, age=(20 - i) * HOUR) for i in range(12)]
    # 120 bytes against a budget of 100: delete oldest-first until 90 or less remain.
    assert planned(objects, max_bytes=100) == [
        ("m_1_r0/00.bin", "size"), ("m_1_r0/01.bin", "size"), ("m_1_r0/02.bin", "size")]


def test_size_budget_low_watermark_is_configurable():
    objects = [obj(f"{i:02d}.bin", size=10, age=(20 - i) * HOUR) for i in range(12)]
    assert len(planned(objects, max_bytes=100, low_watermark=0.5)) == 7     # 120 -> 50
    assert len(planned(objects, max_bytes=100, low_watermark=1.0)) == 2     # 120 -> 100


def test_size_budget_does_nothing_until_the_budget_is_exceeded():
    at_budget = [obj(f"{i}.bin", size=10) for i in range(10)]
    assert planned(at_budget, max_bytes=100) == []          # between watermark and budget
    assert len(planned(at_budget + [obj("x.bin", size=1)], max_bytes=100)) == 2


def test_size_budget_breaks_timestamp_ties_by_name_whatever_the_listing_order():
    objects = [obj(name, size=40) for name in ("d.bin", "b.bin", "a.bin", "c.bin")]
    for _ in range(5):
        random.Random(_).shuffle(objects)
        assert planned(objects, max_bytes=100, low_watermark=0.5) == [
            ("a.bin", "size"), ("b.bin", "size"), ("c.bin", "size")]


def test_size_budget_never_takes_recent_objects_even_if_still_over():
    objects = [obj("old.bin", size=10, age=HOUR),
               obj("writing-1.bin", size=500, age=MINUTE),
               obj("writing-2.bin", size=500, age=0)]
    assert planned(objects, max_bytes=100) == [("old.bin", "size")]


def test_size_budget_counts_only_what_the_other_policies_leave():
    expired = [obj(f"old-{i}.bin", size=40, age=3 * DAY) for i in range(3)]
    live = [obj(f"live-{i}.bin", size=40, age=HOUR) for i in range(2)]
    # 200 bytes against 100, but ageing alone brings the store to 80.
    assert planned(expired + live, max_bytes=100, ttl_s=DAY) == [
        ("old-0.bin", "age"), ("old-1.bin", "age"), ("old-2.bin", "age")]


# ---------------------------------------------------------------- planning: age


def test_age_deletes_objects_unused_for_longer_than_the_ttl():
    objects = [obj("stale.bin", age=2 * DAY + 1), obj("exact.bin", age=2 * DAY),
               obj("fresh.bin", age=HOUR)]
    assert planned(objects, ttl_s=2 * DAY) == [("stale.bin", "age")]


def test_age_floor_of_one_hour_is_enforced():
    objects = [obj("a.bin", age=HOUR - 1), obj("b.bin", age=HOUR + 1)]
    assert planned(objects, ttl_s=1, atime_reliable=True) == [("b.bin", "age")]


def test_age_floor_of_one_day_is_enforced_when_only_write_times_are_known():
    objects = [obj("a.bin", age=DAY - 1), obj("b.bin", age=DAY + 1)]
    assert planned(objects, ttl_s=2 * HOUR) == [("b.bin", "age")]


def test_age_policy_is_off_without_a_ttl():
    assert planned([obj("ancient.bin", age=1000 * DAY)]) == []


# ---------------------------------------------------------------- planning: configurations


def test_config_name_groups_a_configuration_with_its_rank_directories():
    assert config_name("org_model_3f9a/config.json") == "org_model_3f9a"
    assert config_name("org_model_3f9a_r0/0ab/1c_g0/deadbeef.bin") == "org_model_3f9a"
    assert config_name("org_model_3f9a_r12/x.bin") == "org_model_3f9a"
    assert config_name("model_r2_3f9a/x.bin") == "model_r2_3f9a"       # _r2 is in the model name
    assert config_name("stray.bin") is None


def test_config_change_deletes_other_configurations_after_the_grace_period():
    objects = [
        obj("old_aaa/config.json", age=30 * DAY),
        obj("old_aaa_r0/000/00_g0/1.bin", age=2 * DAY),
        obj("old_aaa_r1/000/00_g0/1.bin", age=3 * DAY),
        obj("new_bbb/config.json", age=30 * DAY),
        obj("new_bbb_r0/000/00_g0/1.bin", age=5 * DAY),
        obj("stray.bin", age=90 * DAY),
    ]
    assert planned(objects, keep_configs=["new_bbb"]) == [
        ("old_aaa/config.json", "config"),
        ("old_aaa_r1/000/00_g0/1.bin", "config"),
        ("old_aaa_r0/000/00_g0/1.bin", "config"),
    ]


def test_config_change_spares_a_configuration_still_in_use():
    objects = [obj("old_aaa/config.json", age=30 * DAY),
               obj("old_aaa_r0/1.bin", age=10 * DAY),
               obj("old_aaa_r0/2.bin", age=DAY - 1)]           # newest object: within the grace
    assert planned(objects, keep_configs=["new_bbb"]) == []
    assert len(planned(objects, keep_configs=["new_bbb"], config_grace_s=HOUR)) == 3


def test_config_change_is_off_when_keep_configs_is_empty():
    assert planned([obj("old_aaa_r0/1.bin", age=400 * DAY)]) == []


def test_config_change_accepts_a_rank_directory_name_in_keep_configs():
    objects = [obj("new_bbb/config.json"), obj("new_bbb_r0/1.bin"), obj("new_bbb_r1/1.bin")]
    assert planned(objects, keep_configs=["new_bbb_r0"]) == []


def test_config_change_leaves_similarly_named_configurations_distinct():
    objects = [obj("model_aaa_r0/1.bin"), obj("model_aaab_r0/1.bin")]
    assert planned(objects, keep_configs=["model_aaa"]) == [("model_aaab_r0/1.bin", "config")]


# ---------------------------------------------------------------- planning: purge


def test_purge_deletes_whole_namespaces_and_matches_whole_path_components():
    objects = [obj("tenant-a/m_1/config.json", age=HOUR), obj("tenant-a/m_1_r0/1.bin", age=HOUR),
               obj("tenant-ab/m_1_r0/1.bin", age=HOUR),
               obj("shared/tenant-b/1.bin", age=HOUR), obj("shared/tenant-c/1.bin", age=HOUR)]
    assert sorted(planned(objects, purge_prefixes=["tenant-a", "shared/tenant-b/"])) == [
        ("shared/tenant-b/1.bin", "purge"),
        ("tenant-a/m_1/config.json", "purge"),
        ("tenant-a/m_1_r0/1.bin", "purge"),
    ]


def test_purge_leaves_recent_objects_for_the_next_run_and_says_so():
    objects = [obj("tenant-a/done.bin", age=HOUR), obj("tenant-a/in-flight.bin", age=10)]
    result = plan(objects, cfg(purge_prefixes=["tenant-a"]), NOW)
    assert [d.obj.key for d in result.deletions] == ["tenant-a/done.bin"]
    assert result.skipped_recent == 1


# ---------------------------------------------------------------- planning: shared rules


@pytest.mark.parametrize("policy", [
    {"max_bytes": 1},
    {"ttl_s": HOUR, "atime_reliable": True, "min_age_s": 2 * HOUR},
    {"keep_configs": ["new_bbb"], "config_grace_s": 0},
    {"purge_prefixes": ["old_aaa_r0"]},
])
def test_no_policy_deletes_an_object_younger_than_min_age(policy: dict[str, Any]):
    min_age = policy.get("min_age_s", 300)
    objects = [obj("old_aaa_r0/young.bin", size=100, age=min_age - 1),
               obj("old_aaa_r0/old.bin", size=100, age=min_age)]
    assert [key for key, _ in planned(objects, **policy)] == ["old_aaa_r0/old.bin"]


def test_objects_dated_in_the_future_are_kept():
    assert planned([obj("skewed.bin", size=100, age=-HOUR)], max_bytes=1, min_age_s=0) == []


def test_each_object_is_claimed_by_the_first_policy_that_applies():
    objects = [obj("tenant-a/old_aaa_r0/1.bin", age=9 * DAY),      # purge, and also expired
               obj("old_aaa_r0/1.bin", age=9 * DAY),               # stale config, and also expired
               obj("new_bbb_r0/1.bin", age=9 * DAY),               # expired only
               obj("new_bbb_r0/2.bin", size=500, age=HOUR)]        # over budget only
    assert planned(objects, purge_prefixes=["tenant-a"], keep_configs=["new_bbb", "tenant-a"],
                   ttl_s=DAY, max_bytes=100) == [
        ("tenant-a/old_aaa_r0/1.bin", "purge"),
        ("old_aaa_r0/1.bin", "config"),
        ("new_bbb_r0/1.bin", "age"),
        ("new_bbb_r0/2.bin", "size"),
    ]


def test_max_delete_per_run_caps_the_plan_and_reports_the_rest_as_deferred():
    objects = [obj(f"{i:03d}.bin", age=(200 - i) * DAY) for i in range(50)]
    result = plan(objects, cfg(ttl_s=DAY, max_delete_per_run=7), NOW)
    assert [d.obj.key for d in result.deletions] == [f"{i:03d}.bin" for i in range(7)]
    assert result.deferred == 43


def test_a_capped_run_serves_the_policies_in_order():
    objects = [obj("tenant-a/1.bin"), obj("tenant-a/2.bin"),
               obj("old_aaa_r0/1.bin"), obj("old_aaa_r0/2.bin"),
               obj("new_bbb_r0/expired.bin", age=5 * DAY),
               obj("new_bbb_r0/big.bin", size=500, age=HOUR)]
    result = plan(objects, cfg(purge_prefixes=["tenant-a"], keep_configs=["new_bbb", "tenant-a"],
                               ttl_s=3 * DAY, max_bytes=100, max_delete_per_run=5), NOW)
    assert [d.reason for d in result.deletions] == [
        Reason.PURGE, Reason.PURGE, Reason.CONFIG, Reason.CONFIG, Reason.AGE]
    assert result.deferred == 1


def test_plan_invariants_hold_on_random_stores():
    rng = random.Random(9)
    for _ in range(200):
        ages = [0, 100, 299, 300, HOUR, DAY, 9 * DAY]
        objects = [ObjectInfo(f"{rng.choice(['m_a', 'm_a_r0', 'm_b_r0', 't'])}/{i}.bin",
                              rng.randrange(0, 50), NOW - rng.choice(ages))
                   for i in range(rng.randrange(0, 40))]
        config = cfg(max_bytes=rng.choice([None, 1, 200, 10_000]), ttl_s=rng.choice([None, DAY]),
                     keep_configs=rng.choice([[], ["m_a"]]), purge_prefixes=rng.choice([[], ["t"]]),
                     max_delete_per_run=rng.choice([3, 100_000]))
        result = plan(objects, config, NOW)
        keys = [d.obj.key for d in result.deletions]
        assert len(keys) == len(set(keys)) <= config.max_delete_per_run
        assert all(NOW - d.obj.last_used >= config.min_age_s for d in result.deletions)
        assert result == plan(rng.sample(objects, len(objects)), config, NOW)
        # The budget is met whenever the cap and the recent objects leave it reachable.
        recent = sum(o.size for o in objects if NOW - o.last_used < config.min_age_s)
        left = result.total_bytes - sum(d.obj.size for d in result.deletions)
        if config.max_bytes and not result.deferred and recent <= config.max_bytes:
            assert left <= config.max_bytes


# ---------------------------------------------------------------- filesystem backend


def test_fs_lists_every_regular_file_with_relative_keys_and_sizes(store: Path):
    put(store, "m_abc/config.json", size=3, age=100)
    put(store, "m_abc_r0/0ab/1c_g0/deadbeef.bin", size=7, age=50)
    put(store, "top.bin", size=1, age=10)
    (store / "m_abc_r1" / "empty").mkdir(parents=True)
    assert list(FsBackend(store).list()) == [
        ObjectInfo("m_abc/config.json", 3, NOW - 100),
        ObjectInfo("m_abc_r0/0ab/1c_g0/deadbeef.bin", 7, NOW - 50),
        ObjectInfo("top.bin", 1, NOW - 10),
    ]


def test_fs_last_used_is_the_write_time_unless_access_times_are_vouched_for(store: Path):
    put(store, "read-recently.bin", age=5 * DAY, read_age=HOUR)
    put(store, "never-read.bin", age=2 * DAY, read_age=4 * DAY)
    by_default = {o.key: o.last_used for o in FsBackend(store).list()}
    assert by_default == {"read-recently.bin": NOW - 5 * DAY, "never-read.bin": NOW - 2 * DAY}
    trusting = {o.key: o.last_used for o in FsBackend(store, atime_reliable=True).list()}
    assert trusting == {"read-recently.bin": NOW - HOUR, "never-read.bin": NOW - 2 * DAY}


def test_fs_list_skips_symlinks_and_special_files(store: Path, tmp_path: Path):
    outside = tmp_path / "outside"
    put(outside, "secret.bin")
    put(store, "real.bin")
    (store / "link-to-file.bin").symlink_to(outside / "secret.bin")
    (store / "link-to-dir").symlink_to(outside, target_is_directory=True)
    os.mkfifo(store / "pipe")
    assert [o.key for o in FsBackend(store).list()] == ["real.bin"]


def test_fs_root_may_itself_be_a_symlink(store: Path, tmp_path: Path):
    put(store, "a/1.bin")
    alias = tmp_path / "alias"
    alias.symlink_to(store, target_is_directory=True)
    backend = FsBackend(alias)
    listing = list(backend.list())
    assert [o.key for o in listing] == ["a/1.bin"]
    assert backend.delete(listing).deleted == ["a/1.bin"]
    assert files(store) == set()


def test_fs_list_raises_when_the_root_is_absent(tmp_path: Path):
    with pytest.raises(FileNotFoundError):
        list(FsBackend(tmp_path / "not-mounted").list())


def test_fs_delete_removes_the_objects_and_reports_them(store: Path):
    put(store, "a/1.bin")
    put(store, "a/2.bin")
    backend = FsBackend(store)
    result = backend.delete([o for o in backend.list() if o.key == "a/1.bin"])
    assert result == DeleteResult(deleted=["a/1.bin"])
    assert files(store) == {"a/2.bin"}


def test_fs_delete_of_a_vanished_object_is_not_an_error(store: Path):
    put(store, "a/kept.bin")
    result = FsBackend(store).delete([obj("a/gone.bin"), obj("gone-dir/x.bin")])
    assert result == DeleteResult(missing=["a/gone.bin", "gone-dir/x.bin"])


def test_fs_delete_leaves_an_object_that_was_used_after_it_was_listed(store: Path):
    path = put(store, "a/1.bin", age=2 * DAY)
    backend = FsBackend(store)
    listing = list(backend.list())
    os.utime(path, (NOW, NOW))                      # an engine rewrote it in the meantime
    assert backend.delete(listing) == DeleteResult(changed=["a/1.bin"])
    assert path.exists()


@pytest.mark.parametrize("key", ["../outside/victim.bin", "a/../../outside/victim.bin",
                                 "/etc/hosts", "a//victim.bin", "./victim.bin", ""])
def test_fs_delete_refuses_keys_that_are_not_paths_inside_the_root(store: Path, tmp_path: Path,
                                                                   key: str):
    victim = put(tmp_path / "outside", "victim.bin")
    put(store, "a/victim.bin")
    put(store, "victim.bin")
    result = FsBackend(store).delete([obj(key)])
    assert result.deleted == [] and [k for k, _ in result.errors] == [key]
    assert victim.exists() and files(store) == {"a/victim.bin", "victim.bin"}


def test_fs_delete_does_not_follow_a_directory_swapped_for_a_symlink(store: Path, tmp_path: Path):
    victim = put(tmp_path / "outside", "1.bin")
    put(store, "a/1.bin")
    backend = FsBackend(store)
    listing = list(backend.list())
    (store / "a" / "1.bin").unlink()
    (store / "a").rmdir()
    (store / "a").symlink_to(tmp_path / "outside", target_is_directory=True)
    result = backend.delete(listing)
    assert result.deleted == [] and [key for key, _ in result.errors] == ["a/1.bin"]
    assert victim.exists()


def test_fs_delete_does_not_follow_a_file_swapped_for_a_symlink(store: Path, tmp_path: Path):
    victim = put(tmp_path / "outside", "1.bin")
    path = put(store, "a/1.bin")
    backend = FsBackend(store)
    listing = list(backend.list())
    path.unlink()
    path.symlink_to(victim)
    result = backend.delete(listing)
    assert result.deleted == [] and [key for key, _ in result.errors] == ["a/1.bin"]
    assert victim.exists() and path.is_symlink()


def test_fs_remove_empty_dirs_prunes_upwards_but_never_the_root(store: Path):
    put(store, "m_r0/0ab/1c_g0/1.bin")
    put(store, "m_r0/0ab/2d_g0/2.bin")
    put(store, "m_r0/fff/00_g0/3.bin")
    backend = FsBackend(store)
    doomed = [o for o in backend.list() if not o.key.endswith("3.bin")]
    result = backend.delete(doomed)
    assert backend.remove_empty_dirs(result.deleted) == 3      # 1c_g0, 2d_g0 and 0ab
    assert dirs(store) == {"m_r0", "m_r0/fff", "m_r0/fff/00_g0"}
    last = list(backend.list())
    assert backend.remove_empty_dirs(backend.delete(last).deleted) == 3
    assert store.is_dir() and list(store.iterdir()) == []


def test_fs_remove_empty_dirs_leaves_directories_it_did_not_empty(store: Path):
    put(store, "a/1.bin")
    (store / "just-created-by-an-engine").mkdir()
    backend = FsBackend(store)
    backend.remove_empty_dirs(backend.delete(list(backend.list())).deleted)
    assert dirs(store) == {"just-created-by-an-engine"}


def test_fs_remove_empty_dirs_refuses_keys_outside_the_root(store: Path, tmp_path: Path):
    (tmp_path / "outside" / "empty").mkdir(parents=True)
    with pytest.raises(ValueError):
        FsBackend(store).remove_empty_dirs(["../outside/empty/x.bin"])
    assert (tmp_path / "outside" / "empty").is_dir()


# ---------------------------------------------------------------- S3 backend


def test_s3_lists_across_pages_with_keys_relative_to_the_prefix():
    client = FakeS3(page_size=2)
    for i in range(5):
        client.put(f"prod/a/m_abc_r0/{i}.bin", size=i + 1, age=i * HOUR)
    listing = list(S3Backend("kv", "prod/a/", client).list())
    assert listing == [ObjectInfo(f"m_abc_r0/{i}.bin", i + 1, NOW - i * HOUR) for i in range(5)]
    assert [call["Token"] for call in client.list_calls] == [None, "2", "4"]
    assert {call["Bucket"] for call in client.list_calls} == {"kv"}


def test_s3_prefix_is_a_directory_and_never_matches_a_sibling():
    client = FakeS3()
    client.put("prod/a/1.bin")
    client.put("prod/ab/1.bin")
    client.put("prod/a/")                           # a console-made "folder" is not an object
    backend = S3Backend("kv", "prod/a", client)     # no trailing slash given
    assert [o.key for o in backend.list()] == ["1.bin"]
    assert client.list_calls[0]["Prefix"] == "prod/a/"


def test_s3_without_a_prefix_manages_the_whole_bucket():
    client = FakeS3()
    client.put("m_abc_r0/1.bin")
    backend = S3Backend("kv", client=client)
    assert [o.key for o in backend.list()] == ["m_abc_r0/1.bin"]
    assert backend.delete(list(backend.list())).deleted == ["m_abc_r0/1.bin"]
    assert client.objects == {}


def test_s3_list_of_an_empty_store():
    assert list(S3Backend("kv", "prod/a", FakeS3()).list()) == []


def test_s3_deletes_in_batches_of_at_most_a_thousand_full_keys():
    client = FakeS3()
    for i in range(2500):
        client.put(f"prod/a/{i:04d}.bin")
    client.put("prod/b/keep.bin")
    backend = S3Backend("kv", "prod/a", client)
    result = backend.delete(list(backend.list()))
    assert [len(call) for call in client.delete_calls] == [1000, 1000, 500]
    assert client.delete_calls[0][0] == "prod/a/0000.bin"
    assert len(result.deleted) == 2500 and result.errors == []
    assert set(client.objects) == {"prod/b/keep.bin"}


def test_s3_reports_per_key_failures_and_carries_on():
    client = FakeS3()
    for name in ("1.bin", "2.bin", "3.bin"):
        client.put(f"p/{name}")
    client.denied = {"p/2.bin"}
    backend = S3Backend("kv", "p", client)
    result = backend.delete(list(backend.list()))
    assert result.deleted == ["1.bin", "3.bin"]
    assert result.errors == [("2.bin", "AccessDenied: Access Denied")]


def test_s3_a_failed_request_fails_only_its_own_batch():
    client = FakeS3()
    for i in range(1500):
        client.put(f"p/{i:04d}.bin")
    client.failing_calls = {1}
    backend = S3Backend("kv", "p", client)
    result = backend.delete(list(backend.list()))
    assert len(result.errors) == 1000 and len(result.deleted) == 500
    assert result.errors[0] == ("0000.bin", "ConnectionError: connection reset")
    assert len(client.objects) == 1000


def test_s3_has_no_directories_to_remove():
    assert S3Backend("kv", "p", FakeS3()).remove_empty_dirs(["a/b/c.bin"]) == 0


def test_s3_creates_a_boto3_client_only_when_none_is_given(monkeypatch: pytest.MonkeyPatch):
    made: list[tuple[str, str | None]] = []
    fake_boto3 = types.SimpleNamespace(
        client=lambda service, endpoint_url=None: made.append((service, endpoint_url)) or FakeS3())
    monkeypatch.setitem(sys.modules, "boto3", fake_boto3)
    config = StoreConfig(backend="s3", bucket="kv", prefix="p", endpoint_url="http://minio:9000")
    backend = make_backend(config)
    assert isinstance(backend, S3Backend) and made == [("s3", "http://minio:9000")]
    assert list(backend.list()) == []


def test_s3_without_boto3_says_how_to_install_it(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setitem(sys.modules, "boto3", None)         # makes "import boto3" fail
    with pytest.raises(ImportError, match=r"pip install 'fhr3\[s3\]'"):
        S3Backend("kv", "p")


# ---------------------------------------------------------------- manager


def test_run_once_enforces_the_size_budget_and_reports_it(store: Path):
    for i in range(12):
        put(store, f"m_abc_r0/0a{i % 2}/00_g0/{i:02d}.bin", size=10, age=(20 - i) * HOUR)
    report = fs_manager(store, max_bytes=100).run_once()
    assert files(store) == {f"m_abc_r0/0a{i % 2}/00_g0/{i:02d}.bin" for i in range(3, 12)}
    assert (report.objects_before, report.bytes_before) == (12, 120)
    assert (report.objects_after, report.bytes_after) == (9, 90)
    assert report.deleted_objects == {"purge": 0, "config": 0, "age": 0, "size": 3}
    assert report.deleted_bytes == {"purge": 0, "config": 0, "age": 0, "size": 30}
    assert report.error_count == 0 and report.errors == ()
    assert report.dry_run is False and report.started_at == NOW
    assert [d.obj.key[-6:] for d in report.deletions] == ["00.bin", "01.bin", "02.bin"]


def test_run_once_applies_every_policy_and_accounts_by_reason(store: Path):
    put(store, "tenant-a/m_abc_r0/1.bin", size=1)
    put(store, "old_aaa/config.json", size=2, age=40 * DAY)
    put(store, "old_aaa_r0/000/00_g0/1.bin", size=4, age=3 * DAY)
    put(store, "new_bbb/config.json", size=8, age=HOUR)
    put(store, "new_bbb_r0/000/00_g0/expired.bin", size=16, age=8 * DAY)
    put(store, "new_bbb_r0/000/00_g0/lru.bin", size=32, age=2 * DAY)
    put(store, "new_bbb_r0/000/00_g0/hot.bin", size=64, age=HOUR)
    report = fs_manager(store, purge_prefixes=["tenant-a"], keep_configs=["new_bbb"],
                        ttl_s=7 * DAY, max_bytes=100).run_once()
    assert files(store) == {"new_bbb/config.json", "new_bbb_r0/000/00_g0/hot.bin"}
    assert report.deleted_objects == {"purge": 1, "config": 2, "age": 1, "size": 1}
    assert report.deleted_bytes == {"purge": 1, "config": 6, "age": 16, "size": 32}
    assert (report.bytes_before, report.bytes_after) == (127, 72)
    assert report.effective_ttl_s == 7 * DAY


def test_run_once_removes_emptied_directories_but_keeps_the_root(store: Path):
    put(store, "m_abc/config.json", age=9 * DAY)
    put(store, "m_abc_r0/0ab/1c_g0/1.bin", age=9 * DAY)
    put(store, "m_abc_r0/0ab/2d_g0/2.bin", age=9 * DAY)
    put(store, "m_abc_r1/0ab/1c_g0/3.bin", age=HOUR)
    report = fs_manager(store, ttl_s=DAY).run_once()
    # The configuration record stays (it goes only with its configuration), and so does its directory.
    assert dirs(store) == {"m_abc", "m_abc_r1", "m_abc_r1/0ab", "m_abc_r1/0ab/1c_g0"}
    assert report.dirs_removed == 4
    put(store, "m_abc_r1/0ab/1c_g0/3.bin", age=9 * DAY)
    fs_manager(store, ttl_s=DAY).run_once()
    assert store.is_dir() and files(store) == {"m_abc/config.json"}     # the root and the record remain


def test_run_once_dry_run_reports_the_same_plan_and_deletes_nothing(store: Path):
    for i in range(12):
        put(store, f"m_abc_r0/{i:02d}.bin", size=10, age=(20 - i) * HOUR)
    before = files(store)
    dry = fs_manager(store, max_bytes=100, dry_run=True).run_once()
    assert files(store) == before
    assert dry.dry_run is True and dry.dirs_removed == 0
    real = fs_manager(store, max_bytes=100).run_once()
    assert len(files(store)) == 9
    for name in ("objects_before", "bytes_before", "objects_after", "bytes_after",
                 "deleted_objects", "deleted_bytes", "deletions"):
        assert getattr(dry, name) == getattr(real, name), name


def test_run_once_never_deletes_recent_objects(store: Path):
    put(store, "m_abc_r0/in-flight.bin", size=500, age=299)
    put(store, "m_abc_r0/settled.bin", size=500, age=300)
    report = fs_manager(store, max_bytes=100).run_once()
    assert files(store) == {"m_abc_r0/in-flight.bin"}
    assert report.bytes_after == 500                        # still over budget, and says so


def test_run_once_respects_max_delete_per_run(store: Path):
    for i in range(10):
        put(store, f"m_abc_r0/{i}.bin", age=(30 - i) * DAY)
    report = fs_manager(store, ttl_s=DAY, max_delete_per_run=4).run_once()
    assert files(store) == {f"m_abc_r0/{i}.bin" for i in range(4, 10)}
    assert report.deleted_objects["age"] == 4 and report.deferred == 6


def test_run_once_stays_inside_the_root_and_follows_no_symlink(store: Path, tmp_path: Path):
    neighbour = put(tmp_path / "other-store", "m_abc_r0/1.bin", size=999, age=400 * DAY)
    put(store, "m_abc_r0/1.bin", age=400 * DAY)
    (store / "tenant-a").symlink_to(tmp_path / "other-store", target_is_directory=True)
    (store / "m_abc_r0" / "link.bin").symlink_to(neighbour)
    report = fs_manager(store, ttl_s=DAY, max_bytes=1, purge_prefixes=["tenant-a"]).run_once()
    assert neighbour.exists()
    assert report.objects_before == 1 and report.bytes_before == 10
    assert report.deleted_objects == {"purge": 0, "config": 0, "age": 1, "size": 0}
    assert (store / "tenant-a").is_symlink() and (store / "m_abc_r0" / "link.bin").is_symlink()


def test_run_once_tolerates_objects_that_vanish_after_listing(store: Path):
    put(store, "m_abc_r0/a/1.bin", size=10, age=9 * DAY)
    put(store, "m_abc_r0/b/2.bin", size=20, age=9 * DAY)

    class RacedBackend(FsBackend):
        """Another manager deletes one object between this one's listing and its deletes."""

        def delete(self, objects):
            (store / "m_abc_r0/a/1.bin").unlink()
            return super().delete(objects)

    config = StoreConfig(backend="fs", root=str(store), ttl_s=DAY)
    report = StoreManager(config, RacedBackend(store), clock=lambda: NOW).run_once()
    assert report.error_count == 0 and report.missing == 1
    assert report.deleted_objects["age"] == 1 and report.deleted_bytes["age"] == 20
    assert (report.objects_after, report.bytes_after) == (0, 0)
    assert dirs(store) == set()                             # the vanished object's directory too


def test_run_once_counts_objects_used_after_listing_as_skipped(store: Path):
    put(store, "m_abc_r0/1.bin", size=10, age=9 * DAY)

    class TouchedBackend(FsBackend):
        def delete(self, objects):
            os.utime(store / "m_abc_r0/1.bin", (NOW, NOW))
            return super().delete(objects)

    config = StoreConfig(backend="fs", root=str(store), ttl_s=DAY)
    report = StoreManager(config, TouchedBackend(store), clock=lambda: NOW).run_once()
    assert files(store) == {"m_abc_r0/1.bin"}
    assert report.skipped_recent == 1 and report.error_count == 0
    assert (report.objects_after, report.bytes_after) == (1, 10)


def test_run_once_reports_a_listing_failure_and_deletes_nothing(tmp_path: Path):
    report = fs_manager(tmp_path / "not-mounted", ttl_s=DAY, max_bytes=1).run_once()
    assert report.error_count == 1
    assert report.errors[0].startswith("list: FileNotFoundError")
    assert report.objects_before == 0 and sum(report.deleted_objects.values()) == 0


@pytest.mark.skipif(os.geteuid() == 0, reason="root can read any directory")
def test_run_once_deletes_nothing_when_part_of_the_store_is_unreadable(store: Path):
    put(store, "m_abc_r0/1.bin", age=9 * DAY)
    put(store, "locked/2.bin", age=9 * DAY)
    (store / "locked").chmod(0)
    try:
        report = fs_manager(store, ttl_s=DAY).run_once()
    finally:
        (store / "locked").chmod(0o755)
    assert report.errors[0].startswith("list: PermissionError")
    assert files(store) == {"m_abc_r0/1.bin", "locked/2.bin"}


def test_run_once_reports_delete_failures_and_truncates_the_list():
    class FailingBackend:
        def list(self):
            return [obj(f"{i:03d}.bin") for i in range(50)]

        def delete(self, objects):
            return DeleteResult(errors=[(o.key, "Permission denied") for o in objects])

        def remove_empty_dirs(self, keys):
            return 0

    report = StoreManager(cfg(ttl_s=DAY), FailingBackend(), clock=lambda: NOW).run_once()
    assert report.error_count == 50 and len(report.errors) == MAX_REPORTED_ERRORS
    assert report.errors[0] == "000.bin: Permission denied"
    assert (report.objects_after, report.bytes_after) == (50, 500)
    assert sum(report.deleted_objects.values()) == 0 and report.deletions == ()


def test_run_once_on_s3_stays_inside_the_prefix():
    client = FakeS3(page_size=3)
    for i in range(12):
        client.put(f"prod/a/m_abc_r0/{i:02d}.bin", size=10, age=(20 - i) * HOUR)
    client.put("prod/ab/m_abc_r0/ancient.bin", size=999, age=900 * DAY)
    client.put("elsewhere.bin", size=999, age=900 * DAY)
    config = StoreConfig(backend="s3", bucket="kv", prefix="prod/a", max_bytes=100, ttl_s=DAY)
    report = StoreManager(config, S3Backend("kv", "prod/a", client), clock=lambda: NOW).run_once()
    assert report.deleted_objects["size"] == 3 and report.bytes_after == 90
    assert sorted(client.objects) == (
        ["elsewhere.bin"] + [f"prod/a/m_abc_r0/{i:02d}.bin" for i in range(3, 12)]
        + ["prod/ab/m_abc_r0/ancient.bin"])


def test_run_once_uses_the_injected_clock(store: Path):
    put(store, "m_abc_r0/1.bin", age=2 * DAY)
    config = StoreConfig(backend="fs", root=str(store), ttl_s=DAY)
    early = StoreManager(config, FsBackend(store), clock=lambda: NOW - 2 * DAY + HOUR).run_once()
    assert early.deleted_objects["age"] == 0
    on_time = StoreManager(config, FsBackend(store), clock=lambda: NOW).run_once()
    assert on_time.deleted_objects["age"] == 1


def test_report_is_one_json_line_without_the_per_object_list(store: Path):
    put(store, "m_abc_r0/1.bin", age=9 * DAY)
    report = fs_manager(store, ttl_s=DAY).run_once()
    line = report.to_json()
    assert "\n" not in line
    assert set(json.loads(line)) == {
        "started_at", "dry_run", "objects_before", "bytes_before", "objects_after",
        "bytes_after", "deleted_objects", "deleted_bytes", "missing", "skipped_recent",
        "deferred", "dirs_removed", "effective_ttl_s", "scanned_fraction", "part_fill", "behind",
        "error_count", "errors", "stopped"}
    assert json.loads(line)["deleted_objects"] == {"purge": 0, "config": 0, "age": 1, "size": 0}


def test_manager_logs_each_deletion_at_debug_level(store: Path, caplog: pytest.LogCaptureFixture):
    put(store, "m_abc_r0/1.bin", size=10, age=9 * DAY)
    with caplog.at_level(logging.DEBUG, logger="fhr3.storemgr.manager"):
        fs_manager(store, ttl_s=DAY, dry_run=True).run_once()
        fs_manager(store, ttl_s=DAY).run_once()
    assert caplog.messages == ["would delete m_abc_r0/1.bin (age, 10 bytes)",
                               "delete m_abc_r0/1.bin (age, 10 bytes)"]


def test_the_manager_never_opens_an_object(store: Path, monkeypatch: pytest.MonkeyPatch):
    put(store, "m_abc/config.json", age=9 * DAY)
    put(store, "m_abc_r0/1.bin", age=9 * DAY)
    manager = fs_manager(store, ttl_s=DAY, max_bytes=1)
    opened: list[Any] = []
    real_open = os.open

    def recording_open(path, flags, *args, **kwargs):
        opened.append(flags)
        return real_open(path, flags, *args, **kwargs)

    monkeypatch.setattr(os, "open", recording_open)
    monkeypatch.setattr("builtins.open", lambda *a, **k: pytest.fail("opened a file"))
    assert manager.run_once().deleted_objects["age"] == 1          # the configuration record is exempt
    assert opened and all(flags & os.O_DIRECTORY for flags in opened)


# ---------------------------------------------------------------- command line


def write_config(tmp_path: Path, **fields: Any) -> str:
    path = tmp_path / "store.json"
    path.write_text(json.dumps({"backend": "fs", **fields}))
    return str(path)


def test_cli_help_exits_cleanly(capsys: pytest.CaptureFixture[str]):
    with pytest.raises(SystemExit) as exit_info:
        cli.main(["--help"])
    assert exit_info.value.code == 0
    out = capsys.readouterr().out
    assert all(flag in out for flag in ("--config", "--dry-run", "--once", "--interval"))


def test_cli_runs_once_by_default_and_prints_one_json_line(store: Path, tmp_path: Path,
                                                         capsys: pytest.CaptureFixture[str]):
    put(store, "m_abc_r0/old.bin", age=3 * DAY, now=time.time())
    put(store, "m_abc_r0/new.bin", age=HOUR, now=time.time())
    assert cli.main(["--config", write_config(tmp_path, root=str(store), ttl_s=DAY)]) == 0
    lines = capsys.readouterr().out.splitlines()
    assert len(lines) == 1
    assert json.loads(lines[0])["deleted_objects"]["age"] == 1
    assert files(store) == {"m_abc_r0/new.bin"}


def test_cli_once_flag_is_accepted(store: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]):
    assert cli.main(["--config", write_config(tmp_path, root=str(store)), "--once"]) == 0
    assert len(capsys.readouterr().out.splitlines()) == 1


def test_cli_dry_run_flag_overrides_the_configuration(store: Path, tmp_path: Path,
                                                      capsys: pytest.CaptureFixture[str]):
    put(store, "m_abc_r0/old.bin", age=3 * DAY, now=time.time())
    path = write_config(tmp_path, root=str(store), ttl_s=DAY, dry_run=False)
    assert cli.main(["--config", path, "--dry-run"]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["dry_run"] is True and report["deleted_objects"]["age"] == 1
    assert files(store) == {"m_abc_r0/old.bin"}


def test_cli_interval_runs_until_interrupted(store: Path, tmp_path: Path,
                                             capsys: pytest.CaptureFixture[str],
                                             monkeypatch: pytest.MonkeyPatch):
    sleeps: list[float] = []

    def fake_sleep(seconds: float) -> None:
        sleeps.append(seconds)
        if len(sleeps) == 3:
            raise KeyboardInterrupt

    monkeypatch.setattr(cli.time, "sleep", fake_sleep)
    path = write_config(tmp_path, root=str(store))
    assert cli.main(["--config", path, "--interval", "30"]) == 0
    assert sleeps == [30.0, 30.0, 30.0]
    assert len(capsys.readouterr().out.splitlines()) == 3


# --- The stop signal -------------------------------------------------------------------------
#
# Kubernetes stops a container with SIGTERM. In a pod the store manager is the first process of
# its container, and Linux ignores a signal that a container's first process has no handler
# for. Without a handler the pod would stay for the whole time a pod is given to stop, and
# keep what it holds that long. The tests below stop it while it waits, during a
# walk, while work is handed to its threads, while a thread waits for the limit on file
# operations or is inside a large directory, during deletions and while emptied directories
# are removed, at start-up, in a single run, with a stand-in for an object store, with a second
# signal, with an interrupt from the keyboard, in a program that calls main() in another thread
# and where a handler was set outside Python. Not covered by a test: a signal before main()
# has set its handler, a call of the file system that does not come back, and a real object
# store's client.
#
# Two rules for these tests. (1) A test that sends SIGTERM to its own process first makes sure a
# handler is set (`send_stop`): without one the signal would end the whole test run. (2) A test
# that starts the store manager as a process starts it with SIGTERM ignored
# (`first_process`): the ignored state is inherited and lasts until the program sets a handler,
# which is how Linux treats the first process of a container. Without a handler the test then
# fails on its time limit.

import signal as _signal
import threading as _threading

REAL_SLEEP = time.sleep         # several tests replace time.sleep for the whole process


def send_stop(signum: int = _signal.SIGTERM) -> None:
    """A stop signal to this process, as Kubernetes sends it. Refuses when nothing would catch it.

    Sent to the main thread, which is where Linux delivers a signal that is sent to a process
    (other systems may pick any thread, and the test would then depend on the system).
    """
    if not callable(_signal.getsignal(_signal.SIGTERM)):
        # Not an AssertionError: the store manager takes an Exception from its listing for a fault of the store,
        # reports it and runs on.
        pytest.fail("no handler for SIGTERM is set: the signal would end the test run")
    _signal.pthread_kill(_threading.main_thread().ident, signum)


def status_of(argv: list[str]) -> int:
    """What ``cli.main(argv)`` returns. If it raises KeyboardInterrupt the test fails: pytest takes a
    KeyboardInterrupt that leaves a test for an interrupt of the whole test run and ends it."""
    try:
        return cli.main(argv)
    except KeyboardInterrupt:
        pytest.fail("main() raised KeyboardInterrupt where it should have returned a status")


def slow_tree(store: Path, firsts: int, seconds: int) -> int:
    """Files in vLLM's layout, one in a directory of its own; returns how many directories a walk scans."""
    for first in range(firsts):
        for second in range(seconds):
            leaf = store / "cfg_r0" / f"{first:03x}" / f"{second:02x}_g0"
            leaf.mkdir(parents=True)
            (leaf / f"{first:03x}{second:02x}.bin").write_bytes(b"x")
    return 2 + firsts + firsts * seconds        # the root, the configuration, the <hhh>, the leaves


def two_slow_directories(store: Path, files_each: int = 600) -> None:
    """Two directories of many files. Under `max_ops_per_s` the thread that takes the second one
    waits until the first one's files are paid for: 600 files at 20 operations a second are 30 s."""
    for name in ("00_g0", "01_g0"):
        leaf = store / "cfg_r0" / "000" / name
        leaf.mkdir(parents=True)
        for n in range(files_each):
            (leaf / f"{n:04x}.bin").write_bytes(b"x")


def first_process(argv: list[str]) -> subprocess.Popen:
    """The store manager as its own process, started with SIGTERM ignored (see the rules above)."""
    env = dict(os.environ, PYTHONPATH=str(Path(cli.__file__).resolve().parents[2]))
    return subprocess.Popen([sys.executable, "-m", "fhr3.cli", "store-manager", *argv],
                            stdout=subprocess.PIPE, stderr=subprocess.PIPE, env=env, text=True,
                            preexec_fn=lambda: _signal.signal(_signal.SIGTERM, _signal.SIG_IGN))


def first_report(proc: subprocess.Popen, limit: float = 30.0) -> dict:
    """The process's first report line; fails (and kills the process) if none comes within ``limit`` seconds."""
    line: list[str] = []
    reader = _threading.Thread(target=lambda: line.append(proc.stdout.readline()), daemon=True)
    reader.start()
    reader.join(limit)
    if not line or not line[0]:
        proc.kill()
        pytest.fail(f"the store manager printed no report within {limit} s")
    return json.loads(line[0])


def ended_within(proc: subprocess.Popen, seconds: float) -> float:
    """Seconds the process took to end; fails (and kills it) if it is still running after ``seconds``."""
    started = time.monotonic()
    try:
        proc.wait(timeout=seconds)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait()
        pytest.fail(f"the store manager was still running {seconds} s after SIGTERM")
    return time.monotonic() - started


@pytest.fixture
def handlers_as_found():
    """For a test that stops the store manager inside the test's own process.

    A time limit: a store manager that does not stop would otherwise run for ever and hang the test run. After
    25 s the main thread gets SIGALRM, whose handler fails the test. And a check that main() has put back the
    handlers it found.
    """
    def out_of_time(signum, frame):
        pytest.fail("the store manager had not stopped after 25 s")

    # The test run itself may have been started with SIGINT ignored (a background command of a shell script); the
    # store manager then leaves SIGINT alone, and the tests that send it would test nothing.
    ignored = _signal.getsignal(_signal.SIGINT) is _signal.SIG_IGN
    if ignored:
        _signal.signal(_signal.SIGINT, _signal.default_int_handler)
    before = {signum: _signal.getsignal(signum) for signum in (_signal.SIGTERM, _signal.SIGINT)}
    alarm_before = _signal.signal(_signal.SIGALRM, out_of_time)
    main_thread = _threading.main_thread().ident
    watchdog = _threading.Timer(25, lambda: _signal.pthread_kill(main_thread, _signal.SIGALRM))
    watchdog.daemon = True
    watchdog.start()
    try:
        yield before
    finally:
        watchdog.cancel()
        watchdog.join()                 # a timer that has just fired must find the handler still set
        _signal.signal(_signal.SIGALRM, alarm_before)
        after = {signum: _signal.getsignal(signum) for signum in before}
        for signum, handler in before.items():
            _signal.signal(signum, handler)
        if ignored:
            _signal.signal(_signal.SIGINT, _signal.SIG_IGN)
    assert after == before, "main() left its handler for a stop signal set"


def test_the_stop_signal_ends_the_wait_between_two_runs(store: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str],
                                                         monkeypatch: pytest.MonkeyPatch, handlers_as_found):
    def sleep_and_get_the_stop_signal(seconds: float) -> None:
        _threading.Timer(0.3, send_stop).start()
        REAL_SLEEP(20)                  # the handler interrupts this wait
        raise AssertionError("SIGTERM did not end the wait")

    monkeypatch.setattr(cli.time, "sleep", sleep_and_get_the_stop_signal)
    started = time.monotonic()
    assert cli.main(["--config", write_config(tmp_path, root=str(store)), "--interval", "30"]) == 0
    assert time.monotonic() - started < 5
    assert len(capsys.readouterr().out.splitlines()) == 1           # the one run before the wait


def test_a_stop_between_a_run_and_the_wait_ends_the_process_without_waiting(store: Path, tmp_path: Path,
                                                                            capsys: pytest.CaptureFixture[str],
                                                                            monkeypatch: pytest.MonkeyPatch,
                                                                            handlers_as_found):
    to_json = Report.to_json

    def report_and_get_the_stop_signal(self):
        send_stop()                     # the run's work is done; the handler notes the stop and does not interrupt
        return to_json(self)

    monkeypatch.setattr(Report, "to_json", report_and_get_the_stop_signal)
    monkeypatch.setattr(cli.time, "sleep", lambda seconds: pytest.fail("the store manager began its wait after the stop"))
    assert cli.main(["--config", write_config(tmp_path, root=str(store)), "--interval", "30"]) == 0
    assert len(capsys.readouterr().out.splitlines()) == 1           # the run that was complete is reported


def test_the_stop_signal_ends_a_walk_in_progress(store: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str],
                                                  monkeypatch: pytest.MonkeyPatch, handlers_as_found):
    # The stop arrives while the store manager is inside a walk: the walk is given up, and nothing is reported.
    directories = slow_tree(store, 4, 50)                           # 206
    scanned: list[tuple[str, ...]] = []
    scan = FsBackend._scan

    def scan_slowly_and_get_the_stop_signal_at_the_40th_directory(self, parts):
        scanned.append(parts)
        if len(scanned) == 40:
            send_stop()
        REAL_SLEEP(0.01)                # a walk of about half a second if nothing stops it
        return scan(self, parts)

    monkeypatch.setattr(FsBackend, "_scan", scan_slowly_and_get_the_stop_signal_at_the_40th_directory)
    started = time.monotonic()
    assert cli.main(["--config", write_config(tmp_path, root=str(store), workers=4), "--interval", "30"]) == 0
    assert time.monotonic() - started < 5
    assert 40 <= len(scanned) < directories - 100                   # in progress when stopped, and given up there
    assert capsys.readouterr().out == ""                            # a listing that was given up is not reported


def test_no_directory_is_listed_after_the_stop(store: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str],
                                               monkeypatch: pytest.MonkeyPatch, handlers_as_found):
    # The stop arrives while a level of 300 directories is being handed to the threads. The threads must not go
    # on to list every directory that has been handed over.
    slow_tree(store, 2, 150)
    from fhr3.storemgr import backends

    handed_over: list[int] = []
    listed_after_the_stop: list[object] = []
    stop_sent = []

    class Pool(backends.ThreadPoolExecutor):
        def submit(self, fn, *args, **kwargs):
            handed_over.append(1)
            if len(handed_over) == 4 + 100:                         # the 100th directory of the last level
                send_stop()
                stop_sent.append(True)
                REAL_SLEEP(0.1)         # the main thread is held up: the threads must see the stop by themselves
            return super().submit(fn, *args, **kwargs)

    listdir = os.listdir

    def listdir_noting_the_time(fd):
        if stop_sent:
            listed_after_the_stop.append(fd)
        REAL_SLEEP(0.005)
        return listdir(fd)

    monkeypatch.setattr(backends, "ThreadPoolExecutor", Pool)
    monkeypatch.setattr(backends.os, "listdir", listdir_noting_the_time)
    assert cli.main(["--config", write_config(tmp_path, root=str(store), workers=4), "--interval", "30"]) == 0
    assert stop_sent
    assert len(listed_after_the_stop) <= 4                          # at most what the four threads had begun
    assert capsys.readouterr().out == ""


def test_a_level_is_handed_to_the_threads_in_parts(store: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str],
                                                   monkeypatch: pytest.MonkeyPatch, handlers_as_found):
    # `pool.map` hands a whole level to the pool before it looks at the first result; a stop during that would
    # leave a whole level of directories queued.
    directories = slow_tree(store, 2, 150)                          # the last level has 300
    from fhr3.storemgr import backends

    assert 1 <= backends.HANDOVER <= 4096       # a part must take well under STOP_CHECK_S to hand over
    monkeypatch.setattr(backends, "HANDOVER", 16)
    handed_over: list[int] = []

    class Pool(backends.ThreadPoolExecutor):
        def submit(self, fn, *args, **kwargs):
            handed_over.append(1)
            if len(handed_over) == 4 + 100:
                send_stop()
            return super().submit(fn, *args, **kwargs)

    monkeypatch.setattr(backends, "ThreadPoolExecutor", Pool)
    assert cli.main(["--config", write_config(tmp_path, root=str(store), workers=4), "--interval", "30"]) == 0
    assert len(handed_over) <= 4 + 100 + 16                         # at most the rest of the part in hand
    assert directories == 304 and capsys.readouterr().out == ""


def test_a_stop_that_another_thread_receives_is_seen_within_a_second(store: Path, tmp_path: Path,
                                                                     monkeypatch: pytest.MonkeyPatch, handlers_as_found):
    # The system may hand the signal to a thread of the pool. Python runs the handler in the main thread, once that
    # thread is back in Python code: so the main thread must not wait for a directory without a limit.
    two_slow_directories(store, files_each=200)
    scan = FsBackend._scan
    seen: list[tuple[str, ...]] = []

    def scan_and_signal_this_thread(self, parts):
        seen.append(parts)
        if len(parts) == 3 and len([p for p in seen if len(p) == 3]) == 2:     # the second leaf: its thread will wait 10 s
            if not callable(_signal.getsignal(_signal.SIGTERM)):
                pytest.fail("no handler for SIGTERM is set: the signal would end the test run")
            _threading.Timer(1.5, signal_a_thread, (_threading.get_ident(),)).start()
        return scan(self, parts)

    def signal_a_thread(ident):
        sent.append(time.monotonic())
        _signal.pthread_kill(ident, _signal.SIGTERM)

    sent: list[float] = []
    monkeypatch.setattr(FsBackend, "_scan", scan_and_signal_this_thread)
    path = write_config(tmp_path, root=str(store), workers=4, max_ops_per_s=20)
    assert cli.main(["--config", path, "--interval", "30"]) == 0
    assert sent and time.monotonic() - sent[0] < 1.0        # the directory in hand would take 10 s more
    from fhr3.storemgr import backends
    assert backends.STOP_CHECK_S <= 0.1


def test_a_stop_inside_a_large_directory_on_a_slow_file_system(store: Path, tmp_path: Path,
                                                               monkeypatch: pytest.MonkeyPatch, handlers_as_found):
    from fhr3.storemgr import backends

    leaf = store / "cfg_r0" / "000" / "00_g0"
    leaf.mkdir(parents=True)
    for n in range(600):
        (leaf / f"{n:04x}.bin").write_bytes(b"x")
    stat = os.stat
    calls: list[int] = []

    def slow_stat(path, *args, **kwargs):
        if "dir_fd" in kwargs and str(path).endswith(".bin"):
            calls.append(1)
            if len(calls) == 20:
                send_stop()
            REAL_SLEEP(0.005)           # a slow file system: each stat is a round trip
        return stat(path, *args, **kwargs)

    monkeypatch.setattr(backends.os, "stat", slow_stat)
    assert cli.main(["--config", write_config(tmp_path, root=str(store), workers=4), "--interval", "30"]) == 0
    assert len(calls) <= 20 + 4, f"{len(calls) - 20} more files were examined after the stop"


def test_a_fault_in_one_directory_does_not_wait_for_the_threads_that_wait_for_the_limit(store: Path, tmp_path: Path,
                                                                                         capsys: pytest.CaptureFixture[str],
                                                                                         monkeypatch: pytest.MonkeyPatch,
                                                                                         handlers_as_found):
    # After a fault the pool is left by an exception. Its threads must be told to give up: otherwise the report of
    # the fault waits for their waits, and so does a stop that is asked then.
    from fhr3.storemgr import backends

    two_slow_directories(store)                                     # 00_g0 and 01_g0: the second one's thread waits 30 s
    (store / "cfg_r0" / "000" / "-first_g0").mkdir()
    scan, listdir = FsBackend._scan, os.listdir

    def scan_with_a_fault_in_one_directory(self, parts):
        if parts and parts[-1] == "-first_g0":
            REAL_SLEEP(1.0)                                         # the other two are at work by now
            raise RuntimeError("this directory cannot be read")
        return scan(self, parts)

    monkeypatch.setattr(FsBackend, "_scan", scan_with_a_fault_in_one_directory)
    # Results are taken in the order the file system names the directories; sorted, the faulty one comes first.
    monkeypatch.setattr(backends.os, "listdir", lambda fd: sorted(listdir(fd)))
    started = time.monotonic()
    path = write_config(tmp_path, root=str(store), max_ops_per_s=20, workers=4)
    assert cli.main(["--config", path, "--once"]) == 1              # a failed listing: reported, nothing deleted
    assert time.monotonic() - started < 8
    report = json.loads(capsys.readouterr().out)
    assert report["error_count"] == 1 and "this directory cannot be read" in report["errors"][0]


def test_a_wait_for_the_limit_ends_by_the_clock_however_long_each_sleep_takes(store: Path, monkeypatch: pytest.MonkeyPatch):
    # The wait is slept in pieces so that a stop is seen. Counting the pieces off would make a walk longer than
    # the limit asks (every sleep takes a little longer than asked). The test moves its own clock, so it does not
    # depend on how much longer this machine's sleeps take.
    from fhr3.storemgr import backends

    clock = [1000.0]

    class Time:
        @staticmethod
        def monotonic():
            return clock[0]

        @staticmethod
        def sleep(seconds):
            clock[0] += seconds * 1.1   # every sleep takes a tenth longer than asked

    monkeypatch.setattr(backends, "time", Time)
    backend = FsBackend(store, max_ops_per_s=100)
    backend._spend(200)                 # pays 2 s; the next caller waits for them
    backend._spend(1)
    assert 1002.0 <= clock[0] <= 1002.0 + 0.0051, f"a wait of 2 s for the limit ended {clock[0] - 1000:.3f} s later"


def test_after_a_fault_in_one_run_the_next_run_lists_the_store_again(store: Path, tmp_path: Path,
                                                                    capsys: pytest.CaptureFixture[str],
                                                                    monkeypatch: pytest.MonkeyPatch, handlers_as_found):
    # After a fault the pool's threads are told to give up. That must not carry over to the next run: the loop
    # would end with status 0 at the first run after any fault of the store, although nobody asked it to stop.
    put(store, "m_abc_r0/000/00_g0/x.bin", age=10, now=time.time())
    scan = FsBackend._scan
    faults = [1]

    def scan_with_one_fault(self, parts):
        if faults and len(parts) == 3:
            faults.clear()
            raise RuntimeError("this directory cannot be read")
        return scan(self, parts)

    sleeps: list[float] = []

    def two_waits(seconds):
        sleeps.append(seconds)
        if len(sleeps) == 2:
            raise KeyboardInterrupt

    monkeypatch.setattr(FsBackend, "_scan", scan_with_one_fault)
    monkeypatch.setattr(cli.time, "sleep", two_waits)
    assert cli.main(["--config", write_config(tmp_path, root=str(store)), "--interval", "30"]) == 0
    reports = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    assert [r["error_count"] for r in reports] == [1, 0]            # the run after the fault is a whole run
    assert reports[1]["objects_before"] == 1 and len(sleeps) == 2


def test_a_stop_during_start_up_ends_the_process_before_its_first_run(store: Path, tmp_path: Path,
                                                                      capsys: pytest.CaptureFixture[str],
                                                                      monkeypatch: pytest.MonkeyPatch, handlers_as_found):
    slow_tree(store, 1, 3)
    load_config = cli.load

    def load_and_get_the_stop_signal(path):
        _threading.Timer(0.3, send_stop).start()
        REAL_SLEEP(20)                  # the handler interrupts this: nothing is held at start-up
        return load_config(path)

    monkeypatch.setattr(cli, "load", load_and_get_the_stop_signal)
    monkeypatch.setattr(FsBackend, "_scan", lambda self, parts: pytest.fail("a run was started after the stop"))
    started = time.monotonic()
    assert cli.main(["--config", write_config(tmp_path, root=str(store)), "--interval", "30"]) == 0
    assert time.monotonic() - started < 5
    assert capsys.readouterr().out == ""


def test_a_stop_before_the_arguments_are_read_ends_an_interval_process_with_0(store: Path, tmp_path: Path,
                                                                              monkeypatch: pytest.MonkeyPatch,
                                                                              handlers_as_found):
    parser = cli._parser

    def parser_and_the_stop_signal():
        send_stop()                     # the mode (--interval or a single run) is not known yet
        return parser()

    monkeypatch.setattr(cli, "_parser", parser_and_the_stop_signal)
    monkeypatch.setattr(FsBackend, "_scan", lambda self, parts: pytest.fail("a run was started after the stop"))
    assert cli.main(["--config", write_config(tmp_path, root=str(store)), "--interval", "30"]) == 0


def test_a_single_run_cut_short_by_the_stop_signal_exits_143(store: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str],
                                                             monkeypatch: pytest.MonkeyPatch, handlers_as_found):
    directories = slow_tree(store, 2, 50)
    scanned: list[tuple[str, ...]] = []
    scan = FsBackend._scan

    def scan_and_get_the_stop_signal_at_the_10th_directory(self, parts):
        scanned.append(parts)
        if len(scanned) == 10:
            send_stop()
        REAL_SLEEP(0.01)
        return scan(self, parts)

    monkeypatch.setattr(FsBackend, "_scan", scan_and_get_the_stop_signal_at_the_10th_directory)
    for mode in (["--once"], []):                                   # run once is also the default
        scanned.clear()
        assert cli.main(["--config", write_config(tmp_path, root=str(store), workers=4)] + mode) == 143
        assert 10 <= len(scanned) < directories - 30
        assert capsys.readouterr().out == ""


def test_a_single_run_stopped_during_start_up_exits_143(store: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str],
                                                        monkeypatch: pytest.MonkeyPatch, handlers_as_found):
    slow_tree(store, 1, 3)
    load_config = cli.load

    def load_and_get_the_stop_signal(path):
        _threading.Timer(0.3, send_stop).start()
        REAL_SLEEP(20)                  # the handler interrupts this
        return load_config(path)

    monkeypatch.setattr(FsBackend, "_scan", lambda self, parts: pytest.fail("a run was started after the stop"))
    path = write_config(tmp_path, root=str(store))
    with monkeypatch.context() as patch:
        patch.setattr(cli, "load", load_and_get_the_stop_signal)
        started = time.monotonic()
        assert status_of(["--config", path, "--once"]) == 143
        assert time.monotonic() - started < 5
    parser = cli._parser

    def parser_and_the_stop_signal():
        send_stop()                     # before the mode is known: noted, and taken when start-up begins
        return parser()

    monkeypatch.setattr(cli, "_parser", parser_and_the_stop_signal)
    assert status_of(["--config", path]) == 143                      # run once is also the default
    assert capsys.readouterr().out == ""


def test_a_single_run_stopped_while_it_deletes_prints_its_report_and_is_not_a_clean_run(store: Path, tmp_path: Path,
                                                                                         capsys: pytest.CaptureFixture[str],
                                                                                         monkeypatch: pytest.MonkeyPatch,
                                                                                         handlers_as_found):
    # Under a Kubernetes Job the exit status decides whether the run counts as done.
    now = time.time()
    for n in range(300):
        put(store, f"m_abc_r0/{n:03x}/00_g0/{n:04x}.bin", age=3 * DAY, now=now, size=100)
    tried: list[str] = []
    signals = [_signal.SIGTERM, _signal.SIGINT]
    lock = _threading.Lock()
    delete_one = FsBackend._delete_one

    def delete_and_get_a_signal_at_the_50th_file(self, obj, result):
        with lock:
            tried.append(obj.key)
            n = len(tried)
        if n == 50:
            send_stop(signals.pop(0))
        REAL_SLEEP(0.005)
        return delete_one(self, obj, result)

    monkeypatch.setattr(FsBackend, "_delete_one", delete_and_get_a_signal_at_the_50th_file)
    path = write_config(tmp_path, root=str(store), ttl_s=DAY, min_age_s=0, workers=4)
    assert status_of(["--config", path, "--once"]) == 143            # cut short by the stop signal
    report = json.loads(capsys.readouterr().out)
    left = len(files(store))
    assert report["stopped"] is True and 0 < left < 300 - 40 and report["deleted_objects"]["age"] == 300 - left
    tried.clear()
    with pytest.raises(KeyboardInterrupt):                          # cut short by an interrupt: as Python has it
        cli.main(["--config", path, "--once"])
    report = json.loads(capsys.readouterr().out)
    assert report["stopped"] is True and report["deleted_objects"]["age"] == left - len(files(store)) > 0


def test_a_single_run_that_was_complete_exits_0_whatever_came_after(store: Path, tmp_path: Path,
                                                                    capsys: pytest.CaptureFixture[str],
                                                                    monkeypatch: pytest.MonkeyPatch, handlers_as_found):
    put(store, "m_abc_r0/old.bin", age=3 * DAY, now=time.time())
    to_json = Report.to_json

    def report_and_get_the_stop_signal(self):
        send_stop()                     # the store was listed, the file deleted, the report made
        return to_json(self)

    monkeypatch.setattr(Report, "to_json", report_and_get_the_stop_signal)
    assert cli.main(["--config", write_config(tmp_path, root=str(store), ttl_s=DAY, min_age_s=0), "--once"]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["deleted_objects"]["age"] == 1 and report["stopped"] is False


def test_a_stop_during_the_deletions_reports_what_was_deleted(store: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str],
                                                              monkeypatch: pytest.MonkeyPatch, caplog, handlers_as_found):
    now = time.time()
    for n in range(300):
        put(store, f"m_abc_r0/{n:03x}/00_g0/{n:04x}.bin", age=3 * DAY, now=now, size=100)
    tried: list[str] = []
    delete_one = FsBackend._delete_one

    def delete_and_get_the_stop_signal_at_the_50th_file(self, obj, result):
        tried.append(obj.key)
        if len(tried) == 50:
            send_stop()
        REAL_SLEEP(0.005)
        return delete_one(self, obj, result)

    monkeypatch.setattr(FsBackend, "_delete_one", delete_and_get_the_stop_signal_at_the_50th_file)
    path = write_config(tmp_path, root=str(store), ttl_s=DAY, min_age_s=0, workers=4)
    with caplog.at_level(logging.WARNING, logger="fhr3.storemgr"):
        assert cli.main(["--config", path, "--interval", "30"]) == 0
    report = json.loads(capsys.readouterr().out)                    # one report line: the run that was cut short
    left = len(files(store))
    assert 0 < left < 300 - 40                                      # it stopped deleting soon after the signal
    assert report["deleted_objects"]["age"] == 300 - left           # and reports exactly what it deleted
    assert report["objects_after"] == left and report["dirs_removed"] == 0
    assert report["stopped"] is True and report["deferred"] == left         # the deletions it did not try
    assert any("asked to stop during the deletions" in r.getMessage() for r in caplog.records)


def test_deferred_counts_only_the_deletions_that_were_not_tried(store: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str],
                                                                monkeypatch: pytest.MonkeyPatch, handlers_as_found):
    now = time.time()
    for n in range(300):
        put(store, f"m_abc_r0/{n:03x}/00_g0/{n:04x}.bin", age=3 * DAY, now=now, size=100)
    tried: list[str] = []
    lock = _threading.Lock()
    delete_one = FsBackend._delete_one

    def delete_after_someone_else(self, obj, result):
        with lock:
            tried.append(obj.key)
            n = len(tried)
        if n <= 10:
            os.unlink(store / obj.key)                              # gone before the store manager gets there
        elif n <= 20:
            os.utime(store / obj.key)                               # used again since it was listed: tried, and left
        if n == 50:
            send_stop()
        REAL_SLEEP(0.005)
        return delete_one(self, obj, result)

    monkeypatch.setattr(FsBackend, "_delete_one", delete_after_someone_else)
    path = write_config(tmp_path, root=str(store), ttl_s=DAY, min_age_s=0, workers=4)
    assert cli.main(["--config", path, "--interval", "30"]) == 0
    report = json.loads(capsys.readouterr().out)
    left = len(files(store))
    assert report["stopped"] is True and report["missing"] >= 1 and report["skipped_recent"] == 10
    assert report["deferred"] == left - 10                          # on disk: the ten that were left, and the files not tried
    assert report["deleted_objects"]["age"] + report["missing"] + report["skipped_recent"] + report["deferred"] == 300


def test_directories_removed_before_a_stop_are_counted(store: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str],
                                                       monkeypatch: pytest.MonkeyPatch, handlers_as_found):
    from fhr3.storemgr import backends

    now = time.time()
    for n in range(150):
        put(store, f"m_abc_r0/{n:03x}/00_g0/x.bin", age=3 * DAY, now=now)
    directories = lambda: sum(len(dirs) for _path, dirs, _files in os.walk(store))     # noqa: E731
    before = directories()                                          # 301
    rmdir = os.rmdir
    removals: list[int] = []

    def rmdir_and_get_the_stop_signal_at_the_100th(*args, **kwargs):
        removals.append(1)
        if len(removals) == 100:
            send_stop()
        return rmdir(*args, **kwargs)

    monkeypatch.setattr(backends.os, "rmdir", rmdir_and_get_the_stop_signal_at_the_100th)
    path = write_config(tmp_path, root=str(store), ttl_s=DAY, min_age_s=0, workers=4)
    assert cli.main(["--config", path, "--interval", "30"]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["deleted_objects"]["age"] == 150 and report["stopped"] is True
    assert 100 <= report["dirs_removed"] < before                   # cut short while they were removed
    assert report["dirs_removed"] == before - directories()         # and it counts the ones that are gone


def test_a_complete_removal_of_directories_after_a_stopped_one_is_not_said_to_be_stopped(store: Path):
    # For a program that goes on using the backend after a stop.
    for n in range(8):
        (store / "m_abc_r0" / f"{n:03x}" / "00_g0").mkdir(parents=True)
    keys = [f"m_abc_r0/{n:03x}/00_g0/x.bin" for n in range(8)]
    asked = [True]
    backend = FsBackend(store, workers=2, should_stop=lambda: bool(asked))
    assert backend.remove_empty_dirs(keys) == 0 and backend.left_directories is True
    asked.clear()
    assert backend.remove_empty_dirs(keys) == 17 and backend.left_directories is False


def test_a_stop_while_emptied_directories_are_removed_is_said(store: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str],
                                                              monkeypatch: pytest.MonkeyPatch, caplog, handlers_as_found):
    now = time.time()
    for n in range(100):
        put(store, f"m_abc_r0/{n:03x}/00_g0/x.bin", age=3 * DAY, now=now)
    remove_empty_dirs = FsBackend.remove_empty_dirs

    def stop_then_remove(self, keys):
        send_stop()
        return remove_empty_dirs(self, keys)

    monkeypatch.setattr(FsBackend, "remove_empty_dirs", stop_then_remove)
    path = write_config(tmp_path, root=str(store), ttl_s=DAY, min_age_s=0, workers=4)
    with caplog.at_level(logging.WARNING, logger="fhr3.storemgr"):
        assert cli.main(["--config", path, "--interval", "30"]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["deleted_objects"]["age"] == 100 and report["dirs_removed"] == 0
    assert report["stopped"] is True and report["deferred"] == 0    # every deletion was tried; 200 directories stay
    assert any("asked to stop while the directories" in r.getMessage() for r in caplog.records)


def test_a_second_stop_signal_changes_nothing(store: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                              handlers_as_found):
    quiet: list[str] = []

    def sleep_and_get_three_stop_signals(seconds: float) -> None:
        handler = _signal.getsignal(_signal.SIGTERM)
        with pytest.raises(KeyboardInterrupt):                      # the first one ends the wait
            handler(_signal.SIGTERM, None)
        try:
            handler(_signal.SIGTERM, None)                          # the second one must not interrupt again
            quiet.append("second")
            handler(_signal.SIGINT, None)                           # nor an interrupt from the keyboard after it
            quiet.append("third")
        finally:
            raise KeyboardInterrupt                                 # what the first one raised

    monkeypatch.setattr(cli.time, "sleep", sleep_and_get_three_stop_signals)
    assert cli.main(["--config", write_config(tmp_path, root=str(store)), "--interval", "30"]) == 0
    assert quiet == ["second", "third"]


def test_an_interrupt_from_the_keyboard_is_noted_and_does_not_interrupt_a_run(store: Path, tmp_path: Path,
                                                                              capsys: pytest.CaptureFixture[str],
                                                                              monkeypatch: pytest.MonkeyPatch,
                                                                              handlers_as_found):
    # Like SIGTERM, an interrupt from the keyboard is only noted while a run is in progress: the handler must not
    # raise at whatever line the main thread has reached. Here the main thread is making the report of a run.
    to_json = Report.to_json

    def report_and_get_an_interrupt(self):
        send_stop(_signal.SIGINT)
        return to_json(self)

    monkeypatch.setattr(Report, "to_json", report_and_get_an_interrupt)
    monkeypatch.setattr(cli.time, "sleep", lambda seconds: pytest.fail("the store manager began its wait after the interrupt"))
    assert cli.main(["--config", write_config(tmp_path, root=str(store)), "--interval", "30"]) == 0
    assert len(capsys.readouterr().out.splitlines()) == 1           # the run that was complete is reported


def test_an_interrupt_from_the_keyboard_ends_a_walk_and_a_single_run_raises_it(store: Path, tmp_path: Path,
                                                                               capsys: pytest.CaptureFixture[str],
                                                                               monkeypatch: pytest.MonkeyPatch,
                                                                               handlers_as_found):
    # Python's own handler for SIGINT raises KeyboardInterrupt at whatever line the main thread has reached; inside the
    # thread pool's code that can leave a lock taken, and the process then runs for good.
    directories = slow_tree(store, 2, 50)
    scanned: list[tuple[str, ...]] = []
    during: list[object] = []
    scan = FsBackend._scan

    def scan_and_get_an_interrupt_at_the_10th_directory(self, parts):
        scanned.append(parts)
        if len(scanned) == 10:
            during.append(_signal.getsignal(_signal.SIGINT))
            send_stop(_signal.SIGINT)
        REAL_SLEEP(0.01)
        return scan(self, parts)

    monkeypatch.setattr(FsBackend, "_scan", scan_and_get_an_interrupt_at_the_10th_directory)
    path = write_config(tmp_path, root=str(store), workers=4)
    assert cli.main(["--config", path, "--interval", "30"]) == 0    # the loop ends with status 0 on an interrupt
    assert during[0] is not handlers_as_found[_signal.SIGINT]       # the store manager's handler, not Python's own
    assert 10 <= len(scanned) < directories - 30 and capsys.readouterr().out == ""
    scanned.clear()
    with pytest.raises(KeyboardInterrupt):                          # a single run: as Python has it
        cli.main(["--config", path, "--once"])
    assert 10 <= len(scanned) < directories - 30 and capsys.readouterr().out == ""


def test_an_interrupt_from_the_keyboard_does_not_interrupt_a_single_run_either(store: Path, tmp_path: Path,
                                                                               capsys: pytest.CaptureFixture[str],
                                                                               monkeypatch: pytest.MonkeyPatch,
                                                                               handlers_as_found):
    # The same in a single run. A handler that raised there at whatever line the main thread has reached could do so
    # inside the thread pool's code, and the process could then stay for good.
    put(store, "m_abc_r0/old.bin", age=3 * DAY, now=time.time())
    to_json = Report.to_json

    def report_and_get_an_interrupt(self):
        send_stop(_signal.SIGINT)       # the run's work is done: noted, and nothing more
        return to_json(self)

    monkeypatch.setattr(Report, "to_json", report_and_get_an_interrupt)
    assert status_of(["--config", write_config(tmp_path, root=str(store), ttl_s=DAY, min_age_s=0), "--once"]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["deleted_objects"]["age"] == 1 and report["stopped"] is False


def test_an_interrupt_from_the_keyboard_ends_the_wait_between_two_runs(store: Path, tmp_path: Path,
                                                                       capsys: pytest.CaptureFixture[str],
                                                                       monkeypatch: pytest.MonkeyPatch, handlers_as_found):
    # Where the handler may interrupt, it must do so for the interrupt from the keyboard too. If it only noted that
    # one, the wait would go on, and a SIGTERM sent afterwards would count as a second signal and change nothing.
    def sleep_and_get_an_interrupt(seconds: float) -> None:
        _threading.Timer(0.3, send_stop, (_signal.SIGINT,)).start()
        REAL_SLEEP(20)                  # the handler interrupts this wait
        raise AssertionError("the interrupt did not end the wait")

    monkeypatch.setattr(cli.time, "sleep", sleep_and_get_an_interrupt)
    started = time.monotonic()
    assert status_of(["--config", write_config(tmp_path, root=str(store)), "--interval", "30"]) == 0
    assert time.monotonic() - started < 5
    assert len(capsys.readouterr().out.splitlines()) == 1           # the one run before the wait


def test_an_interrupt_from_the_keyboard_during_start_up_ends_the_process(store: Path, tmp_path: Path,
                                                                         capsys: pytest.CaptureFixture[str],
                                                                         monkeypatch: pytest.MonkeyPatch, handlers_as_found):
    slow_tree(store, 1, 3)
    load_config = cli.load

    def load_and_get_an_interrupt(path):
        _threading.Timer(0.3, send_stop, (_signal.SIGINT,)).start()
        REAL_SLEEP(20)                  # the handler interrupts this: nothing is held at start-up
        return load_config(path)

    monkeypatch.setattr(cli, "load", load_and_get_an_interrupt)
    monkeypatch.setattr(FsBackend, "_scan", lambda self, parts: pytest.fail("a run was started after the interrupt"))
    path = write_config(tmp_path, root=str(store))
    started = time.monotonic()
    assert status_of(["--config", path, "--interval", "30"]) == 0
    with pytest.raises(KeyboardInterrupt):                          # a single run: as Python has it
        cli.main(["--config", path, "--once"])
    assert time.monotonic() - started < 5
    assert capsys.readouterr().out == ""


def test_the_first_of_two_different_signals_decides_how_a_single_run_ends(store: Path, tmp_path: Path,
                                                                          capsys: pytest.CaptureFixture[str],
                                                                          monkeypatch: pytest.MonkeyPatch, handlers_as_found):
    slow_tree(store, 2, 50)
    scanned: list[tuple[str, ...]] = []
    order: list[int] = []
    lock = _threading.Lock()
    scan = FsBackend._scan

    def scan_and_get_two_signals_at_the_10th_directory(self, parts):
        with lock:
            scanned.append(parts)
            n = len(scanned)
        if n == 10:
            send_stop(order[0])
            REAL_SLEEP(0.05)            # the first is handled by now; the walk cannot end before this thread is back
            send_stop(order[1])
        REAL_SLEEP(0.01)
        return scan(self, parts)

    monkeypatch.setattr(FsBackend, "_scan", scan_and_get_two_signals_at_the_10th_directory)
    path = write_config(tmp_path, root=str(store), workers=4)
    order[:] = [_signal.SIGTERM, _signal.SIGINT]
    assert status_of(["--config", path, "--once"]) == 143            # the stop signal came first
    scanned.clear()
    order[:] = [_signal.SIGINT, _signal.SIGTERM]
    with pytest.raises(KeyboardInterrupt):                          # the interrupt came first
        cli.main(["--config", path, "--once"])
    assert capsys.readouterr().out == ""


class Bucket:
    """The two calls of an object store that the backend uses, over a list; ``after_delete(n)`` runs at the end
    of each delete call, with the number of objects deleted so far."""

    def __init__(self, objects: int, after_delete=None) -> None:
        self.keys = [f"prod/m_abc_r0/{n:05d}.bin" for n in range(objects)]
        self.deleted: list[str] = []
        self.after_delete = after_delete

    def list_objects_v2(self, **request):
        old = datetime.now(timezone.utc) - timedelta(days=30)
        return {"IsTruncated": False, "Contents": [{"Key": key, "Size": 10, "LastModified": old} for key in self.keys]}

    def delete_objects(self, **request):
        self.deleted.extend(o["Key"] for o in request["Delete"]["Objects"])
        if self.after_delete:
            self.after_delete(len(self.deleted))
        return {}


def bucket_config(tmp_path: Path) -> str:
    path = tmp_path / "store.json"
    path.write_text(json.dumps({"backend": "s3", "bucket": "kv", "prefix": "prod", "ttl_s": DAY, "min_age_s": 0}))
    return str(path)


def test_the_stop_signal_ends_a_wait_for_the_bucket(tmp_path: Path, capsys: pytest.CaptureFixture[str],
                                                    monkeypatch: pytest.MonkeyPatch, handlers_as_found):
    from fhr3.storemgr import backends

    class SlowBucket:
        def list_objects_v2(self, **request):
            _threading.Timer(0.3, send_stop).start()
            REAL_SLEEP(20)              # a call to the object store that does not come back
            raise AssertionError("SIGTERM did not end the wait for the bucket")

    monkeypatch.setattr(backends, "_boto3_client", lambda endpoint_url: SlowBucket())
    started = time.monotonic()
    assert cli.main(["--config", bucket_config(tmp_path), "--interval", "30"]) == 0
    assert time.monotonic() - started < 5
    assert capsys.readouterr().out == ""


def test_the_stop_signal_ends_the_making_of_a_client_that_takes_long(tmp_path: Path, capsys: pytest.CaptureFixture[str],
                                                                     monkeypatch: pytest.MonkeyPatch, handlers_as_found):
    # Making the client of an object store can take seconds (it may fetch credentials over the network).
    from fhr3.storemgr import backends

    def client_that_takes_long(endpoint_url):
        _threading.Timer(0.3, send_stop).start()
        REAL_SLEEP(20)                  # the handler interrupts this: start-up holds nothing
        raise AssertionError("SIGTERM did not end the making of the client")

    monkeypatch.setattr(backends, "_boto3_client", client_that_takes_long)
    started = time.monotonic()
    assert status_of(["--config", bucket_config(tmp_path), "--interval", "30"]) == 0
    assert time.monotonic() - started < 5
    assert capsys.readouterr().out == ""


def test_a_stop_between_two_pages_of_a_bucket_gives_up_the_listing(tmp_path: Path, capsys: pytest.CaptureFixture[str],
                                                                    monkeypatch: pytest.MonkeyPatch, handlers_as_found):
    from fhr3.storemgr import backends

    class PagedBucket(Bucket):
        pages = 0

        def list_objects_v2(self, **request):
            self.pages += 1
            page = super().list_objects_v2(**request)
            return dict(page, IsTruncated=True, NextContinuationToken=str(self.pages))    # there is always one more

    bucket = PagedBucket(10)
    call = S3Backend._call

    def call_then_the_stop_signal(self, name, **request):
        response = call(self, name, **request)
        if bucket.pages == 2:
            send_stop()                 # between two pages: noted, and seen before the next call
        return response

    monkeypatch.setattr(S3Backend, "_call", call_then_the_stop_signal)
    monkeypatch.setattr(backends, "_boto3_client", lambda endpoint_url: bucket)
    assert cli.main(["--config", bucket_config(tmp_path), "--interval", "30"]) == 0
    assert bucket.pages == 2 and bucket.deleted == [] and capsys.readouterr().out == ""


def test_a_stop_between_two_batches_of_a_bucket_reports_what_was_deleted(tmp_path: Path, capsys: pytest.CaptureFixture[str],
                                                                         monkeypatch: pytest.MonkeyPatch, handlers_as_found):
    # The signal is handled when the first batch of 1,000 has come back and before the next is sent: a stop taken
    # at such a line must not lose the report of what has been deleted.
    from fhr3.storemgr import backends

    bucket = Bucket(2500)
    delete_batch = S3Backend._delete_batch

    def delete_batch_then_the_stop_signal(self, keys):
        failed = delete_batch(self, keys)
        if len(bucket.deleted) == 1000:
            send_stop()
        return failed

    monkeypatch.setattr(S3Backend, "_delete_batch", delete_batch_then_the_stop_signal)
    monkeypatch.setattr(backends, "_boto3_client", lambda endpoint_url: bucket)
    assert cli.main(["--config", bucket_config(tmp_path), "--interval", "30"]) == 0
    report = json.loads(capsys.readouterr().out)
    assert len(bucket.deleted) == 1000 and report["deleted_objects"]["age"] == 1000
    assert report["stopped"] is True and report["deferred"] == 1500


def test_a_batch_on_its_way_at_the_stop_is_counted_as_not_deleted(tmp_path: Path, capsys: pytest.CaptureFixture[str],
                                                                  monkeypatch: pytest.MonkeyPatch, handlers_as_found):
    from fhr3.storemgr import backends

    def stop_inside_the_second_call(deleted: int) -> None:
        if deleted == 2000:
            send_stop()
            REAL_SLEEP(20)              # the call does not come back; the handler ends the wait for it
            raise AssertionError("SIGTERM did not end the call of the object store")

    bucket = Bucket(2500, after_delete=stop_inside_the_second_call)
    monkeypatch.setattr(backends, "_boto3_client", lambda endpoint_url: bucket)
    started = time.monotonic()
    assert cli.main(["--config", bucket_config(tmp_path), "--interval", "30"]) == 0
    assert time.monotonic() - started < 5
    report = json.loads(capsys.readouterr().out)
    assert report["deleted_objects"]["age"] == 1000                 # the batch that had come back
    assert report["stopped"] is True and report["deferred"] == 1500         # the one on its way, and the last


def test_a_bucket_that_is_told_of_a_stop_makes_no_call():
    # A program that uses the backend without the command line gives it only `should_stop`.
    from fhr3.storemgr import StopAsked

    bucket = Bucket(3)
    bucket.list_objects_v2 = bucket.delete_objects = lambda **request: pytest.fail("the object store was called after the stop")
    backend = S3Backend("kv", "prod", client=bucket, should_stop=lambda: True)
    with pytest.raises(StopAsked):
        list(backend.list())
    result = backend.delete([ObjectInfo("m_abc_r0/00000.bin", 10, 0.0)])
    assert result.stopped is True and result.deleted == [] and result.errors == []


def test_an_answer_of_the_bucket_that_had_arrived_at_the_stop_is_used():
    # The stop is handled when a delete call has come back: the batch it deleted must be in the result.
    from contextlib import contextmanager

    bucket = Bucket(1500)
    asked: list[bool] = []

    @contextmanager
    def interruptible():
        yield
        if not asked:
            asked.append(True)
            raise KeyboardInterrupt

    backend = S3Backend("kv", "prod", client=bucket, should_stop=lambda: bool(asked), interruptible=interruptible)
    result = backend.delete([ObjectInfo(f"m_abc_r0/{n:05d}.bin", 10, 0.0) for n in range(1500)])
    assert len(bucket.deleted) == 1000 and len(result.deleted) == 1000 and result.stopped is True


def test_an_interrupt_that_is_not_a_stop_passes_through_the_bucket():
    class InterruptedBucket(Bucket):
        def list_objects_v2(self, **request):
            raise KeyboardInterrupt

        def delete_objects(self, **request):
            raise KeyboardInterrupt

    backend = S3Backend("kv", "prod", client=InterruptedBucket(3))          # nobody asked for a stop
    with pytest.raises(KeyboardInterrupt):
        list(backend.list())
    with pytest.raises(KeyboardInterrupt):
        backend.delete([ObjectInfo("m_abc_r0/00000.bin", 10, 0.0)])


def test_main_puts_back_the_handlers_it_found(store: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str],
                                              monkeypatch: pytest.MonkeyPatch, handlers_as_found):
    before = handlers_as_found
    seen: list[dict] = []
    scan = FsBackend._scan
    monkeypatch.setattr(FsBackend, "_scan", lambda self, parts: (
        seen.append({signum: _signal.getsignal(signum) for signum in before}), scan(self, parts))[1])
    assert cli.main(["--config", write_config(tmp_path, root=str(store)), "--once"]) == 0
    for signum in before:                                           # set during the run, also for a single run
        assert callable(seen[0][signum]) and seen[0][signum] is not before[signum]
        assert _signal.getsignal(signum) is before[signum]          # and taken away after it
    with pytest.raises(SystemExit):
        cli.main(["--config", write_config(tmp_path, root=str(store)), "--interval", "0"])
    assert {signum: _signal.getsignal(signum) for signum in before} == before     # also when main() ends on bad usage

    def own(signum, frame):             # a handler for the interrupt that the calling program set itself
        return None

    _signal.signal(_signal.SIGINT, own)
    try:
        seen.clear()
        assert status_of(["--config", write_config(tmp_path, root=str(store)), "--once"]) == 0
        assert callable(seen[0][_signal.SIGINT]) and seen[0][_signal.SIGINT] is not own     # the store manager's, during the run
        assert _signal.getsignal(_signal.SIGINT) is own             # and the program's own after it
    finally:
        _signal.signal(_signal.SIGINT, before[_signal.SIGINT])


def test_main_called_in_another_thread_sets_no_handler(store: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str],
                                                       monkeypatch: pytest.MonkeyPatch, handlers_as_found):
    # Python lets only the main thread set a handler. A program that runs the store manager in another thread keeps
    # its own handling of signals, and main() must not fail there.
    before = handlers_as_found
    during: list[dict] = []
    outcome: list[object] = []
    scan = FsBackend._scan
    monkeypatch.setattr(FsBackend, "_scan", lambda self, parts: (
        during.append({signum: _signal.getsignal(signum) for signum in before}), scan(self, parts))[1])
    path = write_config(tmp_path, root=str(store))

    def run() -> None:
        try:
            outcome.append(cli.main(["--config", path, "--once"]))
        except BaseException as exc:    # noqa: BLE001   the test reports whatever it was
            outcome.append(exc)

    thread = _threading.Thread(target=run)
    thread.start()
    thread.join(20)
    assert outcome == [0]
    assert during and during[0] == before                           # no handler was set for the run
    assert len(capsys.readouterr().out.splitlines()) == 1


def test_a_handler_that_was_set_outside_python_stays_replaced_and_that_is_said(store: Path, tmp_path: Path,
                                                                               monkeypatch: pytest.MonkeyPatch, caplog,
                                                                               handlers_as_found):
    # For a handler that a C program set, Python's signal.signal returns None, and None cannot be set again.
    before = handlers_as_found
    set_handler = _signal.signal
    asked_for: list[int] = []

    def signal_that_finds_a_handler_from_outside_python(signum, handler):
        found = set_handler(signum, handler)
        asked_for.append(signum)
        return None if signum == _signal.SIGTERM and asked_for.count(signum) == 1 else found

    path = write_config(tmp_path, root=str(store))
    try:
        with monkeypatch.context() as patch, caplog.at_level(logging.WARNING, logger="fhr3.storemgr"):
            patch.setattr(cli.signal, "signal", signal_that_finds_a_handler_from_outside_python)
            assert status_of(["--config", path, "--once"]) == 0      # and no exception from the clean-up
        assert any("set outside Python" in r.getMessage() for r in caplog.records)
        left = _signal.getsignal(_signal.SIGTERM)
        assert callable(left) and left is not before[_signal.SIGTERM]       # the store manager's handler stays
        left(_signal.SIGTERM, None)                                 # a later signal is noted, and nothing more
        left(_signal.SIGINT, None)
        assert _signal.getsignal(_signal.SIGINT) is before[_signal.SIGINT]  # the other handler was put back
    finally:
        set_handler(_signal.SIGTERM, before[_signal.SIGTERM])


def test_after_its_work_the_handler_only_notes_a_signal(store: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                                        handlers_as_found):
    # `interruptible()` sets `may_interrupt` back when its block is left. An exception that is not the handler's can
    # leave it before that is arranged (the handler of another signal that raises between two of its lines); the
    # test makes that state by hand. main() must still end with a handler that only notes a signal: the handler
    # stays set for a moment in every program, and for good where the earlier one cannot be put back.
    work, restore = cli._main, cli._restore
    raised: list[str] = []

    def work_that_leaves_may_interrupt_set(argv, stop):
        status = work(argv, stop)
        stop.may_interrupt = True
        return status

    def one_more_signal_then_restore(previous):
        try:
            send_stop()                 # the store manager's handler is still set here
            REAL_SLEEP(0.01)
        except KeyboardInterrupt:
            raised.append("the handler interrupted after the work had ended")
        finally:
            restore(previous)

    monkeypatch.setattr(cli, "_main", work_that_leaves_may_interrupt_set)
    monkeypatch.setattr(cli, "_restore", one_more_signal_then_restore)
    assert status_of(["--config", write_config(tmp_path, root=str(store)), "--once"]) == 0
    assert raised == []


def test_as_a_first_process_the_store_manager_ends_on_sigterm_while_it_waits(store: Path, tmp_path: Path):
    proc = first_process(["--config", write_config(tmp_path, root=str(store)), "--interval", "30"])
    try:
        assert first_report(proc)["objects_before"] == 0            # its first run is done: it now waits 30 s
        proc.send_signal(_signal.SIGTERM)
        assert ended_within(proc, 5) < 2 and proc.returncode == 0
    finally:
        if proc.poll() is None:
            proc.kill()


def test_an_interrupt_that_was_ignored_when_the_process_started_stays_ignored(store: Path, tmp_path: Path):
    # A shell without job control starts its background commands with SIGINT ignored, and Python leaves it so.
    env = dict(os.environ, PYTHONPATH=str(Path(cli.__file__).resolve().parents[2]))

    def ignore_both():
        _signal.signal(_signal.SIGTERM, _signal.SIG_IGN)
        _signal.signal(_signal.SIGINT, _signal.SIG_IGN)

    proc = subprocess.Popen([sys.executable, "-m", "fhr3.cli", "store-manager", "--config",
                             write_config(tmp_path, root=str(store)), "--interval", "30"],
                            stdout=subprocess.PIPE, stderr=subprocess.PIPE, env=env, text=True, preexec_fn=ignore_both)
    try:
        assert first_report(proc)["objects_before"] == 0
        proc.send_signal(_signal.SIGINT)
        REAL_SLEEP(1.0)
        assert proc.poll() is None, "an interrupt that was ignored at the start ended the store manager"
        proc.send_signal(_signal.SIGTERM)                           # the stop signal is taken whatever was set before
        assert ended_within(proc, 5) < 2 and proc.returncode == 0
    finally:
        if proc.poll() is None:
            proc.kill()


def test_as_a_first_process_the_store_manager_ends_on_sigterm_while_a_thread_waits_for_the_limit(store: Path,
                                                                                                tmp_path: Path):
    # A thread of the walk waits for `max_ops_per_s` (here 30 s). The stop must not wait for it.
    path = write_config(tmp_path, root=str(store), max_ops_per_s=20, workers=4)
    proc = first_process(["--config", path, "--interval", "0.2"])
    try:
        assert first_report(proc)["objects_before"] == 0            # the handler is set and the loop runs
        two_slow_directories(store)
        # The next walk reaches the two directories about 1.2 s from here, and one thread then waits 30 s. If the
        # machine is so slow that it has not got there after 3 s, the test still passes, on another state.
        REAL_SLEEP(3.0)
        proc.send_signal(_signal.SIGTERM)
        assert ended_within(proc, 10) < 2 and proc.returncode == 0
        later = [json.loads(line) for line in proc.stdout.read().splitlines()]
        assert all(report["objects_before"] < 1200 for report in later)        # that walk was given up, not finished
    finally:
        if proc.poll() is None:
            proc.kill()


def test_as_a_first_process_a_single_run_ends_on_sigterm(store: Path, tmp_path: Path):
    two_slow_directories(store)
    path = write_config(tmp_path, root=str(store), max_ops_per_s=20, workers=4)        # a run of more than 30 s
    proc = first_process(["--config", path, "--once"])
    try:
        # A single run prints nothing before its end, so the test cannot see when the program has set its handler,
        # and a signal before that is lost (which is not what this test is about): it sends the signal until the
        # process has ended.
        started = time.monotonic()
        while proc.poll() is None and time.monotonic() - started < 10:
            proc.send_signal(_signal.SIGTERM)
            REAL_SLEEP(0.25)
        if proc.poll() is None:
            proc.kill()
            proc.wait()
            pytest.fail("a single run was still running 10 s after the first SIGTERM")
        assert proc.returncode == 143
        assert proc.stdout.read() == ""                 # the run was cut short: no report
    finally:
        if proc.poll() is None:
            proc.kill()


@pytest.mark.parametrize("argv", [["--interval", "0"], ["--interval", "-5"], ["--interval", "soon"],
                                  ["--once", "--interval", "5"], []])
def test_cli_rejects_bad_usage(tmp_path: Path, argv: list[str]):
    with pytest.raises(SystemExit) as exit_info:
        cli.main((["--config", write_config(tmp_path, root="/s")] if argv else []) + argv)
    assert exit_info.value.code == 2


def test_cli_exits_2_on_a_bad_configuration(tmp_path: Path, capsys: pytest.CaptureFixture[str]):
    assert cli.main(["--config", write_config(tmp_path, root="/s", max_byte=1)]) == 2
    captured = capsys.readouterr()
    assert captured.out == "" and "did you mean 'max_bytes'" in captured.err
    assert cli.main(["--config", str(tmp_path / "absent.json")]) == 2


def test_cli_exits_1_when_the_run_reports_errors(tmp_path: Path,
                                                 capsys: pytest.CaptureFixture[str]):
    path = write_config(tmp_path, root=str(tmp_path / "not-mounted"), ttl_s=DAY)
    assert cli.main(["--config", path]) == 1
    assert json.loads(capsys.readouterr().out)["error_count"] == 1


def test_python_dash_m_runs_the_cli(store: Path, tmp_path: Path):
    put(store, "m_abc_r0/old.bin", age=3 * DAY, now=time.time())
    path = write_config(tmp_path, root=str(store), ttl_s=DAY)
    command = [sys.executable, "-m", "fhr3.storemgr", "--config", path, "--dry-run", "-v"]
    done = subprocess.run(command, capture_output=True, text=True, timeout=60)
    assert done.returncode == 0, done.stderr
    assert json.loads(done.stdout)["deleted_objects"]["age"] == 1       # stdout: the report only
    assert "would delete m_abc_r0/old.bin (age, 10 bytes)" in done.stderr
    assert files(store) == {"m_abc_r0/old.bin"}


# -- the engine's configuration record ---------------------------------------------------------

def test_config_record_goes_only_with_its_configuration():
    from fhr3.storemgr.backends import ObjectInfo
    from fhr3.storemgr.config import from_dict
    from fhr3.storemgr.manager import Reason, is_config_record, plan

    day = 86400.0
    objs = [ObjectInfo("m_abc/config.json", 10, 0.0), ObjectInfo("m_abc_r0/aaa/bb_g0/h1.bin", 100, 0.0),
            ObjectInfo("m_abc_r0/aaa/bb_g0/h2.bin", 100, 9 * day)]
    assert is_config_record("m_abc/config.json") and not is_config_record("m_abc_r0/aaa/config.json")
    cfg = from_dict({"backend": "fs", "root": "/kv", "ttl_s": 2 * day, "max_bytes": 50})
    got = {d.obj.key: d.reason for d in plan(objs, cfg, 10 * day).deletions}
    assert "m_abc/config.json" not in got                       # neither age nor size takes it
    assert got["m_abc_r0/aaa/bb_g0/h1.bin"] == Reason.AGE
    gone = from_dict({"backend": "fs", "root": "/kv", "keep_configs": ["other_def"], "config_grace_s": day})
    old = [ObjectInfo("m_abc/config.json", 10, 0.0), ObjectInfo("m_abc_r0/aaa/bb_g0/h1.bin", 100, 0.0)]
    assert {d.obj.key for d in plan(old, gone, 10 * day).deletions} == {o.key for o in old}


def test_fs_listing_and_deleting_in_parallel_give_the_same_answer_as_one_thread(tmp_path):
    # On a network file system every directory read and every stat is a round trip, so the store is
    # listed and deleted from by many threads. They must give the answer one thread gives.
    from fhr3.storemgr.backends import FsBackend

    root = tmp_path / "store"
    for i in range(300):                                  # vLLM's layout: most files in a directory of their own
        d = root / "model_abc_r0" / f"{i % 37:03x}" / f"{i % 11:02x}_g0"
        d.mkdir(parents=True, exist_ok=True)
        (d / f"{i:064x}.bin").write_bytes(b"x" * (i % 5 + 1))
    (root / "model_abc").mkdir()
    (root / "model_abc" / "config.json").write_text("{}")
    one = list(FsBackend(root, workers=1).list())
    many = list(FsBackend(root, workers=16).list())
    assert many == one and len(one) == 301
    assert [o.key for o in one] == sorted(o.key for o in one)

    victims = one[10:200]
    result = FsBackend(root, workers=16).delete(victims)
    assert result.deleted == [o.key for o in victims]     # reported in the order they were given
    assert not result.errors and not result.missing
    removed = FsBackend(root, workers=16).remove_empty_dirs(result.deleted)
    assert removed > 0
    left = list(FsBackend(root, workers=16).list())
    assert {o.key for o in left} == {o.key for o in one} - {o.key for o in victims}
    assert (root / "model_abc" / "config.json").exists()


def _vllm_store(root, files: int, size: int = 100, start: float = 1_700_000_000.0):
    """A store in vLLM's layout, each file a little newer than the one before."""
    import os as _os
    for i in range(files):
        digest = f"{i * 2654435761 % 2 ** 32:08x}" + "0" * 56
        d = root / "model_abc_r0" / digest[:3] / f"{digest[3:5]}_g0"
        d.mkdir(parents=True, exist_ok=True)
        f = d / f"{digest}.bin"
        f.write_bytes(b"x" * size)
        _os.utime(f, (start + i, start + i))
    (root / "model_abc").mkdir(exist_ok=True)
    (root / "model_abc" / "config.json").write_text("{}")


def test_fs_shards_split_the_store_into_parts_that_cover_it_once(tmp_path):
    from fhr3.storemgr.backends import FsBackend

    root = tmp_path / "store"
    _vllm_store(root, 400)
    backend = FsBackend(root, workers=8)
    everything = {o.key for o in backend.list()}
    parts = [{o.key for o in backend.list(shard=(k, 4))} for k in range(4)]
    assert set().union(*parts) == everything
    config = "model_abc/config.json"
    for a in range(4):
        assert config in parts[a]                          # files above the hash directories: always listed
        for b in range(a + 1, 4):
            assert parts[a] & parts[b] == {config}
    sizes = [len(part) for part in parts]
    assert min(sizes) > 60 and max(sizes) < 140            # hash-named directories: a fair sample each


def test_a_store_scanned_in_parts_is_brought_to_its_budget(tmp_path):
    # Listing a whole store every cycle takes the filesystem's metadata capacity from the engines
    # writing to it. One part per run, held to its share of the budget.
    from fhr3.storemgr.backends import FsBackend
    from fhr3.storemgr.config import StoreConfig
    from fhr3.storemgr.manager import StoreManager

    root = tmp_path / "store"
    _vllm_store(root, 400, size=100)
    config = StoreConfig(backend="fs", root=str(root), max_bytes=10_000, low_watermark=0.9, min_age_s=0,
                         scan_shards=4)
    turn = iter(range(1000))
    manager = StoreManager(config, FsBackend(root, workers=8), clock=lambda: 1_800_000_000.0,
                           choose_shard=lambda n: next(turn) % n)
    first = manager.run_once()
    assert first.scanned_fraction == 0.25
    assert 60 < first.objects_before < 140                 # one part of four
    assert first.bytes_after <= 2_500                      # that part is within its share of the budget
    for _ in range(7):
        manager.run_once()
    left = [o for o in FsBackend(root).list() if o.key.endswith(".bin")]
    assert 80 <= len(left) <= 100                          # 10,000 bytes of 100-byte objects, down to the watermark
    assert (root / "model_abc" / "config.json").exists()


def test_the_operation_limit_slows_the_manager_down(tmp_path):
    import time as _time

    from fhr3.storemgr.backends import FsBackend

    root = tmp_path / "store"
    _vllm_store(root, 60)
    t0 = _time.monotonic()
    fast = list(FsBackend(root, workers=8).list())
    unlimited = _time.monotonic() - t0
    t0 = _time.monotonic()
    slow = list(FsBackend(root, workers=8, max_ops_per_s=400).list())
    limited = _time.monotonic() - t0
    assert slow == fast
    # About 60 files, each in two directories of its own: some 300 operations, so most of a second.
    assert limited > 0.4 and limited > 3 * unlimited


def test_scan_settings_are_validated():
    from fhr3.storemgr.config import StoreConfig

    for bad in ({"scan_shards": 0}, {"scan_shards": 5000}, {"max_ops_per_s": 0}, {"workers": 0}):
        with pytest.raises(ValueError):
            StoreConfig(backend="fs", root="/tmp/x", **bad)
    ok = StoreConfig(backend="fs", root="/tmp/x", scan_shards=16, max_ops_per_s=300, workers=8)
    assert (ok.scan_shards, ok.max_ops_per_s, ok.workers) == (16, 300, 8)


def test_parts_are_examined_in_turn_from_a_random_first_one(tmp_path):
    # With a part chosen at random each run, some parts would wait several rotations while
    # others are examined twice, and the store could grow past its budget.
    from fhr3.storemgr.backends import FsBackend
    from fhr3.storemgr.config import StoreConfig
    from fhr3.storemgr.manager import StoreManager

    root = tmp_path / "store"
    _vllm_store(root, 40)
    seen = []

    class Recording(FsBackend):
        def list(self, shard=None):
            seen.append(shard)
            return super().list(shard=shard)

    config = StoreConfig(backend="fs", root=str(root), max_bytes=10 ** 9, min_age_s=0, scan_shards=4)
    starts = iter([2, 99])
    manager = StoreManager(config, Recording(root, workers=4), clock=lambda: 1_800_000_000.0,
                           choose_shard=lambda n: next(starts))
    for _ in range(9):
        manager.run_once()
    assert seen == [(k, 4) for k in (2, 3, 0, 1, 2, 3, 0, 1, 2)]          # one random start, then every part in turn


def test_a_part_far_over_its_share_is_reported_and_logged_as_behind(tmp_path, caplog):
    # Here the engines have written four times what the budget allows. A store that grows to
    # several times its budget must not produce reports that look healthy.
    import logging

    from fhr3.storemgr.backends import FsBackend
    from fhr3.storemgr.config import StoreConfig
    from fhr3.storemgr.manager import BEHIND_FILL, StoreManager

    root = tmp_path / "store"
    _vllm_store(root, 400, size=100)                       # 40,000 bytes against a budget of 10,000
    config = StoreConfig(backend="fs", root=str(root), max_bytes=10_000, low_watermark=0.9, min_age_s=0,
                         scan_shards=4)
    manager = StoreManager(config, FsBackend(root, workers=8), clock=lambda: 1_800_000_000.0,
                           choose_shard=lambda n: 0)
    with caplog.at_level(logging.WARNING, logger="fhr3.storemgr.manager"):
        first = manager.run_once()
    assert first.part_fill is not None and 2.4 < first.part_fill < 5.6      # about four times its share
    assert first.behind is True and first.part_fill > BEHIND_FILL
    assert any("not keeping up with writes" in r.getMessage() for r in caplog.records)
    assert json.loads(first.to_json())["behind"] is True
    for _ in range(3):
        assert manager.run_once().behind is True           # the other three parts, each seen for the first time
    caplog.clear()
    with caplog.at_level(logging.WARNING, logger="fhr3.storemgr.manager"):
        again = manager.run_once()                         # the first part again: it was trimmed, nothing was written
    assert again.behind is False and again.part_fill <= 1.0
    assert not caplog.records


def test_part_fill_is_absent_without_a_budget_or_a_listing(tmp_path):
    from fhr3.storemgr.backends import FsBackend
    from fhr3.storemgr.config import StoreConfig
    from fhr3.storemgr.manager import StoreManager

    root = tmp_path / "store"
    _vllm_store(root, 20)
    no_budget = StoreManager(StoreConfig(backend="fs", root=str(root), ttl_s=10 ** 9, min_age_s=0),
                             FsBackend(root)).run_once()
    assert no_budget.part_fill is None and no_budget.behind is False
    missing = StoreManager(StoreConfig(backend="fs", root=str(tmp_path / "nowhere"), max_bytes=1000, min_age_s=0),
                           FsBackend(tmp_path / "nowhere")).run_once()
    assert missing.error_count == 1 and missing.part_fill is None and missing.behind is False


def test_the_loop_does_not_wait_while_the_manager_is_behind(monkeypatch, tmp_path):
    import types

    from fhr3.storemgr import cli

    config = tmp_path / "store.json"
    config.write_text(json.dumps({"backend": "fs", "root": str(tmp_path), "max_bytes": 1000}))
    runs = iter([True, True, False, True, False])
    done, sleeps = [], []

    def fake_run(manager):
        done.append(1)
        return types.SimpleNamespace(behind=next(runs), error_count=0)

    def fake_sleep(seconds):
        sleeps.append(len(done))
        if len(sleeps) == 2:
            raise KeyboardInterrupt

    monkeypatch.setattr(cli, "_run", fake_run)
    monkeypatch.setattr(cli.time, "sleep", fake_sleep)
    assert cli.main(["--config", str(config), "--interval", "30"]) == 0
    assert sleeps == [3, 5]                                # waited only after the third and the fifth run


# -- the index of what the store holds ---------------------------------------------------------

def chunk_key(i: int, group: int = 0) -> bytes:
    """A chunk key as vLLM makes one: a 32-byte block hash and a 4-byte group number."""
    return i.to_bytes(32, "big") + group.to_bytes(4, "big")


def index_of(store: Path, writer: str, now: list[float] | None = None, **settings: Any):
    """One pod's index of the store, with a clock the test moves."""
    from fhr3.storemgr.index import INDEX_DIR_NAME, StoreIndex

    return StoreIndex(store / INDEX_DIR_NAME / "dep", writer=writer,
                      clock=(lambda: now[0]) if now is not None else (lambda: NOW), **settings)


def segments(store: Path) -> list[str]:
    from fhr3.storemgr.index import INDEX_DIR_NAME

    return sorted(p.name for p in (store / INDEX_DIR_NAME / "dep").iterdir())


def test_a_lookup_in_the_index_never_touches_the_file_system(store: Path, monkeypatch: pytest.MonkeyPatch):
    """vLLM's file tier answers a lookup by asking the file system. With the index it is a dictionary read,
    for a chunk that is there and for one that is not, on the pod that wrote it and on any other."""
    writer, reader = index_of(store, "a"), index_of(store, "b")
    writer.add([chunk_key(1), chunk_key(2)])
    writer.flush()
    reader.refresh()

    def touched(*args: Any, **kwargs: Any):
        pytest.fail("a lookup went to the file system")

    for name in ("open", "stat", "lstat", "listdir", "scandir", "fstat", "access"):
        monkeypatch.setattr(os, name, touched)
    monkeypatch.setattr("builtins.open", touched)
    for index in (writer, reader):
        assert chunk_key(1) in index and chunk_key(2) in index and chunk_key(3) not in index
    monkeypatch.undo()
    assert len(reader) == 2


def test_a_pod_that_starts_learns_the_store_in_one_read_per_segment_not_one_call_per_chunk(
        store: Path, monkeypatch: pytest.MonkeyPatch):
    """A new or restarted pod must be able to use what the others wrote. It reads the manifest: one
    directory listing and one sequential read per writer's segment, whatever the number of chunks."""
    for writer in ("a", "b"):
        first = index_of(store, writer)
        first.add([chunk_key(i) for i in range(2_000)] if writer == "a" else [chunk_key(i) for i in range(2_000, 3_000)])
        first.flush()
    opened, real_open, real_listdir, listed = [], open, os.listdir, []
    monkeypatch.setattr("builtins.open", lambda *a, **k: opened.append(a[0]) or real_open(*a, **k))
    monkeypatch.setattr(os, "listdir", lambda *a: listed.append(a) or real_listdir(*a))
    monkeypatch.setattr(os, "stat", lambda *a, **k: pytest.fail("asked the file system about one file"))
    started = index_of(store, "new-pod")
    assert started.refresh() == 3_000
    monkeypatch.undo()
    assert len(opened) == 2 and len(listed) == 1            # two segments, 3,000 chunks
    assert all(chunk_key(i) in started for i in range(3_000)) and chunk_key(3_000) not in started
    assert started.stats["records_read"] == 3_000 and started.stats["segments"] == 2
    assert len(segments(store)) == 2                        # the new pod wrote nothing


def test_each_pod_appends_only_to_its_own_segment_and_learns_the_others(store: Path):
    """Several pods share one store. No file is written by two of them (appends from two clients of a
    network file system can overwrite each other), and each learns what the others wrote."""
    a, b = index_of(store, "pod-a"), index_of(store, "pod-b")
    a.add([chunk_key(1)])
    b.add([chunk_key(2)])
    assert chunk_key(1) in a and chunk_key(2) not in a      # its own writes are known at once
    assert (a.flush(), b.flush()) == (1, 1)
    names = segments(store)
    assert len(names) == 2 and names[0].endswith("-pod_a.log") and names[1].endswith("-pod_b.log")
    directory = store / ".fhr3-index" / "dep"
    assert (directory / names[0]).read_bytes() == b"+%s %.3f\n" % (chunk_key(1).hex().encode(), NOW)
    assert chunk_key(2).hex().encode() not in (directory / names[0]).read_bytes()
    assert a.refresh() == 1 and b.refresh() == 1            # each read the other's segment, not its own
    assert chunk_key(2) in a and chunk_key(1) in b


def test_refresh_reads_only_what_was_appended_since_and_waits_for_a_whole_line(store: Path):
    """The manifest is read from where the last reading stopped, so the cost of keeping up does not grow
    with the store. A line another pod is still writing is left for the next reading."""
    writer, reader = index_of(store, "a"), index_of(store, "b")
    writer.add([chunk_key(i) for i in range(3)])
    writer.flush()
    assert reader.refresh() == 3
    writer.add([chunk_key(i) for i in range(3, 5)])
    writer.flush()
    assert reader.refresh() == 2 and reader.refresh() == 0
    path = store / ".fhr3-index" / "dep" / segments(store)[0]
    line = b"+%s %.3f\n" % (chunk_key(9).hex().encode(), NOW)
    with open(path, "ab") as f:
        f.write(line[:30])                                  # half a line
    assert reader.refresh() == 0 and chunk_key(9) not in reader
    with open(path, "ab") as f:
        f.write(line[30:])
    assert reader.refresh() == 1 and chunk_key(9) in reader
    assert reader.stats["bad_records"] == 0


def test_a_writer_starts_a_new_segment_when_one_ends_and_readers_stop_opening_the_old_one(
        store: Path, monkeypatch: pytest.MonkeyPatch):
    """Segments are short so that the store manager can delete old ones whole. A reader must not keep
    opening every segment ever written: one whose end time has passed is read once more and then left."""
    from fhr3.storemgr.index import SKEW_S, segment_end, segment_seconds

    assert (segment_seconds(None), segment_seconds(86_400), segment_seconds(100), segment_seconds(10 ** 9)) == (
        86_400.0, 21_600.0, 60.0, 86_400.0)
    now = [NOW]
    writer, reader = index_of(store, "a", now, ttl_s=4 * HOUR), index_of(store, "b", now)
    assert writer.segment_s == HOUR
    writer.add([chunk_key(1)])
    writer.flush()
    first = segments(store)
    assert segment_end(first[0]) == NOW + HOUR + 1 and segment_end("seg-x-a.log") is None
    assert reader.refresh() == 1
    now[0] += HOUR + 2                                      # the first segment's time is over
    writer.add([chunk_key(2)])
    writer.flush()
    assert len(segments(store)) == 2
    assert reader.refresh() == 1                            # the old one is opened again: its writer may be slow
    now[0] += SKEW_S
    assert reader.refresh() == 0                            # ... and now for the last time
    opened, real_open = [], open
    monkeypatch.setattr("builtins.open", lambda *a, **k: opened.append(os.path.basename(a[0])) or real_open(*a, **k))
    assert reader.refresh() == 0
    monkeypatch.undo()
    assert opened == [name for name in segments(store) if name not in first]
    assert chunk_key(1) in reader and chunk_key(2) in reader


def test_an_entry_expires_after_the_time_to_live(store: Path):
    """The store manager deletes an object a fixed time after it was written. With ``ttl_s`` below that
    time the index stops naming the object first, so a pod never asks for one that has been deleted."""
    now = [NOW]
    writer = index_of(store, "a", now, ttl_s=100.0)
    writer.add([chunk_key(1)])
    now[0] += 60
    writer.add([chunk_key(2)])
    writer.flush()
    now[0] += 41                                            # the first is 101 s old, the second 41 s
    assert chunk_key(1) not in writer and chunk_key(2) in writer
    assert len(writer) == 2 and writer.prune() == 1 and len(writer) == 1
    started = index_of(store, "b", now, ttl_s=100.0)
    assert started.refresh() == 2 and len(started) == 1 and chunk_key(2) in started     # expired lines are not kept
    forever = index_of(store, "c", now)
    forever.refresh()
    now[0] += 10 * DAY
    assert chunk_key(1) in forever and forever.prune() == 0  # no time-to-live: an entry never expires


def test_a_failed_fetch_is_forgotten_by_this_pod_only_until_the_chunk_is_written_again(store: Path):
    """A fetch that fails means the object is gone or unreadable for this pod. The pod stops naming it,
    and the manifest lines it has already read must not bring it back. Other pods are not told: this
    pod cannot know why the fetch failed. A later write by anyone is believed again."""
    now = [NOW]
    a, b = index_of(store, "a", now), index_of(store, "b", now)
    a.add([chunk_key(1)])
    a.flush()
    b.refresh()
    b.discard([chunk_key(1)])
    assert chunk_key(1) not in b and b.stats["discarded"] == 1
    (store / ".fhr3-index" / "dep" / "seg-9999999999-copy.log").write_bytes(
        (store / ".fhr3-index" / "dep" / segments(store)[0]).read_bytes())      # the same line, read anew
    assert b.refresh() == 1 and chunk_key(1) not in b
    assert b.flush() == 0                                   # nothing about it goes into the manifest
    c = index_of(store, "c", now)
    c.refresh()
    assert chunk_key(1) in c
    now[0] += 5
    a.add([chunk_key(1)])                                   # computed and written again
    a.flush()
    assert b.refresh() == 1 and chunk_key(1) in b


def test_lines_that_are_not_records_are_counted_and_skipped(store: Path):
    """A damaged or foreign line in a manifest costs that line, not the index: the pod must still start."""
    from fhr3.storemgr.index import parse_record

    now = [NOW]
    directory = store / ".fhr3-index" / "dep"
    directory.mkdir(parents=True)
    good = b"+%s %.3f\n" % (chunk_key(7).hex().encode(), NOW - 5)
    late = b"+%s %.3f\n" % (chunk_key(8).hex().encode(), NOW + 10 ** 6)       # a writer whose clock is far ahead
    (directory / "seg-1900000000-x.log").write_bytes(
        b"# a comment\n" + good + b"+zz 12\n" + b"+" + chunk_key(1).hex().encode() + b"\n" + b"-ab 1.0\n" + late)
    (directory / "notes.txt").write_bytes(good.replace(b"07 ", b"09 "))        # not a segment: never read
    index = index_of(store, "a", now, ttl_s=100.0)
    assert index.refresh() == 2 and index.stats["bad_records"] == 4
    assert chunk_key(7) in index and chunk_key(8) in index and len(index) == 2
    now[0] += 101
    assert chunk_key(8) not in index                        # dated in the future: taken as written when read
    assert parse_record(good.rstrip()) == (chunk_key(7), NOW - 5)
    assert parse_record(b"") is None and parse_record(b"+ 1.0") is None and parse_record(b"+ab") is None


def test_a_store_that_cannot_be_read_or_written_leaves_the_pod_working(tmp_path: Path):
    """The index fails towards computing: no manifest, or a manifest that cannot be reached, is an empty
    index and never an error. Records that could not be written wait for the store to come back."""
    from fhr3.storemgr.index import StoreIndex

    absent = StoreIndex(tmp_path / "no-store" / ".fhr3-index" / "dep", writer="a", clock=lambda: NOW)
    assert absent.refresh() == 0 and absent.stats["read_errors"] == 0 and chunk_key(1) not in absent
    blocked = tmp_path / "blocked"
    blocked.write_text("a file where the directory should be")
    index = StoreIndex(blocked / "dep", writer="a", clock=lambda: NOW)
    assert index.refresh() == 0 and index.stats["read_errors"] == 1
    index.add([chunk_key(1), chunk_key(2)])
    assert index.flush() == 0 and index.stats["write_errors"] == 1
    assert chunk_key(1) in index                            # this pod still knows what it wrote
    blocked.unlink()                                        # the store is back
    assert index.flush() == 2 and index.stats["records_written"] == 2
    other = StoreIndex(blocked / "dep", writer="b", clock=lambda: NOW)
    assert other.refresh() == 2 and chunk_key(2) in other


def test_the_index_never_holds_more_than_its_limit_and_lets_the_oldest_go_first(
        store: Path, monkeypatch: pytest.MonkeyPatch):
    """The index lives in the engine's memory, and memory that grows without bound can take a node
    down. Whatever the store holds and whatever goes wrong with it, the index, the records waiting
    to be written and the failed fetches remembered each stay within a limit."""
    from fhr3.storemgr import index as index_module

    now = [NOW]
    writer = index_of(store, "a", now)
    for i in range(1_000):                                  # a store that holds ten times the reader's limit
        now[0] += 1
        writer.add([chunk_key(i)])
    writer.flush()
    reader = index_of(store, "b", now, max_entries=100)
    assert reader.refresh() == 1_000 and len(reader) == 90  # cut back to nine tenths of the limit
    assert all(chunk_key(i) in reader for i in range(910, 1_000)) and chunk_key(909) not in reader
    assert reader.stats["pruned"] == 910

    own = index_of(store, "c", now, max_entries=100)        # the same for what a pod writes itself
    own.add([chunk_key(i) for i in range(2_000, 2_111)])    # all at one instant: no "oldest" to choose by time
    assert len(own) == 111 and own.prune() == 21 and len(own) == 90
    own.add([chunk_key(i) for i in range(3_000, 3_010)])
    assert own.prune() == 0 and len(own) == 100             # within the limit: nothing goes

    own.discard([chunk_key(i) for i in range(5_000, 5_300)])        # a store that fails every fetch
    assert len(own._gone) == 100
    monkeypatch.setattr(index_module, "MAX_QUEUED", 10)
    stuck = index_of(store, "d", now)                       # a store that takes no writes, for a long time
    for i in range(35):
        stuck.add([chunk_key(i)])
    assert len(stuck._queue) == 15 and stuck.stats["records_dropped"] == 20      # the oldest ten went, twice
    assert stuck.flush() == 15 and all(chunk_key(i) in stuck for i in range(35))  # memory still knows them all


def test_manifest_files_go_by_age_and_never_to_make_room_or_as_a_configuration():
    """The store manager sees the manifest as files in the store. Deleting one to make room would hide
    objects that are still there from every pod that starts afterwards; treating its directory as a
    configuration would delete it at the first configuration change. By age it goes with its objects."""
    from fhr3.storemgr.manager import is_index_record, is_kv

    old_segment, new_segment = ".fhr3-index/dep/seg-1-a.log", ".fhr3-index/dep/seg-2-a.log"
    assert is_index_record(old_segment) and is_index_record("tenant-a/.fhr3-index/dep/seg-1-a.log")
    assert not is_index_record("m_abc_r0/aaa/bb_g0/h1.bin") and not is_index_record("m_abc_r0/.fhr3-index")
    assert not is_kv(old_segment) and not is_kv("m_abc/config.json") and is_kv("m_abc_r0/aaa/bb_g0/h1.bin")
    assert config_name(old_segment) is None
    objects = [obj(old_segment, size=1000, age=3 * DAY), obj(new_segment, size=1000, age=HOUR),
               obj("m_abc_r0/aaa/bb_g0/h1.bin", size=100, age=3 * DAY),
               obj("m_abc_r0/aaa/bb_g0/h2.bin", size=100, age=HOUR)]
    assert planned(objects, max_bytes=50, min_age_s=0) == [
        ("m_abc_r0/aaa/bb_g0/h1.bin", "size"), ("m_abc_r0/aaa/bb_g0/h2.bin", "size")]
    assert planned(objects, ttl_s=2 * DAY) == [(old_segment, "age"), ("m_abc_r0/aaa/bb_g0/h1.bin", "age")]
    assert planned(objects, keep_configs=["other_def"], config_grace_s=HOUR / 2) == [
        ("m_abc_r0/aaa/bb_g0/h1.bin", "config"), ("m_abc_r0/aaa/bb_g0/h2.bin", "config")]
    tenant = [obj("tenant-a/.fhr3-index/dep/seg-1-a.log"), obj("tenant-a/m_abc_r0/1.bin")]
    assert len(planned(tenant, purge_prefixes=["tenant-a"])) == 2          # offboarding takes all of it


def test_the_index_and_the_store_manager_work_together_on_a_directory_of_the_nodes_own_disk(store: Path):
    """The store may be a directory on the node's own disk; ``store`` here is one. A segment
    past the time-to-live is deleted with its objects, the writer carries on in a directory that was
    cleaned away under it, and a pod that starts afterwards is told only of what is still there."""
    writer = index_of(store, "a")
    writer.add([chunk_key(1)])
    writer.flush()
    segment = store / ".fhr3-index" / "dep" / segments(store)[0]
    os.utime(segment, (NOW - 3 * DAY, NOW - 3 * DAY))
    put(store, "m_abc_r0/aaa/bb_g0/h1.bin", age=3 * DAY)
    put(store, "m_abc_r0/aaa/bb_g0/h2.bin", age=HOUR)
    report = fs_manager(store, ttl_s=2 * DAY, max_bytes=1, min_age_s=2 * HOUR).run_once()
    assert report.deleted_objects == {"purge": 0, "config": 0, "age": 2, "size": 0} and report.error_count == 0
    assert files(store) == {"m_abc_r0/aaa/bb_g0/h2.bin"} and ".fhr3-index" not in dirs(store)
    writer.add([chunk_key(2)])
    assert writer.flush() == 1                              # the directory is made again
    fresh = store / ".fhr3-index" / "dep" / segments(store)[0]
    os.utime(fresh, (NOW - HOUR, NOW - HOUR))
    assert fs_manager(store, ttl_s=2 * DAY, max_bytes=1, min_age_s=0).run_once().deleted_objects["size"] == 1
    assert files(store) == {fresh.relative_to(store).as_posix()}          # the object went to make room; the manifest did not
    started = index_of(store, "b")
    assert started.refresh() == 1 and chunk_key(2) in started and chunk_key(1) not in started


# -- the run-time guard: fetch, or let the GPU compute -----------------------------------------

def guard_at(now: list[float], **settings: Any):
    from fhr3.storemgr.guard import FetchGuard

    return FetchGuard(clock=lambda: now[0], **settings)


def test_without_the_gpus_figure_the_guard_measures_and_allows_everything():
    """By default the guard is off: whatever the store holds is fetched, however slow."""
    guard = guard_at([0.0])
    assert not guard.enabled and guard.open and guard.fetch_ms_per_chunk is None
    guard.fetched(4, 4_000.0)                               # a second per chunk
    assert guard.open and guard.allows("r1") and guard.fetch_ms_per_chunk == 1_000.0
    assert guard.stats == {"refused": 0, "probes": 0, "closed": 0, "reopened": 0}


def test_the_guard_closes_when_fetching_is_slower_than_computing():
    """Here: 115 ms to find and read a chunk the GPU computes in 4 ms. The decision the configurator
    makes once, from figures an operator types, is made on what the pod measures."""
    now = [100.0]
    guard = guard_at(now, gpu_ms_per_chunk=4.0)
    assert guard.enabled and guard.allows("r1")
    guard.fetched(10, 30.0)                                 # 3 ms a chunk: faster than the GPU
    assert guard.open and guard.allows("r2")
    guard.fetched(10, 1_150.0)                              # 115 ms a chunk
    assert not guard.open and guard.fetch_ms_per_chunk == 59.0 and guard.stats["closed"] == 1
    assert not guard.allows("r3") and not guard.allows("r4") and guard.stats["refused"] == 2
    guard.fetched(0, 50.0)                                  # a fetch of nothing says nothing
    assert guard.fetch_ms_per_chunk == 59.0


def test_the_moving_figure_weighs_a_fetch_by_its_chunks_and_forgets_old_fetches():
    """One slow fetch of one chunk must not close the guard on a store that serves large fetches fast,
    and a figure from long ago must not keep deciding: only the last ``window`` fetches count."""
    guard = guard_at([0.0], gpu_ms_per_chunk=4.0, window=3)
    guard.fetched(200, 400.0)                               # 2 ms a chunk
    guard.fetched(1, 50.0)                                  # 50 ms for one chunk: the fixed part of a fetch
    assert guard.open and guard.fetch_ms_per_chunk == pytest.approx(450.0 / 201)
    guard.fetched(10, 20.0)
    guard.fetched(10, 20.0)                                 # the fetch of 200 chunks has left the window
    assert guard.fetch_ms_per_chunk == pytest.approx(90.0 / 21) and not guard.open


def test_a_closed_guard_lets_one_whole_request_through_at_each_probe_interval():
    """A guard that never fetched again would never learn that the store recovered. The probe is one
    request with all its chunks, so that it is measured as a request is, and no more than one."""
    now = [0.0]
    guard = guard_at(now, gpu_ms_per_chunk=4.0, probe_every_s=30.0)
    guard.fetched(1, 100.0)
    assert not guard.open and not guard.allows("r1")
    now[0] = 29.9
    assert not guard.allows("r1")
    now[0] = 30.0
    assert guard.allows("r2") and guard.allows("r2") and guard.allows("r2")      # the probe: every chunk of r2
    assert not guard.allows("r3") and guard.stats["probes"] == 1
    now[0] = 60.0                                           # r2 had nothing to fetch: the next probe is due
    assert guard.allows("r4") and not guard.allows("r2") and guard.stats["probes"] == 2
    now[0] = 90.0
    assert guard.allows(None) and not guard.allows(None)    # a request that cannot be named is one chunk


def test_a_fast_probe_opens_the_guard_again_and_a_slow_one_does_not():
    """The store that became fast again is used again, on the evidence of the probe alone: the slow
    fetches measured before it closed say nothing about the store now."""
    now = [0.0]
    guard = guard_at(now, gpu_ms_per_chunk=4.0, probe_every_s=30.0)
    for _ in range(5):
        guard.fetched(10, 1_000.0)
    assert not guard.open and guard.stats["closed"] == 1
    now[0] = 30.0
    assert guard.allows("probe-1")
    guard.fetched(10, 900.0)                                # still slow
    assert not guard.open and guard.fetch_ms_per_chunk == 90.0
    assert not guard.allows("probe-1")                      # judged: it is no longer let through
    now[0] = 60.0
    assert guard.allows("probe-2")
    guard.fetched(10, 20.0)                                 # 2 ms a chunk
    assert guard.open and guard.fetch_ms_per_chunk == 2.0 and guard.stats["reopened"] == 1
    assert guard.allows("r9") and guard.stats["closed"] == 1
