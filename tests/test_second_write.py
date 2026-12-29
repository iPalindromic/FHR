"""The "computed before" filter, end to end, and the storage tier's write filter."""

import base64
import json
import os

import msgspec
import pytest

from fhr3.analyzer.state import AnalyzerConfig, AnalyzerState
from fhr3.bloom import Bloom, pack_positions, unpack_positions
from fhr3.collector.service import Collector, CollectorConfig
from fhr3.ids import DeploymentSpec, KeyRing, prefix_id
from fhr3.policy.vllm_second_write_tier import SeenFilter, declines_stores, split_store
from fhr3.records import batch_decoder
from fhr3.signals import Signal, attach

FILTER_KEY = b"f" * 32
SPEC = DeploymentSpec(name="dep", model_id="m", block_size=4, bytes_per_token=1, host_bytes=400)


@pytest.fixture
def keys(tmp_path):
    doc = {"tenants": {"t": {"current": {"version": 1, "key": base64.b64encode(b"a" * 32).decode()}}},
           "salt_map_key": base64.b64encode(b"s" * 32).decode(), "salt_map": {}, "unsalted_tenant": "t",
           "filter_key": base64.b64encode(FILTER_KEY).decode()}
    p = tmp_path / "keys.json"
    p.write_text(json.dumps(doc))
    return str(p)


class Sink:
    def __init__(self):
        self.batches = []

    def send(self, body: bytes) -> bool:
        self.batches.append(batch_decoder.decode(body))
        return True


def stored(hashes, parent=None):
    return {"type": "BlockStored", "block_hashes": hashes, "parent_block_hash": parent, "block_size": 4, "medium": "GPU"}


def test_bloom_basics_and_wire_form():
    b = Bloom(1 << 12)
    ids = [bytes([i]) * 16 for i in range(1, 40)]
    for i in ids:
        b.add(i)
    assert all(i in b for i in ids) and (b"\xfe" * 16) not in b
    c = Bloom(1 << 12)
    c.set_positions(unpack_positions(pack_positions(p for i in ids for p in b.positions(i))))
    assert c.bits == b.bits and Bloom.from_doc(b.to_doc()).bits == b.bits
    with pytest.raises(ValueError):
        b.union(Bloom(1 << 13))
    with pytest.raises(ValueError):
        Bloom(100)


def test_collector_reports_a_filter_and_the_tier_reads_it_back(keys, tmp_path):
    sink, now = Sink(), [1000.0]
    col = Collector(CollectorConfig(deployment=SPEC, replica="r0", analyzer_url="http://unused", keys_path=keys,
                                    seen_filter_bits=1 << 16), forwarder=sink, clock=lambda: now[0])
    enc = msgspec.msgpack.Encoder()
    col.handle(0, 0, enc.encode([1000.0, [stored([11, 12, 13])], 0]))
    col.flush()
    batch = sink.batches[-1]
    assert batch.seen_m == 1 << 16 and len(unpack_positions(batch.seen)) > 0

    state = AnalyzerState(AnalyzerConfig())
    state.register(SPEC)
    state.ingest(batch, now[0])
    doc = state.seen_document("dep", now[0])
    assert doc["expires_at"] > now[0]

    path = tmp_path / "seen.json"
    path.write_text(json.dumps(doc))
    flt = SeenFilter(str(path), keys, SPEC.fingerprint(), clock=lambda: now[0])
    flt.reload()
    key = lambda h: h.to_bytes(8, "big") + b"\x00" * 4            # noqa: E731 - an OffloadKey: hash + group index
    assert flt.usable and flt.seen(key(12)) and not flt.seen(key(99))
    # the IDs in the filter are keyed with the deployment's filter key, not a tenant key
    assert prefix_id(FILTER_KEY, SPEC.fingerprint(), (12).to_bytes(8, "big")) in Bloom.from_doc(doc)
    now[0] += 10_000                                              # the document expired: fail open
    assert not flt.usable and flt.seen(key(99))


def test_filter_windows_roll_off():
    cfg = AnalyzerConfig(seen_window_s=10, seen_windows=2)
    state = AnalyzerState(cfg)
    state.register(SPEC)
    b = Bloom(1 << 12)

    def batch(item):
        from fhr3.records import RecordBatch
        return RecordBatch(deployment="dep", replica="r", engine="vllm", seen=pack_positions(b.positions(item)),
                           seen_m=b.m, seen_k=b.k)

    old, new = b"\x01" * 16, b"\x02" * 16
    state.ingest(batch(old), 0.0)
    state.ingest(batch(new), 15.0)
    assert old in Bloom.from_doc(state.seen_document("dep", 16.0))
    merged = Bloom.from_doc(state.seen_document("dep", 21.0))     # the first window is now too old
    assert new in merged and old not in merged
    assert state.seen_document("dep", 1000.0) is None


def test_without_a_filter_key_nothing_is_reported(tmp_path):
    p = tmp_path / "keys.json"
    p.write_text(json.dumps({"tenants": {"t": {"current": {"version": 1, "key": base64.b64encode(b"a" * 32).decode()}}},
                             "unsalted_tenant": "t"}))
    assert KeyRing.load(str(p)).filter_key is None
    sink = Sink()
    col = Collector(CollectorConfig(deployment=SPEC, replica="r0", analyzer_url="http://unused", keys_path=str(p),
                                    seen_filter_bits=1 << 16), forwarder=sink)
    col.handle(0, 0, msgspec.msgpack.Encoder().encode([1.0, [stored([1, 2])], 0]))
    col.flush()
    assert sink.batches[-1].seen == b""


def test_store_job_is_split_in_order_and_signals_decline_stores():
    ks, cs = split_store(["a", "b", "c", "d"], [10, 11, 12, 13], lambda k: k in {"b", "d"})
    assert (ks, cs) == (["b", "d"], [11, 13])
    assert split_store(["a"], [1], lambda k: False) == ([], [])
    assert declines_stores(attach(None, Signal(session="s", done=True)))
    assert declines_stores(attach(None, Signal(ephemeral=True)))
    assert not declines_stores(attach(None, Signal(session="s", done=False))) and not declines_stores(None)


def test_missing_files_fail_open(tmp_path):
    flt = SeenFilter(str(tmp_path / "none.json"), str(tmp_path / "none-keys.json"), b"\x00" * 16)
    flt.reload()
    assert not flt.usable and flt.seen(b"\x00" * 12)


# -- the tier's index and run-time guard -------------------------------------------------------
#
# vLLM is not installed where these run. ``FakeTier`` stands in for vLLM's file tier with the
# methods FHR's tier calls on it; two of them given the same ``store`` are two pods on one store.

import dataclasses  # noqa: E402
import types  # noqa: E402

from fhr3.policy.vllm_second_write_tier import (  # noqa: E402
    Background, TierFront, TierSettings, index_directory, make_front, write_counters)
from fhr3.storemgr import FetchGuard, StoreIndex  # noqa: E402

HIT, MISS = "here", "not here"


@dataclasses.dataclass
class Job:
    job_id: int
    keys: list
    chunk_ids: list
    req_context: object = None


@dataclasses.dataclass
class Result:
    job_id: int
    success: bool
    transfer_bytes: int = 0


class FakeTier:
    """The wrapped tier: writes to and reads from ``store``, and counts the lookups it is asked."""

    def __init__(self, store: dict):
        self.store, self.lookups, self.finished, self.loaded = store, 0, [], []

    def lookup(self, key, req_context):
        self.lookups += 1                                 # on a real tier: a call to the file system
        return HIT if key in self.store else MISS

    def submit_store(self, job) -> None:
        self.store.update({key: b"kv" for key in job.keys})
        self.finished.append(Result(job.job_id, True, 2 * len(job.keys)))

    def submit_load(self, job) -> None:
        found = all(key in self.store for key in job.keys)
        self.loaded += job.keys if found else []
        self.finished.append(Result(job.job_id, found, 2 * len(job.keys) if found else 0))

    def get_finished_jobs(self):
        out, self.finished = self.finished, []
        return out

    def has_pending_work(self) -> bool:
        return bool(self.finished)


def ckey(i: int) -> bytes:
    return i.to_bytes(32, "big") + b"\x00" * 4


def request(name: str = "r1", signal: Signal | None = None):
    return types.SimpleNamespace(req_id=name, kv_transfer_params=attach(None, signal) if signal else None)


class Pod:
    """One engine's tier on a store: the front, the wrapped tier behind it and a clock the test moves."""

    jobs = iter(range(1, 10 ** 6))

    def __init__(self, store: dict, index_dir=None, keep=None, gpu_ms=None, now=None, name="pod", path_of=None,
                 mark_used_every_s=60.0, **guard):
        self.now = now if now is not None else [0.0]
        self.inner = FakeTier(store)
        self.index = StoreIndex(index_dir, writer=name, clock=lambda: 1000.0 + self.now[0]) if index_dir else None
        if self.index is not None:
            self.index.refresh()                          # what a pod does when it starts
        self.front = TierFront(
            self.inner, hit=HIT, miss=MISS, done=lambda job_id: Result(job_id, True, 0),
            narrow=lambda job, keys, chunk_ids: dataclasses.replace(job, keys=keys, chunk_ids=chunk_ids),
            keep=keep, index=self.index, guard=FetchGuard(gpu_ms, clock=lambda: self.now[0], **guard),
            clock=lambda: self.now[0], path_of=path_of, mark_used_every_s=mark_used_every_s)

    def store(self, ids, ctx=None) -> list:
        """Offer chunks to the tier as vLLM does, and collect the finished job."""
        self.front.submit_store(Job(next(self.jobs), [ckey(i) for i in ids], list(range(len(ids))), ctx))
        return self.front.get_finished_jobs()

    def fetch(self, ids, took_ms: float = 0.0, ctx=None) -> list:
        """Fetch chunks; ``took_ms`` pass before the engine sees the result."""
        self.front.submit_load(Job(next(self.jobs), [ckey(i) for i in ids], list(range(len(ids))), ctx))
        self.now[0] += took_ms / 1000.0
        return self.front.get_finished_jobs()

    def lookup(self, i: int, name: str = "r1"):
        return self.front.lookup(ckey(i), request(name))


def test_by_default_every_lookup_goes_to_the_wrapped_tier_and_every_hit_is_fetched():
    """With the defaults the index and the guard are off: an operator who changes no setting gets
    every lookup answered by the wrapped tier, the write filter, and every hit fetched."""
    settings = TierSettings()
    assert (settings.write, settings.index, settings.gpu_compute_ms_per_chunk) == ("second", False, None)
    assert not settings.answers_lookups
    pod = Pod({}, keep=lambda key: key != ckey(2))
    (stored,) = pod.store([1, 2, 3])
    assert stored.success and set(pod.inner.store) == {ckey(1), ckey(3)}       # the write filter
    assert [pod.lookup(i) for i in (1, 2, 3)] == [HIT, MISS, HIT] and pod.inner.lookups == 3
    (fetched,) = pod.fetch([1, 3], took_ms=500.0)                               # slow, and fetched all the same
    assert fetched.success and pod.lookup(1) == HIT and pod.front.guard.open
    c = pod.front.counters()
    assert (c["store_lookups"], c["index_hits"], c["index_misses"], c["guard_refused"]) == (4, 0, 0, 0)
    assert (c["written"], c["skipped"], c["index_on"], c["guard_on"]) == (2, 1, 0, 0)


def test_with_the_index_on_no_lookup_reaches_the_store(tmp_path):
    """The wrapped tier answers a lookup by asking the file system, one call for each lookup.
    With the index the answer comes from memory, for chunks that are there and chunks that are not."""
    pod = Pod({}, tmp_path / "index")
    pod.front.submit_store(Job(7, [ckey(1), ckey(2)], [0, 1]))
    assert pod.lookup(1) == MISS                            # not "here" until the write has finished
    assert [r.job_id for r in pod.front.get_finished_jobs()] == [7]
    assert [pod.lookup(i) for i in (1, 2, 3)] == [HIT, HIT, MISS]
    assert pod.inner.lookups == 0
    c = pod.front.counters()
    assert (c["lookups"], c["index_hits"], c["index_misses"], c["store_lookups"]) == (4, 2, 2, 0)
    assert c["index_on"] == 1 and c["index_entries"] == 2

    failing = Pod({}, tmp_path / "other")
    failing.inner.submit_store = lambda job: failing.inner.finished.append(Result(job.job_id, False))
    failing.store([5])
    assert failing.lookup(5) == MISS and len(failing.index) == 0               # a write that failed is not "here"


def test_a_pod_started_on_a_store_that_holds_chunks_serves_them_without_having_written_them(tmp_path):
    """The case a store exists for: a new or restarted pod starts with empty memory. It reads the
    manifest the others wrote, answers "here" from memory, and fetches chunks it never computed."""
    store, manifest = {}, tmp_path / "kv" / ".fhr3-index" / "dep"
    first = Pod(store, manifest, name="pod-0")
    first.store(range(100))
    first.index.flush()                                     # the tier's background thread does this every second

    restarted = Pod(store, manifest, name="pod-1")
    assert len(restarted.index) == 100 and restarted.index.stats["records_read"] == 100
    assert all(restarted.lookup(i) == HIT for i in range(100)) and restarted.lookup(100) == MISS
    (fetched,) = restarted.fetch(range(100), took_ms=50.0)
    assert fetched.success and restarted.inner.loaded == [ckey(i) for i in range(100)]
    c = restarted.front.counters()
    assert c["written"] == 0 and c["index_records_written"] == 0               # it wrote none of them
    assert (c["fetches"], c["fetched_chunks"], c["store_lookups"]) == (1, 100, 0) and restarted.inner.lookups == 0

    first.store([200])                                      # while both run: what one writes, the other learns
    first.index.flush()
    assert restarted.lookup(200) == MISS and restarted.index.refresh() == 1 and restarted.lookup(200) == HIT


def test_a_chunk_the_index_names_is_not_written_again(tmp_path):
    """While the guard says "not here" for a chunk the store holds, vLLM computes the chunk and offers it
    to the tier again. The store is slow at that moment: the chunk must not be written to it twice."""
    pod = Pod({}, tmp_path / "index")
    pod.store([1, 2])
    writes = []
    pod.inner.submit_store = lambda job: writes.append(list(job.keys)) or FakeTier.submit_store(pod.inner, job)
    (again,) = pod.store([1, 2])                            # nothing left to write: finished at once
    assert again.success and again.transfer_bytes == 0 and writes == []
    pod.store([2, 3])
    assert writes == [[ckey(3)]]
    c = pod.front.counters()
    assert (c["written"], c["skipped"], c["already_stored"]) == (3, 3, 3)


def test_a_fetch_that_fails_makes_the_index_forget_the_chunk(tmp_path):
    """The store manager deletes objects and cannot tell the index which. The first fetch of a deleted
    object fails, vLLM computes the chunk, and the index must not send a second request after it."""
    store = {}
    pod = Pod(store, tmp_path / "index")
    pod.store([1, 2])
    del store[ckey(2)]                                      # deleted behind the tier's back
    assert pod.lookup(2) == HIT
    (failed,) = pod.fetch([1, 2])
    assert not failed.success and pod.front.counters()["fetch_failures"] == 1
    assert pod.lookup(1) == MISS and pod.lookup(2) == MISS  # which of the two was missing is not known
    assert pod.front.guard.fetch_ms_per_chunk is None       # a failure is not a measurement of speed
    pod.store([1, 2])                                       # computed again, written again
    assert pod.lookup(2) == HIT and pod.fetch([1, 2])[0].success


def test_the_guard_says_not_here_while_fetching_is_slower_than_the_gpu_and_probes_for_recovery(tmp_path, caplog):
    """Here a chunk comes back in 115 ms and the GPU computes it in 4 ms: such fetches must stop.
    The tier measures, refuses, and tries one request every probe interval.
    Each change of mind is one line in the engine's log."""
    pod = Pod({}, tmp_path / "index", gpu_ms=4.0, probe_every_s=30.0)
    pod.store(range(20))
    assert pod.lookup(0) == HIT
    pod.fetch(range(10), took_ms=1_150.0)                   # 115 ms a chunk
    assert not pod.front.guard.open
    assert [pod.lookup(i, "r2") for i in range(3)] == [MISS, MISS, MISS]
    assert pod.lookup(99, "r2") == MISS                     # not in the store: not counted as refused
    c = pod.front.counters()
    assert (c["guard_refused"], c["guard_open"], c["guard_closed"], c["fetch_ms_per_chunk"]) == (3, 0, 1, 115.0)
    assert c["index_misses"] == 1 and pod.inner.lookups == 0

    pod.now[0] += 30.0                                      # the probe: one request, all its chunks
    assert pod.lookup(99, "r3") == MISS                     # a chunk the store lacks does not use up the probe
    assert [pod.lookup(i, "r4") for i in range(5)] == [HIT] * 5 and pod.lookup(5, "r5") == MISS
    pod.fetch(range(5), took_ms=10.0)                       # 2 ms a chunk: the store has recovered
    assert pod.front.guard.open and pod.lookup(5, "r5") == HIT
    c = pod.front.counters()
    assert (c["guard_open"], c["guard_reopened"], c["guard_probes"], c["fetch_ms_per_chunk"]) == (1, 1, 1, 2.0)
    assert (c["fetches"], c["fetched_chunks"], c["fetch_ms_total"], c["fetched_bytes"]) == (2, 15, 1160.0, 30)
    assert [r.getMessage() for r in caplog.records] == [
        "storage tier: a chunk comes back in 115.0 ms and the GPU computes one in 4.0 ms: chunks are computed, "
        "and one request is fetched every 30 s to measure again",
        "storage tier: a chunk comes back in 2.0 ms and the GPU computes one in 4.0 ms: fetching again"]


def test_the_guard_works_without_the_index_and_then_spares_the_lookup_as_well():
    """The guard does not need the index. Closed, it answers before the wrapped tier is asked, so the
    slow store is spared the lookup too; the probe goes through the wrapped tier as any lookup did."""
    pod = Pod({ckey(i): b"kv" for i in range(10)}, gpu_ms=4.0, probe_every_s=30.0)
    assert pod.lookup(1) == HIT and pod.inner.lookups == 1
    pod.fetch([1, 2], took_ms=400.0)
    assert [pod.lookup(i, "r2") for i in (1, 2, 50)] == [MISS, MISS, MISS] and pod.inner.lookups == 1
    assert pod.front.counters()["guard_refused"] == 3       # without the index it cannot tell which the store holds
    pod.now[0] += 30.0
    assert pod.lookup(3, "r3") == HIT and pod.inner.lookups == 2


def test_a_store_and_a_fetch_with_the_same_job_number_are_reported_not_silently_confused(tmp_path, caplog):
    """A finished job is known by its number alone. The tier relies on vLLM numbering stores and
    fetches from one counter; if a version does not, the operator must hear of it."""
    pod = Pod({}, tmp_path / "index")
    pod.front.submit_store(Job(5, [ckey(1)], [0]))
    pod.front.submit_load(Job(6, [ckey(1)], [0]))
    assert pod.front.counters()["job_id_clashes"] == 0 and caplog.records == []
    pod.front.submit_load(Job(5, [ckey(1)], [0]))           # the store with this number has not been reported yet
    pod.front.submit_load(Job(5, [ckey(1)], [0]))
    assert pod.front.counters()["job_id_clashes"] == 2
    assert len(caplog.records) == 1 and "the same number (5)" in caplog.text


def test_counters_are_written_whole_for_the_collector_to_read(tmp_path):
    """An operator reads the tier through its counters file: lookups answered from memory, fetches,
    fetches refused and fetch time. The file is replaced, never rewritten in place."""
    pod = Pod({}, tmp_path / "index", gpu_ms=4.0)
    pod.store([1, 2, 3])
    pod.lookup(1), pod.lookup(9)
    pod.fetch([1, 2, 3], took_ms=6.0)
    path = tmp_path / "run" / "tier_stats.json"
    path.parent.mkdir()
    write_counters(str(path), pod.front.counters())
    doc = json.loads(path.read_text())
    assert doc["written_at"] > 0 and not (tmp_path / "run" / "tier_stats.json.tmp").exists()
    assert {k: doc[k] for k in ("lookups", "index_hits", "index_misses", "store_lookups", "guard_refused", "fetches",
                                "fetched_chunks", "fetch_failures", "fetch_ms_total", "fetch_ms_per_chunk")} == {
        "lookups": 2, "index_hits": 1, "index_misses": 1, "store_lookups": 0, "guard_refused": 0, "fetches": 1,
        "fetched_chunks": 3, "fetch_failures": 0, "fetch_ms_total": 6.0, "fetch_ms_per_chunk": 2.0}
    assert (doc["guard_on"], doc["guard_open"], doc["gpu_compute_ms_per_chunk"], doc["index_entries"]) == (1, 1, 4.0, 3)
    assert doc["index_records_written"] == 0 and doc["written"] == 3


def test_requests_that_signal_the_end_are_not_written_whatever_the_write_setting(tmp_path):
    """``"write": "all"`` drops the fleet's filter, not the lifecycle signals: a conversation that says
    it is over will not come back for its chunks."""
    pod = Pod({}, tmp_path / "index", keep=None)            # "all": no filter
    (done,) = pod.store([1, 2], request(signal=Signal(session="s", done=True)))
    assert done.success and pod.inner.store == {} and pod.lookup(1) == MISS
    pod.store([1, 2], request(signal=Signal(session="s", done=False)))
    assert set(pod.inner.store) == {ckey(1), ckey(2)}
    assert (pod.front.stats["written"], pod.front.stats["skipped"]) == (2, 2)


def test_settings_are_taken_out_of_the_tiers_keys_and_say_what_is_wrong_with_a_bad_one():
    """The tier's keys arrive in one JSON object with vLLM's own. FHR's are taken out and checked when the
    engine starts, not when the first request fails; vLLM's are left for its base class."""
    config = {"index": True, "index_ttl_s": 79_200, "gpu_compute_ms_per_chunk": 4, "access_mode": "read_write"}
    settings = TierSettings.take(config)
    assert config == {"access_mode": "read_write"}
    assert settings == TierSettings(index=True, index_ttl_s=79_200, gpu_compute_ms_per_chunk=4)
    assert settings.answers_lookups and (settings.index_refresh_s, settings.guard_probe_s, settings.guard_window) == (5.0, 30.0, 32)
    assert settings.index_max_chunks == 1_000_000           # about 135 MB of the engine's memory, never more
    assert TierSettings.take({}) == TierSettings() and TierSettings(gpu_compute_ms_per_chunk=4.0).answers_lookups
    for bad, name in (({"write": "first"}, "write"), ({"index": "yes"}, "index"), ({"index_dir": "relative"}, "index_dir"),
                      ({"index_refresh_s": 0}, "index_refresh_s"), ({"index_ttl_s": -1}, "index_ttl_s"),
                      ({"gpu_compute_ms_per_chunk": 0}, "gpu_compute_ms_per_chunk"), ({"gpu_compute_ms_per_chunk": True}, "gpu_compute_ms_per_chunk"),
                      ({"guard_probe_s": "30"}, "guard_probe_s"), ({"guard_window": 0}, "guard_window"), ({"guard_window": 2.5}, "guard_window"),
                      ({"index_max_chunks": 0}, "index_max_chunks"), ({"index_max_chunks": 1e6}, "index_max_chunks")):
        with pytest.raises(ValueError, match=f"SecondWriteTier: {name} must be"):
            TierSettings.take(dict(bad))


def test_the_front_is_built_from_the_settings_and_reads_the_manifest_before_the_first_request(keys, tmp_path):
    """What the engine does when it loads the tier. The manifest is read then, so a pod that starts can
    fetch from its first request; each deployment has a manifest of its own; and only what a setting
    needs is asked of the environment."""
    deployment = tmp_path / "deployment.json"
    deployment.write_text(json.dumps({"name": "dep", "model_id": "m", "block_size": 16}))
    spec = DeploymentSpec(name="dep", model_id="m", block_size=16)
    root = tmp_path / "kv"
    inner = {"type": "fs", "root_dir": str(root)}
    env = {"FHR3_DEPLOYMENT_FILE": str(deployment), "FHR3_KEYS_PATH": keys,
           "FHR3_SEEN_FILTER_PATH": str(tmp_path / "none.json"), "FHR3_TIER_STATS_PATH": str(tmp_path / "stats.json")}
    directory = index_directory(TierSettings(index=True), inner, spec.fingerprint())
    assert directory == str(root / ".fhr3-index" / spec.fingerprint().hex())
    other = DeploymentSpec(name="dep", model_id="another-model", block_size=16)
    assert index_directory(TierSettings(index=True), inner, other.fingerprint()) != directory
    assert index_directory(TierSettings(index=True, index_dir="/mnt/shared/idx"), {"type": "obj"},
                           spec.fingerprint()) == "/mnt/shared/idx/" + spec.fingerprint().hex()
    with pytest.raises(ValueError, match='needs "index_dir"'):
        index_directory(TierSettings(index=True), {"type": "obj", "bucket": "b"}, spec.fingerprint())

    earlier = StoreIndex(directory, writer="pod-0")
    earlier.add([ckey(1)])
    earlier.flush()
    store = {ckey(1): b"kv"}
    answers = dict(hit=HIT, miss=MISS, done=lambda job_id: Result(job_id, True, 0), narrow=None)
    front, chores = make_front(FakeTier(store), inner, TierSettings(index=True, gpu_compute_ms_per_chunk=4.0, index_ttl_s=600.0,
                                                                   index_max_chunks=5_000), env=env, **answers)
    assert front.lookup(ckey(1), request()) == HIT and front.guard.enabled and front.index.directory == directory
    assert (front.index.ttl_s, front.index.max_entries) == (600.0, 5_000)
    assert sorted(every for every, _run in chores) == [1.0, 5.0, 10.0, 30.0]    # manifest out, manifest in, counters, filter
    for _every, run in chores:
        run()
    assert json.loads((tmp_path / "stats.json").read_text())["index_hits"] == 1

    plain, chores = make_front(FakeTier(store), inner, TierSettings(write="all"), env={"FHR3_TIER_STATS_PATH": ""}, **answers)
    assert chores == [] and plain.index is None and not plain.guard.enabled     # no filter, no deployment file needed
    plain.submit_store(Job(1, [ckey(5)], [0]))
    assert ckey(5) in store
    nowhere = {"FHR3_TIER_STATS_PATH": str(tmp_path / "no-such-directory" / "stats.json")}
    _front, ((every, publish),) = make_front(FakeTier(store), inner, TierSettings(write="all"), env=nowhere, **answers)
    assert every == 10.0 and publish() is None              # nowhere to write the counters: not an error
    for settings in (TierSettings(), TierSettings(write="all", index=True)):
        with pytest.raises(ValueError, match="FHR3_DEPLOYMENT_FILE"):
            make_front(FakeTier(store), inner, settings, env={}, **answers)


def test_background_work_runs_when_it_is_due_and_one_failure_does_not_stop_the_rest(tmp_path, caplog):
    """The manifest is written and read, the filter reloaded and the counters written beside the
    scheduler. If the store hangs up on one of them, the others still run and the engine is not touched."""
    now, ran = [0.0], []
    front = Pod({}).front

    def broken():
        raise OSError("the store went away")

    background = Background(front, [(1.0, lambda: ran.append("fast")), (5.0, lambda: ran.append("slow")), (2.0, broken)],
                            clock=lambda: now[0])
    assert background.once() == 1.0 and ran == ["fast", "slow"] and front.stats["chore_errors"] == 1
    now[0] = 1.0
    assert background.once() == 1.0 and ran == ["fast", "slow", "fast"]
    now[0] = 5.0
    background.once()
    assert ran == ["fast", "slow", "fast", "fast", "slow"] and front.stats["chore_errors"] == 2
    assert "a background task failed" in caplog.text
    background.stop()
    background.run()                                        # stopped: returns at once
    assert Background(front, []).once() == 60.0             # nothing to do: it sleeps, it does not spin


def test_the_vllm_class_hands_every_decision_to_the_front_and_passes_vllms_own_settings_on(keys, tmp_path, monkeypatch):
    """The class vLLM loads exists only where vLLM's tiering modules do, so no other test here runs its
    body. This one gives it stand-ins for those modules. It protects the wiring (settings taken out,
    the wrapped tier built from "inner", calls delegated, the manifest flushed at shutdown), not the
    match with vLLM's real interface: that is what ``test_second_write_live.py`` in the image is for."""
    import enum
    import importlib.util
    import sys

    import fhr3.policy.vllm_second_write_tier as real

    class LookupResult(enum.Enum):
        HIT, MISS, RETRY = "hit", "miss", "retry"

    class SecondaryTierManager:
        def __init__(self, offloading_spec, primary_kv_view, tier_type, backpressure_detector=None, access_mode=None):
            self.base_args = (offloading_spec, primary_kv_view, tier_type, backpressure_detector, access_mode)

    class Inner(FakeTier):
        locality, medium, cache_hit_source, down = "REMOTE", "FS", "fs", False

        def lookup(self, key, req_context):
            self.lookups += 1
            return LookupResult.HIT if key in self.store else LookupResult.MISS

        def shutdown(self) -> None:
            self.down = True

    made, store = [], {}

    class SecondaryTierFactory:
        @staticmethod
        def create_secondary_tier(config, primary_kv_view, offloading_spec):
            made.append(config)
            return Inner(store)

    class Array(list):
        dtype = "int64"

    stand_ins = {"numpy": {"asarray": lambda values, dtype=None: Array(values)},
                 "vllm": {}, "vllm.v1": {}, "vllm.v1.kv_offload": {}, "vllm.v1.kv_offload.tiering": {},
                 "vllm.v1.kv_offload.base": {"LookupResult": LookupResult},
                 "vllm.v1.kv_offload.tiering.base": {"JobResult": Result, "SecondaryTierManager": SecondaryTierManager},
                 "vllm.v1.kv_offload.tiering.factory": {"SecondaryTierFactory": SecondaryTierFactory}}
    for name, contents in stand_ins.items():
        if contents or name not in sys.modules:             # a package that is already there is left alone
            module = types.ModuleType(name)
            module.__path__ = []                            # type: ignore[attr-defined]
            vars(module).update(contents)
            monkeypatch.setitem(sys.modules, name, module)
    spec = importlib.util.spec_from_file_location("fhr3.policy.tier_with_stand_in_vllm", real.__file__)
    tier = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, spec.name, tier)       # a dataclass looks its module up while it is defined
    spec.loader.exec_module(tier)
    assert tier.SecondaryTierManager is SecondaryTierManager and tier.LookupResult is LookupResult

    deployment = tmp_path / "deployment.json"
    deployment.write_text(json.dumps({"name": "dep", "model_id": "m", "block_size": 16}))
    for name, value in (("FHR3_DEPLOYMENT_FILE", deployment), ("FHR3_KEYS_PATH", keys),
                        ("FHR3_SEEN_FILTER_PATH", tmp_path / "none.json"), ("FHR3_TIER_STATS_PATH", tmp_path / "stats.json")):
        monkeypatch.setenv(name, str(value))
    inner = {"type": "fs", "root_dir": str(tmp_path / "kv")}
    with pytest.raises(ValueError, match='needs "inner"'):
        tier.SecondWriteTier("spec", "view", "SecondWriteTier")
    with pytest.raises(ValueError, match="guard_window must be"):
        tier.SecondWriteTier("spec", "view", "SecondWriteTier", inner=inner, guard_window=0)
    t = tier.SecondWriteTier("spec", "view", "SecondWriteTier", None, inner=inner, access_mode="read_write",
                             index=True, gpu_compute_ms_per_chunk=4.0, some_future_vllm_key=1)
    try:
        assert t.base_args == ("spec", "view", "SecondWriteTier", None, "read_write") and made == [inner]
        assert (t.locality, t.medium, t.cache_hit_source) == ("REMOTE", "FS", "fs")
        assert t._front.index is not None and t._front.guard.gpu_ms_per_chunk == 4.0 and t._background.is_alive()
        assert t.lookup(ckey(1), request()) is LookupResult.MISS
        t.submit_store(Job(1, [ckey(1), ckey(2)], Array([0, 1])))
        t.submit_store(Job(2, [ckey(1)], Array([0]), request(signal=Signal(ephemeral=True))))
        assert t.has_pending_work() and sorted(r.job_id for r in t.get_finished_jobs()) == [1, 2]
        assert (t.written, t.skipped) == (2, 1) and t.lookup(ckey(1), request()) is LookupResult.HIT
        t.submit_load(Job(3, [ckey(1), ckey(2)], Array([0, 1])))
        assert [r.success for r in t.get_finished_jobs()] == [True] and t._inner.lookups == 0
        t.submit_store(Job(4, [ckey(2), ckey(3)], Array([5, 6])))          # one of the two is in the store already
        assert t.get_finished_jobs()[0].job_id == 4 and set(store) == {ckey(1), ckey(2), ckey(3)}
    finally:
        t.shutdown()
    assert t._inner.down and t._background._stop_ev.is_set()
    directory = index_directory(TierSettings(index=True), inner, DeploymentSpec(name="dep", model_id="m", block_size=16).fingerprint())
    started = StoreIndex(directory, writer="pod-1")         # what shutdown flushed, a pod that starts now reads
    assert started.refresh() == 3 and ckey(3) in started


# ---- FHR 3.2: last use is marked on the chunk files, so that the store manager deletes the chunk unused longest


def _chunk_files(root, ids, written_at: float):
    """One file per chunk, as vLLM's file tier keeps them, each written a second after the one before."""
    root.mkdir(parents=True, exist_ok=True)
    for n, i in enumerate(ids):
        path = root / (ckey(i).hex() + ".bin")
        path.write_bytes(b"k" * 1000)
        os.utime(path, (written_at + n, written_at + n))
    return lambda key: str(root / (key.hex() + ".bin"))


def test_a_chunk_that_is_read_back_gets_a_fresh_time_stamp_so_the_store_manager_deletes_the_one_unused_longest(tmp_path):
    import time as _time
    from fhr3.storemgr import StoreConfig, StoreManager, make_backend

    store_dir, old = tmp_path / "store", _time.time() - 3600
    path_of = _chunk_files(store_dir, [1, 2, 3, 4], old)
    pod = Pod({ckey(i): b"kv" for i in (1, 2, 3, 4)}, path_of=path_of)
    assert pod.fetch([1])[0].success                        # chunk 1, written first, is read back
    assert pod.front.flush_used() == 1 and pod.front.stats["used_marked"] == 1
    stamps = {i: os.stat(path_of(ckey(i))).st_mtime for i in (1, 2, 3, 4)}
    assert stamps[1] > stamps[4] > stamps[3] > stamps[2]    # 1 is now the most recently used; 2 the least
    # The store may hold three of the four files: FHR's store manager deletes the one with the oldest time stamp.
    config = StoreConfig(backend="fs", root=str(store_dir), max_bytes=3000, low_watermark=1.0, min_age_s=0)
    report = StoreManager(config, make_backend(config)).run_once()
    left = {p.name for p in store_dir.iterdir() if p.suffix == ".bin"}
    assert report.deleted_objects["size"] == 1
    assert ckey(2).hex() + ".bin" not in left and ckey(1).hex() + ".bin" in left
    assert pod.front.counters()["mark_used_on"] == 1


def test_use_is_marked_at_most_once_in_a_while_and_a_deleted_file_is_only_counted(tmp_path):
    path_of = _chunk_files(tmp_path / "store", [1, 2], 1_000_000.0)
    touched = []
    pod = Pod({ckey(1): b"kv", ckey(2): b"kv"}, path_of=path_of, mark_used_every_s=60.0)
    pod.front._utime = lambda path: (touched.append(path), os.utime(path, None))[0]
    for _ in range(5):                                       # five requests read chunk 1 within a minute
        pod.fetch([1])
    assert pod.front.flush_used() == 1 and len(touched) == 1
    pod.fetch([1])
    assert pod.front.flush_used() == 0 and len(touched) == 1            # still within the minute: not touched again
    pod.now[0] += 61.0
    pod.fetch([1])
    assert pod.front.flush_used() == 1 and len(touched) == 2
    os.remove(path_of(ckey(2)))                              # the store manager made room meanwhile
    pod.front.note_used([ckey(2)])
    assert pod.front.flush_used() == 0
    assert pod.front.stats["used_missing"] == 1 and pod.front.stats["used_errors"] == 0


def test_with_no_file_per_chunk_nothing_is_marked_and_vllm_033s_touch_marks_use_and_is_passed_on(tmp_path):
    plain = Pod({ckey(1): b"kv"})                            # an object store: the wrapped tier names no file
    plain.fetch([1])
    assert plain.front.flush_used() == 0 and plain.front.counters()["mark_used_on"] == 0
    path_of = _chunk_files(tmp_path / "store", [1, 2], 1_000_000.0)
    pod = Pod({ckey(1): b"kv", ckey(2): b"kv"}, path_of=path_of)
    seen = []
    pod.inner.touch = lambda keys, ctx: seen.append(list(keys))
    pod.front.touch([ckey(1), ckey(2)], request())            # vLLM 0.33: these chunks were used by a request
    assert seen == [[ckey(1), ckey(2)]]
    assert pod.front.flush_used() == 2


def test_with_the_index_a_lookup_that_hits_and_a_chunk_offered_again_count_as_use(tmp_path):
    path_of = _chunk_files(tmp_path / "store", [1, 2, 3], 1_000_000.0)
    pod = Pod({}, index_dir=tmp_path / "index", path_of=path_of)
    pod.store([1, 2, 3])
    assert pod.front.flush_used() == 0                      # written, not used
    assert pod.lookup(1) is HIT
    pod.store([2, 3])                                       # offered again: the index names them, nothing is written
    assert pod.front.flush_used() == 3
    pod.front.note_used([ckey(9)])                          # a chunk the store does not hold has no file to mark
    assert pod.front.flush_used() == 0 and pod.front.stats["used_missing"] == 0


def test_mark_used_is_on_by_default_and_a_bad_setting_is_named():
    assert TierSettings().mark_used is True and TierSettings().mark_used_every_s == 60.0
    with pytest.raises(ValueError, match="mark_used must be true or false"):
        TierSettings(mark_used="yes")
    with pytest.raises(ValueError, match="mark_used_every_s"):
        TierSettings(mark_used_every_s=-1)
