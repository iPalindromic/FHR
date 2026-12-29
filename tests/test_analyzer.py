"""The analyzer: counters, profiles, reports and the HTTP service."""

from __future__ import annotations

import dataclasses
import http.client
import json
import shutil
import socket
import ssl
import subprocess

import msgspec
import pytest

from fhr3.analyzer import server as server_mod
from fhr3.analyzer.profiles import (app_sessions, applications, build_profile, profiles_document, return_chance,
                                    return_table, template_tokens)
from fhr3.analyzer.report import (application_rows, fill_times, fleet_filter_error, never_stored, render_markdown, report,
                                  shape_rows)
from fhr3.analyzer.server import AnalyzerService, ServiceConfig
from fhr3.analyzer.state import AnalyzerConfig, AnalyzerState, Decayed
from fhr3.bloom import pack_positions
from fhr3.buckets import EDGES, NB
from fhr3.collector.classify import GPU_EVICTED, HOST_EVICTED, LOST_CAUSES, NEVER_STORED, REFUSED, RESET, STORAGE_EVICTED
from fhr3.collector.lineage import CLASSES, KINDS, N_IDLE, GainDelta, GainRecordBatch, PodDelta
from fhr3.ids import DeploymentSpec
from fhr3.records import AppDelta, RecordBatch, ShapeDelta, TemplateDelta, TierSample, batch_decoder

T0 = 1_000_000.0
DAY = 86_400.0
TPC = 64

SPEC = DeploymentSpec(name="llama-prod", model_id="meta/llama", block_size=TPC, bytes_per_token=1000,
                      host_bytes=6_400_000, storage_bytes=64_000_000)       # 100 host chunks, 1000 storage chunks


def pid(n: int) -> bytes:
    """A 16-byte prefix ID."""
    return n.to_bytes(16, "big")


ROOT_A, A1, A2, A3 = pid(0xA0), pid(0xA1), pid(0xA2), pid(0xA3)
ROOT_B = pid(0xB0)


def vec(*pairs) -> list[int]:
    out = [0] * NB
    for b, n in pairs:
        out[b] = n
    return out


def tpl(id_, tenant="t-a", depth=0, parent=None, root=None, sessions=20, uses=0, losses=0, reloads=0) -> TemplateDelta:
    return TemplateDelta(id=id_, tenant=tenant, depth=depth, parent=parent, root=root if root is not None else id_,
                         sessions=sessions, uses=uses, losses=losses, reloads=reloads)


def app(tenant, root, turn, turn_ends=0, at_risk=None, returned=None, **tok) -> AppDelta:
    return AppDelta(tenant=tenant, root=root, turn=turn, turn_ends=turn_ends,
                    at_risk=at_risk if at_risk is not None else vec(), returned=returned if returned is not None else vec(), **tok)


def rb(templates=(), apps=(), shape=(), tier=None, replica="pod-0", deployment="llama-prod", engine="vllm", **kw) -> RecordBatch:
    return RecordBatch(deployment=deployment, replica=replica, engine=engine, templates=list(templates),
                       apps=list(apps), shape=list(shape), tier=tier, **kw)


@pytest.fixture
def cfg() -> AnalyzerConfig:
    return AnalyzerConfig()


@pytest.fixture
def state(cfg) -> AnalyzerState:
    st = AnalyzerState(cfg)
    st.register(SPEC, {("t-a", ROOT_A): "hr-assistant"})
    return st


def approx(x, rel=1e-9):
    return pytest.approx(x, rel=rel, abs=1e-9)


# =============================================================================================
# Counters and decay
# =============================================================================================

def test_decayed_halves_every_half_life():
    d = Decayed(2)
    d.add(T0, 100.0, (8, 4))
    assert d.at(T0, 100.0) == [8.0, 4.0]
    assert d.at(T0 + 100.0, 100.0) == approx([4.0, 2.0])
    assert d.at(T0 + 300.0, 100.0) == approx([1.0, 0.5])
    assert d.at(T0 + 50.0, 100.0) == approx([8 / 2 ** 0.5, 4 / 2 ** 0.5])
    d.add(T0 + 100.0, 100.0, (1, 1))                       # what was there has halved by now
    assert d.at(T0 + 100.0, 100.0) == approx([5.0, 3.0])
    assert d.at(T0 + 200.0, 100.0) == approx([2.5, 1.5])


def test_decayed_does_not_grow_when_asked_about_the_past():
    d = Decayed(1)
    d.add(T0, 100.0, (8,))
    assert d.at(T0 - 500.0, 100.0) == [8.0]
    d.add(T0 - 500.0, 100.0, (2,))                         # a late batch is simply added
    assert d.at(T0, 100.0) == approx([10.0])


def test_ingest_counts_what_it_accepted_and_rejects_unknown_deployments(state):
    n = state.ingest(rb(templates=[tpl(ROOT_A), tpl(A1, depth=1, parent=ROOT_A, root=ROOT_A)],
                        apps=[app("t-a", ROOT_A, 1, turn_ends=3)],
                        shape=[ShapeDelta("t-a", ROOT_A, requests=3)]), T0)
    assert n == 4
    assert state.ingest(rb(), T0) == 0
    with pytest.raises(KeyError):
        state.ingest(rb(deployment="nobody"), T0)
    assert state.deployments() == ["llama-prod"]


def test_template_counters_accumulate_and_decay_with_the_half_life(state, cfg):
    state.ingest(rb(templates=[tpl(A1, depth=1, parent=ROOT_A, root=ROOT_A, sessions=25, uses=8, losses=2, reloads=4)]), T0)
    st = state.get("llama-prod").templates[A1]
    assert (st.tenant, st.depth, st.parent, st.root) == ("t-a", 1, ROOT_A, ROOT_A)
    assert st.c.at(T0, cfg.half_life_s) == [8.0, 2.0, 4.0]
    assert cfg.half_life_s == DAY                                         # 24 hours by default
    assert st.c.at(T0 + DAY, cfg.half_life_s) == approx([4.0, 1.0, 2.0])
    state.ingest(rb(templates=[tpl(A1, depth=1, parent=ROOT_A, root=ROOT_A, sessions=25, uses=8)]), T0 + DAY)
    assert st.c.at(T0 + DAY, cfg.half_life_s) == approx([12.0, 1.0, 2.0])
    assert st.c.at(T0 + 3 * DAY, cfg.half_life_s) == approx([3.0, 0.25, 0.5])


def test_half_life_is_configurable():
    st = AnalyzerState(AnalyzerConfig(half_life_s=60.0))
    st.register(SPEC)
    st.ingest(rb(apps=[app("t-a", None, 1, turn_ends=16, at_risk=vec((0, 16)), returned=vec((0, 4)), tok_first=1600)]), T0)
    a = st.get("llama-prod").apps[("t-a", None, 1)]
    assert a.c.at(T0 + 120.0, 60.0)[:2] == approx([4.0, 400.0])
    assert a.at_risk.at(T0 + 60.0, 60.0)[0] == approx(8.0)
    assert a.returned.at(T0 + 60.0, 60.0)[0] == approx(2.0)


def test_template_sessions_are_kept_per_replica_as_the_largest_count_reported(state):
    state.ingest(rb(templates=[tpl(ROOT_A, sessions=12)], replica="pod-0"), T0)
    state.ingest(rb(templates=[tpl(ROOT_A, sessions=20)], replica="pod-0"), T0 + 5)
    state.ingest(rb(templates=[tpl(ROOT_A, sessions=15)], replica="pod-0"), T0 + 10)     # cumulative: never goes down
    state.ingest(rb(templates=[tpl(ROOT_A, sessions=9)], replica="pod-1"), T0 + 10)
    d = state.get("llama-prod")
    assert d.templates[ROOT_A].sessions == {"pod-0": 20, "pod-1": 9}
    assert app_sessions(d, "t-a", ROOT_A) == 29                           # an upper bound: the sum over replicas
    assert app_sessions(d, "t-b", ROOT_A) == 0                            # not that tenant's chunk
    assert app_sessions(d, "t-a", ROOT_B) == 0


def test_application_counters_accumulate_per_tenant_root_and_turn(state, cfg):
    state.ingest(rb(apps=[
        app("t-a", ROOT_A, 1, turn_ends=10, at_risk=vec((0, 10), (1, 8)), returned=vec((0, 2)),
            tok_first=640, tok_reused=64, tok_reloaded=128, tok_recomputed=192),
        app("t-a", ROOT_A, 2, turn_ends=2, at_risk=vec((0, 2))),
        app("t-b", None, 1, turn_ends=1),
    ]), T0)
    state.ingest(rb(apps=[app("t-a", ROOT_A, 1, turn_ends=5, at_risk=vec((0, 5), (2, 1)), returned=vec((2, 1)), tok_first=64)],
                    replica="pod-1"), T0)
    d = state.get("llama-prod")
    assert set(d.apps) == {("t-a", ROOT_A, 1), ("t-a", ROOT_A, 2), ("t-b", None, 1)}
    a = d.apps[("t-a", ROOT_A, 1)]
    assert a.at_risk.at(T0, DAY) == vec((0, 15), (1, 8), (2, 1))
    assert a.returned.at(T0, DAY) == vec((0, 2), (2, 1))
    # turn ends, first, reused, reloaded, recomputed, and of the recomputed those never written below the GPU
    assert a.c.at(T0, DAY) == [15.0, 704.0, 64.0, 128.0, 192.0, 0.0]
    assert d.apps[("t-b", None, 1)].c.at(T0, DAY)[0] == 1.0


def test_shape_tier_and_key_versions_are_recorded(state):
    state.ingest(rb(shape=[ShapeDelta("t-a", ROOT_A, requests=30, repeated_tokens=3000, computed_tokens=9000,
                                      offset_sum=2400, offset_n=24)],
                    tier=TierSample(T0 - 10.0, T0, gpu_computed_chunks=200, host_stored_chunks=50,
                                    storage_stored_chunks=20, events_dropped=3),
                    key_versions={"t-a": 2}), T0)
    state.ingest(rb(tier=TierSample(T0, T0 + 10.0, events_dropped=4), key_versions={"t-b": 1}), T0 + 10.0)
    state.ingest(rb(tier=TierSample(T0, T0 + 10.0), replica="pod-1", engine="sglang"), T0 + 10.0)
    d = state.get("llama-prod")
    assert d.shape[("t-a", ROOT_A)].c.at(T0, DAY) == [30.0, 3000.0, 9000.0, 2400.0, 24.0]
    assert d.key_versions == {"t-a": 2, "t-b": 1}
    assert set(d.replicas) == {"pod-0", "pod-1"}
    assert d.replicas["pod-0"].dropped == 7                               # a plain total: never decays
    assert d.replicas["pod-0"].last_ts == T0 + 10.0
    assert (d.replicas["pod-0"].engine, d.replicas["pod-1"].engine) == ("vllm", "sglang")


def test_the_least_used_templates_are_dropped_when_there_are_too_many():
    st = AnalyzerState(AnalyzerConfig(max_templates=20))
    st.register(SPEC)
    st.ingest(rb(templates=[tpl(pid(i), uses=i) for i in range(1, 21)]), T0)
    assert len(st.get("llama-prod").templates) == 20                      # at the limit: nothing dropped
    st.ingest(rb(templates=[tpl(pid(21), uses=21)]), T0)
    left = st.get("llama-prod").templates
    assert len(left) < 21
    assert pid(1) not in left and pid(21) in left and pid(20) in left     # the least used go first


# -- registration --------------------------------------------------------------------------------

def filled(state: AnalyzerState, now: float = T0) -> None:
    state.ingest(rb(
        templates=[tpl(ROOT_A, sessions=40, uses=100, losses=7, reloads=3),
                   tpl(A1, depth=1, parent=ROOT_A, root=ROOT_A, sessions=40, uses=90)],
        apps=[app("t-a", ROOT_A, 1, turn_ends=200, at_risk=vec((0, 200), (1, 160)), returned=vec((1, 40)), tok_first=6400),
              app("t-b", None, 2, turn_ends=5, tok_recomputed=320)],
        shape=[ShapeDelta("t-a", ROOT_A, requests=30, repeated_tokens=3000, computed_tokens=9000, offset_sum=2400, offset_n=24)],
        tier=TierSample(now - 10.0, now, 200, 50, 20, 0), key_versions={"t-a": 2, "t-b": 1},
    ), now)


def test_registering_the_same_fingerprint_again_keeps_the_counters_and_updates_the_spec(state):
    filled(state)
    resized = DeploymentSpec(name="llama-prod", model_id="meta/llama", block_size=TPC, bytes_per_token=1000,
                             host_bytes=12_800_000, replicas=8)           # sizing is not part of the fingerprint
    assert resized.fingerprint() == SPEC.fingerprint()
    state.register(resized)
    d = state.get("llama-prod")
    assert d.spec.host_bytes == 12_800_000 and d.spec.replicas == 8
    assert len(d.templates) == 2 and len(d.apps) == 2 and len(d.shape) == 1
    assert d.names == {("t-a", ROOT_A): "hr-assistant"}                   # names untouched when none are given
    state.register(resized, {("t-a", ROOT_A): "hr-bot"})
    assert state.get("llama-prod").names == {("t-a", ROOT_A): "hr-bot"}
    assert len(state.get("llama-prod").templates) == 2


@pytest.mark.parametrize("change", [
    {"block_size": 32}, {"model_id": "meta/llama-2"}, {"model_revision": "abc"}, {"tokenizer_revision": "t2"},
    {"hash_algo": "sha256_cbor"}, {"hash_seed": "other"}, {"blocks_per_chunk": 2}, {"lora_name": "sql"},
    {"engine": "sglang"}, {"hash_block_size": 16},
])
def test_a_new_fingerprint_starts_the_deployment_fresh(state, change):
    filled(state)
    base = dict(name="llama-prod", model_id="meta/llama", block_size=TPC, bytes_per_token=1000)
    changed = DeploymentSpec(**{**base, **change})
    assert changed.fingerprint() != SPEC.fingerprint()
    state.register(changed)
    d = state.get("llama-prod")
    assert d.spec == changed
    # Old prefix IDs no longer match anything: nothing of the old counters may survive.
    assert d.templates == {} and d.apps == {} and d.shape == {} and d.replicas == {} and d.key_versions == {}
    assert state.deployments() == ["llama-prod"]


def test_deployments_are_independent(state):
    other = DeploymentSpec(name="qwen-prod", model_id="qwen", engine="sglang")
    state.register(other)
    filled(state)
    assert state.get("qwen-prod").templates == {}
    state.ingest(rb(templates=[tpl(pid(9))], deployment="qwen-prod"), T0)
    assert set(state.get("qwen-prod").templates) == {pid(9)}
    assert pid(9) not in state.get("llama-prod").templates
    assert sorted(state.deployments()) == ["llama-prod", "qwen-prod"]


# -- snapshots -----------------------------------------------------------------------------------

def dump(d) -> dict:
    """Everything a snapshot is documented to carry, in a comparable form."""
    return {
        "templates": {k: (s.tenant, s.depth, s.parent, s.root, s.sessions, s.c.v, s.c.t) for k, s in d.templates.items()},
        "apps": {k: (s.at_risk.v, s.at_risk.t, s.returned.v, s.returned.t, s.c.v, s.c.t) for k, s in d.apps.items()},
        "shape": {k: (s.c.v, s.c.t) for k, s in d.shape.items()},
        "key_versions": d.key_versions,
        "validated": d.validated,
    }


def test_snapshot_round_trip(state, cfg, tmp_path):
    filled(state)
    state.get("llama-prod").validated = {"cached_share": 0.41, "at": T0}
    path = tmp_path / "state.json"
    state.save(str(path))
    assert [p.name for p in tmp_path.iterdir()] == ["state.json"]         # written atomically: no temp file left
    json.loads(path.read_text())

    fresh = AnalyzerState(cfg)
    fresh.register(SPEC, {("t-a", ROOT_A): "hr-assistant"})
    fresh.load(str(path))
    assert dump(fresh.get("llama-prod")) == dump(state.get("llama-prod"))
    # The restored counters behave like the originals: same profiles, and they keep decaying.
    later = T0 + DAY
    assert profiles_document(fresh.get("llama-prod"), cfg, later) == profiles_document(state.get("llama-prod"), cfg, later)
    assert return_table(fresh.get("llama-prod"), cfg, later) == return_table(state.get("llama-prod"), cfg, later)
    assert fresh.get("llama-prod").templates[ROOT_A].c.at(later, DAY) == approx([50.0, 3.5, 1.5])


def test_snapshot_is_ignored_after_a_fingerprint_change(state, cfg, tmp_path):
    filled(state)
    path = tmp_path / "state.json"
    state.save(str(path))
    changed = AnalyzerState(cfg)
    changed.register(DeploymentSpec(name="llama-prod", model_id="meta/llama", block_size=32))
    changed.load(str(path))
    d = changed.get("llama-prod")
    assert d.templates == {} and d.apps == {} and d.shape == {} and d.key_versions == {}


def test_snapshot_of_a_deployment_that_is_no_longer_registered_is_ignored(state, cfg, tmp_path):
    filled(state)
    path = tmp_path / "state.json"
    state.save(str(path))
    other = AnalyzerState(cfg)
    other.register(DeploymentSpec(name="qwen-prod", model_id="qwen"))
    other.load(str(path))
    assert other.deployments() == ["qwen-prod"]
    assert other.get("qwen-prod").templates == {}


def test_loading_a_missing_snapshot_does_nothing(state, tmp_path):
    state.load(str(tmp_path / "never-written.json"))
    assert state.get("llama-prod").templates == {}


def test_saving_twice_replaces_the_snapshot(state, cfg, tmp_path):
    path = tmp_path / "state.json"
    state.save(str(path))
    filled(state)
    state.save(str(path))
    fresh = AnalyzerState(cfg)
    fresh.register(SPEC)
    fresh.load(str(path))
    assert len(fresh.get("llama-prod").templates) == 2
    assert [p.name for p in tmp_path.iterdir()] == ["state.json"]


def test_a_count_vector_of_the_wrong_length_cannot_shorten_the_stored_one(state):
    good = app("t-a", None, 1, turn_ends=5, at_risk=[5] * NB, returned=[1] * NB)
    short = AppDelta(tenant="t-a", root=None, turn=1, turn_ends=5, at_risk=[5], returned=[1])
    state.ingest(rb(apps=[good]), T0)
    try:
        state.ingest(rb(apps=[short]), T0)                                 # rejecting it would be fine too
    except (ValueError, msgspec.ValidationError):
        pass
    state.ingest(rb(apps=[good]), T0)
    a = state.get("llama-prod").apps[("t-a", None, 1)]
    assert len(a.at_risk.v) == NB and len(a.returned.v) == NB
    table = return_table(state.get("llama-prod"), state.cfg, T0)
    assert len(table["classes"]["1"]["at_risk"]) == NB


# =============================================================================================
# Profiles
# =============================================================================================

@pytest.mark.parametrize("at_risk, returned, expected", [
    ([], [], None),
    (vec(), vec(), None),
    (vec((1, 50)), vec((1, 10)), None),                                   # nobody was seen entering bucket 0
    (vec((0, 100)), vec(), 0.0),
    (vec((0, 100)), vec((0, 20)), 0.2),
    (vec((0, 100), (1, 80)), vec((0, 20), (1, 40)), 0.6),                 # 1 - 0.8 * 0.5
    (vec((0, 100), (1, 80), (2, 40), (3, 30)), vec((0, 20), (1, 40), (2, 10)), 0.7),   # 1 - 0.8 * 0.5 * 0.75
    (vec((0, 10)), vec((0, 10)), 1.0),
    (vec((0, 10)), vec((0, 25)), 1.0),                                    # never above certainty
    ([200] + [150] * (NB - 1), vec((0, 50)), 0.25),
])
def test_return_chance_is_a_product_limit_estimate(at_risk, returned, expected):
    got = return_chance(at_risk, returned)
    assert got == (None if expected is None else approx(expected))


def profile_state(cfg=None) -> AnalyzerState:
    """One application of tenant A with three turn classes, plus unrelated traffic."""
    st = AnalyzerState(cfg or AnalyzerConfig())
    st.register(SPEC, {("t-a", ROOT_A): "hr-assistant", ("t-b", ROOT_B): "code-review"})
    st.ingest(rb(
        templates=[
            tpl(ROOT_A, sessions=40, uses=100),
            tpl(A1, depth=1, parent=ROOT_A, root=ROOT_A, sessions=40, uses=90),
            tpl(A2, depth=2, parent=A1, root=ROOT_A, sessions=30, uses=60),
            tpl(A3, depth=3, parent=A2, root=ROOT_A, sessions=20, uses=10),       # a rare branch
            tpl(pid(0xC0), tenant="t-c", sessions=50, uses=500),
            tpl(pid(0xC9), tenant="t-c", depth=9, root=pid(0xC0), sessions=50, uses=500),
        ],
        apps=[
            # Turn 1: 40 of 200 sessions return, all between 15 and 30 s.
            app("t-a", ROOT_A, 1, turn_ends=200, at_risk=[200] + [160] * 8, returned=vec((1, 40)),
                tok_first=64_000, tok_reused=6_400, tok_reloaded=640, tok_recomputed=1_280),
            # Turn 2: only 3 returns observed, all inside 15 s.
            app("t-a", ROOT_A, 2, turn_ends=40, at_risk=[40] + [37] * 8, returned=vec((0, 3)), tok_first=6_400),
            # Turn 3: 25 of 30 return between 240 and 480 s.
            app("t-a", ROOT_A, 3, turn_ends=30, at_risk=[30] * 6 + [5] * 3, returned=vec((5, 25)), tok_recomputed=640),
            # Another tenant's sessions, with no shared template: a long tail of late returns.
            app("t-c", None, 1, turn_ends=1000, at_risk=[1000] * NB, returned=vec((8, 600)), tok_first=1_000_000),
        ],
    ), T0)
    return st


def test_profile_gives_the_chance_of_return_per_turn_class():
    st = profile_state()
    p = build_profile(st.get("llama-prod"), st.cfg, "t-a", ROOT_A, T0)
    assert p["return_chance"] == {"1": 0.25, "2": 0.075, "3": 0.8333}
    assert p["first_turns"] == 200.0
    assert p["private_tokens"] == {"first": 70_400, "reused": 6_400, "reloaded": 640, "recomputed": 1_920}


def test_hold_time_is_the_95th_percentile_gap_of_the_turn_class_with_a_pooled_fallback():
    st = profile_state()
    assert st.cfg.min_returns == 20
    p = build_profile(st.get("llama-prod"), st.cfg, "t-a", ROOT_A, T0)
    # Turn 1 has 40 returns of its own, all in the 15-30 s bucket: hold for 30 s.
    # Turn 3 has 25 of its own in the 240-480 s bucket: 480 s.
    # Turn 2 has only 3 (its own would say 15 s): it takes the application's pooled figure, 480 s.
    assert p["expires_s"] == {"1": 30.0, "2": 480.0, "3": 480.0}
    # Reported gaps are placed inside their bucket in proportion to its count; hold times above
    # stay at the bucket's upper edge, which is the safe side for a hold.
    assert p["gap_p50_s"] == 26.6 and p["gap_p90_s"] == 414.7


def test_no_hold_time_without_enough_returns_anywhere():
    st = AnalyzerState(AnalyzerConfig())
    st.register(SPEC)
    st.ingest(rb(apps=[app("t-a", ROOT_A, 1, turn_ends=50, at_risk=[50] * NB, returned=vec((1, 10))),
                       app("t-a", ROOT_A, 2, turn_ends=10, at_risk=[10] * NB, returned=vec((2, 9)))]), T0)
    p = build_profile(st.get("llama-prod"), st.cfg, "t-a", ROOT_A, T0)
    assert p["expires_s"] == {}                                           # 19 returns in all: one short
    assert set(p["return_chance"]) == {"1", "2"}                          # the chance is still reported
    st.ingest(rb(apps=[app("t-a", ROOT_A, 2, returned=vec((2, 1)))]), T0)
    p = build_profile(st.get("llama-prod"), st.cfg, "t-a", ROOT_A, T0)
    assert p["expires_s"] == {"1": 60.0, "2": 60.0}                       # pooled: 10 by 30 s, 20 by 60 s


@pytest.mark.parametrize("bucket, hold", [(0, 15.0), (1, 30.0), (2, 60.0), (3, 120.0), (4, 240.0), (5, 480.0),
                                          (6, 960.0), (7, 1920.0), (8, 3600.0)])
def test_hold_time_is_the_upper_edge_of_the_bucket_capped_at_one_hour(bucket, hold):
    st = AnalyzerState(AnalyzerConfig())
    st.register(SPEC)
    st.ingest(rb(apps=[app("t-a", ROOT_A, 4, turn_ends=50, at_risk=[50] * NB, returned=vec((bucket, 30)))]), T0)
    p = build_profile(st.get("llama-prod"), st.cfg, "t-a", ROOT_A, T0)
    assert p["expires_s"] == {"4": hold}
    assert all(v <= 3600.0 for v in p["expires_s"].values())              # never above one hour


def test_hold_time_follows_the_95th_percentile_not_the_longest_gap():
    def hold(returned):
        st = AnalyzerState(AnalyzerConfig())
        st.register(SPEC)
        st.ingest(rb(apps=[app("t-a", ROOT_A, 1, turn_ends=100, at_risk=[100] * NB, returned=returned)]), T0)
        return build_profile(st.get("llama-prod"), st.cfg, "t-a", ROOT_A, T0)["expires_s"]["1"]

    assert hold(vec((0, 95), (6, 5))) == 15.0                             # 95% are back within 15 s
    assert hold(vec((0, 94), (6, 6))) == 960.0                            # not quite 95%: the tail decides


def test_max_expires_is_configurable_below_an_hour():
    st = AnalyzerState(AnalyzerConfig(max_expires_s=300.0))
    st.register(SPEC)
    st.ingest(rb(apps=[app("t-a", ROOT_A, 1, turn_ends=50, at_risk=[50] * NB, returned=vec((6, 30)))]), T0)
    assert build_profile(st.get("llama-prod"), st.cfg, "t-a", ROOT_A, T0)["expires_s"] == {"1": 300.0}


ONE_OFF_CASES = [
    # first turns, at risk in bucket 0, returned in bucket 0, one-off?
    (100, 100, 5, True),            # 5% return over 100 first turns
    (5000, 5000, 499, True),        # 9.98%
    (99, 99, 0, False),             # not enough first turns, however few return
    (100, 100, 10, False),          # 10% is not below 10%
    (100, 100, 50, False),
    (100, 0, 0, False),             # no idea whether they return: not one-off
    (100, 100, 0, True),            # nobody ever came back
]


@pytest.mark.parametrize("first_turns, at_risk0, returned0, expected", ONE_OFF_CASES)
def test_one_off_needs_enough_first_turns_and_a_low_chance_of_return(first_turns, at_risk0, returned0, expected):
    st = AnalyzerState(AnalyzerConfig())
    assert (st.cfg.min_first_turns, st.cfg.one_off_below) == (100, 0.10)  # the defaults
    st.register(SPEC)
    st.ingest(rb(apps=[app("t-a", ROOT_A, 1, turn_ends=first_turns, at_risk=[at_risk0] + [at_risk0 - returned0] * 8,
                           returned=vec((0, returned0)))]), T0)
    assert build_profile(st.get("llama-prod"), st.cfg, "t-a", ROOT_A, T0)["one_off"] is expected


def test_one_off_looks_at_first_turns_only():
    st = AnalyzerState(AnalyzerConfig())
    st.register(SPEC)
    # Plenty of later turns that rarely return, but only 10 first turns: not enough to judge.
    st.ingest(rb(apps=[app("t-a", ROOT_A, 1, turn_ends=10, at_risk=[10] * NB),
                       app("t-a", ROOT_A, 5, turn_ends=5000, at_risk=[5000] * NB)]), T0)
    assert build_profile(st.get("llama-prod"), st.cfg, "t-a", ROOT_A, T0)["one_off"] is False
    # A chatty application is not one-off just because its long sessions end.
    st.ingest(rb(apps=[app("t-a", ROOT_B, 1, turn_ends=500, at_risk=[500] + [100] * 8, returned=vec((0, 400))),
                       app("t-a", ROOT_B, 8, turn_ends=500, at_risk=[500] * NB)]), T0)
    assert build_profile(st.get("llama-prod"), st.cfg, "t-a", ROOT_B, T0)["one_off"] is False


def test_one_off_fades_when_the_application_stops_sending():
    st = AnalyzerState(AnalyzerConfig())
    st.register(SPEC)
    st.ingest(rb(apps=[app("t-a", ROOT_A, 1, turn_ends=150, at_risk=[150] * NB)]), T0)
    d = st.get("llama-prod")
    assert build_profile(d, st.cfg, "t-a", ROOT_A, T0)["one_off"] is True
    assert build_profile(d, st.cfg, "t-a", ROOT_A, T0 + DAY)["one_off"] is False     # 75 first turns' worth left


def test_template_length_is_everything_up_to_the_applications_chunk():
    # An application is named by the deepest chunk k sessions share, so its template
    # ends at that chunk. Deeper shared chunks are other applications' and do not extend it.
    st = profile_state()
    d = st.get("llama-prod")
    assert template_tokens(d, "t-a", ROOT_A, T0, DAY) == TPC              # named by a chunk at depth 0
    assert build_profile(d, st.cfg, "t-a", ROOT_A, T0)["template_tokens"] == TPC
    assert template_tokens(d, "t-a", A2, T0, DAY) == 3 * TPC              # named by a chunk at depth 2
    assert template_tokens(d, "t-c", pid(0xC9), T0, DAY) == 10 * TPC
    assert template_tokens(d, "t-b", A2, T0, DAY) == 0                    # another tenant's chunk
    assert template_tokens(d, "t-a", pid(0xEE), T0, DAY) == 0             # unknown root
    assert build_profile(d, st.cfg, None, None, T0)["template_tokens"] == 0   # the pooled profile has none


def test_template_length_of_a_root_with_no_deeper_template_is_one_chunk(state):
    state.ingest(rb(templates=[tpl(ROOT_A, uses=10)]), T0)
    assert template_tokens(state.get("llama-prod"), "t-a", ROOT_A, T0, DAY) == TPC


def test_a_profile_only_counts_its_own_application():
    st = profile_state()
    d = st.get("llama-prod")
    mine = build_profile(d, st.cfg, "t-a", ROOT_A, T0)
    assert mine["first_turns"] == 200.0                                   # tenant C's 1000 are not in here
    assert max(mine["expires_s"].values()) == 480.0                       # nor its late returns
    unnamed = build_profile(d, st.cfg, "t-c", None, T0)                   # tenant C's sessions without a template
    assert unnamed["first_turns"] == 1000.0
    assert unnamed["expires_s"] == {"1": 3600.0}
    assert unnamed["return_chance"] == {"1": 0.6}
    assert build_profile(d, st.cfg, "t-b", ROOT_B, T0)["return_chance"] == {}


def test_applications_lists_named_roots_only():
    st = profile_state()
    assert applications(st.get("llama-prod")) == [("t-a", ROOT_A)]        # root None is not an application


# -- the profile document ------------------------------------------------------------------------

TURNS = {str(n) for n in range(1, 9)}


def check_profile_entry(entry: dict) -> None:
    assert {"one_off", "template_tokens", "expires_s"} <= set(entry)
    assert isinstance(entry["one_off"], bool)
    assert isinstance(entry["template_tokens"], int) and not isinstance(entry["template_tokens"], bool)
    assert entry["template_tokens"] >= 0
    assert isinstance(entry["expires_s"], dict)
    for turn, seconds in entry["expires_s"].items():
        assert turn in TURNS                                              # "1" to "8"; "8" means 8 or more
        assert isinstance(seconds, (int, float)) and not isinstance(seconds, bool)
        assert 0 <= seconds <= 3600


def test_profiles_document_matches_the_schema_the_adapter_reads():
    st = profile_state()
    doc = profiles_document(st.get("llama-prod"), st.cfg, T0)
    assert {"deployment", "generated_at", "expires_at", "default", "apps"} <= set(doc)
    assert doc["deployment"] == "llama-prod"
    assert doc["generated_at"] == T0
    assert doc["expires_at"] == T0 + st.cfg.profile_ttl_s == T0 + 600.0
    check_profile_entry(doc["default"])
    assert set(doc["apps"]) == {"hr-assistant", "code-review"}            # keyed by registered name
    for entry in doc["apps"].values():
        check_profile_entry(entry)
    assert json.loads(json.dumps(doc)) == doc                             # plain JSON, string keys throughout

    hr = doc["apps"]["hr-assistant"]
    assert (hr["one_off"], hr["template_tokens"], hr["expires_s"]) == (False, TPC, {"1": 30.0, "2": 480.0, "3": 480.0})
    quiet = doc["apps"]["code-review"]                                    # registered, nothing observed yet
    assert (quiet["one_off"], quiet["template_tokens"], quiet["expires_s"]) == (False, 0, {})


def test_profiles_document_default_pools_every_application_and_is_never_one_off():
    st = profile_state()
    doc = profiles_document(st.get("llama-prod"), st.cfg, T0)
    default = doc["default"]
    assert default["one_off"] is False and default["template_tokens"] == 0
    # Turn 1 pooled over tenants A and C: 40 returns by 30 s and 600 in the last bucket.
    assert default["expires_s"]["1"] == 3600.0
    assert default["expires_s"]["3"] == 480.0                             # only tenant A has turn 3
    assert set(default["expires_s"]) == {"1", "2", "3"}


def test_profiles_document_does_not_name_unregistered_applications():
    st = profile_state()
    doc = profiles_document(st.get("llama-prod"), st.cfg, T0)
    text = json.dumps(doc)
    assert "t-c" not in text and pid(0xC0).hex() not in text and ROOT_A.hex() not in text


def test_profiles_document_of_an_empty_deployment(state, cfg):
    doc = profiles_document(state.get("llama-prod"), cfg, T0)
    assert doc["default"] == {"one_off": False, "template_tokens": 0, "expires_s": {}}
    assert set(doc["apps"]) == {"hr-assistant"}
    check_profile_entry(doc["apps"]["hr-assistant"])


def test_profiles_document_is_accepted_by_the_adapters_parser():
    pytest.importorskip("aiohttp")
    from fhr3.adapter.profiles import ProfileDocument

    st = profile_state()
    raw = json.loads(json.dumps(profiles_document(st.get("llama-prod"), st.cfg, T0)))
    parsed = ProfileDocument.from_dict(raw, "llama-prod")
    assert (parsed.generated_at, parsed.expires_at) == (T0, T0 + 600.0)
    hr = parsed.defaults("hr-assistant", 1)
    assert (hr.expires_s, hr.one_off, hr.template_tokens) == (30.0, False, TPC)
    assert parsed.defaults("hr-assistant", 2).expires_s == 480.0
    assert parsed.defaults("hr-assistant", 7).expires_s == 480.0          # nearest lower turn
    assert parsed.defaults(None, 1).expires_s == 3600.0                   # the default profile
    with pytest.raises(ValueError):
        ProfileDocument.from_dict(raw, "another-deployment")


def test_a_one_off_application_is_flagged_in_the_document():
    st = AnalyzerState(AnalyzerConfig())
    st.register(SPEC, {("t-a", ROOT_A): "summarizer"})
    st.ingest(rb(templates=[tpl(ROOT_A, sessions=300, uses=300)],
                 apps=[app("t-a", ROOT_A, 1, turn_ends=300, at_risk=[300] + [297] * 8, returned=vec((0, 3)))]), T0)
    doc = profiles_document(st.get("llama-prod"), st.cfg, T0)
    assert doc["apps"]["summarizer"]["one_off"] is True
    assert doc["apps"]["summarizer"]["template_tokens"] == TPC
    assert doc["default"]["one_off"] is False


# -- the return table ----------------------------------------------------------------------------

def test_return_table_pools_counts_by_turn_class_over_applications_and_tenants():
    st = profile_state()
    table = return_table(st.get("llama-prod"), st.cfg, T0)
    assert (table["deployment"], table["generated_at"], table["expires_at"]) == ("llama-prod", T0, T0 + 600.0)
    assert set(table["classes"]) == {"1", "2", "3"}
    for c in table["classes"].values():
        assert set(c) == {"at_risk", "returned"}
        assert len(c["at_risk"]) == NB and len(c["returned"]) == NB
    assert table["classes"]["1"]["at_risk"] == [1200.0] + [1160.0] * 8    # tenants A and C together
    assert table["classes"]["1"]["returned"] == vec((1, 40), (8, 600))
    assert table["classes"]["3"]["returned"] == vec((5, 25))
    assert json.loads(json.dumps(table)) == table
    assert "t-a" not in json.dumps(table) and "t-c" not in json.dumps(table)   # counts only


def test_return_table_decays_and_is_rounded():
    st = profile_state()
    table = return_table(st.get("llama-prod"), st.cfg, T0 + DAY)
    assert table["classes"]["1"]["at_risk"][0] == 600.0
    assert table["classes"]["2"]["returned"][0] == 1.5
    third = return_table(st.get("llama-prod"), st.cfg, T0 + DAY * 1.5849625007211562)   # a factor of three
    assert third["classes"]["1"]["returned"][1] == 13.33                  # two decimals


def test_return_table_of_an_empty_deployment(state, cfg):
    assert return_table(state.get("llama-prod"), cfg, T0)["classes"] == {}


def test_return_table_seeds_the_vllm_policys_return_model():
    from fhr3.policy.return_model import ReturnModel

    st = profile_state()
    table = json.loads(json.dumps(return_table(st.get("llama-prod"), st.cfg, T0)))
    model = ReturnModel()
    model.load_priors(table["classes"])
    assert set(model.ar) == {(1,), (2,), (3,), None}                      # every class was usable
    assert model.rt[(3,)][5] > 0 and model.ar[(1,)][0] > 0
    # A class that often returns late scores higher at that age than one that never does.
    assert model.hazard((3,), 5) > model.hazard((2,), 5)


# =============================================================================================
# Reports
# =============================================================================================

def report_state(k_sessions: int = 20) -> AnalyzerState:
    st = AnalyzerState(AnalyzerConfig(k_sessions=k_sessions))
    st.register(SPEC, {("t-a", ROOT_A): "hr-assistant"})
    st.ingest(rb(
        templates=[
            tpl(ROOT_A, sessions=40, uses=100, losses=5, reloads=2),
            tpl(A1, depth=1, parent=ROOT_A, root=ROOT_A, sessions=40, uses=90, losses=3),
            tpl(pid(0xA9), sessions=19, uses=30),                          # tenant A's small application
            tpl(ROOT_B, tenant="t-b", sessions=25, uses=60, losses=10),
        ],
        apps=[
            app("t-a", ROOT_A, 1, turn_ends=200, at_risk=[200] + [160] * 8, returned=vec((1, 40)),
                tok_first=64_000, tok_reused=6_400, tok_reloaded=640, tok_recomputed=1_280),
            app("t-a", pid(0xA9), 1, turn_ends=19, tok_first=1_900, tok_recomputed=64),
            app("t-a", None, 1, turn_ends=7, tok_first=700),
            app("t-b", ROOT_B, 1, turn_ends=60, at_risk=[60] * NB, tok_first=9_000, tok_recomputed=6_400),
        ],
        shape=[
            ShapeDelta("t-a", ROOT_A, requests=50, repeated_tokens=4_000, computed_tokens=10_000, offset_sum=4_800, offset_n=40),
            ShapeDelta("t-b", None, requests=30, repeated_tokens=9_000, computed_tokens=12_000, offset_sum=600, offset_n=30),
        ],
        tier=TierSample(T0 - 10.0, T0, gpu_computed_chunks=200, host_stored_chunks=50, storage_stored_chunks=20, events_dropped=3),
    ), T0)
    return st


def test_platform_report_lists_applications_with_their_profiles():
    st = report_state()
    rep = report(st.get("llama-prod"), st.cfg, T0)
    assert (rep["deployment"], rep["engine"], rep["tenant"], rep["generated_at"]) == ("llama-prod", "vllm", None, T0)
    by_name = {r["application"]: r for r in rep["applications"]}
    assert set(by_name) == {"hr-assistant", ROOT_B.hex()}                 # registered name, else the root's ID
    hr = by_name["hr-assistant"]
    assert (hr["tenant"], hr["root"], hr["template_tokens"], hr["one_off"]) == ("t-a", ROOT_A.hex(), TPC, False)
    assert hr["first_turns"] == 200.0 and hr["return_chance"] == {"1": 0.25}
    assert hr["hold_s"] == {"1": 30.0} and hr["gap_p50_s"] == 22.5
    assert (hr["template_uses"], hr["template_recomputed"]) == (100.0, 5.0)
    assert hr["template_tokens_recomputed"] == 5 * TPC                    # in tokens, like the figures beside it
    assert hr["private_tokens"] == {"first": 64_000, "reused": 6_400, "reloaded": 640, "recomputed": 1_280}
    assert rep["reuse_reported"] is True and rep["note"].startswith("Reuse served from GPU memory was reported")
    # Totals cover everything, named or not.
    assert rep["private_tokens"] == {"first": 75_600, "reused": 6_400, "reloaded": 640, "recomputed": 7_744, "never_stored": 0}
    assert rep["template_tokens_recomputed"] == 18 * TPC
    assert json.loads(json.dumps(rep)) == rep


def test_an_applications_recomputed_tokens_are_tokens_and_cover_its_whole_template():
    """The report's column is in tokens, not a count of recomputations of the template's last chunk:
    every chunk of the template, the last one and those before it, each time it was computed again."""
    from fhr3.analyzer.report import render_markdown

    st = AnalyzerState(AnalyzerConfig(k_sessions=20))
    st.register(SPEC, {("t-a", A1): "hr-assistant"})
    st.ingest(rb(
        templates=[tpl(ROOT_A, sessions=40, uses=100, losses=5),
                   tpl(A1, depth=1, parent=ROOT_A, root=A1, sessions=40, uses=90, losses=3)],
        apps=[app("t-a", A1, 1, turn_ends=200, at_risk=[200] + [160] * 8, returned=vec((1, 40)),
                  tok_first=64_000, tok_reloaded=640, tok_recomputed=1_280)],
    ), T0)
    rep = report(st.get("llama-prod"), st.cfg, T0)
    hr = next(r for r in rep["applications"] if r["application"] == "hr-assistant")
    assert hr["template_recomputed"] == 3.0 and hr["template_tokens_recomputed"] == (3 + 5) * TPC
    text = render_markdown(rep)
    assert f"| {1_280 + 8 * TPC:,} |" in text
    # No request asked vLLM to report reuse from GPU memory: the report says the zero is not a measurement.
    assert rep["private_tokens"]["reused"] == 0 and rep["reuse_reported"] is False
    assert "was not reported by the engine" in rep["note"] and "report_reuse" in rep["note"]
    assert "Reuse straight from GPU memory is not in these figures" in text


def test_applications_with_fewer_than_k_sessions_are_not_listed():
    st = report_state(k_sessions=20)
    rep = report(st.get("llama-prod"), st.cfg, T0)
    listed = {r["root"] for r in rep["applications"]}
    assert pid(0xA9).hex() not in listed                                  # 19 sessions
    assert pid(0xA9).hex() not in json.dumps(rep)                         # not anywhere in the report
    assert listed == {ROOT_A.hex(), ROOT_B.hex()}
    # One more session on that replica and it qualifies.
    st.ingest(rb(templates=[tpl(pid(0xA9), sessions=20)]), T0)
    assert pid(0xA9).hex() in {r["root"] for r in report(st.get("llama-prod"), st.cfg, T0)["applications"]}


def test_the_session_bar_is_the_analyzers_k_sessions():
    st = report_state(k_sessions=30)
    listed = {r["root"] for r in report(st.get("llama-prod"), st.cfg, T0)["applications"]}
    assert listed == {ROOT_A.hex()}                                       # tenant B's 25 sessions are too few now


def test_applications_are_ordered_by_recomputed_tokens():
    st = report_state()
    rows = report(st.get("llama-prod"), st.cfg, T0)["applications"]
    assert [r["root"] for r in rows] == [ROOT_B.hex(), ROOT_A.hex()]      # 6,400 + 10 against 1,280 + 5
    costs = [r["private_tokens"]["recomputed"] + r["template_recomputed"] for r in rows]
    assert costs == sorted(costs, reverse=True)


@pytest.mark.parametrize("tenant, roots", [("t-a", {ROOT_A.hex()}), ("t-b", {ROOT_B.hex()}), ("t-nobody", set())])
def test_a_tenant_filter_limits_every_row(tenant, roots):
    st = report_state()
    rep = report(st.get("llama-prod"), st.cfg, T0, tenant=tenant)
    assert rep["tenant"] == tenant
    assert {r["root"] for r in rep["applications"]} == roots
    assert all(r["tenant"] == tenant for r in rep["applications"])
    assert all(r["tenant"] == tenant for r in rep["prompt_shape"])
    assert "replicas" not in rep and "simulator_validated" not in rep     # the platform's view only
    text = json.dumps(rep)
    for other, root in (("t-a", ROOT_A), ("t-b", ROOT_B)):
        if other != tenant:
            assert root.hex() not in text and f'"{other}"' not in text


def test_a_tenant_filter_limits_the_totals_too():
    st = report_state()
    d = st.get("llama-prod")
    a, b = report(d, st.cfg, T0, tenant="t-a"), report(d, st.cfg, T0, tenant="t-b")
    assert a["private_tokens"] == {"first": 66_600, "reused": 6_400, "reloaded": 640, "recomputed": 1_344, "never_stored": 0}
    assert b["private_tokens"] == {"first": 9_000, "reused": 0, "reloaded": 0, "recomputed": 6_400, "never_stored": 0}
    assert (a["template_tokens_recomputed"], b["template_tokens_recomputed"]) == (8 * TPC, 10 * TPC)
    assert len(a["prompt_shape"]) == 1 and len(b["prompt_shape"]) == 1
    empty = report(d, st.cfg, T0, tenant="t-nobody")
    assert empty["private_tokens"] == {"first": 0, "reused": 0, "reloaded": 0, "recomputed": 0, "never_stored": 0}
    assert empty["template_tokens_recomputed"] == 0 and empty["prompt_shape"] == []


def many_applications(n: int) -> AnalyzerState:
    st = AnalyzerState(AnalyzerConfig())
    st.register(SPEC)
    st.ingest(rb(templates=[tpl(pid(i), sessions=20, uses=20) for i in range(1, n + 1)],
                 apps=[app("t-a", pid(i), 1, turn_ends=20, tok_recomputed=i) for i in range(1, n + 1)],
                 shape=[ShapeDelta("t-a", pid(i), requests=20, repeated_tokens=50, computed_tokens=100) for i in range(1, n + 1)]),
              T0)
    return st


def test_the_row_limit_is_capped_at_500():
    st = many_applications(510)
    d = st.get("llama-prod")
    assert len(application_rows(d, st.cfg, T0, None, 10_000)) == 510      # they all qualify
    for asked in (501, 10_000, 10 ** 9):
        rep = report(d, st.cfg, T0, limit=asked)
        assert len(rep["applications"]) == 500
        assert len(rep["prompt_shape"]) == 500
    assert len(report(d, st.cfg, T0, limit=500)["applications"]) == 500
    assert len(report(d, st.cfg, T0, limit=499)["applications"]) == 499
    assert len(report(d, st.cfg, T0, tenant="t-a", limit=10_000)["applications"]) == 500


def test_the_row_limit_defaults_to_100_and_is_at_least_one():
    st = many_applications(120)
    d = st.get("llama-prod")
    assert len(report(d, st.cfg, T0)["applications"]) == 100
    assert len(report(d, st.cfg, T0, limit=7)["applications"]) == 7
    assert len(report(d, st.cfg, T0, limit=7)["prompt_shape"]) == 7
    for asked in (0, -1, -10 ** 6):
        assert len(report(d, st.cfg, T0, limit=asked)["applications"]) == 1
    # The rows kept are the most expensive ones.
    assert [r["private_tokens"]["recomputed"] for r in report(d, st.cfg, T0, limit=3)["applications"]] == [120, 119, 118]


def shape_report(k=20, **delta) -> list[dict]:
    st = AnalyzerState(AnalyzerConfig(k_sessions=k))
    st.register(SPEC, {("t-a", ROOT_A): "hr-assistant"})
    fields = dict(requests=50, repeated_tokens=4_000, computed_tokens=10_000, offset_sum=4_800, offset_n=40)
    fields.update(delta)
    st.ingest(rb(shape=[ShapeDelta("t-a", fields.pop("root", ROOT_A), **fields)]), T0)
    return report(st.get("llama-prod"), st.cfg, T0)["prompt_shape"]


def test_prompt_shape_row_says_how_much_repeats_and_where():
    (row,) = shape_report()
    assert row["tenant"] == "t-a" and row["application"] == "hr-assistant"
    assert (row["first_turns"], row["computed_tokens"], row["repeated_but_computed_tokens"]) == (50, 10_000, 4_000)
    assert row["share"] == 0.4
    assert row["typical_offset_tokens"] == 120                            # 4,800 / 40
    assert "varies" in row["finding"]


@pytest.mark.parametrize("delta, shown", [
    ({}, True),
    ({"repeated_tokens": 500}, True),                                     # exactly 5% of what was computed
    ({"repeated_tokens": 499}, False),                                    # under 5%: not worth a finding
    ({"repeated_tokens": 0, "offset_sum": 0, "offset_n": 0}, False),
    ({"requests": 19}, False),                                            # fewer than k first turns
    ({"requests": 20}, True),
    ({"computed_tokens": 0, "repeated_tokens": 0}, False),
])
def test_prompt_shape_section_appears_only_when_enough_is_repeated(delta, shown):
    assert bool(shape_report(**delta)) is shown


def test_prompt_shape_row_without_a_shared_template_or_an_offset():
    (row,) = shape_report(root=None, offset_sum=0, offset_n=0)
    assert row["application"] == "(no shared template)"
    assert row["typical_offset_tokens"] is None
    (unnamed,) = shape_report(root=ROOT_B)
    assert unnamed["application"] == ROOT_B.hex()


def test_prompt_shape_rows_are_ordered_by_tokens_lost():
    st = report_state()
    rows = report(st.get("llama-prod"), st.cfg, T0)["prompt_shape"]
    assert [r["repeated_but_computed_tokens"] for r in rows] == [9_000, 4_000]
    assert shape_rows(st.get("llama-prod"), st.cfg, T0, "t-a")[0]["application"] == "hr-assistant"


def test_fill_times_per_replica():
    st = report_state()
    d = st.get("llama-prod")
    assert (d.spec.host_chunks, d.spec.storage_chunks) == (100, 1000)
    times = fill_times(d, T0)
    # In 10 s the replica stored 50 chunks on the host tier and 20 in storage, and computed 200.
    assert times == {"pod-0": {"engine": "vllm", "computed_chunks_per_s": 20.0, "gpu_fill_s": None, "host_fill_s": 20.0,
                               "storage_fill_s": 500.0, "events_dropped": 3, "engine_restarts": 0}}    # SPEC sizes no GPU cache
    rep = report(d, st.cfg, T0)
    assert rep["replicas"] == times and rep["simulator_validated"] == {}
    # The rates are ratios, so they hold while the samples age.
    assert fill_times(d, T0 + 300.0)["pod-0"]["host_fill_s"] == 20.0


def test_fill_time_is_unknown_for_a_tier_that_is_not_written_or_not_sized():
    st = AnalyzerState(AnalyzerConfig())
    st.register(DeploymentSpec(name="llama-prod", model_id="meta/llama", block_size=TPC))    # no sizing given
    st.ingest(rb(tier=TierSample(T0 - 10.0, T0, 200, 50, 0, 0)), T0)
    st.ingest(rb(tier=TierSample(T0, T0, 5, 5, 5, 0), replica="pod-1"), T0)                  # a window of no length
    assert fill_times(st.get("llama-prod"), T0) == {
        "pod-0": {"engine": "vllm", "computed_chunks_per_s": 20.0, "gpu_fill_s": None, "host_fill_s": None,
                  "storage_fill_s": None, "events_dropped": 0, "engine_restarts": 0}}


def test_report_says_when_recomputed_tokens_were_never_written_below_the_gpu():
    """Every answer vLLM generates is computed again on the next turn, because vLLM writes only
    prompts to host memory by default. The report names the setting."""
    st = AnalyzerState(AnalyzerConfig())
    st.register(DeploymentSpec(name="llama-prod", model_id="meta/llama", block_size=TPC))
    st.ingest(rb(apps=[AppDelta("t-a", ROOT_A, 2, turn_ends=900, tok_first=400_000, tok_reloaded=600_000,
                                tok_recomputed=90_000, tok_unstored=72_000)]), T0)
    d = st.get("llama-prod")
    rep = report(d, st.cfg, T0)
    assert rep["private_tokens"]["recomputed"] == 90_000 and rep["private_tokens"]["never_stored"] == 72_000
    ns = rep["never_stored"]
    assert (ns["tokens"], ns["share_of_recomputed"]) == (72_000, 0.8)
    assert '"offload_prompt_only": false' in ns["finding"] and "store_threshold" in ns["finding"]
    md = render_markdown(rep)
    assert "## Recomputed because never written below the GPU" in md and "72,000 of the recomputed session tokens (80%)" in md
    # an SGLang deployment is told about SGLang's setting
    assert "write_through_selective" in never_stored("sglang", 90_000.0, 72_000.0)["finding"]
    # nothing is said when the host tier did hold what was lost, or when there is too little to go on
    assert never_stored("vllm", 90_000.0, 9_000.0) is None and never_stored("vllm", 5_000.0, 5_000.0) is None
    st.ingest(rb(apps=[AppDelta("t-a", ROOT_A, 2, tok_recomputed=900_000)]), T0)
    quiet = report(d, st.cfg, T0)
    assert quiet["never_stored"] is None and "never written below" not in render_markdown(quiet)


def test_report_decays_with_the_counters():
    st = report_state()
    rep = report(st.get("llama-prod"), st.cfg, T0 + DAY)
    assert rep["private_tokens"]["first"] == 37_800
    hr = {r["application"]: r for r in rep["applications"]}["hr-assistant"]
    assert hr["first_turns"] == 100.0 and hr["template_uses"] == 50.0


def test_markdown_report():
    st = report_state()
    d = st.get("llama-prod")
    md = render_markdown(report(d, st.cfg, T0))
    assert md.startswith("# FHR report: llama-prod\n")
    assert "## Applications" in md and "## Prompts that cannot be reused as written" in md
    apps_part, shape_part = md.split("## Prompts that cannot be reused as written")
    row = next(line for line in apps_part.splitlines() if line.startswith("| hr-assistant"))
    assert f"| {TPC} |" in row and "25%" in row                           # template tokens; return after turn 1
    row = next(line for line in shape_part.splitlines() if line.startswith("| hr-assistant"))
    assert "4,000" in row and "40%" in row and "120" in row               # repeated tokens, share, offset
    assert "pod-0" in md

    mine = render_markdown(report(d, st.cfg, T0, tenant="t-a"))
    assert mine.startswith("# FHR report: llama-prod (tenant t-a)\n")
    assert ROOT_B.hex() not in mine and "Replica" not in mine

    empty = render_markdown(report(d, st.cfg, T0, tenant="t-nobody"))
    assert "## Applications" not in empty and "## Prompts" not in empty


# =============================================================================================
# The HTTP service
# =============================================================================================

class Clock:
    def __init__(self, t: float = T0):
        self.t = t

    def __call__(self) -> float:
        return self.t


@pytest.fixture
def start_service(stop_analyzer_service):
    running = []

    def start(clock=None, **cfg):
        cfg.setdefault("deployments", [SPEC])
        cfg.setdefault("apps", {"llama-prod": {"hr-assistant": {"tenant": "t-a", "root": ROOT_A.hex()}}})
        cfg.setdefault("refresh_s", 3600.0)                               # tests refresh by hand
        svc = AnalyzerService(ServiceConfig(host="127.0.0.1", port=0, **cfg), clock=clock or Clock())
        httpd = svc.serve(block=False)
        running.append(svc)
        return svc, httpd.server_address[1]

    yield start
    for svc in running:
        stop_analyzer_service(svc)


def call(port, method, path, body=None, headers=None, context=None):
    if context is not None:
        conn = http.client.HTTPSConnection("127.0.0.1", port, timeout=5, context=context)
    else:
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
    try:
        conn.request(method, path, body=body, headers=headers or {})
        r = conn.getresponse()
        return r.status, {k.lower(): v for k, v in r.getheaders()}, r.read()
    finally:
        conn.close()


def get(port, path, **kw):
    return call(port, "GET", path, **kw)


def post_batch(port, batch: RecordBatch):
    return call(port, "POST", "/v1/records", body=msgspec.msgpack.encode(batch),
                headers={"Content-Type": "application/msgpack"})


REPORT_BATCH = rb(
    templates=[tpl(ROOT_A, sessions=40, uses=100), tpl(ROOT_B, tenant="t-b", sessions=25, uses=60)],
    apps=[app("t-a", ROOT_A, 1, turn_ends=200, at_risk=[200] + [160] * 8, returned=vec((1, 40)), tok_first=64_000),
          app("t-b", ROOT_B, 1, turn_ends=60, at_risk=[60] * NB, tok_first=9_000)],
    tier=TierSample(T0 - 10.0, T0, 200, 50, 20, 0), key_versions={"t-a": 2},
)


def test_healthz(start_service):
    _, port = start_service()
    status, headers, body = get(port, "/healthz")
    assert status == 200 and json.loads(body) == {"ok": True}


def test_post_records_ingests_a_msgpack_batch(start_service):
    svc, port = start_service()
    status, headers, body = post_batch(port, REPORT_BATCH)
    assert status == 200
    assert json.loads(body) == {"accepted": 4}                            # 2 templates and 2 application rows
    d = svc.state.get("llama-prod")
    assert set(d.templates) == {ROOT_A, ROOT_B}
    assert d.apps[("t-a", ROOT_A, 1)].c.at(T0, DAY)[0] == 200.0
    assert d.key_versions == {"t-a": 2} and d.replicas["pod-0"].engine == "vllm"
    assert batch_decoder.decode(msgspec.msgpack.encode(REPORT_BATCH)) == REPORT_BATCH


def test_post_records_uses_the_services_clock_for_decay(start_service):
    clock = Clock()
    svc, port = start_service(clock=clock)
    post_batch(port, REPORT_BATCH)
    clock.t = T0 + DAY
    post_batch(port, REPORT_BATCH)
    assert svc.state.get("llama-prod").templates[ROOT_A].c.at(T0 + DAY, DAY)[0] == approx(150.0)


def test_post_records_for_an_unknown_deployment_is_404(start_service):
    svc, port = start_service()
    status, _, body = post_batch(port, rb(deployment="nobody", templates=[tpl(ROOT_A)]))
    assert status == 404
    assert svc.state.deployments() == ["llama-prod"]                      # and it is not created


@pytest.mark.parametrize("body", [
    b"\xc1",                                                              # not msgpack at all
    b"not msgpack",
    msgspec.msgpack.encode({"deployment": "llama-prod"}),                 # required fields missing
    msgspec.msgpack.encode(["llama-prod", "pod-0", "vllm"]),              # not a map
    msgspec.msgpack.encode({"deployment": "llama-prod", "replica": "r", "engine": "vllm", "templates": "many"}),
    msgspec.msgpack.encode({"deployment": "llama-prod", "replica": "r", "engine": "vllm", "apps": [["t-a", None, "one"]]}),
    msgspec.msgpack.encode({"deployment": 7, "replica": "r", "engine": "vllm"}),
    msgspec.msgpack.encode(REPORT_BATCH)[:-3],                            # cut short
])
def test_post_records_with_a_bad_body_is_400(start_service, body):
    svc, port = start_service()
    status, _, _ = call(port, "POST", "/v1/records", body=body)
    assert status == 400
    d = svc.state.get("llama-prod")
    assert d.templates == {} and d.apps == {}                             # nothing half-ingested


def test_post_records_larger_than_the_limit_is_413_without_reading_it(start_service):
    _, port = start_service()
    assert server_mod.MAX_BODY == 32 * 1024 * 1024
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
    try:
        conn.putrequest("POST", "/v1/records")
        conn.putheader("Content-Length", str(server_mod.MAX_BODY + 1))
        conn.endheaders()                                                 # the body is never sent
        assert conn.getresponse().status == 413
    finally:
        conn.close()


def test_post_records_of_exactly_the_limit_is_not_refused_for_size(start_service, monkeypatch):
    _, port = start_service()
    body = msgspec.msgpack.encode(REPORT_BATCH)
    monkeypatch.setattr(server_mod, "MAX_BODY", len(body))
    assert call(port, "POST", "/v1/records", body=body)[0] == 200
    monkeypatch.setattr(server_mod, "MAX_BODY", len(body) - 1)
    assert call(port, "POST", "/v1/records", body=body)[0] == 413


def test_post_records_without_a_body_is_refused(start_service):
    _, port = start_service()
    assert call(port, "POST", "/v1/records", body=b"")[0] in (400, 411, 413)


def test_unknown_paths_are_404(start_service):
    _, port = start_service()
    assert get(port, "/")[0] == 404
    assert get(port, "/v1/records")[0] == 404                             # records are write-only
    assert get(port, "/v1/unknown?deployment=llama-prod")[0] == 404
    assert call(port, "POST", "/v1/profiles", body=b"x")[0] == 404
    assert call(port, "POST", "/v1/report", body=b"x")[0] == 404


@pytest.mark.parametrize("kind", ["profiles", "return-table"])
def test_documents_are_served_with_an_etag_and_answer_304_when_unchanged(start_service, kind):
    svc, port = start_service()
    post_batch(port, REPORT_BATCH)
    svc.refresh()
    status, headers, body = get(port, f"/v1/{kind}?deployment=llama-prod")
    assert status == 200
    assert headers["content-type"] == "application/json"
    etag = headers["etag"]
    assert etag.startswith('"') and etag.endswith('"')
    doc = json.loads(body)
    assert doc["deployment"] == "llama-prod" and doc["generated_at"] == T0

    status, headers, body = get(port, f"/v1/{kind}?deployment=llama-prod", headers={"If-None-Match": etag})
    assert (status, body) == (304, b"")
    assert headers["etag"] == etag

    status, _, body = get(port, f"/v1/{kind}?deployment=llama-prod", headers={"If-None-Match": '"something-else"'})
    assert status == 200 and json.loads(body) == doc


def test_the_served_profiles_are_the_profiles_document(start_service):
    svc, port = start_service()
    post_batch(port, REPORT_BATCH)
    svc.refresh()
    doc = json.loads(get(port, "/v1/profiles?deployment=llama-prod")[2])
    assert doc == json.loads(json.dumps(profiles_document(svc.state.get("llama-prod"), svc.cfg.analyzer, T0)))
    assert doc["apps"]["hr-assistant"] == {**doc["apps"]["hr-assistant"], "one_off": False, "template_tokens": TPC,
                                           "expires_s": {"1": 30.0}}
    table = json.loads(get(port, "/v1/return-table?deployment=llama-prod")[2])
    assert table == json.loads(json.dumps(return_table(svc.state.get("llama-prod"), svc.cfg.analyzer, T0)))
    assert table["classes"]["1"]["returned"][1] == 40.0


@pytest.mark.parametrize("kind", ["profiles", "return-table"])
def test_a_refreshed_document_has_a_new_etag(start_service, kind):
    clock = Clock()
    svc, port = start_service(clock=clock)
    _, headers, before = get(port, f"/v1/{kind}?deployment=llama-prod")
    old = headers["etag"]
    post_batch(port, REPORT_BATCH)
    # Documents are rebuilt on the refresh timer, not on every batch.
    assert get(port, f"/v1/{kind}?deployment=llama-prod", headers={"If-None-Match": old})[0] == 304
    clock.t = T0 + 30.0
    svc.refresh()
    status, headers, after = get(port, f"/v1/{kind}?deployment=llama-prod", headers={"If-None-Match": old})
    assert status == 200
    assert headers["etag"] != old
    assert json.loads(after) != json.loads(before)
    assert json.loads(after)["generated_at"] == T0 + 30.0


@pytest.mark.parametrize("path", ["/v1/profiles?deployment=nobody", "/v1/profiles", "/v1/return-table?deployment=nobody",
                                  "/v1/return-table", "/v1/report?deployment=nobody", "/v1/report"])
def test_unknown_deployments_are_404(start_service, path):
    _, port = start_service(insecure_reports=True)
    status, _, body = get(port, path)
    assert status == 404


def test_seen_filter_is_404_until_a_collector_reports_one_then_served_with_an_etag(start_service):
    from fhr3.bloom import Bloom, pack_positions

    clock = Clock()
    svc, port = start_service(clock=clock)
    status, _, body = get(port, "/v1/seen-filter?deployment=llama-prod")
    assert status == 404                                                  # no collector reports a filter
    post_batch(port, rb(seen=pack_positions([3, 17, 40]), seen_m=64, seen_k=7))
    clock.t = T0 + 30.0
    svc.refresh()
    status, headers, body = get(port, "/v1/seen-filter?deployment=llama-prod")
    assert status == 200
    doc = json.loads(body)
    assert (doc["deployment"], doc["m"], doc["k"], doc["generated_at"]) == ("llama-prod", 64, 7, T0 + 30.0)
    bits = Bloom.from_doc(doc).bits
    assert [p for p in range(64) if bits[p >> 3] & (1 << (p & 7))] == [3, 17, 40]
    status, _, body = get(port, "/v1/seen-filter?deployment=llama-prod", headers={"If-None-Match": headers["etag"]})
    assert (status, body) == (304, b"")
    assert get(port, "/v1/seen-filter?deployment=nobody")[0] == 404


# -- the HTTP layer: malformed requests and ETags -------------------------------------------------

@pytest.mark.parametrize("bad", [
    {"seen": b"12345", "seen_m": 64, "seen_k": 7},
    {"seen": b"\x01\x00\x00\x00", "seen_m": 13, "seen_k": 7},
])
def test_a_batch_with_a_malformed_seen_filter_is_400_and_ingests_nothing(start_service, bad):
    svc, port = start_service()
    batch = rb(templates=[tpl(ROOT_A, uses=5)], apps=[app("t-a", ROOT_A, 1, turn_ends=5)], **bad)
    try:
        status = post_batch(port, batch)[0]
    except (http.client.HTTPException, OSError):
        status = None                                                     # the connection was dropped
    d = svc.state.get("llama-prod")
    assert d.templates == {} and d.apps == {}                             # all of the batch or none of it
    assert status == 400


def test_a_non_numeric_content_length_gets_an_http_error_not_a_dropped_connection(start_service):
    _, port = start_service()
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
    try:
        conn.putrequest("POST", "/v1/records")
        conn.putheader("Content-Length", "abc")
        conn.endheaders()
        try:
            status = conn.getresponse().status
        except (http.client.HTTPException, OSError):
            status = None
    finally:
        conn.close()
    assert status is not None and 400 <= status < 500


def test_etag_changes_when_the_document_changes_within_one_second(start_service):
    svc, port = start_service(clock=Clock(T0 + 0.1))
    _, headers, before = get(port, "/v1/return-table?deployment=llama-prod")
    svc.state.ingest(REPORT_BATCH, T0 + 0.2)
    svc.clock.t = T0 + 0.9
    svc.refresh()
    status, _, after = get(port, "/v1/return-table?deployment=llama-prod", headers={"If-None-Match": headers["etag"]})
    assert status == 200
    assert json.loads(after)["classes"] != json.loads(before)["classes"]


# -- report access control -----------------------------------------------------------------------

def test_reports_are_refused_without_tls(start_service):
    svc, port = start_service()
    post_batch(port, REPORT_BATCH)
    for path in ("/v1/report?deployment=llama-prod", "/v1/report?deployment=llama-prod&tenant=t-a",
                 "/v1/report?deployment=llama-prod&format=md"):
        status, _, body = get(port, path)
        assert status == 403
        assert b"hr-assistant" not in body and ROOT_A.hex().encode() not in body
    # Profiles and the return table are not reports: engines and adapters fetch them.
    assert get(port, "/v1/profiles?deployment=llama-prod")[0] == 200


def test_reports_are_served_without_tls_only_when_insecure_reports_is_set(start_service):
    svc, port = start_service(insecure_reports=True)
    post_batch(port, REPORT_BATCH)
    status, headers, body = get(port, "/v1/report?deployment=llama-prod")
    assert status == 200 and headers["content-type"] == "application/json"
    rep = json.loads(body)
    assert rep == json.loads(json.dumps(report(svc.state.get("llama-prod"), svc.cfg.analyzer, T0)))
    assert {r["application"] for r in rep["applications"]} == {"hr-assistant", ROOT_B.hex()}
    assert "replicas" in rep

    mine = json.loads(get(port, "/v1/report?deployment=llama-prod&tenant=t-b")[2])
    assert mine["tenant"] == "t-b"
    assert {r["tenant"] for r in mine["applications"]} == {"t-b"} and "replicas" not in mine


def test_report_limit_and_format_parameters(start_service):
    svc, port = start_service(insecure_reports=True)
    post_batch(port, REPORT_BATCH)
    one = json.loads(get(port, "/v1/report?deployment=llama-prod&limit=1")[2])
    assert len(one["applications"]) == 1
    assert len(json.loads(get(port, "/v1/report?deployment=llama-prod&limit=100000")[2])["applications"]) == 2
    for bad in ("abc", "1.5", "1e3", "0x10"):
        assert get(port, f"/v1/report?deployment=llama-prod&limit={bad}")[0] == 400
    assert len(json.loads(get(port, "/v1/report?deployment=llama-prod&limit=-3")[2])["applications"]) == 1
    status, headers, body = get(port, "/v1/report?deployment=llama-prod&format=md")
    assert status == 200 and headers["content-type"] == "text/markdown"
    assert body.decode().startswith("# FHR report: llama-prod\n")


def test_the_http_row_limit_is_capped_too(start_service):
    svc, port = start_service(insecure_reports=True)
    big = many_applications(510).get("llama-prod")
    with svc.state.lock:
        svc.state.get("llama-prod").templates.update(big.templates)
        svc.state.get("llama-prod").apps.update(big.apps)
    rep = json.loads(get(port, "/v1/report?deployment=llama-prod&limit=100000")[2])
    assert len(rep["applications"]) == 500


def test_tenants_for_maps_a_certificate_common_name_to_tenants():
    readers = {"team-a": ["t-a"], "team-ab": ["t-a", "t-b"], "platform": ["*"], "nobody": []}
    svc = AnalyzerService(ServiceConfig(deployments=[SPEC], readers=readers))
    assert svc.tenants_for("team-a") == ["t-a"]
    assert svc.tenants_for("team-ab") == ["t-a", "t-b"]
    assert svc.tenants_for("platform") == ["*"]
    assert svc.tenants_for("nobody") == []
    assert svc.tenants_for("stranger") is None                            # an unknown name may read nothing
    assert svc.tenants_for("TEAM-A") is None
    assert svc.tenants_for(None) is None                                  # no certificate, no reports

    insecure = AnalyzerService(ServiceConfig(deployments=[SPEC], readers=readers, insecure_reports=True))
    assert insecure.tenants_for(None) == ["*"]                            # local development only
    assert insecure.tenants_for("team-a") == ["t-a"]                      # a certificate still binds
    assert insecure.tenants_for("stranger") is None


READERS = {"team-a": ["t-a"], "team-ab": ["t-a", "t-b"], "platform": ["*"], "nobody": []}

ACCESS = [
    # common name, tenant asked for, status
    ("team-a", "t-a", 200),
    ("team-a", "t-b", 403),
    ("team-a", None, 403),            # the platform view is not a tenant's to read
    ("team-a", "*", 403),
    ("team-ab", "t-a", 200),
    ("team-ab", "t-b", 200),
    ("team-ab", None, 403),
    ("platform", None, 200),
    ("platform", "t-a", 200),
    ("platform", "t-b", 200),
    ("nobody", "t-a", 403),
    ("nobody", None, 403),
    ("stranger", "t-a", 403),         # a valid certificate that is not in the readers list
    ("stranger", None, 403),
    (None, "t-a", 403),
    (None, None, 403),
]


@pytest.mark.parametrize("cn, tenant, expected", ACCESS)
def test_a_caller_reads_only_the_tenants_bound_to_its_certificate(start_service, monkeypatch, cn, tenant, expected):
    svc, port = start_service(readers=READERS)
    svc.state.ingest(REPORT_BATCH, T0)
    monkeypatch.setattr(server_mod, "_common_name", lambda handler: cn)   # as if the TLS layer had verified it
    path = "/v1/report?deployment=llama-prod" + (f"&tenant={tenant}" if tenant else "")
    status, _, body = get(port, path)
    assert status == expected
    if status == 200:
        rep = json.loads(body)
        assert rep["tenant"] == tenant
        if tenant:
            assert {r["tenant"] for r in rep["applications"]} == {tenant}
            assert "replicas" not in rep
    else:
        assert b"applications" not in body and ROOT_A.hex().encode() not in body


def test_common_name_is_read_from_the_peer_certificate():
    class Conn:
        def __init__(self, cert):
            self.cert = cert

        def getpeercert(self):
            return self.cert

    class Handler:
        def __init__(self, connection):
            self.connection = connection

    cert = {"subject": ((("organizationName", "Example"),), (("commonName", "team-a"),)), "issuer": ((("commonName", "ca"),),)}
    assert server_mod._common_name(Handler(Conn(cert))) == "team-a"
    assert server_mod._common_name(Handler(Conn({"subject": ((("organizationName", "Example"),),)}))) is None
    assert server_mod._common_name(Handler(Conn({}))) is None
    assert server_mod._common_name(Handler(Conn(None))) is None
    assert server_mod._common_name(Handler(object())) is None             # a plain socket has no certificate


# -- mutual TLS, with certificates made by the openssl command ------------------------------------

@pytest.fixture(scope="module")
def pki(tmp_path_factory):
    """A throwaway CA, a server certificate and client certificates named after readers."""
    openssl = shutil.which("openssl")
    if openssl is None:
        pytest.skip("the openssl command is not available")
    d = tmp_path_factory.mktemp("pki")
    (d / "ca.cnf").write_text(
        "[req]\ndistinguished_name = dn\nx509_extensions = v3_ca\nprompt = no\n[dn]\nCN = fhr3-test-ca\n"
        "[v3_ca]\nbasicConstraints = critical,CA:TRUE\nkeyUsage = critical,keyCertSign,cRLSign\n"
        "subjectKeyIdentifier = hash\n")
    (d / "leaf.ext").write_text("basicConstraints = CA:FALSE\nsubjectAltName = IP:127.0.0.1,DNS:localhost\n")

    def run(*args):
        done = subprocess.run([openssl, *args], cwd=d, capture_output=True, text=True, timeout=30)
        if done.returncode != 0:
            pytest.skip(f"openssl {args[0]} failed: {done.stderr.strip()[:200]}")

    def key(name):
        run("ecparam", "-name", "prime256v1", "-genkey", "-noout", "-out", f"{name}.key")

    def ca(name):
        key(name)
        run("req", "-x509", "-new", "-sha256", "-key", f"{name}.key", "-out", f"{name}.pem", "-days", "2", "-config", "ca.cnf")

    def leaf(name, issuer="ca"):
        key(name)
        run("req", "-new", "-sha256", "-key", f"{name}.key", "-out", f"{name}.csr", "-subj", f"/CN={name}")
        run("x509", "-req", "-sha256", "-in", f"{name}.csr", "-CA", f"{issuer}.pem", "-CAkey", f"{issuer}.key",
            "-CAcreateserial", "-out", f"{name}.pem", "-days", "2", "-extfile", "leaf.ext")

    ca("ca")
    ca("other-ca")
    for name in ("server", "team-a", "platform", "collector"):
        leaf(name)
    leaf("impostor", issuer="other-ca")                                   # says it is the platform; wrong CA
    return d


def client_context(pki, name: str | None) -> ssl.SSLContext:
    ctx = ssl.create_default_context(cafile=str(pki / "ca.pem"))
    if name is not None:
        ctx.load_cert_chain(str(pki / f"{name}.pem"), str(pki / f"{name}.key"))
    return ctx


def test_reports_over_mutual_tls_are_bound_to_the_client_certificate(start_service, pki):
    svc, port = start_service(tls_cert=str(pki / "server.pem"), tls_key=str(pki / "server.key"),
                              tls_ca=str(pki / "ca.pem"), readers={"team-a": ["t-a"], "platform": ["*"]})
    svc.state.ingest(REPORT_BATCH, T0)
    team, platform, collector = (client_context(pki, n) for n in ("team-a", "platform", "collector"))

    status, _, body = get(port, "/v1/report?deployment=llama-prod&tenant=t-a", context=team)
    assert status == 200
    rep = json.loads(body)
    assert rep["tenant"] == "t-a" and {r["tenant"] for r in rep["applications"]} == {"t-a"}
    assert ROOT_B.hex() not in body.decode()
    assert get(port, "/v1/report?deployment=llama-prod&tenant=t-b", context=team)[0] == 403
    assert get(port, "/v1/report?deployment=llama-prod", context=team)[0] == 403

    status, _, body = get(port, "/v1/report?deployment=llama-prod", context=platform)
    assert status == 200 and {r["tenant"] for r in json.loads(body)["applications"]} == {"t-a", "t-b"}
    assert get(port, "/v1/report?deployment=llama-prod&tenant=t-b", context=platform)[0] == 200

    # A certificate from the right CA whose name is not a reader (a collector's, say) can post
    # records and fetch the return table, but may read no report.
    status, _, _ = call(port, "POST", "/v1/records", body=msgspec.msgpack.encode(REPORT_BATCH), context=collector)
    assert status == 200
    assert get(port, "/v1/return-table?deployment=llama-prod", context=collector)[0] == 200
    assert get(port, "/v1/report?deployment=llama-prod&tenant=t-a", context=collector)[0] == 403
    assert get(port, "/v1/report?deployment=llama-prod", context=collector)[0] == 403


def test_the_collectors_forwarder_and_table_puller_speak_mutual_tls(start_service, pki, tmp_path):
    from fhr3.collector.service import Forwarder, TablePuller

    svc, port = start_service(tls_cert=str(pki / "server.pem"), tls_key=str(pki / "server.key"), tls_ca=str(pki / "ca.pem"))
    url = f"https://127.0.0.1:{port}"
    ca, cert, key = (str(pki / name) for name in ("ca.pem", "collector.pem", "collector.key"))
    forwarder = Forwarder(url, ca, cert, key)
    assert forwarder.send(msgspec.msgpack.encode(REPORT_BATCH)) is True
    assert set(svc.state.get("llama-prod").templates) == {ROOT_A, ROOT_B}
    svc.refresh()
    table = tmp_path / "return-table.json"
    assert TablePuller(url, "llama-prod", str(table), forwarder._ctx).once() == "updated"
    assert json.loads(table.read_text())["classes"]["1"]["returned"][1] == 40.0

    # Without a client certificate, or trusting another CA, sending fails; it does not raise.
    assert Forwarder(url, ca, None, None).send(msgspec.msgpack.encode(REPORT_BATCH)) is False
    assert Forwarder(url, str(pki / "other-ca.pem"), cert, key).send(msgspec.msgpack.encode(REPORT_BATCH)) is False
    assert svc.state.get("llama-prod").templates[ROOT_A].c.at(T0, DAY)[0] == 100.0     # counted once


def test_with_a_client_ca_set_a_client_must_present_a_certificate_it_signed(start_service, pki):
    svc, port = start_service(tls_cert=str(pki / "server.pem"), tls_key=str(pki / "server.key"),
                              tls_ca=str(pki / "ca.pem"), readers={"platform": ["*"]}, insecure_reports=True)
    svc.state.ingest(REPORT_BATCH, T0)
    for name in (None, "impostor"):                                       # no certificate; one from another CA
        for path in ("/v1/report?deployment=llama-prod", "/v1/profiles?deployment=llama-prod", "/healthz"):
            with pytest.raises((ssl.SSLError, OSError, http.client.HTTPException)):
                get(port, path, context=client_context(pki, name))
    with pytest.raises((OSError, http.client.HTTPException)):
        get(port, "/healthz")                                             # plain HTTP to the TLS port
    assert get(port, "/healthz", context=client_context(pki, "platform"))[0] == 200


def test_an_idle_connection_does_not_stall_other_clients_of_the_tls_port(start_service, pki):
    svc, port = start_service(tls_cert=str(pki / "server.pem"), tls_key=str(pki / "server.key"), tls_ca=str(pki / "ca.pem"))
    ctx = client_context(pki, "team-a")
    assert get(port, "/healthz", context=ctx)[0] == 200
    idle = socket.create_connection(("127.0.0.1", port), timeout=5)       # connects, never starts a handshake
    try:
        conn = http.client.HTTPSConnection("127.0.0.1", port, timeout=0.4, context=ctx)
        try:
            conn.request("GET", "/healthz")
            status = conn.getresponse().status
        except OSError:                                                   # timed out waiting for the handshake
            status = None
        finally:
            conn.close()
    finally:
        idle.close()
    assert status == 200


# -- service life cycle --------------------------------------------------------------------------

def test_stop_saves_a_snapshot_that_the_next_start_loads(start_service, stop_analyzer_service, tmp_path):
    path = tmp_path / "snap" / "state.json"
    path.parent.mkdir()
    svc, port = start_service(snapshot_path=str(path))
    post_batch(port, REPORT_BATCH)
    assert not path.exists()
    stop_analyzer_service(svc)                                            # calls svc.stop()
    assert path.exists()

    again, port2 = start_service(snapshot_path=str(path))
    d = again.state.get("llama-prod")
    assert set(d.templates) == {ROOT_A, ROOT_B}
    assert d.apps[("t-a", ROOT_A, 1)].returned.at(T0, DAY) == vec((1, 40))
    assert d.names == {("t-a", ROOT_A): "hr-assistant"}                   # names come from the configuration
    # The documents are there from the first request on: serve() refreshes before it listens.
    doc = json.loads(get(port2, "/v1/profiles?deployment=llama-prod")[2])
    assert doc["apps"]["hr-assistant"]["expires_s"] == {"1": 30.0}

    changed = AnalyzerService(ServiceConfig(deployments=[DeploymentSpec(name="llama-prod", model_id="meta/llama", block_size=32)],
                                            snapshot_path=str(path)))
    assert changed.state.get("llama-prod").templates == {}                # a new fingerprint: the snapshot is ignored


def test_the_operator_chooses_when_an_application_counts_as_one_off(tmp_path):
    """one_off_below and min_first_turns: the share of an application's conversations that must send a second
    prompt for it not to be one-off, and how many conversations must have been seen first. The defaults stay
    at 10 in 100 and 100 conversations. Here 25 in 100 of the application's conversations come back."""
    def profile(**settings):
        st = AnalyzerState(AnalyzerConfig(**settings))
        st.register(SPEC, {("t-a", ROOT_A): "hr-assistant"})
        st.ingest(rb(templates=[tpl(ROOT_A, sessions=40, uses=100)],
                     apps=[app("t-a", ROOT_A, 1, turn_ends=200, at_risk=[200] + [160] * 8, returned=vec((1, 40)), tok_first=64_000)]), T0)
        return build_profile(st.get("llama-prod"), st.cfg, "t-a", ROOT_A, T0)

    assert (AnalyzerConfig().min_first_turns, AnalyzerConfig().one_off_below) == (100, 0.10)
    usual = profile()
    assert usual["return_chance"] == {"1": 0.25} and usual["first_turns"] == 200.0 and usual["one_off"] is False
    assert profile(one_off_below=0.30)["one_off"] is True                 # 25 in 100 is below 30 in 100
    assert profile(one_off_below=0.25)["one_off"] is False                # not below 25 in 100
    assert profile(one_off_below=0.30, min_first_turns=500)["one_off"] is False     # 200 conversations seen, 500 asked for
    assert profile(one_off_below=0.30, min_first_turns=200)["one_off"] is True
    assert profile(one_off_below=0)["one_off"] is False and profile(one_off_below=1)["one_off"] is True   # never; whenever enough are seen
    for bad in ({"one_off_below": 10}, {"one_off_below": -0.1}, {"one_off_below": "0.1"}, {"one_off_below": True},
                {"min_first_turns": 0}, {"min_first_turns": 2.5}, {"min_first_turns": "100"}, {"min_first_turns": True}):
        with pytest.raises(ValueError, match="one_off_below|min_first_turns"):
            AnalyzerConfig(**bad)
    # from the analyzer's configuration file
    path = tmp_path / "analyzer.json"
    base = {"deployments": [{"name": "llama-prod", "model_id": "meta/llama", "block_size": 64}], "insecure_reports": True}
    path.write_text(json.dumps({**base, "analyzer": {"one_off_below": 0.3, "min_first_turns": 50}}))
    cfg = ServiceConfig.load(str(path))
    assert (cfg.analyzer.one_off_below, cfg.analyzer.min_first_turns) == (0.3, 50)
    path.write_text(json.dumps({**base, "analyzer": {"one_off_below": 30}}))       # "30 in 100" written as 30
    with pytest.raises(ValueError, match="one_off_below must be a share between 0 and 1"):
        ServiceConfig.load(str(path))


def test_service_config_load(tmp_path):
    path = tmp_path / "analyzer.json"
    path.write_text(json.dumps({
        "host": "127.0.0.1", "port": 0, "insecure_reports": True, "refresh_s": 12.5,
        "deployments": [{"name": "llama-prod", "model_id": "meta/llama", "block_size": 64},
                        {"name": "qwen-prod", "model_id": "qwen", "engine": "sglang"}],
        "apps": {"llama-prod": {"hr-assistant": {"tenant": "t-a", "root": ROOT_A.hex()}}},
        "analyzer": {"k_sessions": 50, "half_life_s": 3600.0},
        "readers": {"team-a": ["t-a"], "platform": ["*"]},
        "snapshot_path": str(tmp_path / "state.json"),
    }))
    cfg = ServiceConfig.load(str(path))
    assert [d.name for d in cfg.deployments] == ["llama-prod", "qwen-prod"]
    assert all(isinstance(d, DeploymentSpec) for d in cfg.deployments)
    assert cfg.deployments[1].engine == "sglang"
    assert (cfg.analyzer.k_sessions, cfg.analyzer.half_life_s, cfg.analyzer.min_first_turns) == (50, 3600.0, 100)
    assert cfg.readers == {"team-a": ["t-a"], "platform": ["*"]}
    assert cfg.insecure_reports is True and cfg.refresh_s == 12.5 and cfg.tls_ca is None

    svc = AnalyzerService(cfg)
    assert sorted(svc.state.deployments()) == ["llama-prod", "qwen-prod"]
    assert svc.state.get("llama-prod").names == {("t-a", ROOT_A): "hr-assistant"}
    assert svc.state.get("qwen-prod").names == {}
    assert svc.tenants_for("team-a") == ["t-a"]


def test_service_config_defaults_are_safe():
    cfg = ServiceConfig()
    assert cfg.host == "127.0.0.1"                                        # not exposed unless asked
    assert cfg.insecure_reports is False and cfg.readers == {}
    assert cfg.analyzer == AnalyzerConfig()
    assert (cfg.analyzer.k_sessions, cfg.analyzer.max_expires_s, cfg.analyzer.half_life_s) == (20, 3600.0, DAY)


def test_bucket_edges_are_the_ones_the_module_lists():
    assert EDGES == [0.0, 15.0, 30.0, 60.0, 120.0, 240.0, 480.0, 960.0, 1920.0, float("inf")]
    assert NB == 9


# =============================================================================================
# Limits, repeated pieces, agents, and what the report points out
# =============================================================================================

def test_a_batch_that_cannot_be_counted_is_rejected_whole(state):
    from fhr3.records import PieceDelta
    good = dict(templates=[tpl(ROOT_A, uses=5)], pieces=[PieceDelta("t-a", b"p" * 12, 40, 3)])
    for bad in (dict(apps=[app("t-a", ROOT_A, 0, turn_ends=1)]),                    # turn classes are 1 to 8
                dict(apps=[app("t-a", ROOT_A, 9, turn_ends=1)]),
                dict(apps=[app("t-a", ROOT_A, 1, at_risk=[-1] + [0] * (NB - 1))]),
                dict(seen=b"\x01\x00\x00\x00", seen_m=64, seen_k=0),
                dict(seen=b"\x01\x00\x00\x00", seen_m=1 << 40, seen_k=7),         # would allocate 128 GB
                dict(policy={"evicted": -4})):
        with pytest.raises(ValueError):
            state.ingest(rb(**good, **bad), T0)
    d = state.get("llama-prod")
    assert d.templates == {} and d.apps == {} and d.pieces == {} and d.replicas == {}
    assert state.ingest(rb(**good), T0) == 1


def test_application_and_shape_tables_are_bounded():
    st = AnalyzerState(AnalyzerConfig(max_apps=20, max_pieces=10))
    st.register(SPEC)
    from fhr3.records import PieceDelta
    for n in range(30):
        st.ingest(rb(apps=[app("t-a", pid(0x1000 + n), 1, turn_ends=1 + n)],
                     shape=[ShapeDelta("t-a", pid(0x1000 + n), requests=1 + n)],
                     pieces=[PieceDelta("t-a", n.to_bytes(12, "big"), 32, 1 + n)]), T0)
    d = st.get("llama-prod")
    assert len(d.apps) <= 20 and len(d.shape) <= 20 and len(d.pieces) <= 10
    assert ("t-a", pid(0x1000 + 29), 1) in d.apps and ("t-a", pid(0x1000), 1) not in d.apps   # the busiest stay
    assert ("t-a", (29).to_bytes(12, "big")) in d.pieces


def pieces_state() -> AnalyzerState:
    from fhr3.records import PieceDelta
    st = report_state()
    st.ingest(rb(pieces=[PieceDelta("t-a", b"\xaa" * 12, 64, 50), PieceDelta("t-a", b"\xab" * 12, 16, 400),
                         PieceDelta("t-b", b"\xbb" * 12, 128, 10)]), T0)
    st.ingest(rb(pieces=[PieceDelta("t-a", b"\xaa" * 12, 64, 25)], replica="pod-1"), T0)
    return st


def test_repeated_pieces_are_listed_by_what_they_cost_and_only_to_their_tenant():
    from fhr3.analyzer.report import piece_rows
    st = pieces_state()
    d = st.get("llama-prod")
    rows = piece_rows(d, st.cfg, T0, None, 50)
    assert [(r["tenant"], r["fingerprint"], r["tokens"], r["times_computed"], r["tokens_computed"]) for r in rows] == [
        ("t-a", "ab" * 12, 16, 400.0, 6_400), ("t-a", "aa" * 12, 64, 75.0, 4_800), ("t-b", "bb" * 12, 128, 10.0, 1_280)]
    mine = report(d, st.cfg, T0, tenant="t-b")
    assert [r["fingerprint"] for r in mine["prompt_pieces"]] == ["bb" * 12]
    assert "aa" * 12 not in json.dumps(mine)
    assert report(d, st.cfg, T0, tenant="t-nobody")["prompt_pieces"] == []
    assert piece_rows(d, st.cfg, T0, None, 1) == rows[:1]
    md = render_markdown(report(d, st.cfg, T0, tenant="t-a"))
    assert "### Repeated pieces" in md and "ab" * 12 in md and "bb" * 12 not in md
    # They fade with everything else.
    assert piece_rows(d, st.cfg, T0 + 10 * DAY, None, 50) == []


def test_pieces_survive_a_snapshot(tmp_path):
    st = pieces_state()
    st.save(str(tmp_path / "state.json"))
    fresh = AnalyzerState(st.cfg)
    fresh.register(SPEC)
    fresh.load(str(tmp_path / "state.json"))
    got = fresh.get("llama-prod").pieces[("t-a", b"\xaa" * 12)]
    assert got.tokens == 64 and got.c.at(T0, DAY) == approx([75.0])


def test_restarts_and_policy_counters_are_reported_per_replica():
    st = AnalyzerState(AnalyzerConfig())
    st.register(SPEC)
    st.ingest(rb(tier=TierSample(T0 - 10.0, T0, 200, 50, 20, 0, 1),
                 policy={"requests": 100, "evicted": 40, "returns_after_done": 2, "degraded": 1}), T0)
    st.ingest(rb(tier=TierSample(T0, T0 + 10.0, 200, 50, 20, 0, 0), policy={"requests": 30, "evicted": 1}), T0 + 10.0)
    st.ingest(rb(tier=TierSample(T0, T0 + 10.0, 10, 0, 0, 0), replica="pod-1"), T0 + 10.0)
    d = st.get("llama-prod")
    times = fill_times(d, T0 + 10.0)
    assert times["pod-0"]["engine_restarts"] == 1
    assert times["pod-0"]["policy"] == {"requests": 130, "evicted": 41, "returns_after_done": 2}   # no longer degraded
    assert "policy" not in times["pod-1"]                                # no policy on that replica
    md = render_markdown(report(d, st.cfg, T0 + 10.0))
    assert "engine restarts 1" in md and "2 sessions returned after being marked done" in md
    assert "plain LRU" not in md
    st.ingest(rb(policy={"requests": 5, "degraded": 1}), T0 + 20.0)
    assert "plain LRU" in render_markdown(report(d, st.cfg, T0 + 20.0))


def test_without_tls_an_agent_list_closes_records_and_documents(start_service):
    svc, port = start_service(agents=["collector"])
    assert post_batch(port, REPORT_BATCH)[0] == 403
    assert svc.state.get("llama-prod").templates == {}
    for kind in ("profiles", "return-table", "seen-filter"):
        assert get(port, f"/v1/{kind}?deployment=llama-prod")[0] == 403
    assert get(port, "/healthz")[0] == 200


def test_only_certificates_named_as_agents_may_post_records_and_fetch_documents(start_service, pki):
    svc, port = start_service(tls_cert=str(pki / "server.pem"), tls_key=str(pki / "server.key"), tls_ca=str(pki / "ca.pem"),
                              readers={"team-a": ["t-a"]}, agents=["collector"])
    collector, team = client_context(pki, "collector"), client_context(pki, "team-a")
    body = msgspec.msgpack.encode(REPORT_BATCH)
    assert call(port, "POST", "/v1/records", body=body, context=team)[0] == 403        # a report reader is not an agent
    assert svc.state.get("llama-prod").templates == {}
    assert call(port, "POST", "/v1/records", body=body, context=collector)[0] == 200
    assert get(port, "/v1/return-table?deployment=llama-prod", context=team)[0] == 403
    assert get(port, "/v1/profiles?deployment=llama-prod", context=collector)[0] == 200
    # Reports stay bound to readers: an agent is not a reader.
    assert get(port, "/v1/report?deployment=llama-prod&tenant=t-a", context=team)[0] == 200
    assert get(port, "/v1/report?deployment=llama-prod&tenant=t-a", context=collector)[0] == 403


def test_a_client_that_never_finishes_the_handshake_is_dropped_after_the_time_limit(start_service, pki, monkeypatch):
    monkeypatch.setattr(server_mod, "HANDSHAKE_TIMEOUT_S", 0.3)
    svc, port = start_service(tls_cert=str(pki / "server.pem"), tls_key=str(pki / "server.key"), tls_ca=str(pki / "ca.pem"))
    idle = socket.create_connection(("127.0.0.1", port), timeout=5)
    try:
        idle.settimeout(3.0)
        assert idle.recv(1) == b""                                            # the server hung up on it
    finally:
        idle.close()
    assert get(port, "/healthz", context=client_context(pki, "team-a"))[0] == 200


def test_stop_lets_go_of_the_port():
    svc = AnalyzerService(ServiceConfig(host="127.0.0.1", port=0, deployments=[SPEC], refresh_s=3600.0), clock=Clock())
    port = svc.serve(block=False).server_address[1]
    assert get(port, "/healthz")[0] == 200
    svc.stop()                                                                # stop() alone, not the test fixture
    assert svc.httpd.socket.fileno() == -1
    with pytest.raises(OSError):                                              # nothing listens there any more
        socket.create_connection(("127.0.0.1", port), timeout=1.0).close()
    svc.stop()                                                                # stopping twice is harmless


def test_quantile_reads_the_upper_edge_for_holds_and_interpolates_for_reports():
    from fhr3.buckets import quantile
    # 2,010 returns after turn 1; the median falls in the 120 to 240 s bucket, near its lower edge.
    returned = [26, 68, 316, 555, 421, 384, 183, 41, 16]
    assert quantile(returned, 0.5) == 240.0                       # the bucket's upper edge
    assert quantile(returned, 0.5, interpolate=True) == pytest.approx(131.4, abs=0.1)
    assert quantile(returned, 0.95) == 960.0
    assert quantile([0] * NB, 0.5, interpolate=True) is None
    assert quantile([0] * (NB - 1) + [4], 0.5, interpolate=True) == pytest.approx(1920.0 * 1.5)   # the open bucket


def test_a_fleet_whose_routing_splits_conversations_is_reported_with_a_warning():
    """On round-robin replicas each collector takes a turn that has moved for a new session, and
    the report shows fewer conversations coming back than did."""
    import dataclasses

    def note(spec, replicas=("pod-0",)):
        st = AnalyzerState(AnalyzerConfig())
        st.register(spec)
        for name in replicas:
            st.ingest(rb(tier=TierSample(T0 - 10.0, T0, 10, 0, 0, 0), replica=name), T0)
        rep = report(st.get(spec.name), st.cfg, T0)
        return rep["fleet_note"], render_markdown(rep)

    one = dataclasses.replace(SPEC, replicas=1, routing="roundrobin")
    assert note(one) == (None, note(one)[1]) and "Note:" not in note(one)[1]
    # two replicas reporting, whatever the description says
    text, md = note(one, replicas=("pod-0", "pod-1"))
    assert text.startswith("2 replicas behind roundrobin routing") and "fhr3 replay --scope fleet" in text
    assert "Note: 2 replicas behind roundrobin routing" in md
    # the description says three, only one has reported so far
    assert note(dataclasses.replace(SPEC, replicas=3, routing="random"))[0].startswith("3 replicas behind random")
    # routing that keeps a conversation on one replica needs no warning
    for routing in ("affinity", "cacheaware"):
        assert note(dataclasses.replace(SPEC, replicas=4, routing=routing), replicas=("pod-0", "pod-1"))[0] is None
    # a tenant's view carries it too: its own return figures are affected the same way
    st = AnalyzerState(AnalyzerConfig())
    st.register(dataclasses.replace(SPEC, replicas=2, routing="roundrobin"))
    assert report(st.get(SPEC.name), st.cfg, T0, tenant="t-a")["fleet_note"] is not None


def test_the_default_expiry_of_a_deployment_with_several_applications_is_one_pooled_time():
    """An agent and a chat application on one deployment: pooled per turn, the default would give
    a chat's sixth turn the agent's 15 seconds, and release sessions that then come back."""
    st = AnalyzerState(AnalyzerConfig())
    agent_root, chat_root = pid(0xA6), pid(0xC4)
    st.register(SPEC, {("t-a", agent_root): "agent", ("t-a", chat_root): "chat"})
    st.ingest(rb(apps=[
        # an agent: steps a few seconds apart, many turns
        app("t-a", agent_root, 5, turn_ends=400, at_risk=[400] + [20] * 8, returned=vec((0, 380))),
        app("t-a", agent_root, 6, turn_ends=380, at_risk=[380] + [20] * 8, returned=vec((0, 360))),
        # a chat: few turns, minutes apart; its own sixth turn has too few returns to speak for itself
        app("t-a", chat_root, 1, turn_ends=1000, at_risk=[1000] * 6 + [700] * 3, returned=vec((5, 300))),
        app("t-a", chat_root, 6, turn_ends=10, at_risk=[10] * 6 + [4] * 3, returned=vec((5, 6))),
    ]), T0)
    d = st.get("llama-prod")
    doc = profiles_document(d, st.cfg, T0)
    # each application's own profile keeps its own schedule
    assert set(doc["apps"]["agent"]["expires_s"].values()) == {15.0}
    assert doc["apps"]["chat"]["expires_s"]["1"] == 480.0
    # the default is one time for every turn: the 95th percentile of all returns together
    default = doc["default"]["expires_s"]
    assert set(default) == {str(t) for t in range(1, 9)} and len(set(default.values())) == 1
    assert default["6"] == 480.0                                         # not the agent's 15 seconds
    # one application alone: per turn
    solo = AnalyzerState(AnalyzerConfig())
    solo.register(SPEC, {("t-a", agent_root): "agent"})
    solo.ingest(rb(apps=[app("t-a", agent_root, 5, turn_ends=400, at_risk=[400] + [20] * 8, returned=vec((0, 380)))]), T0)
    assert profiles_document(solo.get("llama-prod"), solo.cfg, T0)["default"]["expires_s"] == {"5": 15.0}


def test_a_replica_that_was_replaced_drops_out_of_the_report():
    """A pod that crash-looped and was replaced must not stay in the report as a second replica:
    it would make a deployment of one look like a fleet."""
    import dataclasses

    st = AnalyzerState(AnalyzerConfig())
    st.register(dataclasses.replace(SPEC, replicas=1, routing="roundrobin"))
    st.ingest(rb(tier=TierSample(T0 - 10.0, T0, 10, 5, 0, 0), replica="old-pod"), T0)
    d = st.get("llama-prod")
    early = report(d, st.cfg, T0 + 60.0)
    assert set(early["replicas"]) == {"old-pod"}
    st.ingest(rb(tier=TierSample(T0 + 3590.0, T0 + 3600.0, 10, 5, 0, 0), replica="new-pod"), T0 + 3600.0)
    late = report(d, st.cfg, T0 + 3600.0)
    assert set(late["replicas"]) == {"new-pod"} and late["fleet_note"] is None
    assert "old-pod" not in render_markdown(late)
    # two that are both alive are still a fleet
    st.ingest(rb(tier=TierSample(T0 + 3590.0, T0 + 3600.0, 10, 5, 0, 0), replica="third-pod"), T0 + 3600.0)
    assert report(d, st.cfg, T0 + 3600.0)["fleet_note"].startswith("2 replicas")


def test_the_report_sets_cache_turnover_against_how_soon_sessions_return():
    """What decides whether a rule for what to keep can add anything: whether the cache turns over
    faster than sessions return, or outlives them."""
    import dataclasses

    def rep_for(gpu_tokens, host_bytes, computed, host):
        spec = dataclasses.replace(SPEC, gpu_cache_tokens=gpu_tokens, host_bytes=host_bytes, replicas=1)
        st = AnalyzerState(AnalyzerConfig())
        st.register(spec)
        st.ingest(rb(tier=TierSample(T0 - 100.0, T0, computed, host, 0, 0),
                     apps=[app("t-a", pid(0xA0), 1, turn_ends=400, at_risk=[400] * NB, returned=vec((3, 100), (5, 60)))]), T0)
        return report(st.get(spec.name), st.cfg, T0)

    # no host tier, a GPU cache of 1,500 chunks, 10 chunks computed a second: 150 s
    quick = rep_for(1500 * TPC, 0, 1000, 0)
    assert quick["replicas"]["pod-0"]["gpu_fill_s"] == 150.0 and quick["replicas"]["pod-0"]["host_fill_s"] is None
    t = quick["turnover"]
    assert t["fill_s"] == 150.0 and t["gap_p50_s"] <= 150.0 < t["gap_p90_s"]      # half are back by then, not nine in ten
    assert "some sessions return after their chunks are gone" in t["verdict"]
    md = render_markdown(quick)
    assert "## Cache turnover against returns" in md and "GPU cache fill time 150.0 s" in md
    # the same traffic with a cache 100 times the size: it outlives the sessions
    roomy = rep_for(100_000 * TPC, 0, 1000, 0)
    assert roomy["turnover"]["fill_s"] == 10_000.0 and "outlives the sessions" in roomy["turnover"]["verdict"]
    # a cache that lasts 10 s: gone before most sessions return
    tight = rep_for(100 * TPC, 0, 1000, 0)
    assert "discarded before most sessions return" in tight["turnover"]["verdict"]
    # with a host tier a chunk passes both: 100 s on the GPU, then 100 chunks of host tier filled at 10 a second
    both = rep_for(1000 * TPC, 100 * TPC * 1000, 1000, 1000)
    assert both["turnover"]["fill_s"] == 110.0
    # nothing to say before any session has returned, or to a tenant
    st = AnalyzerState(AnalyzerConfig()); st.register(SPEC)
    st.ingest(rb(tier=TierSample(T0 - 100.0, T0, 1000, 0, 0, 0)), T0)
    assert report(st.get(SPEC.name), st.cfg, T0)["turnover"] is None
    assert "turnover" not in report(st.get(SPEC.name), st.cfg, T0, tenant="t-a")


# =============================================================================================
# What is left to gain, and why
#
# How much of what the pods computed a cache could have avoided, and why it did not. The
# report's other sections cannot say: there "first" is judged per pod, and the one cause they
# know is "never stored".
# =============================================================================================

def gain(tenant, root, first=0, reused=0, reloaded=0, lost=None, cls="private", **single) -> GainDelta:
    """One application's row as a collector sends it: tokens of one class by how they were obtained.
    ``lost`` maps (cause, idle-time bucket) to tokens computed again; ``single`` is elsewhere, untested, unclassed."""
    by_class, lost_v = [0] * (len(CLASSES) * len(KINDS)), [0] * (len(LOST_CAUSES) * N_IDLE)
    for (cause, bucket), tokens in (lost or {}).items():
        lost_v[LOST_CAUSES.index(cause) * N_IDLE + bucket] += tokens
    row = CLASSES.index(cls) * len(KINDS)
    by_class[row:row + len(KINDS)] = [first, reused, reloaded, sum(lost_v)]
    return GainDelta(tenant, root, by_class, lost=lost_v, **single)


def gb(rows=(), pod=None, **kw) -> GainRecordBatch:
    """A batch from a collector that reports what is left to gain (``pod`` is then never absent)."""
    base = rb(**kw)
    return GainRecordBatch(**{name: getattr(base, name) for name in base.__struct_fields__}, gain=list(rows),
                           pod=pod if pod is not None else PodDelta())


def chunks_of(tokens: int) -> TierSample:
    """The pod's own count of that many tokens computed, in whole KV blocks."""
    assert tokens % TPC == 0
    return TierSample(T0 - 10.0, T0, gpu_computed_chunks=tokens // TPC)


def gain_state(k_sessions: int = 20) -> AnalyzerState:
    """Three applications on one pod: tenant A's assistant, a small one of tenant A's below the bar,
    and tenant B's. 93,568 tokens computed by the pod's own count."""
    st = AnalyzerState(AnalyzerConfig(k_sessions=k_sessions))
    st.register(SPEC, {("t-a", ROOT_A): "hr-assistant"})
    st.ingest(gb(
        templates=[tpl(ROOT_A, sessions=40), tpl(pid(0xA9), sessions=19), tpl(ROOT_B, tenant="t-b", sessions=25)],
        rows=[
            gain("t-a", ROOT_A, first=60_000, reused=200_000, reloaded=30_000, elsewhere=12_000,
                 lost={(HOST_EVICTED, 1): 8_000, (HOST_EVICTED, 2): 2_000, (NEVER_STORED, 0): 4_000,
                       (GPU_EVICTED, 5): 1_000, (REFUSED, 0): 500}),
            gain("t-a", pid(0xA9), first=1_900, lost={(HOST_EVICTED, 0): 68}),
            gain("t-a", None, first=700),
            gain("t-b", ROOT_B, first=9_000, lost={(RESET, 3): 6_400}),
        ],
        tier=chunks_of(93_568),
    ), T0)
    return st


def test_the_report_says_per_application_how_much_was_avoidable_and_why():
    """The table "how much is left, and why": tokens used, computed, the part no cache could have
    avoided (new text), and the avoidable rest by cause."""
    st = gain_state()
    rep = report(st.get("llama-prod"), st.cfg, T0)
    left = rep["left_to_gain"]
    rows = {r["application"]: r for r in left["applications"]}
    assert list(rows) == ["hr-assistant", ROOT_B.hex(), "(no shared template)"]          # most avoidable first
    hr = rows["hr-assistant"]
    assert (hr["tenant"], hr["root"]) == ("t-a", ROOT_A.hex())
    assert (hr["tokens"], hr["served_from_gpu_memory"], hr["loaded_from_host_or_storage"]) == (305_500, 200_000, 30_000)
    assert (hr["computed"], hr["new_text"], hr["avoidable"]) == (75_500, 48_000, 27_500)
    assert hr["new_text"] + hr["avoidable"] == hr["computed"]
    assert hr["avoidable_by_cause"] == {
        "routed_elsewhere": 12_000, "evicted_from_gpu_memory": 1_000, "evicted_from_host_memory": 10_000,
        "evicted_from_storage": 0, "refused_by_fhr_policy": 500, "never_stored": 4_000, "engine_reset": 0}
    assert sum(hr["avoidable_by_cause"].values()) == hr["avoidable"]                     # every avoidable token has a cause
    assert hr["avoidable_share_of_computed"] == round(27_500 / 75_500, 4)
    assert rows[ROOT_B.hex()]["avoidable_by_cause"]["engine_reset"] == 6_400
    # The total covers everything, named or not.
    total = left["total"]
    assert (total["computed"], total["new_text"], total["avoidable"]) == (93_568, 59_600, 33_968)
    assert total["computed"] == sum(r["computed"] for r in left["applications"])
    assert left["applications_not_listed"] == 0 and set(left["causes"]) == set(hr["avoidable_by_cause"])
    assert json.loads(json.dumps(rep)) == rep


def test_an_application_below_the_session_bar_is_counted_with_its_tenants_unnamed_rest():
    """Nothing may fall out of the total because an application is too small to be named, and its
    ID must still not appear."""
    st = gain_state()
    rep = report(st.get("llama-prod"), st.cfg, T0)
    unnamed = next(r for r in rep["left_to_gain"]["applications"] if r["root"] is None)
    assert (unnamed["tenant"], unnamed["computed"], unnamed["avoidable"]) == ("t-a", 1_900 + 68 + 700, 68)
    assert pid(0xA9).hex() not in json.dumps(rep)
    st.ingest(rb(templates=[tpl(pid(0xA9), sessions=20)]), T0)                            # one more session: named
    assert pid(0xA9).hex() in {r["root"] for r in report(st.get("llama-prod"), st.cfg, T0)["left_to_gain"]["applications"]}


def test_a_tenant_sees_its_own_rows_of_what_is_left_and_no_check_against_the_pods():
    """A tenant's report holds its own applications only. The pods' counters and the fleet's filter
    belong to every tenant together, so neither is in it."""
    st = gain_state()
    mine = report(st.get("llama-prod"), st.cfg, T0, tenant="t-b")
    left = mine["left_to_gain"]
    assert [r["root"] for r in left["applications"]] == [ROOT_B.hex()]
    assert (left["total"]["computed"], left["total"]["avoidable"]) == (15_400, 6_400)
    assert "reconciliation" not in mine and left["fleet_filter_error"] is None            # the pods' counts are not per tenant
    assert ROOT_A.hex() not in json.dumps(mine) and "hr-assistant" not in json.dumps(mine)
    assert report(st.get("llama-prod"), st.cfg, T0, tenant="t-nobody")["left_to_gain"] is None


def test_rows_beyond_the_limit_stay_in_the_total():
    """The row limit shortens the list, never the total: a report cut to its largest rows must still
    add up to what the pods computed."""
    st = gain_state()
    left = report(st.get("llama-prod"), st.cfg, T0, limit=1)["left_to_gain"]
    assert [r["application"] for r in left["applications"]] == ["hr-assistant"]
    assert left["applications_not_listed"] == 2 and left["total"]["computed"] == 93_568


def test_every_block_is_reported_in_one_of_three_classes():
    """Private, shared by a few, template; and what was served from cache by blocks the collector no
    longer remembered. Together they are every token the requests used."""
    st = AnalyzerState(AnalyzerConfig())
    st.register(SPEC)
    st.ingest(gb(rows=[
        gain("t-a", None, first=6_400, reused=640, lost={(HOST_EVICTED, 0): 1_280}),
        gain("t-a", None, cls="few", reused=3_200, reloaded=320, lost={(HOST_EVICTED, 1): 128}),
        gain("t-a", None, cls="template", reused=64_000, reloaded=1_280, lost={(GPU_EVICTED, 4): 256}, unclassed=192),
    ]), T0)
    left = report(st.get("llama-prod"), st.cfg, T0)["left_to_gain"]
    assert left["by_block_class"] == {
        "private": {"computed_first": 6_400, "computed_again": 1_280, "loaded_from_host_or_storage": 0,
                    "served_from_gpu_memory": 640},
        "shared_by_a_few": {"computed_first": 0, "computed_again": 128, "loaded_from_host_or_storage": 320,
                            "served_from_gpu_memory": 3_200},
        "template": {"computed_first": 0, "computed_again": 256, "loaded_from_host_or_storage": 1_280,
                     "served_from_gpu_memory": 64_000},
        "class_not_known": {"served_from_gpu_memory": 192},
    }
    in_classes = sum(sum(c.values()) for c in left["by_block_class"].values())
    assert in_classes == left["total"]["tokens"] == 77_696                                # no block outside the classes


def test_recomputed_tokens_are_reported_by_cause_and_idle_time():
    """Under 1 minute, 1 to 5, 5 to 15, 15 to 60, over 60, and "not known". Beside a tier's fill time
    they say what a tier twice the size would have kept."""
    st = gain_state()
    left = report(st.get("llama-prod"), st.cfg, T0)["left_to_gain"]
    idle = left["recomputed_by_idle_time"]
    assert idle["buckets"] == ["under 1 min", "1 to 5 min", "5 to 15 min", "15 to 60 min", "over 60 min", "not known"]
    assert idle["by_cause"]["evicted_from_host_memory"] == [68, 8_000, 2_000, 0, 0, 0]
    assert idle["by_cause"]["evicted_from_gpu_memory"] == [0, 0, 0, 0, 0, 1_000]
    assert idle["by_cause"]["engine_reset"] == [0, 0, 0, 6_400, 0, 0]
    assert idle["all"] == [4_568, 8_000, 2_000, 6_400, 0, 1_000]
    assert "routed_elsewhere" not in idle["by_cause"]                                     # never on this pod: no idle time
    hr = next(r for r in left["applications"] if r["application"] == "hr-assistant")
    assert hr["recomputed_by_idle_time"] == [4_500, 8_000, 2_000, 0, 0, 1_000]


def test_the_reports_total_is_set_beside_the_pods_own_count_and_flagged_beyond_two_percent():
    """With no engine counters to read, the pod's own count is the collector's: every KV block it
    saw computed. What the report is short of is what could be charged to no application."""
    st = gain_state()
    d = st.get("llama-prod")
    rec = report(d, st.cfg, T0)["reconciliation"]
    assert (rec["report_tokens"], rec["pods_tokens"]) == (93_568, 93_568)
    assert rec["pods_source"] == "collector's count of KV blocks computed"
    assert (rec["difference"], rec["within_2_percent"]) == (0.0, True) and "within 2%" in rec["finding"]
    assert rec["engine_counters"] is None                                                 # no collector read any
    # 1 block in 100 for a tenant nobody mapped: within the 2%.
    st.ingest(gb(rows=[gain("t-a", ROOT_A, first=99 * TPC)], tier=chunks_of(100 * TPC), pod=PodDelta(unattributed_chunks=1),
                 replica="pod-1"), T0)
    rec = report(d, st.cfg, T0)["reconciliation"]
    assert rec["within_2_percent"] is True and rec["unattributed_tokens"] == TPC
    assert rec["replicas"]["pod-1"] == {"source": "collector's count of KV blocks computed", "report_tokens": 99 * TPC,
                                        "outside_whole_blocks_tokens": 0, "pods_tokens": 100 * TPC, "difference": -0.01}
    # A pod that lost events and paused: a fifth of what it computed is in no row.
    st.ingest(gb(rows=[gain("t-a", ROOT_A, first=40_000 * TPC)],
                 tier=TierSample(T0 - 10.0, T0, gpu_computed_chunks=50_000, events_dropped=260),
                 pod=PodDelta(unattributed_chunks=10_000), replica="pod-2"), T0)
    rec = report(d, st.cfg, T0)["reconciliation"]
    assert rec["within_2_percent"] is False and rec["difference"] < -0.19
    assert "below the pods' own count" in rec["finding"] and "incomplete" in rec["finding"]
    assert f"{10_001 * TPC:,} tokens" in rec["finding"] and "260 batches" in rec["finding"]
    assert rec["replicas"]["pod-2"]["difference"] == -0.2 and rec["replicas"]["pod-0"]["difference"] == 0.0


def test_the_check_uses_the_engines_counters_where_the_collector_reads_them():
    """vLLM counts tokens: prompt tokens not served from cache, plus the tokens it generated (a KV
    block holds either). The report counts whole blocks, so each request leaves up to a block less
    one token uncounted, half of that on average: 31.5 tokens with 64-token blocks."""
    st = AnalyzerState(AnalyzerConfig())
    st.register(SPEC)
    d = st.get("llama-prod")
    engine = PodDelta(engine_read=True, engine_prompt_tokens=100_000, engine_cached_tokens=60_000,
                      engine_generated_tokens=5_000, engine_requests=100)
    st.ingest(gb(rows=[gain("t-a", None, first=41_856)], tier=chunks_of(41_856), pod=engine), T0)
    rec = report(d, st.cfg, T0)["reconciliation"]
    assert rec["pods_source"] == "engine counters" and rec["pods_tokens"] == 100_000 - 60_000 + 5_000
    assert rec["engine_counters"] == {"prompt_tokens": 100_000, "prompt_tokens_from_cache": 60_000,
                                      "generated_tokens": 5_000, "requests": 100}
    assert (rec["report_tokens"], rec["outside_whole_blocks_tokens"]) == (41_856, 3_150)
    assert rec["difference"] == round((41_856 + 3_150 - 45_000) / 45_000, 4) and rec["within_2_percent"] is True
    # What a collector counted before it had read the engine's counters once is left out of the check.
    st.ingest(gb(rows=[gain("t-a", None, first=6_400)], tier=chunks_of(6_400), pod=PodDelta(engine_read=False)), T0)
    rec = report(d, st.cfg, T0)["reconciliation"]
    assert (rec["report_tokens"], rec["not_checked_tokens"], rec["within_2_percent"]) == (48_256, 6_400, True)
    # The engine computed far more than the events showed: flagged, although the collector's own count agrees.
    st.ingest(gb(rows=[gain("t-a", None, first=6_400)], tier=chunks_of(6_400),
                 pod=PodDelta(engine_read=True, engine_prompt_tokens=20_000, engine_requests=10)), T0)
    rec = report(d, st.cfg, T0)["reconciliation"]
    assert rec["within_2_percent"] is False and rec["pods_tokens"] == 65_000
    md = render_markdown(report(d, st.cfg, T0))
    assert "## Check against the pods' own counters" in md and "**Flag.** The report's computed tokens are" in md
    assert "The engines counted 120,000 prompt tokens, 60,000 of them served from cache" in md
    assert "60,000 prompt tokens computed." in md


def test_a_collector_from_before_these_counts_changes_nothing_and_is_named():
    """An older collector sends neither field. Its batch is counted as before, and the report says
    which pods the new figures leave out instead of showing a difference that is not one."""
    st = report_state()                                                                    # plain RecordBatch from pod-0
    d = st.get("llama-prod")
    old = report(d, st.cfg, T0)
    assert old["left_to_gain"] is None and old["reconciliation"] is None
    assert "What is left to gain" not in render_markdown(old) and "Check against" not in render_markdown(old)
    st.ingest(gb(rows=[gain("t-a", ROOT_A, first=6_400)], tier=chunks_of(6_400), replica="pod-new"), T0)
    new = report(d, st.cfg, T0)
    assert new["private_tokens"] == old["private_tokens"] and new["applications"] == old["applications"]
    assert new["left_to_gain"]["notes"] == [
        "These pods run a collector that does not report these counts, and are left out: pod-0."]
    assert set(new["reconciliation"]["replicas"]) == {"pod-new"} and new["reconciliation"]["within_2_percent"] is True


def test_rows_in_a_layout_this_analyzer_does_not_know_are_skipped_and_show_in_the_check():
    """A newer collector may count more causes. Refusing its batch would lose everything in it for
    good; taking the row as it is would put tokens under the wrong cause."""
    st = AnalyzerState(AnalyzerConfig())
    st.register(SPEC)
    wider = GainDelta("t-a", ROOT_A, [64] * 16, lost=[0] * 42)
    n = st.ingest(gb(rows=[wider, gain("t-a", None, first=6_400)], apps=[app("t-a", None, 1, turn_ends=5)],
                     tier=chunks_of(6_400 + 640)), T0)
    d = st.get("llama-prod")
    assert n == 1 and set(d.gain) == {("t-a", None)} and len(d.apps) == 1
    rec = report(d, st.cfg, T0)["reconciliation"]
    assert (rec["report_tokens"], rec["pods_tokens"], rec["within_2_percent"]) == (6_400, 7_040, False)


@pytest.mark.parametrize("bad", [
    {"rows": [GainDelta("t-a", None, [0] * 12, elsewhere=-1)]},
    {"rows": [GainDelta("t-a", None, [64, -64] + [0] * 10)]},
    {"rows": [GainDelta("t-a", None, lost=[-1] + [0] * 35)]},
    {"pod": PodDelta(engine_prompt_tokens=-5)},
    {"pod": PodDelta(unattributed_chunks=-1)},
])
def test_a_batch_with_a_negative_gain_count_is_rejected_whole(state, bad):
    """A negative count would lower a total for good. Nothing of such a batch is counted, so a
    collector that sends it again cannot have part of it counted twice."""
    with pytest.raises(ValueError):
        state.ingest(gb(apps=[app("t-a", ROOT_A, 1, turn_ends=5)], tier=chunks_of(640), **bad), T0)
    d = state.get("llama-prod")
    assert d.apps == {} and d.gain == {} and d.pods == {} and d.replicas == {}


def test_what_is_left_and_the_pods_own_counts_decay_together(cfg):
    """Both sides of the check fade at the same rate, so a day later they still agree."""
    st = gain_state()
    d = st.get("llama-prod")
    later = report(d, st.cfg, T0 + DAY)
    assert later["left_to_gain"]["total"]["computed"] == 46_784                           # half
    rec = later["reconciliation"]
    assert (rec["report_tokens"], rec["pods_tokens"], rec["difference"]) == (46_784, 46_784, 0.0)


def test_what_is_left_and_the_pods_own_counts_survive_a_snapshot_together(tmp_path):
    """After a restart the report must not show a difference that is only one table restored without
    the other; and a file from before these tables must still load."""
    st = gain_state()
    st.ingest(gb(rows=[gain("t-a", ROOT_A, first=640)], tier=chunks_of(640), replica="pod-1",
                 pod=PodDelta(engine_read=True, engine_prompt_tokens=700, engine_requests=2, refusals_published=True)), T0)
    path = tmp_path / "state.json"
    st.save(str(path))
    fresh = AnalyzerState(st.cfg)
    fresh.register(SPEC, {("t-a", ROOT_A): "hr-assistant"})
    fresh.load(str(path))
    before, after = report(st.get("llama-prod"), st.cfg, T0 + 3600.0), report(fresh.get("llama-prod"), st.cfg, T0 + 3600.0)
    assert after["left_to_gain"]["total"] == before["left_to_gain"]["total"]
    assert after["left_to_gain"]["applications"] == before["left_to_gain"]["applications"]
    assert {k: v for k, v in after["reconciliation"].items() if k != "event_batches_lost"} == \
           {k: v for k, v in before["reconciliation"].items() if k != "event_batches_lost"}
    assert fresh.get("llama-prod").pods["pod-1"].refusals_published is True
    # A file from before these tables existed loads as it always did.
    blob = json.loads(path.read_text())
    for key in ("gain", "pods"):
        del blob["llama-prod"][key]
    path.write_text(json.dumps(blob))
    older = AnalyzerState(st.cfg)
    older.register(SPEC)
    older.load(str(path))
    assert len(older.get("llama-prod").templates) == 3 and older.get("llama-prod").gain == {}
    assert report(older.get("llama-prod"), st.cfg, T0)["reconciliation"] is None
    # One written with another layout restores neither table: one without the other would read as a difference.
    blob = json.loads(path.read_text())
    blob["llama-prod"]["gain"] = [["t-a", None, [1.0] * 7, T0]]
    blob["llama-prod"]["pods"] = [["pod-0", False, [640.0] * 8, T0]]
    path.write_text(json.dumps(blob))
    other = AnalyzerState(st.cfg)
    other.register(SPEC)
    other.load(str(path))
    assert other.get("llama-prod").gain == {} and other.get("llama-prod").pods == {}


def test_the_gain_table_is_bounded():
    """One row per application, and the least used are dropped beyond the limit the other tables
    have: an analyzer fed endless application IDs must not grow without end."""
    st = AnalyzerState(AnalyzerConfig(max_apps=20))
    st.register(SPEC)
    for n in range(30):
        st.ingest(gb(rows=[gain("t-a", pid(0x1000 + n), first=64 * (1 + n))]), T0)
    d = st.get("llama-prod")
    assert len(d.gain) <= 20 and ("t-a", pid(0x1000 + 29)) in d.gain and ("t-a", pid(0x1000)) not in d.gain


def test_a_refused_store_does_not_get_advice_to_change_an_engine_setting():
    """A store FHR's own policy declined reads as "never stored", which by itself would tell the
    operator to change a vLLM setting. With refusals on the pod, the report says it cannot tell
    the two apart, and names the policy first."""
    st = AnalyzerState(AnalyzerConfig())
    st.register(DeploymentSpec(name="llama-prod", model_id="meta/llama", block_size=TPC))
    d = st.get("llama-prod")
    lost = AppDelta("t-a", ROOT_A, 2, turn_ends=900, tok_first=400_000, tok_recomputed=90_000, tok_unstored=72_000)
    st.ingest(gb(apps=[lost], rows=[gain("t-a", None, first=400_000, lost={(NEVER_STORED, 1): 72_000, (HOST_EVICTED, 1): 18_000})],
                 policy={"requests": 5_000, "stores_skipped": 310}), T0)
    rep = report(d, st.cfg, T0)
    ns = rep["never_stored"]
    assert ns["tokens"] == 72_000 and ns["refused_stores"] == 310
    assert "declined 310 stores" in ns["finding"] and "Look at the policy first" in ns["finding"]
    assert "Neither more memory nor a different order" not in ns["finding"]
    assert rep["left_to_gain"]["notes"] == [
        "FHR's cache policy declined 310 stores to host memory and does not say which KV blocks they were. "
        "Tokens lost that way are counted under \"never stored\", not under \"refused\"."]
    assert "does not say which KV blocks" in render_markdown(rep)
    # A policy that names what it declines: the collector has told the two apart, and nothing needs saying.
    st.ingest(gb(policy={"stores_skipped": 5}, pod=PodDelta(refusals_published=True)), T0)
    rep = report(d, st.cfg, T0)
    assert "refused_stores" not in rep["never_stored"] and rep["left_to_gain"]["notes"] == []
    assert "a setting does" in rep["never_stored"]["finding"]
    # the function alone, called without refused stores: no such field
    assert "refused_stores" not in never_stored("vllm", 90_000.0, 72_000.0)


def test_first_tokens_that_could_not_be_tested_against_the_fleet_are_pointed_out_in_a_fleet():
    """Without the fleet's filter a block another pod holds reads as new text, and the avoidable part
    as smaller than it is. The report says so, where there is a fleet to be tested against."""
    spec = dataclasses.replace(SPEC, replicas=4)
    st = AnalyzerState(AnalyzerConfig())
    st.register(spec)
    st.ingest(gb(rows=[gain("t-a", None, first=64_000, untested=64_000)], tier=chunks_of(64_000)), T0)
    left = report(st.get("llama-prod"), st.cfg, T0)["left_to_gain"]
    assert left["total"]["not_tested_against_fleet"] == 64_000 and left["total"]["new_text"] == 64_000
    assert len(left["notes"]) == 1 and left["notes"][0].startswith("64,000 tokens were first on their pod")
    assert "FHR3_SEEN_FILTER_BITS" in left["notes"][0]
    # One pod alone has no fleet to be tested against.
    solo = AnalyzerState(AnalyzerConfig())
    solo.register(dataclasses.replace(SPEC, replicas=1))
    solo.ingest(gb(rows=[gain("t-a", None, first=64_000, untested=64_000)]), T0)
    assert report(solo.get("llama-prod"), solo.cfg, T0)["left_to_gain"]["notes"] == []


def test_a_fleet_filter_too_full_to_trust_is_pointed_out():
    """A Bloom filter reads some new blocks as seen, and the fuller it is the more: with half of its
    bits set and 7 hashes, 0.8% of them; with three quarters, 13%. Those tokens are under "routed
    elsewhere" and belong under new text."""
    st = AnalyzerState(AnalyzerConfig())
    st.register(SPEC)
    d = st.get("llama-prod")
    row = gain("t-a", None, first=100_000, elsewhere=20_000)
    st.ingest(gb(rows=[row], seen=pack_positions(range(0, 64, 2)), seen_m=64, seen_k=7), T0)
    assert fleet_filter_error(d, st.cfg, T0) == approx(0.5 ** 7)
    left = report(d, st.cfg, T0)["left_to_gain"]
    assert left["fleet_filter_error"] == 0.0078 and left["notes"] == []                    # under 1%: nothing to say
    st.ingest(gb(seen=pack_positions(range(1, 32, 2)), seen_m=64, seen_k=7, replica="pod-1"), T0)
    left = report(d, st.cfg, T0)["left_to_gain"]
    assert left["fleet_filter_error"] == round(0.75 ** 7, 4)
    assert len(left["notes"]) == 1 and "13.3% of new text" in left["notes"][0]
    assert f"about {round(80_000 * 0.75 ** 7 / (1 - 0.75 ** 7)):,} of the tokens" in left["notes"][0]
    assert fleet_filter_error(d, st.cfg, T0 + 7200.0) is None                              # the filter covers an hour
    empty = AnalyzerState(AnalyzerConfig())
    empty.register(SPEC)
    assert fleet_filter_error(empty.get("llama-prod"), empty.cfg, T0) is None              # no collector reports one


def test_markdown_report_explains_what_is_left_to_gain():
    """The report as a person reads it: the totals in a sentence, one row per application with the
    causes as columns, what each cause means, the classes, the idle times, and the check."""
    st = gain_state()
    md = render_markdown(report(st.get("llama-prod"), st.cfg, T0))
    assert "## What is left to gain, and why" in md
    assert "The pods computed 93,568 tokens. 59,600 were new, which no cache can avoid" in md
    assert "33,968 (36%) had been computed before and were computed again" in md and "lower is better" in md
    head = next(line for line in md.splitlines() if line.startswith("| Application | Tokens"))
    assert head == ("| Application | Tokens | Computed | New text | Avoidable | Routed elsewhere | Evicted from GPU memory | "
                    "Evicted from host memory | Refused by FHR's policy | Never stored | Engine reset |")   # storage: nothing lost there
    assert "| All | 323,568 | 93,568 | 59,600 | 33,968 | 12,000 | 1,000 | 10,068 | 500 | 4,000 | 6,400 |" in md
    assert "| hr-assistant | 305,500 | 75,500 | 48,000 | 27,500 | 12,000 | 1,000 | 10,000 | 500 | 4,000 | 0 |" in md
    assert "- Evicted from host memory: the pod's host memory held it and evicted it." in md
    assert "### KV blocks by how many conversations share them" in md
    assert "| Private to one conversation | 71,600 | 21,968 | 30,000 | 200,000 |" in md
    assert "### Tokens computed again, by how long the KV block had been unused" in md
    assert "| Evicted from host memory | 68 | 8,000 | 2,000 | 0 | 0 | 0 |" in md
    assert "This report: 93,568 tokens computed. The pods' own count (collector's count of KV blocks computed): 93,568." in md
    assert "A tier twice the size keeps it about twice as long" in md
    # the report's other sections are still there, after these two
    assert md.index("## What is left to gain") < md.index("## Check against the pods") < md.index("## Replicas")
    mine = render_markdown(report(st.get("llama-prod"), st.cfg, T0, tenant="t-b"))
    assert "## What is left to gain, and why" in mine and "hr-assistant" not in mine and "Check against" not in mine
    # A cause that cost nothing has no column, unless it is one of the five every report shows.
    st.ingest(gb(rows=[gain("t-a", ROOT_A, lost={(STORAGE_EVICTED, 4): 640})], tier=chunks_of(640)), T0)
    md = render_markdown(report(st.get("llama-prod"), st.cfg, T0))
    assert "| Evicted from host memory | Evicted from storage | Refused by FHR's policy |" in md
    assert "- Evicted from storage: the storage tier held it and removed it." in md
    assert "| Evicted from storage | 0 | 0 | 0 | 0 | 640 | 0 |" in md


def test_gain_fields_travel_over_http_and_a_batch_without_them_is_still_accepted(start_service):
    """Older collector with newer analyzer, and the reverse: the new fields are optional on the wire
    in both directions."""
    svc, port = start_service(insecure_reports=True)
    plain = post_batch(port, REPORT_BATCH)                                                 # an older collector
    assert plain[0] == 200 and json.loads(plain[2]) == {"accepted": 4}
    status, _, body = get(port, "/v1/report?deployment=llama-prod")
    assert status == 200 and json.loads(body)["left_to_gain"] is None
    newer = gb(rows=[gain("t-a", ROOT_A, first=64_000, lost={(HOST_EVICTED, 1): 6_400})], tier=chunks_of(70_400),
               pod=PodDelta(unattributed_chunks=0), replica="pod-1")
    assert post_batch(port, newer)[0] == 200
    rep = json.loads(get(port, "/v1/report?deployment=llama-prod")[2])
    assert rep["left_to_gain"]["total"]["avoidable_by_cause"]["evicted_from_host_memory"] == 6_400
    assert rep["reconciliation"]["within_2_percent"] is True and set(rep["reconciliation"]["replicas"]) == {"pod-1"}
    assert rep["applications"] and rep["private_tokens"]["first"] == 73_000               # what was there before, unchanged
    md = get(port, "/v1/report?deployment=llama-prod&format=md")[2].decode()
    assert "## What is left to gain, and why" in md
    # The same bytes read by the decoder an older analyzer has: the new fields are skipped.
    old = batch_decoder.decode(msgspec.msgpack.encode(newer))
    assert type(old) is RecordBatch and old.tier.gpu_computed_chunks == 1_100
    bad = gb(rows=[GainDelta("t-a", None, [0] * 12, elsewhere=-1)])
    assert post_batch(port, bad)[0] == 400
