"""The collector: classification, session lineage and the service.

``Classifier`` and ``Lineage`` are driven with engine-neutral events and chunks. The service is
driven the way the engines drive it: msgpack batches handed to ``Collector.handle``, and once
over real ZeroMQ sockets on the loopback address.
"""

from __future__ import annotations

import base64
import dataclasses
import hashlib
import json
import os
import random
import socket
import threading
import time

import msgspec
import pytest
import zmq

import fhr3
from fhr3.analyzer.server import AnalyzerService, ServiceConfig
from fhr3.bloom import Bloom
from fhr3.buckets import NB
from fhr3.collector.classify import (ELSEWHERE, FIRST, GPU_EVICTED, HOST_EVICTED, LOST_CAUSES, NEVER_STORED, NEW,
                                     RECOMPUTE, REFUSED, RELOAD, RESET, REUSE, STORAGE_EVICTED, Chunk, Classifier)
from fhr3.collector.lineage import (CLASSES, IDLE_FORGET_S, IDLE_UNKNOWN, KINDS, N_IDLE, GainDelta, Lineage,
                                    gain_batch_decoder)
from fhr3.collector.service import Collector, CollectorConfig, Forwarder, MetricsServer, TablePuller, metric_sum
from fhr3.events import END_SEQ, TIER_GPU, TIER_HOST, TIER_STORAGE, Batch, Cleared, Removed, Stored
from fhr3.ids import DeploymentSpec, KeyRing, canonical_hash, prefix_id
from fhr3.records import AppDelta, RecordBatch, batch_decoder
from fhr3.sim.trace import read_trace

SALT_A = "salt-of-tenant-a"          # the salts conftest.py maps to tenants t-a and t-b
SALT_B = "salt-of-tenant-b"
TPC = 4                              # tokens per chunk of the deployment fixtures


class Clock:
    """A clock the test moves by hand."""

    def __init__(self, t: float = 1000.0):
        self.t = t

    def __call__(self) -> float:
        return self.t


def H(h: int) -> bytes:
    """The raw (canonical) form of a block hash."""
    return canonical_hash(h)


def vec(*pairs) -> list[int]:
    """An idle-age vector with the given (bucket, count) entries."""
    out = [0] * NB
    for b, n in pairs:
        out[b] = n
    return out


def test_fixture_salts_map_to_the_two_tenants(keyring, tenant_salts):
    assert tenant_salts == {"t-a": SALT_A, "t-b": SALT_B}
    assert keyring.tenant_for_salt(SALT_A) == "t-a"
    assert keyring.tenant_for_salt(SALT_B) == "t-b"
    assert keyring.tenant_for_salt("somebody-else") is None
    assert keyring.tenant_for_salt(None) is None


# =============================================================================================
# Classifier
# =============================================================================================

def gpu(hashes, parent=None, salt=SALT_A, session=None, tokens=None, group=0) -> Stored:
    """A vLLM GPU store: the salt is carried (and authoritative) on the first block of a chain only."""
    first = parent is None
    return Stored(hashes=list(hashes), parent=parent, tier=TIER_GPU, session=session,
                  salt=salt if first else None, salt_known=first, group=group, tokens=tokens)


def sgl(hashes, parent=None, salt=SALT_A, session=None) -> Stored:
    """An SGLang GPU store: every event carries the salt."""
    return Stored(hashes=list(hashes), parent=parent, tier=TIER_GPU, session=session, salt=salt, salt_known=True)


def lower(hashes, tier) -> Stored:
    """A store on the host or storage tier. Those events carry hashes only."""
    return Stored(hashes=list(hashes), parent=None, tier=tier)


@pytest.fixture
def clock() -> Clock:
    return Clock(1000.0)


@pytest.fixture
def classifier(deployment_spec, keyring, clock) -> Classifier:
    return Classifier(deployment_spec, lambda: keyring, clock=clock)


def run_of(classifier, *evs, ts=1000.0, rank=0) -> list[list[Chunk]]:
    return classifier.process(Batch(ts, rank, list(evs)))


def kinds(runs) -> list[list[str]]:
    return [[c.kind for c in run] for run in runs]


def test_first_store_gives_one_run_of_consecutive_chunks(classifier):
    runs = run_of(classifier, gpu([1, 2, 3], session="chat-1"), ts=1234.5)
    assert kinds(runs) == [[FIRST, FIRST, FIRST]]
    c0, c1, c2 = runs[0]
    assert [c.raw for c in runs[0]] == [H(1), H(2), H(3)]
    assert [c.depth for c in runs[0]] == [0, 1, 2]              # 0 = first chunk of a prompt
    assert (c0.parent, c1.parent, c2.parent) == (None, H(1), H(2))
    assert {c.tenant for c in runs[0]} == {"t-a"}
    assert {c.ts for c in runs[0]} == {1234.5}
    assert {c.session for c in runs[0]} == {"chat-1"}


def test_each_gpu_store_event_is_its_own_run(classifier):
    runs = run_of(classifier, gpu([1, 2]), gpu([3], parent=2), gpu([11], salt=SALT_B))
    assert [[c.raw for c in r] for r in runs] == [[H(1), H(2)], [H(3)], [H(11)]]
    assert [r[0].tenant for r in runs] == ["t-a", "t-a", "t-b"]


def test_a_later_event_continues_the_depth_and_parent_of_its_chain(classifier):
    run_of(classifier, gpu([1, 2]))
    (run,) = run_of(classifier, gpu([3, 4], parent=2))
    assert [c.depth for c in run] == [2, 3]
    assert [c.parent for c in run] == [H(2), H(3)]


def test_store_of_a_gpu_resident_chunk_is_a_reuse_report(classifier):
    run_of(classifier, gpu([1, 2]))
    assert kinds(run_of(classifier, gpu([1, 2, 3]))) == [[REUSE, REUSE, FIRST]]


def test_store_after_gpu_removal_is_a_recomputation(classifier):
    run_of(classifier, gpu([1, 2, 3]))
    run_of(classifier, Removed([2, 3], TIER_GPU))
    assert kinds(run_of(classifier, gpu([1, 2, 3]))) == [[REUSE, RECOMPUTE, RECOMPUTE]]
    # It is resident again afterwards.
    assert kinds(run_of(classifier, gpu([3], parent=2))) == [[REUSE]]


@pytest.mark.parametrize("tier", [TIER_HOST, TIER_STORAGE])
def test_store_of_a_chunk_held_in_a_lower_tier_is_a_reload(classifier, tier):
    run_of(classifier, gpu([1, 2, 3]))
    assert run_of(classifier, lower([2, 3], tier)) == []        # lower-tier stores are not GPU runs
    run_of(classifier, Removed([2, 3], TIER_GPU))
    assert kinds(run_of(classifier, gpu([2, 3, 4], parent=1))) == [[RELOAD, RELOAD, FIRST]]


@pytest.mark.parametrize("tier", [TIER_HOST, TIER_STORAGE])
def test_chunk_evicted_from_the_lower_tier_too_is_recomputed_not_reloaded(classifier, tier):
    run_of(classifier, gpu([1, 2]))
    run_of(classifier, lower([2], tier))
    run_of(classifier, Removed([2], TIER_GPU))
    run_of(classifier, Removed([2], tier))
    assert kinds(run_of(classifier, gpu([2], parent=1))) == [[RECOMPUTE]]


def test_a_recomputed_chunk_says_whether_the_engine_had_ever_written_it_below_the_gpu(classifier):
    """vLLM writes only prompts to host memory by default, so every answer it generates is
    computed again on the conversation's next turn. That loss needs a different setting from a
    chunk the host tier held and then discarded, so the two are told apart."""
    run_of(classifier, gpu([1, 2, 3, 4]))
    run_of(classifier, lower([1, 2], TIER_HOST))                # the prompt went to host memory; 3 and 4 never did
    run_of(classifier, Removed([1, 2, 3, 4], TIER_GPU))
    run_of(classifier, Removed([2], TIER_HOST))                 # the host tier discarded 2
    (run,) = run_of(classifier, gpu([1, 2, 3, 4]))
    assert [(c.kind, c.unstored) for c in run] == [(RELOAD, False), (RECOMPUTE, False), (RECOMPUTE, True), (RECOMPUTE, True)]
    # after an engine restart, what host memory held was written, then lost: not "never written"
    run_of(classifier, lower([1, 2, 3], TIER_HOST))
    classifier.mark_restart()
    (run,) = run_of(classifier, gpu([1, 2, 3, 4]))
    assert [(c.kind, c.unstored) for c in run] == [(RECOMPUTE, False), (RECOMPUTE, False), (RECOMPUTE, False), (RECOMPUTE, True)]


def test_removal_from_a_lower_tier_does_not_touch_gpu_residency(classifier):
    run_of(classifier, gpu([1]))
    run_of(classifier, lower([1], TIER_HOST))
    run_of(classifier, Removed([1], TIER_HOST))
    assert kinds(run_of(classifier, gpu([1]))) == [[REUSE]]


def test_chunk_this_replica_never_had_is_first_even_if_another_rank_has_it(classifier):
    # State is kept per rank (and per KV cache group): each rank has its own block pool.
    run_of(classifier, gpu([1, 2]), rank=0)
    assert kinds(run_of(classifier, gpu([1, 2]), rank=1)) == [[FIRST, FIRST]]
    assert kinds(run_of(classifier, gpu([1, 2]), rank=0)) == [[REUSE, REUSE]]


def test_state_is_kept_per_kv_cache_group(classifier):
    run_of(classifier, gpu([1], group=0))
    assert kinds(run_of(classifier, gpu([1], group=1))) == [[FIRST]]
    run_of(classifier, Removed([1], TIER_GPU, 1))
    assert kinds(run_of(classifier, gpu([1], group=0))) == [[REUSE]]      # group 0 still has it
    assert kinds(run_of(classifier, gpu([1], group=1))) == [[RECOMPUTE]]


def test_integer_and_bytes_forms_of_a_hash_are_the_same_chunk(classifier):
    full = bytes(range(100, 132))
    low64 = int.from_bytes(full[-8:], "big")
    (run,) = run_of(classifier, gpu([full]))
    assert run[0].raw == full[-8:]
    assert kinds(run_of(classifier, gpu([low64]))) == [[REUSE]]


def test_signed_sglang_hashes_are_canonicalised(classifier):
    (run,) = run_of(classifier, sgl([-1, -2]))
    assert [c.raw for c in run] == [b"\xff" * 8, b"\xff" * 7 + b"\xfe"]
    assert kinds(run_of(classifier, sgl([-3], parent=-2))) == [[FIRST]]
    assert run_of(classifier, sgl([-3], parent=-2))[0][0].depth == 2


# -- tenants -----------------------------------------------------------------------------------

def test_vllm_tenant_comes_from_the_salt_of_the_chains_first_block(classifier):
    (first,) = run_of(classifier, gpu([1, 2], salt=SALT_B))
    (later,) = run_of(classifier, gpu([3], parent=2))            # no salt on this event
    assert {c.tenant for c in first} == {"t-b"}
    assert later[0].tenant == "t-b"


def test_sglang_tenant_comes_from_the_salt_on_every_event(classifier):
    # Even when the start of the chain was never seen, the event's own salt names the tenant.
    (run,) = run_of(classifier, sgl([7, 8], parent=6, salt=SALT_B))
    assert {c.tenant for c in run} == {"t-b"}
    assert [c.depth for c in run] == [-1, -1]                   # -1 = start of chain not seen


def test_vllm_chain_whose_start_was_not_seen_has_no_tenant_and_is_not_emitted(classifier):
    assert run_of(classifier, gpu([7, 8], parent=6)) == []
    assert run_of(classifier, gpu([9], parent=8)) == []


def test_chunks_of_an_unmapped_salt_are_not_emitted(classifier):
    assert run_of(classifier, gpu([1, 2], salt="somebody-else")) == []
    assert run_of(classifier, gpu([3], parent=2)) == []          # the rest of that chain neither
    assert run_of(classifier, sgl([4], parent=3, salt="somebody-else")) == []
    # A mapped tenant in the same batch is unaffected.
    assert kinds(run_of(classifier, gpu([5], salt="somebody-else"), gpu([6]))) == [[FIRST]]


def test_unsalted_chunks_are_ignored_unless_an_unsalted_tenant_is_named(deployment_spec, keys_data, keyring, clock):
    assert run_of(Classifier(deployment_spec, lambda: keyring, clock=clock), gpu([1], salt=None)) == []
    ring = KeyRing(dict(keys_data, unsalted_tenant="t-b"))
    (run,) = run_of(Classifier(deployment_spec, lambda: ring, clock=clock), gpu([1], salt=None))
    assert run[0].tenant == "t-b"


def test_the_keyring_is_looked_up_on_every_event_so_a_rotation_is_picked_up(deployment_spec, keys_data, clock):
    rings = [KeyRing(dict(keys_data, salt_map={})), KeyRing(keys_data)]
    c = Classifier(deployment_spec, lambda: rings[0], clock=clock)
    assert run_of(c, gpu([1])) == []
    rings.pop(0)
    assert len(run_of(c, gpu([2]))) == 1


# -- counters ----------------------------------------------------------------------------------

def test_counters_count_computed_chunks_and_lower_tier_stores_and_reset_when_taken(classifier):
    run_of(classifier, gpu([1, 2, 3]))                            # 3 computed
    run_of(classifier, gpu([1, 2]))                               # reuse: not computed
    run_of(classifier, lower([1, 2], TIER_HOST), lower([3], TIER_STORAGE))
    run_of(classifier, Removed([1, 2], TIER_GPU))
    run_of(classifier, gpu([1]))                                  # reload: not computed
    run_of(classifier, Removed([2], TIER_HOST))
    run_of(classifier, gpu([2], parent=1))                        # recomputation: computed
    assert classifier.take_counters() == (4, 2, 1)
    assert classifier.take_counters() == (0, 0, 0)


def test_tier_counters_include_chunks_of_tenants_that_are_not_mapped(classifier):
    # Tier state is per replica, not per tenant.
    run_of(classifier, gpu([1, 2], salt="somebody-else"))
    assert classifier.take_counters() == (2, 0, 0)


# -- gaps --------------------------------------------------------------------------------------

def test_mark_gap_pauses_output_until_the_refill_window_has_passed(deployment_spec, keyring, clock):
    c = Classifier(deployment_spec, lambda: keyring, refill_window_s=600.0, clock=clock)
    assert not c.degraded
    assert len(run_of(c, gpu([1]))) == 1
    c.mark_gap()
    assert c.degraded
    assert run_of(c, gpu([2])) == []
    clock.t += 599.0
    assert c.degraded
    assert run_of(c, gpu([3])) == []
    clock.t += 1.0
    assert not c.degraded
    assert kinds(run_of(c, gpu([4]))) == [[FIRST]]


def test_all_blocks_cleared_ends_the_pause_at_once(classifier):
    classifier.mark_gap()
    assert run_of(classifier, gpu([1])) == []
    assert run_of(classifier, Cleared()) == []
    assert not classifier.degraded
    assert kinds(run_of(classifier, gpu([2]))) == [[FIRST]]


def test_after_a_gap_what_was_resident_is_no_longer_known(classifier):
    run_of(classifier, gpu([1, 2]))
    run_of(classifier, Removed([2], TIER_GPU))
    classifier.mark_gap()
    run_of(classifier, Cleared())                                 # resume without waiting
    # Neither "still resident" nor "removed" can be claimed for chunks seen before the gap.
    assert kinds(run_of(classifier, gpu([1, 2]))) == [[FIRST, FIRST]]


def test_residency_is_relearned_while_output_is_paused(classifier, clock):
    classifier.mark_gap()
    assert run_of(classifier, gpu([1, 2])) == []
    clock.t += 601.0
    assert kinds(run_of(classifier, gpu([1, 2, 3]))) == [[REUSE, REUSE, FIRST]]


def test_run_stored_before_all_blocks_cleared_in_the_same_batch_stays_suppressed(classifier):
    classifier.mark_gap()
    runs = run_of(classifier, gpu([1]), Cleared(), gpu([2]))
    # Chunk 1 was stored while the resident sets were unknown; only chunk 2 can be classified.
    assert [[c.raw for c in r] for r in runs] == [[H(2)]]


def test_store_after_all_blocks_cleared_is_a_recomputation(classifier):
    run_of(classifier, gpu([1, 2]))
    run_of(classifier, Cleared())
    assert kinds(run_of(classifier, gpu([1, 2]))) == [[RECOMPUTE, RECOMPUTE]]


def test_all_blocks_cleared_on_one_rank_leaves_the_other_ranks_alone(classifier):
    run_of(classifier, gpu([1]), rank=0)
    run_of(classifier, gpu([2]), rank=1)
    run_of(classifier, Cleared(), rank=1)
    assert kinds(run_of(classifier, gpu([1]), rank=0)) == [[REUSE]]      # rank 0 still holds chunk 1


# -- depth and bounds --------------------------------------------------------------------------

def test_descendants_of_a_chain_whose_start_was_not_seen_keep_depth_minus_one(classifier):
    (orphan,) = run_of(classifier, sgl([7, 8], parent=6))        # parent 6 was never seen
    assert [c.depth for c in orphan] == [-1, -1]
    (child,) = run_of(classifier, sgl([9, 10], parent=8))
    assert [c.depth for c in child] == [-1, -1]


def test_chunks_deeper_than_max_depth_are_not_emitted(keyring, clock):
    spec = DeploymentSpec(name="d", model_id="m", block_size=TPC, max_depth=2)
    c = Classifier(spec, lambda: keyring, clock=clock)
    (run,) = run_of(c, gpu([1, 2, 3, 4, 5]))
    assert [x.depth for x in run] in ([0, 1], [0, 1, 2])          # nothing beyond the limit
    assert run_of(c, gpu([6, 7], parent=5)) == []
    assert c.take_counters() == (7, 0, 0)                         # they still fill the tier


def test_tokens_are_cut_per_chunk_when_the_event_carries_them(classifier):
    (run,) = run_of(classifier, gpu([1, 2, 3], tokens=list(range(100, 112))))
    assert [c.tokens for c in run] == [[100, 101, 102, 103], [104, 105, 106, 107], [108, 109, 110, 111]]
    (plain,) = run_of(classifier, gpu([4], parent=3))
    assert plain[0].tokens is None


def test_removed_memory_is_bounded_and_forgets_the_oldest(deployment_spec, keyring, clock):
    c = Classifier(deployment_spec, lambda: keyring, removed_capacity=2, clock=clock)
    run_of(c, gpu([1]), gpu([2]), gpu([3]))
    run_of(c, Removed([1], TIER_GPU), Removed([2], TIER_GPU), Removed([3], TIER_GPU))
    assert kinds(run_of(c, gpu([1]), gpu([2]), gpu([3]))) == [[FIRST], [RECOMPUTE], [RECOMPUTE]]


def test_chain_memory_is_bounded_and_a_forgotten_parent_reads_as_an_unseen_start(deployment_spec, keyring, clock):
    c = Classifier(deployment_spec, lambda: keyring, meta_capacity=2, clock=clock)
    run_of(c, sgl([1]), sgl([2], parent=1), sgl([3], parent=2))  # chunk 1 is forgotten
    (run,) = run_of(c, sgl([21], parent=1))
    assert run[0].depth == -1
    (run,) = run_of(c, sgl([4], parent=3))
    assert run[0].depth == 3


def test_a_template_chunk_in_constant_use_is_not_forgotten_by_the_classifier(deployment_spec, keyring, clock):
    c = Classifier(deployment_spec, lambda: keyring, meta_capacity=6, clock=clock)
    run_of(c, gpu([1, 2]))                                        # the template: cached from now on
    for i in range(20):                                           # twenty sessions build on it
        runs = run_of(c, gpu([100 + i], parent=2))
        assert [(x.tenant, x.depth) for r in runs for x in r] == [("t-a", 2)], f"session {i}"


def test_integer_hash_with_hash_form_bytes_is_rejected(deployment_spec, keyring, clock):
    c = Classifier(deployment_spec, lambda: keyring, hash_form="bytes", clock=clock)
    with pytest.raises(ValueError):
        run_of(c, gpu([1]))
    full = bytes(range(32))
    (run,) = run_of(c, gpu([full]))
    assert run[0].raw == full                                     # the full hash is kept


# =============================================================================================
# Lineage
# =============================================================================================

def chunks(ts, hashes, parent=None, depth=0, tenant="t-a", kind=FIRST, session=None) -> list[Chunk]:
    """One run: consecutive chunks of one store event, as the classifier would emit them."""
    out, prev = [], (H(parent) if parent is not None else None)
    ks = kind if isinstance(kind, list) else [kind] * len(hashes)
    for i, h in enumerate(hashes):
        out.append(Chunk(ks[i], ts, H(h), prev, tenant, depth + i if depth >= 0 else -1, session))
        prev = H(h)
    return out


def fake_id(tenant: str, raw: bytes) -> bytes:
    """Stands in for the keyed prefix ID."""
    return hashlib.sha256(tenant.encode() + b"|" + raw).digest()[:16]


def ID(h: int, tenant: str = "t-a") -> bytes:
    return fake_id(tenant, H(h))


def take(lin: Lineage):
    templates, apps = lin.take(fake_id)
    return {t.id: t for t in templates}, {(a.tenant, a.root, a.turn): a for a in apps}


def exported_ids(templates: dict, apps: dict) -> set:
    out = set()
    for t in templates.values():
        out |= {t.id, t.parent, t.root}
    out |= {a.root for a in apps.values()}
    return out - {None}


def test_every_conversation_is_a_new_session():
    lin = Lineage(TPC, k_sessions=3)
    a = lin.observe_run(chunks(1000.0, [1, 2, 3]))
    b = lin.observe_run(chunks(1001.0, [11, 12, 13]))
    c = lin.observe_run(chunks(1001.0, [21], tenant="t-b"))
    assert len({a[0], b[0], c[0]}) == 3
    assert (a[1], b[1], c[1]) == (1, 1, 1)
    assert (a[2], b[2], c[2]) == (H(1), H(11), H(21))             # the application: the first chunk


def test_a_run_without_a_tenant_is_not_counted():
    lin = Lineage(TPC, k_sessions=3)
    assert lin.observe_run(chunks(1000.0, [1, 2], tenant=None)) is None
    lin.sweep(1100.0)
    assert lin.take(fake_id) == ([], [])


def test_a_run_that_extends_the_sessions_tail_is_a_continuation():
    lin = Lineage(TPC, k_sessions=3)
    key, turn, root = lin.observe_run(chunks(1000.0, [1, 2, 3]))
    again = lin.observe_run(chunks(1030.0, [4, 5], parent=3, depth=3))
    assert again == (key, 2, root)
    third = lin.observe_run(chunks(1090.0, [6], parent=5, depth=5))
    assert third == (key, 3, root)


def test_a_run_that_restores_the_sessions_tail_is_a_continuation():
    # The session's chunks were evicted, so its next turn computes them again and goes on.
    lin = Lineage(TPC, k_sessions=3)
    key, _, _ = lin.observe_run(chunks(1000.0, [1, 2, 3]))
    again = lin.observe_run(chunks(1100.0, [1, 2, 3, 4], kind=[RECOMPUTE] * 3 + [FIRST]))
    assert again[:2] == (key, 2)
    # Re-storing only the tail and going on is the same thing.
    third = lin.observe_run(chunks(1200.0, [4, 5], parent=3, depth=3, kind=[RECOMPUTE, FIRST]))
    assert third[:2] == (key, 3)
    templates, apps = take(lin)
    assert templates == {}                                        # all of it stayed private


def test_a_request_that_branches_off_a_shared_prefix_is_a_new_session():
    lin = Lineage(TPC, k_sessions=3)
    first = lin.observe_run(chunks(1000.0, [1, 2, 3, 4]))
    branch = lin.observe_run(chunks(1001.0, [21, 22], parent=2, depth=2))
    assert branch[0] != first[0]
    assert branch[1] == 1
    assert branch[2] == H(1)                                      # same application as the prefix
    # The first session can still go on from its own tail.
    assert lin.observe_run(chunks(1050.0, [5], parent=4, depth=4))[:2] == (first[0], 2)


def test_a_chunk_becomes_a_template_chunk_when_a_second_session_stores_it():
    lin = Lineage(TPC, k_sessions=2)
    lin.observe_run(chunks(1000.0, [1, 2, 3]))
    other = lin.observe_run(chunks(1100.0, [1, 2, 7], kind=[RECOMPUTE, RELOAD, FIRST]))
    assert other[1] == 1
    templates, apps = take(lin)
    assert set(templates) == {ID(1), ID(2)}
    assert templates[ID(1)].sessions == 2 and templates[ID(2)].sessions == 2
    assert (templates[ID(1)].depth, templates[ID(2)].depth) == (0, 1)
    assert (templates[ID(1)].parent, templates[ID(2)].parent) == (None, ID(1))
    assert templates[ID(1)].root == templates[ID(2)].root == ID(1)
    assert templates[ID(1)].tenant == "t-a"


def test_a_chunk_becomes_a_template_chunk_when_the_second_session_was_served_it_from_cache():
    # The second session's prefix [1, 2] was a cache hit, so there is no store event for it:
    # only its own chunks arrive, with chunk 2 as their parent.
    lin = Lineage(TPC, k_sessions=2)
    lin.observe_run(chunks(1000.0, [1, 2, 3]))
    lin.observe_run(chunks(1001.0, [8, 9], parent=2, depth=2))
    templates, apps = take(lin)
    assert set(templates) == {ID(1), ID(2)}
    assert all(t.sessions == 2 for t in templates.values())
    assert all(t.uses == 1 for t in templates.values())           # the second session's turn
    assert exported_ids(templates, apps) == {ID(1), ID(2)}


def test_template_counters_are_uses_losses_and_reloads_since_the_last_take():
    lin = Lineage(TPC, k_sessions=2)
    lin.observe_run(chunks(1000.0, [1, 2, 3]))
    lin.observe_run(chunks(1100.0, [1, 2, 7], kind=[RECOMPUTE, RELOAD, FIRST]))
    lin.observe_run(chunks(1200.0, [9], parent=2, depth=2))       # a third session, prefix cached
    templates, _ = take(lin)
    assert (templates[ID(1)].uses, templates[ID(1)].losses, templates[ID(1)].reloads) == (2, 1, 0)
    assert (templates[ID(2)].uses, templates[ID(2)].losses, templates[ID(2)].reloads) == (2, 0, 1)
    assert lin.take(fake_id) == ([], [])                          # deltas: nothing new
    lin.observe_run(chunks(1300.0, [10], parent=2, depth=2))
    templates, _ = take(lin)
    assert {(t.uses, t.losses, t.reloads) for t in templates.values()} == {(1, 0, 0)}
    assert all(t.sessions >= 2 for t in templates.values())       # cumulative


def test_an_explicit_session_id_wins_over_lineage():
    lin = Lineage(TPC, k_sessions=3)
    inferred = lin.observe_run(chunks(1000.0, [1, 2, 3]))
    # This run extends the first session's tail, but the event names another session.
    named = lin.observe_run(chunks(1030.0, [4, 5], parent=3, depth=3, session="chat-7"))
    assert named[0] != inferred[0]
    assert named[1] == 1
    # Unrelated chunks under the same session ID belong to that session.
    again = lin.observe_run(chunks(1090.0, [50, 51], session="chat-7"))
    assert again[:2] == (named[0], 2)
    other = lin.observe_run(chunks(1090.0, [60], session="chat-8"))
    assert other[0] not in (named[0], inferred[0])


def test_explicit_session_ids_keep_two_sessions_apart_that_lineage_would_merge():
    lin = Lineage(TPC, k_sessions=3)
    a = lin.observe_run(chunks(1000.0, [1, 2], session="a"))
    b = lin.observe_run(chunks(1000.1, [3], parent=2, depth=2, session="b"))   # within the chunked-prefill window
    assert a[0] != b[0]


def test_chunked_prefill_is_one_request():
    turns = []
    lin = Lineage(TPC, k_sessions=3, on_turn=turns.append)
    a = lin.observe_run(chunks(1000.000, [1, 2]))
    b = lin.observe_run(chunks(1000.005, [3, 4], parent=2, depth=2))
    assert b == a and a[1] == 1
    lin.sweep(1010.0)
    _, apps = take(lin)
    assert apps[("t-a", None, 1)].turn_ends == 1
    assert apps[("t-a", None, 1)].returned == vec()
    assert [t.chain for t in turns] == [[H(1), H(2), H(3), H(4)]]
    assert lin.turns_seen == 1


def test_chunked_prefill_is_linked_even_when_the_first_run_ended_on_shared_chunks():
    lin = Lineage(TPC, k_sessions=3)
    old = lin.observe_run(chunks(1000.0, [1, 2, 3, 4, 5, 6]))
    # A new request computes the shared start again, then its own chunks a few milliseconds later.
    new = lin.observe_run(chunks(1100.000, [1, 2], kind=RECOMPUTE))
    more = lin.observe_run(chunks(1100.004, [31, 32], parent=2, depth=2))
    assert new[0] != old[0]
    assert more[:2] == (new[0], 1)
    # Half a second later the same parent is another request: a branch off the shared prefix.
    late = lin.observe_run(chunks(1100.5, [41, 42], parent=2, depth=2))
    assert late[0] not in (old[0], new[0])


GAPS = [(6.0, 0), (14.9, 0), (15.0, 1), (29.9, 1), (30.0, 2), (59.0, 2), (60.0, 3), (130.0, 4), (300.0, 5),
        (500.0, 6), (1000.0, 7), (1920.0, 8), (3000.0, 8)]


@pytest.mark.parametrize("gap, bucket", GAPS)
def test_a_return_is_recorded_in_the_bucket_of_its_idle_age(gap, bucket):
    lin = Lineage(TPC, k_sessions=3)
    lin.observe_run(chunks(1000.0, [1, 2]))
    assert lin.observe_run(chunks(1000.0 + gap, [3], parent=2, depth=2))[1] == 2
    _, apps = take(lin)
    first = apps[("t-a", None, 1)]
    assert first.returned == vec((bucket, 1))
    assert first.at_risk == vec(*[(b, 1) for b in range(bucket + 1)])   # it reached every bucket up to there
    assert first.turn_ends == 1


def test_runs_closer_together_than_the_turn_gap_are_one_turn():
    lin = Lineage(TPC, k_sessions=3, turn_gap_s=2.0)
    lin.observe_run(chunks(1000.0, [1, 2]))
    assert lin.observe_run(chunks(1001.9, [3], parent=2, depth=2))[1] == 1
    assert lin.observe_run(chunks(1004.0, [4], parent=3, depth=3))[1] == 2


def test_a_return_is_recorded_for_the_turn_class_the_session_was_idle_in():
    lin = Lineage(TPC, k_sessions=3)
    lin.observe_run(chunks(1000.0, [1, 2]))
    lin.observe_run(chunks(1040.0, [3], parent=2, depth=2))          # after turn 1: 40 s, bucket 2
    lin.observe_run(chunks(1540.0, [4], parent=3, depth=3))          # after turn 2: 500 s, bucket 6
    _, apps = take(lin)
    assert apps[("t-a", None, 1)].returned == vec((2, 1))
    assert apps[("t-a", None, 2)].returned == vec((6, 1))
    assert apps[("t-a", None, 2)].at_risk == vec(*[(b, 1) for b in range(7)])
    assert apps[("t-a", None, 3)].returned == vec()
    assert [apps[("t-a", None, t)].turn_ends for t in (1, 2, 3)] == [1, 1, 0]   # turn 3 is still open
    assert [apps[("t-a", None, t)].tok_first for t in (1, 2, 3)] == [2 * TPC, TPC, TPC]


def test_turn_counts_of_eight_and_more_share_a_class():
    lin = Lineage(TPC, k_sessions=3)
    lin.observe_run(chunks(1000.0, [1]))
    for turn in range(2, 11):
        got = lin.observe_run(chunks(1000.0 + 20.0 * turn, [turn], parent=turn - 1, depth=turn - 1))
        assert got[1] == turn                                        # the session's real turn number
    lin.sweep(2000.0)
    _, apps = take(lin)
    assert sorted(turn for (_t, _r, turn) in apps) == [1, 2, 3, 4, 5, 6, 7, 8]
    assert apps[("t-a", None, 8)].turn_ends == 3                    # turns 8, 9 and 10
    assert sum(apps[("t-a", None, 8)].returned) == 2                # returns after turns 8 and 9


def test_at_risk_counts_grow_as_an_idle_session_ages():
    lin = Lineage(TPC, k_sessions=3)
    lin.observe_run(chunks(1000.0, [1, 2]))
    assert lin.take(fake_id) == ([], [AppDelta("t-a", None, 1, tok_first=2 * TPC, at_risk=vec(), returned=vec())])

    seen = vec()
    for now, expect in [(1010.0, vec((0, 1))),                       # idle 10 s: reached bucket 0
                        (1025.0, vec((1, 1))),                       # idle 25 s: bucket 1
                        (1100.0, vec((2, 1), (3, 1))),               # idle 100 s: buckets 2 and 3
                        (3000.0, vec((4, 1), (5, 1), (6, 1), (7, 1), (8, 1)))]:
        lin.sweep(now)
        _, apps = take(lin)
        assert apps[("t-a", None, 1)].at_risk == expect, now
        assert apps[("t-a", None, 1)].returned == vec()
        seen = [x + y for x, y in zip(seen, expect)]
    assert seen == [1] * NB                                          # each bucket counted exactly once


def test_sweep_closes_a_turn_once_it_has_been_idle_for_the_turn_gap():
    lin = Lineage(TPC, k_sessions=3, turn_gap_s=2.0)
    lin.observe_run(chunks(1000.0, [1, 2]))
    lin.sweep(1002.0)
    assert lin.turns_seen == 0
    lin.sweep(1002.5)
    assert lin.turns_seen == 1
    lin.sweep(1100.0)
    assert lin.turns_seen == 1                                       # closed once


def test_at_risk_counted_by_sweep_is_not_counted_again_when_the_session_returns():
    lin = Lineage(TPC, k_sessions=3)
    lin.observe_run(chunks(1000.0, [1, 2]))
    lin.sweep(1020.0)                                                # buckets 0 and 1
    lin.observe_run(chunks(1040.0, [3], parent=2, depth=2))          # returns in bucket 2
    _, apps = take(lin)
    assert apps[("t-a", None, 1)].at_risk == vec((0, 1), (1, 1), (2, 1))
    assert apps[("t-a", None, 1)].returned == vec((2, 1))


def test_a_session_idle_past_the_last_bucket_is_forgotten():
    lin = Lineage(TPC, k_sessions=3)
    first = lin.observe_run(chunks(1000.0, [1, 2]))
    lin.sweep(1000.0 + IDLE_FORGET_S + 1.0)
    _, apps = take(lin)
    assert apps[("t-a", None, 1)].at_risk == [1] * NB
    lin.sweep(1000.0 + IDLE_FORGET_S + 100.0)
    assert lin.take(fake_id) == ([], [])                             # nothing more to learn
    # If it does come back it is a new session: the old one is gone.
    back = lin.observe_run(chunks(1000.0 + IDLE_FORGET_S + 200.0, [3], parent=2, depth=2))
    assert back[0] != first[0] and back[1] == 1


def test_private_tokens_are_counted_by_how_each_chunk_was_obtained():
    lin = Lineage(TPC, k_sessions=3)
    lin.observe_run(chunks(1000.0, [1, 2, 3, 4]))
    lin.observe_run(chunks(1100.0, [1, 2, 3, 4, 5], kind=[REUSE, RELOAD, RECOMPUTE, RECOMPUTE, FIRST]))
    _, apps = take(lin)
    t1, t2 = apps[("t-a", None, 1)], apps[("t-a", None, 2)]
    assert (t1.tok_first, t1.tok_reused, t1.tok_reloaded, t1.tok_recomputed) == (4 * TPC, 0, 0, 0)
    assert (t2.tok_first, t2.tok_reused, t2.tok_reloaded, t2.tok_recomputed) == (TPC, TPC, TPC, 2 * TPC)


def test_take_returns_deltas():
    lin = Lineage(TPC, k_sessions=3)
    lin.observe_run(chunks(1000.0, [1, 2]))
    lin.sweep(1010.0)
    _, apps = take(lin)
    assert apps[("t-a", None, 1)].tok_first == 2 * TPC
    assert lin.take(fake_id) == ([], [])


# -- the privacy rule --------------------------------------------------------------------------

def test_nothing_is_exported_by_id_until_k_sessions_have_used_the_chunk():
    k = 3
    lin = Lineage(TPC, k_sessions=k)
    lin.observe_run(chunks(1000.0, [1, 2, 101]))                     # session 1 computes the template
    lin.observe_run(chunks(1010.0, [102], parent=2, depth=2))        # session 2: template from cache
    lin.sweep(1100.0)
    templates, apps = take(lin)
    assert templates == {}
    assert exported_ids(templates, apps) == set()                    # two sessions: nothing named
    assert set(apps) == {("t-a", None, 1)}

    lin.observe_run(chunks(1200.0, [103], parent=2, depth=2))        # session 3: the bar is met
    lin.sweep(1300.0)
    templates, apps = take(lin)
    assert set(templates) == {ID(1), ID(2)}
    assert all(t.sessions == k for t in templates.values())
    assert exported_ids(templates, apps) == {ID(1), ID(2)}
    assert ("t-a", ID(2), 1) in apps                                 # the application can be named now: by the
    assert ("t-a", ID(1), 1) not in apps                             # deepest chunk the k sessions share
    private = {ID(h) for h in (101, 102, 103)}
    assert not private & exported_ids(templates, apps)


def test_a_chunk_shared_by_fewer_than_k_sessions_is_never_named_even_below_a_template():
    lin = Lineage(TPC, k_sessions=3)
    lin.observe_run(chunks(1000.0, [1, 2, 50, 101]))
    lin.observe_run(chunks(1010.0, [102], parent=50, depth=3))       # chunk 50: two sessions
    lin.observe_run(chunks(1020.0, [103], parent=2, depth=2))        # chunks 1, 2: three sessions
    lin.observe_run(chunks(1030.0, [104], parent=2, depth=2))
    lin.sweep(1100.0)
    templates, apps = take(lin)
    assert set(templates) == {ID(1), ID(2)}
    assert ID(50) not in exported_ids(templates, apps)


def test_the_same_session_using_a_chunk_many_times_does_not_make_it_a_template():
    lin = Lineage(TPC, k_sessions=2)
    key, _, _ = lin.observe_run(chunks(1000.0, [1, 2]))
    # Turn 2 computes its evicted chunks again; turns 3 to 6 each add one chunk.
    assert lin.observe_run(chunks(1050.0, [1, 2, 3], kind=[RECOMPUTE, RECOMPUTE, FIRST]))[:2] == (key, 2)
    for turn in range(3, 7):
        got = lin.observe_run(chunks(1000.0 + 50.0 * (turn - 1), [turn + 1], parent=turn, depth=turn))
        assert got[:2] == (key, turn)
    lin.sweep(2000.0)
    templates, apps = take(lin)
    assert templates == {}
    assert exported_ids(templates, apps) == set()


def test_applications_below_the_bar_are_pooled_under_no_root():
    lin = Lineage(TPC, k_sessions=3)
    lin.observe_run(chunks(1000.0, [1, 2, 3]))                       # application with root 1
    lin.observe_run(chunks(1001.0, [11, 12]))                        # application with root 11
    lin.observe_run(chunks(1002.0, [21], tenant="t-b"))              # another tenant
    lin.sweep(1100.0)
    templates, apps = take(lin)
    assert templates == {}
    assert set(apps) == {("t-a", None, 1), ("t-b", None, 1)}         # pooled per tenant, never across
    pooled = apps[("t-a", None, 1)]
    assert pooled.turn_ends == 2
    assert pooled.tok_first == 5 * TPC
    assert pooled.at_risk == vec((0, 2), (1, 2), (2, 2), (3, 2))     # both idle about 100 s
    assert apps[("t-b", None, 1)].tok_first == TPC


def test_an_application_above_the_bar_is_reported_under_its_root_and_the_rest_stays_pooled():
    lin = Lineage(TPC, k_sessions=2)
    lin.observe_run(chunks(1000.0, [1, 2, 101]))
    lin.observe_run(chunks(1001.0, [102], parent=2, depth=2))        # chunks 1 and 2 now have two sessions
    lin.observe_run(chunks(1002.0, [11, 12]))                        # root 11 has one
    lin.observe_run(chunks(1003.0, [21, 22]))                        # root 21 has one
    lin.sweep(1100.0)
    _, apps = take(lin)
    assert set(apps) == {("t-a", ID(2), 1), ("t-a", None, 1)}
    assert apps[("t-a", ID(2), 1)].turn_ends == 2
    assert apps[("t-a", None, 1)].turn_ends == 2
    assert apps[("t-a", None, 1)].tok_first == 4 * TPC


def test_exportable_names_a_chunk_only_at_k_sessions():
    lin = Lineage(TPC, k_sessions=2)
    lin.observe_run(chunks(1000.0, [1, 2, 3]))
    assert lin.exportable("t-a", H(1), fake_id) is None
    lin.observe_run(chunks(1001.0, [9], parent=2, depth=2))
    assert lin.exportable("t-a", H(1), fake_id) == ID(1)
    assert lin.exportable("t-a", H(3), fake_id) is None              # private
    assert lin.exportable("t-a", H(999), fake_id) is None            # unknown
    assert lin.exportable("t-a", None, fake_id) is None


def test_k_sessions_is_never_less_than_two():
    lin = Lineage(TPC, k_sessions=1)
    lin.observe_run(chunks(1000.0, [1, 2]))
    lin.sweep(1100.0)
    templates, apps = take(lin)
    assert templates == {} and exported_ids(templates, apps) == set()


# -- capture records ---------------------------------------------------------------------------

def test_on_turn_gets_the_full_chain_from_the_prompts_first_chunk():
    turns = []
    lin = Lineage(TPC, k_sessions=3, on_turn=turns.append)
    one = lin.observe_run(chunks(1000.0, [1, 2, 3]))
    two = lin.observe_run(chunks(1001.0, [8, 9], parent=2, depth=2))  # prefix [1, 2] came from cache
    lin.sweep(1010.0)
    assert [(t.ts, t.tenant, t.session, t.turn) for t in turns] == [(1000.0, "t-a", one[0], 1), (1001.0, "t-a", two[0], 1)]
    assert turns[0].chain == [H(1), H(2), H(3)]
    assert turns[1].chain == [H(1), H(2), H(8), H(9)]                 # including the chunks it did not store


def test_on_turn_is_called_once_per_turn_also_when_a_return_closes_it():
    turns = []
    lin = Lineage(TPC, k_sessions=3, on_turn=turns.append)
    lin.observe_run(chunks(1000.0, [1, 2]))
    lin.observe_run(chunks(1050.0, [3], parent=2, depth=2))           # closes turn 1, opens turn 2
    assert [(t.ts, t.turn, t.chain) for t in turns] == [(1000.0, 1, [H(1), H(2)])]
    lin.sweep(1100.0)
    lin.sweep(1200.0)
    assert [(t.ts, t.turn, t.chain) for t in turns] == [(1000.0, 1, [H(1), H(2)]), (1050.0, 2, [H(1), H(2), H(3)])]


def test_on_turn_is_not_called_when_the_start_of_the_chain_is_unknown():
    turns = []
    lin = Lineage(TPC, k_sessions=3, on_turn=turns.append)
    lin.observe_run(chunks(1000.0, [5, 6], parent=4, depth=-1))       # start of chain not seen
    lin.sweep(1010.0)
    assert turns == []
    _, apps = take(lin)
    assert apps[("t-a", None, 1)].turn_ends == 1                      # the turn itself still counts


# -- bounds ------------------------------------------------------------------------------------

def test_chunk_memory_is_bounded():
    lin = Lineage(TPC, k_sessions=2, max_chunks=2)
    lin.observe_run(chunks(1000.0, [1, 2, 3]))                        # chunk 1 is forgotten
    branch = lin.observe_run(chunks(1001.0, [21], parent=1, depth=1))
    assert branch[2] is None                                          # its application is unknown now
    assert lin.exportable("t-a", H(1), fake_id) is None


def test_session_memory_is_bounded():
    lin = Lineage(TPC, k_sessions=2, max_sessions=1)
    first = lin.observe_run(chunks(1000.0, [1, 2]))
    lin.observe_run(chunks(1001.0, [11, 12]))                         # pushes the first session out
    back = lin.observe_run(chunks(1050.0, [3], parent=2, depth=2))
    assert back[0] != first[0] and back[1] == 1


# -- sessions and applications in harder cases -------------------------------------------------

def test_the_same_explicit_session_id_in_two_tenants_is_two_sessions():
    lin = Lineage(TPC, k_sessions=3)
    a = lin.observe_run(chunks(1000.0, [1, 2], tenant="t-a", session="session-1"))
    b = lin.observe_run(chunks(1000.5, [51, 52, 53], tenant="t-b", session="session-1"))
    assert a[0] != b[0]
    lin.sweep(1100.0)
    _, apps = take(lin)
    assert apps[("t-a", None, 1)].tok_first == 2 * TPC
    assert apps[("t-b", None, 1)].tok_first == 3 * TPC


def test_a_template_chunk_in_constant_use_is_not_forgotten_by_lineage():
    lin = Lineage(TPC, k_sessions=2, max_chunks=6)
    lin.observe_run(chunks(1000.0, [1, 2, 100]))                      # the template [1, 2], then cached
    for i in range(1, 20):                                            # nineteen more sessions use it
        who = lin.observe_run(chunks(1000.0 + 10.0 * i, [100 + i], parent=2, depth=2))
        assert who[2] == H(1), f"session {i}"                         # still the same application
    assert lin.exportable("t-a", H(1), fake_id) == ID(1)


def test_a_long_running_turn_does_not_keep_idle_turns_behind_it_open():
    turns = []
    lin = Lineage(TPC, k_sessions=3, on_turn=turns.append)
    lin.observe_run(chunks(1000.0, [1]))                              # a long generation starts ...
    lin.observe_run(chunks(1001.0, [50, 51]))                         # ... and a short request after it
    for i in range(1, 30):                                            # the long one stores a block every second
        lin.observe_run(chunks(1000.0 + i, [1 + i], parent=i, depth=i))
    lin.sweep(1030.0)
    # The short request has been idle for 29 s: its turn is over.
    assert [t.chain for t in turns] == [[H(50), H(51)]]
    _, apps = take(lin)
    assert apps[("t-a", None, 1)].turn_ends == 1
    assert apps[("t-a", None, 1)].at_risk == vec((0, 1), (1, 1))


def test_one_conversation_resumed_after_long_breaks_is_not_k_sessions():
    lin = Lineage(TPC, k_sessions=3)
    lin.observe_run(chunks(1000.0, [1, 2, 3]))
    now, tail = 1000.0, 3
    for _ in range(4):                                               # the same conversation, hours apart
        now += IDLE_FORGET_S + 1000.0
        lin.sweep(now - 1.0)
        lin.observe_run(chunks(now, [tail + 1], parent=tail, depth=tail))
        tail += 1
    lin.sweep(now + 100.0)
    templates, apps = take(lin)
    assert templates == {}
    assert exported_ids(templates, apps) == set()


def test_applications_that_share_only_their_first_chunk_are_told_apart():
    lin = Lineage(TPC, k_sessions=2)
    # Application X: chunks 1, 10, 11 shared. Application Y: chunks 1, 20, 21 shared.
    lin.observe_run(chunks(1000.0, [1, 10, 11, 101]))
    lin.observe_run(chunks(1001.0, [102], parent=11, depth=3))
    lin.observe_run(chunks(1002.0, [20, 21, 201], parent=1, depth=1))
    lin.observe_run(chunks(1003.0, [202], parent=21, depth=3))
    lin.sweep(1100.0)
    _, apps = take(lin)
    assert {root for (_tenant, root, _turn) in apps} == {ID(11), ID(21)}


# =============================================================================================
# Collector service
# =============================================================================================

_enc = msgspec.msgpack.Encoder()


def v_stored(hashes, parent=None, salt=None, tokens=None, **extra) -> dict:
    """A vLLM BlockStored. ``salt`` goes where vLLM puts it: the first block's extra keys."""
    ev = {"type": "BlockStored", "block_hashes": hashes, "parent_block_hash": parent,
          "token_ids": tokens if tokens is not None else [0] * (TPC * len(hashes)), "block_size": TPC,
          "lora_id": None, "medium": "GPU", "lora_name": None}
    if salt is not None:
        ev["extra_keys"] = [[salt]] + [None] * (len(hashes) - 1)
    ev.update(extra)
    return ev


def s_stored(hashes, parent=None, salt=None, medium="GPU", **extra) -> dict:
    ev = {"type": "BlockStored", "block_hashes": hashes, "parent_block_hash": parent,
          "token_ids": [0] * (TPC * len(hashes)), "block_size": TPC, "medium": medium, "cache_salt": salt}
    ev.update(extra)
    return ev


def removed(hashes, medium="GPU") -> dict:
    return {"type": "BlockRemoved", "block_hashes": hashes, "medium": medium}


def payload(ts, *evs, rank=0) -> bytes:
    return _enc.encode([ts, list(evs), rank])


class FakeForwarder:
    """Records what the collector posts. ``fail_next`` makes that many sends fail first."""

    def __init__(self):
        self.sent: list[bytes] = []
        self.attempts = 0
        self.fail_next = 0
        self.down = False

    def send(self, body: bytes) -> bool:
        self.attempts += 1
        if self.down:
            return False
        if self.fail_next > 0:
            self.fail_next -= 1
            return False
        self.sent.append(body)
        return True

    def batches(self) -> list[RecordBatch]:
        return [batch_decoder.decode(b) for b in self.sent]


@pytest.fixture
def make_collector(keys_file):
    made = []

    def make(spec, clock=None, forwarder=None, **cfg):
        clock = clock or Clock(1000.0)
        forwarder = forwarder or FakeForwarder()
        cfg.setdefault("replay_base_port", None)
        cfg.setdefault("k_sessions", 2)
        cfg.setdefault("turn_gap_s", 2.0)
        config = CollectorConfig(deployment=spec, replica="pod-0", analyzer_url="http://127.0.0.1:9",
                                 keys_path=keys_file, **cfg)
        c = Collector(config, forwarder=forwarder, clock=clock)
        made.append(c)
        return c, forwarder, clock

    yield make
    for c in made:
        if c._capture is not None and not c._capture.closed:
            c._capture.close()


def flush_one(c, fwd) -> RecordBatch:
    before = len(fwd.sent)
    c.flush()
    assert len(fwd.sent) == before + 1
    return batch_decoder.decode(fwd.sent[-1])


def by_key(apps) -> dict:
    return {(a.tenant, a.root, a.turn): a for a in apps}


# Distinctive 64-bit hashes, so that finding their bytes in an output would mean a leak.
T1, T2 = 0xA1A1A1A1A1A10001, 0xA1A1A1A1A1A10002            # template of tenant A's application
A3, A4, A5 = 0xA1A1A1A1A1A1AA03, 0xA1A1A1A1A1A1AA04, 0xA1A1A1A1A1A1AA05   # conversation 1
B3, B4 = 0xA1A1A1A1A1A1BB03, 0xA1A1A1A1A1A1BB04            # conversation 2
C1, C2 = 0xC3C3C3C3C3C30001, 0xC3C3C3C3C3C30002            # tenant B
U1 = 0xD4D4D4D4D4D40001                                     # a tenant that is not mapped


def vllm_stream():
    """(seq, payload) of a small vLLM stream; see test_vllm_stream_end_to_end for the story."""
    return [
        (0, payload(1000.0, v_stored([T1, T2, A3, A4], salt=SALT_A))),
        (1, payload(1001.0, v_stored([B3, B4], parent=T2))),
        (2, payload(1040.0, v_stored([A5], parent=A4))),
        (3, payload(1041.0, v_stored([C1, C2], salt=SALT_B), v_stored([U1], salt="somebody-else"))),
    ]


def test_vllm_stream_end_to_end(make_collector, deployment_spec, tenant_keys):
    c, fwd, clock = make_collector(deployment_spec)
    fp = deployment_spec.fingerprint()
    pid = lambda tenant, h: prefix_id(tenant_keys[tenant], fp, H(h))     # noqa: E731
    # Conversation 1 computes the template [T1, T2] and its own chunks. Conversation 2 gets the
    # template from cache and stores only its own chunks. Conversation 1 comes back after 40 s.
    # Tenant B and an unmapped tenant each store something.
    for seq, body in vllm_stream():
        c.handle(0, seq, body)
    clock.t = 1100.0
    batch = flush_one(c, fwd)

    assert (batch.deployment, batch.replica, batch.engine) == ("llama-test", "pod-0", "vllm")
    assert batch.key_versions == {"t-a": 2, "t-b": 1}
    assert batch.tier.start_ts == 1000.0 and batch.tier.end_ts == 1100.0
    assert batch.tier.gpu_computed_chunks == 10                      # every chunk, mapped tenant or not
    assert batch.tier.host_stored_chunks == 0 and batch.tier.storage_stored_chunks == 0
    assert batch.tier.events_dropped == 0
    assert batch.shape == []

    templates = {t.id: t for t in batch.templates}
    assert set(templates) == {pid("t-a", T1), pid("t-a", T2)}
    root, second = templates[pid("t-a", T1)], templates[pid("t-a", T2)]
    assert (root.tenant, root.depth, root.parent, root.root, root.sessions) == ("t-a", 0, None, pid("t-a", T1), 2)
    assert (second.depth, second.parent, second.root, second.sessions) == (1, pid("t-a", T1), pid("t-a", T1), 2)
    assert root.uses == second.uses == 2          # conversation 2's turn, and conversation 1's second turn
    assert root.losses == second.losses == root.reloads == second.reloads == 0

    apps = by_key(batch.apps)                                        # named by the deepest shared chunk, T2
    assert set(apps) == {("t-a", pid("t-a", T2), 1), ("t-a", pid("t-a", T2), 2), ("t-b", None, 1)}
    first = apps[("t-a", pid("t-a", T2), 1)]
    assert first.turn_ends == 2
    assert first.returned == vec((2, 1))                             # 40 s: the 30 to 60 s bucket
    assert first.at_risk == vec((0, 2), (1, 2), (2, 2), (3, 1))      # conversation 2 has been idle 99 s
    assert first.tok_first == 6 * TPC
    second_turn = apps[("t-a", pid("t-a", T2), 2)]
    assert (second_turn.turn_ends, second_turn.tok_first) == (1, TPC)
    assert second_turn.at_risk == vec((0, 1), (1, 1), (2, 1), (3, 1))  # idle 60 s
    assert second_turn.returned == vec()
    other = apps[("t-b", None, 1)]                                   # one session: pooled, not named
    assert (other.turn_ends, other.tok_first) == (1, 2 * TPC)
    assert first.tok_reused == first.tok_reloaded == first.tok_recomputed == 0


def test_what_leaves_the_pod_holds_no_salts_raw_hashes_or_session_ids(make_collector, deployment_spec):
    c, fwd, clock = make_collector(deployment_spec)
    c.handle(0, 0, payload(1000.0, v_stored([T1, T2, A3, A4], salt=SALT_A, session_id="chat-session-0001")))
    c.handle(0, 1, payload(1001.0, v_stored([B3, B4], parent=T2, session_id="chat-session-0002")))
    clock.t = 1100.0
    c.flush()
    (body,) = fwd.sent
    for secret in (SALT_A.encode(), b"chat-session-0001", b"chat-session-0002", *(H(h) for h in (T1, T2, A3, A4, B3, B4))):
        assert secret not in body
    batch = batch_decoder.decode(body)
    assert len(batch.templates) == 2 and all(len(t.id) == 16 for t in batch.templates)


def test_sglang_stream_end_to_end(make_collector, sglang_spec, tenant_keys):
    c, fwd, clock = make_collector(sglang_spec)
    fp = sglang_spec.fingerprint()
    pid = lambda h: prefix_id(tenant_keys["t-a"], fp, H(h))             # noqa: E731
    # SGLang: signed hashes, the salt on every event, host and storage tiers on the same stream,
    # and no event at all when a request hits the cache.
    c.handle(0, 0, payload(1000.0, s_stored([-101, -102, -103], salt=SALT_A)))
    c.handle(0, 1, payload(1000.5, s_stored([-103], medium="CPU_PINNED")))        # copied to host memory
    c.handle(0, 2, payload(1001.0, removed([-103], "GPU")))                        # evicted from the GPU
    c.handle(0, 3, payload(1025.0, s_stored([-103, -104], parent=-102, salt=SALT_A)))   # the session returns
    c.handle(0, 4, payload(1031.0, s_stored([-201, -202], parent=-102, salt=SALT_A)))   # a second session
    c.handle(0, 5, payload(1032.0, s_stored([-104], medium="DISK"), s_stored([-104], medium="EXTERNAL")))
    c.handle(0, 6, payload(1033.0, s_stored([-301], salt=None), s_stored([-302], salt="somebody-else")))
    clock.t = 1100.0
    batch = flush_one(c, fwd)

    assert (batch.deployment, batch.engine) == ("llama-test-sgl", "sglang")
    assert (batch.tier.gpu_computed_chunks, batch.tier.host_stored_chunks, batch.tier.storage_stored_chunks) == (8, 1, 2)
    templates = {t.id: t for t in batch.templates}
    assert set(templates) == {pid(-101), pid(-102)}
    assert {t.sessions for t in batch.templates} == {2}
    assert {t.uses for t in batch.templates} == {1}

    apps = by_key(batch.apps)
    # Named by the deepest chunk both sessions share, -102. Unsalted and unmapped stores are dropped.
    assert set(apps) == {("t-a", pid(-102), 1), ("t-a", pid(-102), 2)}
    first, second = apps[("t-a", pid(-102), 1)], apps[("t-a", pid(-102), 2)]
    assert first.returned == vec((1, 1))                                 # back after 25 s: the 15 to 30 s bucket
    assert first.turn_ends == 2
    assert first.tok_first == 5 * TPC
    assert (second.tok_reloaded, second.tok_first, second.tok_recomputed) == (TPC, TPC, 0)   # -103 came from host memory


def test_the_same_hashes_give_different_prefix_ids_per_tenant_and_per_deployment(
        make_collector, deployment_spec, sglang_spec, tenant_keys):
    ids = []
    for spec, stored in ((deployment_spec, v_stored), (sglang_spec, s_stored)):
        c, fwd, clock = make_collector(spec)
        c.handle(0, 0, payload(1000.0, stored([1, 2], salt=SALT_A), stored([1, 3], salt=SALT_A)))
        c.handle(0, 1, payload(1000.0, stored([11, 12], salt=SALT_B), stored([11, 13], salt=SALT_B)))
        clock.t = 1100.0
        batch = flush_one(c, fwd)
        assert len(batch.templates) == 2
        ids += [t.id for t in batch.templates]
        assert {t.id for t in batch.templates} == {prefix_id(tenant_keys["t-a"], spec.fingerprint(), H(1)),
                                                   prefix_id(tenant_keys["t-b"], spec.fingerprint(), H(11))}
    assert len(set(ids)) == 4


def test_flush_reports_the_window_and_starts_a_new_one(make_collector, deployment_spec):
    c, fwd, clock = make_collector(deployment_spec)
    c.handle(0, 0, payload(1000.0, v_stored([1, 2], salt=SALT_A)))
    clock.t = 1005.0
    first = flush_one(c, fwd)
    clock.t = 1010.0
    second = flush_one(c, fwd)
    assert (first.tier.start_ts, first.tier.end_ts) == (1000.0, 1005.0)
    assert (second.tier.start_ts, second.tier.end_ts) == (1005.0, 1010.0)
    assert first.tier.gpu_computed_chunks == 2 and second.tier.gpu_computed_chunks == 0
    assert second.templates == [] and [a.tok_first for a in second.apps] == []


def test_a_rotated_tenant_key_is_picked_up_from_the_key_file(make_collector, deployment_spec, keys_file, keys_data):
    c, fwd, clock = make_collector(deployment_spec)
    c.handle(0, 0, payload(1000.0, v_stored([1, 2], salt=SALT_A), v_stored([1, 3], salt=SALT_A)))
    clock.t = 1010.0
    before = flush_one(c, fwd)
    assert before.key_versions == {"t-a": 2, "t-b": 1}
    old_id = prefix_id(b"A" * 32, deployment_spec.fingerprint(), H(1))
    assert [t.id for t in before.templates] == [old_id]

    # The secret is rotated: t-a gets key version 3 and the old key becomes "previous".
    rotated = json.loads(json.dumps(keys_data))
    new_key = b"N" * 32
    rotated["tenants"]["t-a"] = {"current": {"version": 3, "key": base64.b64encode(new_key).decode()},
                                 "previous": rotated["tenants"]["t-a"]["current"]}
    with open(keys_file, "w") as f:
        json.dump(rotated, f)
    os.utime(keys_file, (2_000_000_000, 2_000_000_000))               # make sure the change is visible
    clock.t = 1100.0                                                   # the file is looked at every 30 s
    c.handle(0, 1, payload(1100.0, v_stored([1, 4], salt=SALT_A)))     # the template is used again
    clock.t = 1110.0
    after = flush_one(c, fwd)
    assert after.key_versions == {"t-a": 3, "t-b": 1}
    assert [t.id for t in after.templates] == [prefix_id(new_key, deployment_spec.fingerprint(), H(1))]
    assert after.templates[0].id != old_id


# -- the capture file --------------------------------------------------------------------------

def test_capture_file_has_one_hashed_chain_per_turn_and_read_trace_reads_it(
        make_collector, deployment_spec, tenant_keys, tmp_path):
    path = tmp_path / "capture.jsonl"
    c, fwd, clock = make_collector(deployment_spec, capture_path=str(path))
    fp = deployment_spec.fingerprint()
    pid = lambda tenant, h: prefix_id(tenant_keys[tenant], fp, H(h))     # noqa: E731
    for seq, body in vllm_stream():
        c.handle(0, seq, body)
    clock.t = 1100.0
    c.flush()

    lines = [json.loads(line) for line in path.read_text().splitlines()]
    assert len(lines) == 4                                           # one per finished turn of a mapped tenant
    documented = {"ts", "tenant", "session", "turn", "chain", "signal", "max_offload_tokens"}   # sim/trace.py
    assert all({"ts", "tenant", "session", "turn", "chain"} <= set(line) <= documented for line in lines)
    by_turn = {(line["ts"], line["turn"]): line for line in lines}
    conv1, conv2, conv1_again, tenant_b = (by_turn[k] for k in [(1000.0, 1), (1001.0, 1), (1040.0, 2), (1041.0, 1)])
    assert conv1["chain"] == [pid("t-a", h).hex() for h in (T1, T2, A3, A4)]
    # Conversation 2 stored only its own chunks, yet its chain starts at the prompt's first chunk.
    assert conv2["chain"] == [pid("t-a", h).hex() for h in (T1, T2, B3, B4)]
    assert conv1_again["chain"] == [pid("t-a", h).hex() for h in (T1, T2, A3, A4, A5)]
    assert tenant_b["chain"] == [pid("t-b", h).hex() for h in (C1, C2)]
    assert (conv1["tenant"], tenant_b["tenant"]) == ("t-a", "t-b")
    # The session is a keyed digest: stable across the session's turns, distinct between sessions.
    assert conv1["session"] == conv1_again["session"]
    assert len({conv1["session"], conv2["session"], tenant_b["session"]}) == 3
    assert all(len(line["session"]) == 32 and int(line["session"], 16) >= 0 for line in lines)

    reqs = list(read_trace(str(path)))
    assert len(reqs) == 4
    got = {(r.ts, r.turn): r for r in reqs}
    assert got[(1001.0, 1)].chain == [pid("t-a", h) for h in (T1, T2, B3, B4)]
    assert got[(1001.0, 1)].tenant == "t-a"
    assert got[(1001.0, 1)].session == conv2["session"]
    assert got[(1040.0, 2)].turn == 2
    assert all(r.signal is None and r.max_offload_tokens is None for r in reqs)


def test_capture_file_never_holds_the_clients_session_id_or_raw_hashes(make_collector, deployment_spec, tmp_path):
    path = tmp_path / "capture.jsonl"
    c, fwd, clock = make_collector(deployment_spec, capture_path=str(path))
    c.handle(0, 0, payload(1000.0, v_stored([T1, T2], salt=SALT_A, session_id="chat-session-0001")))
    clock.t = 1100.0
    c.flush()
    text = path.read_text()
    assert len(text.splitlines()) == 1
    assert "chat-session-0001" not in text
    assert SALT_A not in text
    assert H(T1).hex() not in text and H(T2).hex() not in text


def test_without_a_capture_path_nothing_is_captured(make_collector, deployment_spec, tmp_path):
    c, fwd, clock = make_collector(deployment_spec)
    c.handle(0, 0, payload(1000.0, v_stored([1, 2], salt=SALT_A)))
    clock.t = 1100.0
    c.flush()
    assert [p.name for p in tmp_path.iterdir()] == ["keys.json"]


# -- sequence numbers --------------------------------------------------------------------------

def test_duplicate_sequence_numbers_are_ignored(make_collector, deployment_spec):
    c, fwd, clock = make_collector(deployment_spec)
    body = payload(1000.0, v_stored([1, 2], salt=SALT_A), s_stored([1], medium="CPU"))
    c.handle(0, 0, body)
    c.handle(0, 0, body)
    c.handle(0, 1, payload(1000.5, v_stored([3], parent=2)))
    c.handle(0, 1, payload(1000.5, v_stored([3], parent=2)))
    c.handle(0, 0, body)                                              # an old one again (replay overlap)
    clock.t = 1100.0
    batch = flush_one(c, fwd)
    assert batch.tier.gpu_computed_chunks == 3
    assert batch.tier.host_stored_chunks == 1                         # would be 3 if duplicates were processed
    (app,) = batch.apps
    assert (app.tok_first, app.tok_reused) == (3 * TPC, 0)            # a second pass would look like reuse
    assert batch.tier.events_dropped == 0
    assert not c.classifier.degraded


def test_the_first_batch_seen_sets_the_baseline_whatever_its_number(make_collector, deployment_spec):
    c, fwd, clock = make_collector(deployment_spec)
    c.handle(0, 5712, payload(1000.0, v_stored([1, 2], salt=SALT_A)))
    c.handle(0, 5713, payload(1000.1, v_stored([3], parent=2)))
    clock.t = 1100.0
    batch = flush_one(c, fwd)
    assert batch.tier.events_dropped == 0 and batch.tier.gpu_computed_chunks == 3
    assert not c.classifier.degraded


def test_sequence_numbers_are_tracked_per_rank(make_collector, deployment_spec):
    c, fwd, clock = make_collector(deployment_spec, ranks=2)
    c.handle(0, 40, payload(1000.0, v_stored([1], salt=SALT_A), rank=0))
    c.handle(1, 0, payload(1000.0, v_stored([2], salt=SALT_A), rank=1))    # not a duplicate of rank 0's
    c.handle(1, 1, payload(1000.0, v_stored([3], salt=SALT_A), rank=1))
    c.handle(0, 41, payload(1000.0, v_stored([4], salt=SALT_A), rank=0))   # not a gap after rank 1's
    clock.t = 1100.0
    batch = flush_one(c, fwd)
    assert batch.tier.gpu_computed_chunks == 4
    assert batch.tier.events_dropped == 0


def test_a_gap_without_a_replay_socket_degrades_the_classifier_and_counts_the_lost_batches(make_collector, deployment_spec):
    c, fwd, clock = make_collector(deployment_spec, replay_base_port=None)
    c.handle(0, 0, payload(1000.0, v_stored([1, 2], salt=SALT_A)))
    assert not c.classifier.degraded
    c.handle(0, 3, payload(1001.0, v_stored([11, 12], salt=SALT_A)))    # batches 1 and 2 never arrived
    assert c.classifier.degraded
    clock.t = 1100.0
    batch = flush_one(c, fwd)
    assert batch.tier.events_dropped == 2
    # Classification is paused: the batch after the gap adds nothing to lineage.
    (app,) = batch.apps
    assert app.tok_first == 2 * TPC
    assert app.turn_ends == 1

    clock.t = 1105.0
    assert flush_one(c, fwd).tier.events_dropped == 0                   # reported once

    c.handle(0, 4, payload(1106.0, v_stored([21], salt=SALT_A)))        # still inside the refill window
    clock.t = 1110.0
    assert flush_one(c, fwd).apps == []
    clock.t = 1601.0                                                    # the window (600 s) has passed
    assert not c.classifier.degraded
    c.handle(0, 5, payload(1601.0, v_stored([31], salt=SALT_A)))
    clock.t = 1610.0
    assert [a.tok_first for a in flush_one(c, fwd).apps] == [TPC]


def test_lost_batches_accumulate_over_several_gaps_and_ranks(make_collector, deployment_spec):
    c, fwd, clock = make_collector(deployment_spec, ranks=2)
    c.handle(0, 0, payload(1000.0))
    c.handle(0, 2, payload(1000.0))                                     # lost 1
    c.handle(0, 10, payload(1000.0))                                    # lost 7
    c.handle(1, 7, payload(1000.0, rank=1))
    c.handle(1, 9, payload(1000.0, rank=1))                             # lost 1
    assert flush_one(c, fwd).tier.events_dropped == 9


def test_a_sequence_that_starts_over_after_an_engine_restart_is_not_silently_ignored(make_collector, deployment_spec):
    c, fwd, clock = make_collector(deployment_spec)
    c.handle(0, 90_000, payload(1000.0, v_stored([1, 2], salt=SALT_A)))
    c.handle(0, 90_001, payload(1001.0, v_stored([3], parent=2)))
    assert flush_one(c, fwd).tier.gpu_computed_chunks == 3
    # The engine restarts: an empty cache and a new publisher, counting from 0 again.
    for seq in range(20):
        c.handle(0, seq, payload(1100.0 + seq, v_stored([100 + seq], salt=SALT_A)))
    clock.t = 1200.0
    batch = flush_one(c, fwd)
    noticed = batch.tier.events_dropped > 0 or c.classifier.degraded
    assert batch.tier.gpu_computed_chunks == 20 or noticed


# -- forwarding --------------------------------------------------------------------------------

def test_batches_are_kept_and_sent_again_in_order_when_the_forwarder_fails(make_collector, deployment_spec):
    c, fwd, clock = make_collector(deployment_spec)
    fwd.down = True
    c.handle(0, 0, payload(1000.0, v_stored([1, 2], salt=SALT_A)))
    clock.t = 1005.0
    c.flush()
    c.handle(0, 1, payload(1006.0, v_stored([3], parent=2)))
    clock.t = 1010.0
    c.flush()
    assert fwd.sent == [] and fwd.attempts == 2

    fwd.down = False
    clock.t = 1015.0
    c.flush()
    b1, b2, b3 = fwd.batches()
    assert [(b.tier.start_ts, b.tier.end_ts) for b in (b1, b2, b3)] == [(1000.0, 1005.0), (1005.0, 1010.0), (1010.0, 1015.0)]
    assert [b.tier.gpu_computed_chunks for b in (b1, b2, b3)] == [2, 1, 0]
    assert sum(a.tok_first for b in (b1, b2, b3) for a in b.apps) == 3 * TPC   # nothing lost, nothing twice

    clock.t = 1020.0
    c.flush()
    assert len(fwd.sent) == 4                                            # and nothing is sent twice


def test_a_send_that_fails_midway_keeps_the_rest_for_later(make_collector, deployment_spec):
    c, fwd, clock = make_collector(deployment_spec)
    fwd.down = True
    for t in (1005.0, 1010.0):
        clock.t = t
        c.flush()
    fwd.down = False

    class FailSecond(FakeForwarder):
        def send(self, body):
            if len(self.sent) == 1 and not getattr(self, "failed", False):
                self.failed = True
                return False
            return super().send(body)

    c.forwarder = flaky = FailSecond()
    clock.t = 1015.0
    c.flush()
    assert [b.tier.end_ts for b in flaky.batches()] == [1005.0]
    clock.t = 1020.0
    c.flush()
    assert [b.tier.end_ts for b in flaky.batches()] == [1005.0, 1010.0, 1015.0, 1020.0]


def test_the_backlog_is_bounded_and_keeps_the_newest_batches(make_collector, deployment_spec):
    c, fwd, clock = make_collector(deployment_spec, max_backlog=3)
    fwd.down = True
    for i in range(10):
        clock.t = 1000.0 + 5.0 * (i + 1)
        c.flush()
    fwd.down = False
    clock.t = 1100.0
    c.flush()
    ends = [b.tier.end_ts for b in fwd.batches()]
    assert len(ends) <= 3
    assert ends == sorted(ends) and ends[-1] == 1100.0
    assert ends[0] >= 1040.0                                             # only recent windows survive


# -- prompt shape through the service ----------------------------------------------------------

def test_shape_analysis_is_fed_only_what_first_turns_had_to_compute(make_collector, keys_file):
    import random
    rng = random.Random(11)
    spec = DeploymentSpec(name="llama-shape", model_id="m", block_size=16)
    template = [rng.randrange(1000, 60000) for _ in range(24 * 16)]
    c, fwd, clock = make_collector(spec, shape=True, k_sessions=3)
    n_sessions, seq = 6, 0
    for s in range(n_sessions):
        header = [rng.randrange(1000, 60000) for _ in range(16)]        # a per-request first block
        hashes = [10_000 * (s + 1) + j for j in range(25)]              # so every chunk hashes differently
        c.handle(0, seq, payload(1000.0 + s, v_stored(hashes, salt=SALT_A, tokens=header + template)))
        seq += 1
    # A reuse report of the last prompt (same hashes, GPU-resident): nothing was computed.
    c.handle(0, seq, payload(1000.0 + n_sessions - 0.5, v_stored(hashes, salt=SALT_A, tokens=header + template)))
    # A second turn of the first session: not a first turn, so not examined.
    c.handle(0, seq + 1, payload(1050.0, v_stored([999_001], parent=10_024, tokens=template[:16])))
    clock.t = 1100.0
    batch = flush_one(c, fwd)

    (shape,) = batch.shape
    assert (shape.tenant, shape.root) == ("t-a", None)                  # no root shared by k sessions
    assert shape.requests == n_sessions
    assert shape.computed_tokens == n_sessions * 25 * 16
    assert shape.offset_n == n_sessions - 2                             # from the third session on
    assert 0 < shape.repeated_tokens <= shape.offset_n * len(template)
    assert shape.repeated_tokens >= shape.offset_n * len(template) // 2
    assert shape.offset_sum / shape.offset_n >= 16                      # past the per-request header
    assert batch.templates == []


def test_fingerprints_of_the_most_repeated_pieces_are_forwarded(make_collector, tenant_keys):
    import random

    from fhr3.collector.shape import piece_fingerprints
    rng = random.Random(11)
    spec = DeploymentSpec(name="llama-shape", model_id="m", block_size=16)
    template = [rng.randrange(1000, 60000) for _ in range(24 * 16)]
    c, fwd, clock = make_collector(spec, shape=True, k_sessions=3)
    for s in range(6):
        header = [rng.randrange(1000, 60000) for _ in range(16)]
        hashes = [10_000 * (s + 1) + j for j in range(25)]
        c.handle(0, s, payload(1000.0 + s, v_stored(hashes, salt=SALT_A, tokens=header + template)))
    clock.t = 1100.0
    c.flush()
    assert c.shape.top_pieces("t-a", tenant_keys["t-a"])                 # the collector does know them
    body = fwd.sent[-1]
    mine = [fp for fp, _start, _n in piece_fingerprints(template, tenant_keys["t-a"])]
    assert any(fp.encode() in body or bytes.fromhex(fp) in body for fp in mine)


def test_without_shape_analysis_token_ids_are_not_decoded(make_collector, deployment_spec):
    c, fwd, clock = make_collector(deployment_spec)
    assert c.shape is None
    c.handle(0, 0, payload(1000.0, v_stored([1], salt=SALT_A, tokens=[5, 6, 7, 8])))
    clock.t = 1100.0
    assert flush_one(c, fwd).shape == []


# -- configuration -----------------------------------------------------------------------------

def test_config_from_env(monkeypatch, tmp_path, keys_file):
    dep = tmp_path / "deployment.json"
    dep.write_text(json.dumps({"name": "llama-env", "model_id": "m", "engine": "sglang", "block_size": 32}))
    for name in [n for n in os.environ if n.startswith("FHR3_")]:
        monkeypatch.delenv(name)
    monkeypatch.setenv("FHR3_DEPLOYMENT_FILE", str(dep))
    monkeypatch.setenv("FHR3_ANALYZER_URL", "https://analyzer.example:8443")
    cfg = CollectorConfig.from_env()
    assert cfg.deployment == DeploymentSpec(name="llama-env", model_id="m", engine="sglang", block_size=32)
    assert cfg.analyzer_url == "https://analyzer.example:8443"
    assert (cfg.base_port, cfg.ranks, cfg.hash_form, cfg.k_sessions) == (5557, 1, "int64", 20)
    assert cfg.shape is False and cfg.capture_path is None and cfg.replay_base_port is None
    assert cfg.bind_host == "127.0.0.1"                                  # events stay on the pod's loopback

    monkeypatch.setenv("FHR3_KEYS_PATH", keys_file)
    monkeypatch.setenv("FHR3_REPLICA", "pod-7")
    monkeypatch.setenv("FHR3_EVENTS_PORT", "6000")
    monkeypatch.setenv("FHR3_REPLAY_PORT", "6100")
    monkeypatch.setenv("FHR3_RANKS", "2")
    monkeypatch.setenv("FHR3_K_SESSIONS", "50")
    monkeypatch.setenv("FHR3_SHAPE", "1")
    monkeypatch.setenv("FHR3_CAPTURE_PATH", "/tmp/capture.jsonl")
    cfg = CollectorConfig.from_env()
    assert (cfg.keys_path, cfg.replica, cfg.base_port, cfg.replay_base_port, cfg.ranks, cfg.k_sessions) == (
        keys_file, "pod-7", 6000, 6100, 2, 50)
    assert cfg.shape is True and cfg.capture_path == "/tmp/capture.jsonl"


def test_the_collector_binds_unless_told_that_the_engine_does(monkeypatch, tmp_path):
    dep = tmp_path / "deployment.json"
    dep.write_text(json.dumps({"name": "d", "model_id": "m"}))
    monkeypatch.setenv("FHR3_DEPLOYMENT_FILE", str(dep))
    monkeypatch.setenv("FHR3_ANALYZER_URL", "http://127.0.0.1:9")
    monkeypatch.delenv("FHR3_EVENTS_CONNECT", raising=False)
    assert CollectorConfig.from_env().connect is False                   # in-pod events: the collector binds
    monkeypatch.setenv("FHR3_EVENTS_CONNECT", "1")
    assert CollectorConfig.from_env().connect is True                    # a router subscribes too: connect


def test_config_from_env_rejects_unknown_deployment_fields(monkeypatch, tmp_path):
    dep = tmp_path / "deployment.json"
    dep.write_text(json.dumps({"name": "d", "model_id": "m", "blok_size": 32}))
    monkeypatch.setenv("FHR3_DEPLOYMENT_FILE", str(dep))
    monkeypatch.setenv("FHR3_ANALYZER_URL", "http://127.0.0.1:9")
    with pytest.raises(ValueError):
        CollectorConfig.from_env()


# =============================================================================================
# Real sockets (loopback only)
# =============================================================================================

def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def nothing_listens_on(port: int) -> bool:
    with socket.socket() as s:
        s.settimeout(0.5)
        return s.connect_ex(("127.0.0.1", port)) != 0


def wait_until(cond, timeout: float = 5.0) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if cond():
            return True
        time.sleep(0.005)
    return cond()


def test_collector_loop_over_real_zeromq_sockets(make_collector, deployment_spec, tmp_path):
    port = free_port()
    capture = tmp_path / "capture.jsonl"
    c, fwd, _ = make_collector(deployment_spec, clock=time.time, base_port=port, capture_path=str(capture),
                               flush_s=3600.0, topic="kv-events")
    errors = []

    def loop():
        try:
            c.run()
        except BaseException as e:                                       # pragma: no cover - reported below
            errors.append(e)

    thread = threading.Thread(target=loop, daemon=True)
    thread.start()
    pub = zmq.Context.instance().socket(zmq.PUB)
    pub.setsockopt(zmq.LINGER, 0)
    seq = lambda n: n.to_bytes(8, "big")                                 # noqa: E731
    ts = time.time() - 30.0                                              # so the turn is over at the last flush
    try:
        # The collector binds; the engine's publisher connects.
        pub.connect(f"tcp://127.0.0.1:{port}")
        first = payload(ts, v_stored([1, 2], salt=SALT_A))
        # A PUB socket drops what it sends before the subscription arrives, so batch 0 is sent
        # until it is seen. Sending it again is harmless: duplicates are ignored.
        deadline = time.monotonic() + 5.0
        while c.classifier.gpu_computed < 2 and time.monotonic() < deadline:
            pub.send_multipart([b"kv-events", seq(0), first])
            time.sleep(0.01)
        assert c.classifier.gpu_computed == 2

        stray = payload(ts, v_stored([50, 51, 52, 53], salt=SALT_A))
        pub.send_multipart([b"other-topic", seq(1), stray])              # a topic the collector did not ask for
        pub.send_multipart([b"kv-events", seq(1)])                       # not three frames: ignored
        pub.send_multipart([b"kv-events", seq(1), payload(ts + 0.1, v_stored([3], parent=2))])
        assert wait_until(lambda: c.classifier.gpu_computed == 3)
        # A batch that cannot be decoded must not stop the loop. What it stored and removed is
        # unknown, so it counts as lost and the rank's output pauses, as after a gap.
        pub.send_multipart([b"kv-events", seq(2), b"\xc1 not msgpack"])
        pub.send_multipart([b"kv-events", seq(3), payload(ts + 0.2, v_stored([4], parent=3))])
        assert wait_until(lambda: c.classifier.gpu_computed == 4)
        assert thread.is_alive() and c.classifier.is_degraded(0)
    finally:
        c.stop()
        thread.join(timeout=3.0)
        pub.close(linger=0)
    assert not thread.is_alive()
    assert errors == []

    batch = batch_decoder.decode(fwd.sent[-1])                           # the loop flushes when it stops
    assert len(fwd.sent) == 1
    assert batch.tier.gpu_computed_chunks == 4                           # the tier counter sees every store
    assert batch.tier.events_dropped == 1                                # the undecodable batch
    (app,) = batch.apps
    assert (app.tenant, app.turn, app.turn_ends, app.tok_first) == ("t-a", 1, 1, 3 * TPC)   # chunk 4: while paused
    assert c._capture.closed                                             # and closes the capture file
    (line,) = capture.read_text().splitlines()
    assert len(json.loads(line)["chain"]) == 3

    # The loop closed its sockets: nothing listens on the port any more (ZeroMQ lets go of it a
    # moment after the socket is closed).
    assert wait_until(lambda: nothing_listens_on(port))


def test_collector_connects_as_a_second_subscriber_when_the_engine_binds(make_collector, deployment_spec):
    # With a cache-aware router subscribed to the same events the publisher binds, and the
    # collector connects to it.
    pub = zmq.Context.instance().socket(zmq.PUB)
    pub.setsockopt(zmq.LINGER, 0)
    port = pub.bind_to_random_port("tcp://127.0.0.1")
    c, fwd, _ = make_collector(deployment_spec, clock=time.time, base_port=port, connect=True, flush_s=0.0)
    thread = threading.Thread(target=c.run, daemon=True)
    thread.start()
    try:
        body = payload(time.time() - 30.0, v_stored([1, 2, 3], salt=SALT_A))
        computed = lambda: sum(b.tier.gpu_computed_chunks for b in fwd.batches())     # noqa: E731
        deadline = time.monotonic() + 5.0
        # With flush_s = 0 the loop flushes on every pass, so the batch shows up while it runs.
        while computed() < 3 and time.monotonic() < deadline:
            pub.send_multipart([b"", (7).to_bytes(8, "big"), body])
            time.sleep(0.01)
        assert computed() == 3
    finally:
        c.stop()
        thread.join(timeout=3.0)
        pub.close(linger=0)
    assert not thread.is_alive()
    assert computed() == 3                                               # the batch was processed once
    ends = [b.tier.end_ts for b in fwd.batches()]
    assert len(ends) >= 2 and ends == sorted(ends)                       # periodic flushes, then the final one


class ReplayServer(threading.Thread):
    """Stands in for the engine's replay socket: a ROUTER that answers one request."""

    def __init__(self, port: int, buffered: dict[int, bytes]):
        super().__init__(daemon=True)
        self.port, self.buffered = port, buffered
        self.requested: list[int] = []
        self.ready = threading.Event()
        self.error: BaseException | None = None

    def run(self) -> None:
        sock = zmq.Context.instance().socket(zmq.ROUTER)
        sock.setsockopt(zmq.LINGER, 0)
        try:
            sock.bind(f"tcp://127.0.0.1:{self.port}")
            self.ready.set()
            if not sock.poll(5000):
                return
            ident, empty, start = sock.recv_multipart()
            start_seq = int.from_bytes(start, "big")
            self.requested.append(start_seq)
            for n in sorted(self.buffered):
                if n >= start_seq:
                    sock.send_multipart([ident, b"", b"kv-events", n.to_bytes(8, "big"), self.buffered[n]])
            sock.send_multipart([ident, b"", b"kv-events", END_SEQ, b""])
        except BaseException as e:                                       # pragma: no cover - reported by the test
            self.error = e
        finally:
            self.ready.set()
            sock.close(linger=0)


@pytest.fixture
def replay_server():
    servers = []

    def start(buffered):
        server = ReplayServer(free_port(), buffered)
        server.start()
        assert server.ready.wait(5.0)
        servers.append(server)
        return server

    yield start
    for server in servers:
        server.join(timeout=6.0)
        assert server.error is None


def test_a_gap_is_filled_from_the_engines_replay_socket(make_collector, deployment_spec, replay_server):
    batches = {
        0: payload(1000.0, v_stored([1, 2], salt=SALT_A)),
        1: payload(1000.1, v_stored([3], parent=2)),
        2: payload(1000.2, v_stored([4], parent=3)),
        3: payload(1000.3, v_stored([5], parent=4)),
    }
    server = replay_server({1: batches[1], 2: batches[2], 3: batches[3]})
    c, fwd, clock = make_collector(deployment_spec, replay_base_port=server.port)
    c.handle(0, 0, batches[0])
    c.handle(0, 3, batches[3])                                           # 1 and 2 were missed
    server.join(timeout=6.0)
    assert server.requested == [1]                                       # asks from the first missing batch
    assert not c.classifier.degraded
    clock.t = 1100.0
    batch = flush_one(c, fwd)
    assert batch.tier.events_dropped == 0
    assert batch.tier.gpu_computed_chunks == 5                           # 3 was replayed too, and counted once
    (app,) = batch.apps
    assert (app.tok_first, app.tok_reused, app.turn_ends) == (5 * TPC, 0, 1)
    c.handle(0, 4, payload(1100.0, v_stored([6], parent=5)))
    assert not c.classifier.degraded


def test_a_replay_that_starts_too_late_leaves_the_gap_open(make_collector, deployment_spec, replay_server):
    batches = {n: payload(1000.0 + n / 10, v_stored([10 + n], salt=SALT_A)) for n in range(5)}
    server = replay_server({3: batches[3], 4: batches[4]})               # the engine's buffer no longer has 1 and 2
    c, fwd, clock = make_collector(deployment_spec, replay_base_port=server.port)
    c.handle(0, 0, batches[0])
    c.handle(0, 4, batches[4])
    server.join(timeout=6.0)
    assert server.requested == [1]
    assert c.classifier.degraded
    clock.t = 1100.0
    assert flush_one(c, fwd).tier.events_dropped == 2                    # 1 and 2; 3 and 4 came from the replay


# -- the collector's HTTP clients against a real analyzer --------------------------------------

@pytest.fixture
def analyzer(deployment_spec, stop_analyzer_service):
    """A real analyzer on an ephemeral loopback port."""
    svc = AnalyzerService(ServiceConfig(host="127.0.0.1", port=0, deployments=[deployment_spec], refresh_s=3600.0))
    httpd = svc.serve(block=False)
    yield svc, f"http://127.0.0.1:{httpd.server_address[1]}"
    stop_analyzer_service(svc)


def test_forwarder_posts_batches_to_the_analyzer(make_collector, deployment_spec, analyzer):
    svc, url = analyzer
    forwarder = Forwarder(url + "/", None, None, None)
    assert forwarder.url == url + "/v1/records"
    c, _, clock = make_collector(deployment_spec, forwarder=forwarder)
    for seq, body in vllm_stream():
        c.handle(0, seq, body)
    clock.t = 1100.0
    c.flush()
    dep = svc.state.get("llama-test")
    assert len(dep.templates) == 2
    assert dep.key_versions == {"t-a": 2, "t-b": 1}
    assert dep.replicas["pod-0"].engine == "vllm"
    assert {tenant for (tenant, _root, _turn) in dep.apps} == {"t-a", "t-b"}


def test_forwarder_reports_failure_instead_of_raising(analyzer):
    svc, url = analyzer
    unknown = msgspec.msgpack.encode(RecordBatch(deployment="nobody", replica="r", engine="vllm"))
    assert Forwarder(url, None, None, None).send(unknown) is False       # 404 from the analyzer
    assert Forwarder(url, None, None, None).send(b"\xc1") is False       # 400
    assert Forwarder(f"http://127.0.0.1:{free_port()}", None, None, None).send(b"x") is False   # nobody listens


def test_forwarder_reports_failure_when_the_peer_does_not_speak_http():
    listener = socket.socket()
    listener.bind(("127.0.0.1", 0))
    listener.listen(1)

    def answer_with_garbage():
        conn, _ = listener.accept()
        with conn:
            conn.recv(65536)
            conn.sendall(b"\x00\x00\x12\x04\x00\x00\x00\x00\x00 this is not HTTP\r\n\r\n")

    server = threading.Thread(target=answer_with_garbage, daemon=True)
    server.start()
    try:
        forwarder = Forwarder(f"http://127.0.0.1:{listener.getsockname()[1]}", None, None, None)
        try:
            sent = forwarder.send(b"batch")
        except Exception as e:                                           # documented: a bool, never an exception
            sent = e
    finally:
        server.join(timeout=5.0)
        listener.close()
    assert sent is False


def test_table_puller_keeps_the_return_table_on_a_file(analyzer, tmp_path):
    svc, url = analyzer
    path = tmp_path / "return-table.json"
    puller = TablePuller(url, "llama-test", str(path), None)
    assert puller.once() == "updated"
    table = json.loads(path.read_text())
    assert table["deployment"] == "llama-test" and "classes" in table
    assert puller.once() == "unchanged"                                  # ETag: 304, the file is left alone
    assert json.loads(path.read_text()) == table
    assert not (tmp_path / "return-table.json.tmp").exists()

    missing = TablePuller(url, "nobody", str(tmp_path / "other.json"), None)
    assert missing.once() == "http 404"
    assert not (tmp_path / "other.json").exists()
    down = TablePuller(f"http://127.0.0.1:{free_port()}", "llama-test", str(tmp_path / "down.json"), None)
    assert down.once().startswith("error")
    assert not (tmp_path / "down.json").exists()


# =============================================================================================
# Further cases: replays, restarts, lost batches, policy counters, lineage
# =============================================================================================

def test_batches_a_replay_delivered_are_duplicates_when_they_arrive_live(make_collector, deployment_spec, replay_server):
    batches = {0: payload(1000.0, v_stored([1, 2], salt=SALT_A))}
    for n in range(1, 6):
        batches[n] = payload(1000.0 + n / 10, v_stored([2 + n], parent=1 + n))
    server = replay_server({n: batches[n] for n in range(1, 6)})         # the engine was already at batch 5
    c, fwd, clock = make_collector(deployment_spec, replay_base_port=server.port)
    c.handle(0, 0, batches[0])
    c.handle(0, 2, batches[2])                                           # 1 was missed: replay delivers 1 to 5
    server.join(timeout=6.0)
    for n in (3, 4, 5):                                                  # ... which then also arrive live
        c.handle(0, n, batches[n])
    clock.t = 1100.0
    batch = flush_one(c, fwd)
    assert (batch.tier.gpu_computed_chunks, batch.tier.events_dropped, batch.tier.restarts) == (7, 0, 0)
    assert not c.classifier.degraded


def test_an_engine_restart_is_counted_and_what_the_gpu_held_is_then_a_recomputation(make_collector, deployment_spec):
    c, fwd, clock = make_collector(deployment_spec)
    c.handle(0, 500, payload(1000.0, v_stored([1, 2], salt=SALT_A)))
    c.handle(0, 501, payload(1000.5, v_stored([3], parent=2)))
    clock.t = 1010.0
    assert flush_one(c, fwd).tier.restarts == 0
    # The engine restarts with an empty cache; its sequence starts again. The conversation goes on.
    c.handle(0, 0, payload(1100.0, v_stored([1, 2, 3], salt=SALT_A)))
    c.handle(0, 1, payload(1100.5, v_stored([4], parent=3)))
    c.handle(0, 1, payload(1100.5, v_stored([4], parent=3)))             # a true duplicate is still ignored
    clock.t = 1200.0
    batch = flush_one(c, fwd)
    assert (batch.tier.restarts, batch.tier.events_dropped) == (1, 0)
    assert not c.classifier.degraded                                     # a restart leaves nothing unknown
    second = by_key(batch.apps)[("t-a", None, 2)]
    assert (second.tok_recomputed, second.tok_first, second.tok_reused) == (3 * TPC, TPC, 0)
    assert flush_one(c, fwd).tier.restarts == 0                          # counted once


def test_a_restart_on_one_rank_leaves_the_other_rank_alone(make_collector, deployment_spec):
    c, fwd, clock = make_collector(deployment_spec, ranks=2)
    c.handle(0, 40, payload(1000.0, v_stored([1], salt=SALT_A), rank=0))
    c.handle(1, 40, payload(1000.0, v_stored([2], salt=SALT_A), rank=1))
    c.handle(1, 0, payload(1050.0, v_stored([2], salt=SALT_A), rank=1))  # rank 1 restarted
    c.handle(0, 41, payload(1050.0, v_stored([1], salt=SALT_A), rank=0))
    clock.t = 1100.0
    batch = flush_one(c, fwd)
    assert batch.tier.restarts == 1
    assert batch.tier.gpu_computed_chunks == 3                           # rank 0 still held chunk 1: not computed again


def test_an_undecodable_batch_counts_as_lost_and_pauses_its_rank(make_collector, deployment_spec):
    c, fwd, clock = make_collector(deployment_spec, ranks=2)
    c.handle(0, 0, payload(1000.0, v_stored([1, 2], salt=SALT_A)))
    c.handle(1, 0, payload(1000.0, v_stored([50], salt=SALT_A), rank=1))
    c.handle(0, 1, b"\xc1 this is not msgpack")                          # does not raise
    assert c.classifier.is_degraded(0) and not c.classifier.is_degraded(1)
    c.handle(0, 2, payload(1000.5, v_stored([3], parent=2)))             # stored, but no longer classified
    c.handle(1, 1, payload(1000.5, v_stored([51], parent=50), rank=1))   # the other rank carries on
    clock.t = 1100.0
    batch = flush_one(c, fwd)
    assert batch.tier.events_dropped == 1
    assert batch.tier.gpu_computed_chunks == 5
    assert sum(a.tok_first for a in batch.apps) == 4 * TPC               # chunks 1, 2, 50 and 51


def test_policy_counters_are_forwarded_as_deltas(make_collector, deployment_spec, tmp_path):
    stats = tmp_path / "policy_stats.json"
    c, fwd, clock = make_collector(deployment_spec, policy_stats_path=str(stats))
    assert flush_one(c, fwd).policy == {}                                # the policy has not written yet

    def write(**counters):
        stats.write_text(json.dumps({"held_chunks": 9, "sessions": 4, "degraded": False, "written_at": 1.0, **counters}))

    write(requests=100, stores_skipped=7, evicted=40, released_evicted=5, returns_after_done=2)
    assert flush_one(c, fwd).policy == {"requests": 100, "stores_skipped": 7, "evicted": 40, "released_evicted": 5,
                                        "returns_after_done": 2}         # counters only, no gauges
    write(requests=130, stores_skipped=7, evicted=41, released_evicted=5, returns_after_done=2)
    assert flush_one(c, fwd).policy == {"requests": 30, "evicted": 1}
    assert flush_one(c, fwd).policy == {}                                # nothing new
    write(requests=10, stores_skipped=0, evicted=0, released_evicted=0, returns_after_done=0, degraded=True)
    assert flush_one(c, fwd).policy == {"requests": 10, "degraded": 1}   # the engine restarted: counters began again
    stats.write_text("{ not json")
    assert flush_one(c, fwd).policy == {}


def test_without_a_stats_file_setting_no_policy_counters_are_read(make_collector, deployment_spec):
    c, fwd, clock = make_collector(deployment_spec)
    assert c.cfg.policy_stats_path is None and flush_one(c, fwd).policy == {}


def test_prompt_shape_rows_are_reported_under_the_same_application_as_the_session_rows(make_collector):
    import random
    rng = random.Random(5)
    spec = DeploymentSpec(name="llama-shape", model_id="m", block_size=16)
    fp = spec.fingerprint()
    preamble = [rng.randrange(1000, 60000) for _ in range(16)]           # one chunk every session shares
    template = [rng.randrange(1000, 60000) for _ in range(12 * 16)]
    c, fwd, clock = make_collector(spec, shape=True, k_sessions=2)
    for s in range(4):
        header = [rng.randrange(1000, 60000) for _ in range(16)]         # then a per-request value
        own = [10_000 * (s + 1) + j for j in range(13)]
        if s == 0:                                                       # the first session computes the preamble
            c.handle(0, s, payload(1000.0 + s, v_stored([77] + own, salt=SALT_A, tokens=preamble + header + template)))
        else:                                                            # the others get it from cache
            c.handle(0, s, payload(1000.0 + s, v_stored(own, parent=77, tokens=header + template)))
    clock.t = 1100.0
    batch = flush_one(c, fwd)
    app_id = prefix_id(b"A" * 32, fp, H(77))
    assert {a.root for a in batch.apps} == {app_id}
    assert {(x.tenant, x.root) for x in batch.shape} == {("t-a", app_id)}
    (shape,) = batch.shape
    assert shape.requests == 4 and shape.repeated_tokens > 0
    assert all(p.tenant == "t-a" and len(p.fp) == 12 and p.computed >= 1 for p in batch.pieces) and batch.pieces
    assert flush_one(c, fwd).pieces == []                                # deltas: nothing new


def test_turn_gap_comes_from_the_environment(monkeypatch, tmp_path):
    dep = tmp_path / "deployment.json"
    dep.write_text(json.dumps({"name": "llama-env", "model_id": "m", "block_size": 32}))
    for name in [n for n in os.environ if n.startswith("FHR3_")]:
        monkeypatch.delenv(name)
    monkeypatch.setenv("FHR3_DEPLOYMENT_FILE", str(dep))
    monkeypatch.setenv("FHR3_ANALYZER_URL", "https://analyzer.example:8443")
    assert CollectorConfig.from_env().turn_gap_s == 5.0
    monkeypatch.setenv("FHR3_TURN_GAP_S", "30")
    monkeypatch.setenv("FHR3_POLICY_STATS_PATH", "/run/fhr3/policy_stats.json")
    cfg = CollectorConfig.from_env()
    assert (cfg.turn_gap_s, cfg.policy_stats_path) == (30.0, "/run/fhr3/policy_stats.json")


# -- lineage -----------------------------------------------------------------------------------

def test_the_session_that_computed_the_template_joins_the_application_once_it_is_shared():
    lin = Lineage(TPC, k_sessions=2)
    lin.observe_run(chunks(1000.0, [1, 2, 101]))                      # the first session computes the template
    lin.sweep(1010.0)                                                 # and its turn ends before anyone shares it
    _, apps = take(lin)
    assert set(apps) == {("t-a", None, 1)}
    lin.observe_run(chunks(1020.0, [102], parent=2, depth=2))         # a second session: [1, 2] is a template now
    lin.sweep(1100.0)
    _, apps = take(lin)
    assert set(apps) == {("t-a", ID(2), 1)}                           # both sessions, from here on
    row = apps[("t-a", ID(2), 1)]
    assert row.turn_ends == 1
    assert row.at_risk == vec((0, 1), (1, 2), (2, 2), (3, 2))         # the first session's bucket 0 went out before


def test_a_session_keeps_its_application_while_its_own_history_grows():
    lin = Lineage(TPC, k_sessions=2)
    lin.observe_run(chunks(1000.0, [1, 2, 101]))
    lin.observe_run(chunks(1001.0, [201], parent=2, depth=2))
    for turn in range(2, 6):                                          # the first session goes on for four more turns
        lin.observe_run(chunks(1000.0 + 20.0 * turn, [100 + turn], parent=99 + turn, depth=1 + turn))
    lin.sweep(1200.0)
    _, apps = take(lin)
    assert {root for (_t, root, _turn) in apps} == {ID(2)}
    assert sorted(turn for (_t, _r, turn) in apps) == [1, 2, 3, 4, 5]


def test_sessions_with_nothing_shared_are_pooled_however_deep_their_prompts():
    lin = Lineage(TPC, k_sessions=2)
    lin.observe_run(chunks(1000.0, list(range(1, 400))))
    lin.observe_run(chunks(1001.0, list(range(1001, 1400))))
    lin.sweep(1100.0)
    templates, apps = take(lin)
    assert templates == {} and set(apps) == {("t-a", None, 1)}
    assert apps[("t-a", None, 1)].tok_first == 2 * 399 * TPC


def test_tokens_of_a_turn_in_progress_are_reported_by_the_next_take_and_not_again():
    lin = Lineage(TPC, k_sessions=2)
    lin.observe_run(chunks(1000.0, [1, 2]))
    _, apps = take(lin)
    assert apps[("t-a", None, 1)].tok_first == 2 * TPC and apps[("t-a", None, 1)].turn_ends == 0
    lin.observe_run(chunks(1001.0, [3], parent=2, depth=2))           # the same turn goes on
    lin.sweep(1100.0)
    _, apps = take(lin)
    assert (apps[("t-a", None, 1)].tok_first, apps[("t-a", None, 1)].turn_ends) == (TPC, 1)


def test_a_session_pushed_out_by_the_session_limit_has_its_turn_closed():
    turns = []
    lin = Lineage(TPC, k_sessions=2, max_sessions=1, on_turn=turns.append)
    lin.observe_run(chunks(1000.0, [1, 2]))
    lin.observe_run(chunks(1001.0, [11, 12]))                         # pushes the first session out
    assert [t.chain for t in turns] == [[H(1), H(2)]]
    assert lin.turns_seen == 1


def test_on_close_reports_every_turn_end_with_the_sessions_anchor():
    closed = []
    lin = Lineage(TPC, k_sessions=2, on_close=lambda key, turn, anchor: closed.append((turn, anchor)))
    lin.observe_run(chunks(1000.0, [1, 2, 101]))
    lin.observe_run(chunks(1001.0, [201], parent=2, depth=2))
    lin.observe_run(chunks(1002.0, [7, 8], parent=6, depth=-1))       # the start of this chain was never seen
    lin.sweep(1100.0)
    assert sorted(closed, key=lambda x: x[1]) == [(1, H(2)), (1, H(2)), (1, H(8))]


def test_the_default_turn_gap_is_five_seconds():
    lin = Lineage(TPC, k_sessions=2)
    lin.observe_run(chunks(1000.0, [1]))
    assert lin.observe_run(chunks(1004.9, [2], parent=1, depth=1))[1] == 1     # slow generation, not a return
    assert lin.observe_run(chunks(1010.0, [3], parent=2, depth=2))[1] == 2



def test_after_a_restart_the_first_batches_may_be_missed_without_pausing(make_collector, deployment_spec):
    c, fwd, clock = make_collector(deployment_spec)
    c.handle(0, 700, payload(1000.0, v_stored([1, 2], salt=SALT_A)))
    # The restarted engine's first three batches went out before its publisher had connected.
    c.handle(0, 3, payload(1100.0, v_stored([21, 22], salt=SALT_A)))
    c.handle(0, 4, payload(1100.5, v_stored([23], parent=22)))
    clock.t = 1200.0
    batch = flush_one(c, fwd)
    assert (batch.tier.restarts, batch.tier.events_dropped) == (1, 3)
    assert not c.classifier.degraded                                     # the cache was empty: nothing to mistake
    assert sum(a.tok_first for a in batch.apps) == 5 * TPC


def test_batches_missed_after_a_restart_are_fetched_from_the_replay_socket(make_collector, deployment_spec, replay_server):
    new = {0: payload(1100.0, v_stored([21, 22], salt=SALT_A)), 1: payload(1100.1, v_stored([23], parent=22)),
           2: payload(1100.2, v_stored([24], parent=23))}
    server = replay_server(new)
    c, fwd, clock = make_collector(deployment_spec, replay_base_port=server.port)
    c.handle(0, 700, payload(1000.0, v_stored([1, 2], salt=SALT_A)))
    c.handle(0, 2, new[2])                                               # the first batch seen after the restart
    server.join(timeout=6.0)
    assert server.requested == [0]
    clock.t = 1200.0
    batch = flush_one(c, fwd)
    assert (batch.tier.restarts, batch.tier.events_dropped, batch.tier.gpu_computed_chunks) == (1, 0, 6)


class RefusingForwarder(FakeForwarder):
    """Answers the next ``refuse_next`` sends the way an analyzer answers a batch it will never accept."""

    def __init__(self):
        super().__init__()
        self.rejected = False
        self.refuse_next = 0

    def send(self, body: bytes) -> bool:
        if self.refuse_next:
            self.refuse_next -= 1
            self.rejected = True
            return False
        self.rejected = False
        return super().send(body)


def test_a_batch_the_analyzer_refuses_for_good_does_not_block_the_ones_behind_it(make_collector, deployment_spec):
    fwd = RefusingForwarder()
    c, _, clock = make_collector(deployment_spec, forwarder=fwd)
    c.handle(0, 0, payload(1000.0, v_stored([1, 2], salt=SALT_A)))
    fwd.down = True                                                      # the analyzer is away: keep and retry
    clock.t = 1005.0
    c.flush()
    assert len(c._backlog) == 1 and c.batches_rejected == 0
    fwd.down = False
    fwd.refuse_next = 1                                                  # it is back, and answers 400 to that batch
    c.handle(0, 1, payload(1006.0, v_stored([3], parent=2)))
    clock.t = 1010.0
    c.flush()
    assert c.batches_rejected == 1 and len(c._backlog) == 0
    assert [b.tier.end_ts for b in fwd.batches()] == [1010.0]            # the next batch went through


def test_forwarder_tells_a_refused_batch_from_an_analyzer_that_is_away(analyzer):
    svc, url = analyzer
    f = Forwarder(url, None, None, None)
    assert f.send(b"\xc1") is False and f.rejected is True               # 400: never acceptable
    unknown = msgspec.msgpack.encode(RecordBatch(deployment="nobody", replica="r", engine="vllm"))
    assert f.send(unknown) is False and f.rejected is False              # 404: the analyzer may learn of it later
    away = Forwarder(f"http://127.0.0.1:{free_port()}", None, None, None)
    assert away.send(b"x") is False and away.rejected is False


# =============================================================================================
# One request arrives as several store events (vLLM v0.34.0)
# =============================================================================================

from fhr3.collector.requests import RequestGrouper  # noqa: E402


def test_grouper_joins_events_that_continue_each_other_into_one_request():
    g = RequestGrouper(link_s=2.0)
    assert g.add(chunks(1000.0, [1, 2, 3])) == []                     # held: more may follow
    assert g.add(chunks(1000.5, [4, 5], parent=3, depth=3)) == []     # the next scheduling step
    assert g.add(chunks(1000.9, [6], parent=5, depth=5)) == []
    assert len(g) == 1
    (request,) = g.take(1003.0)                                       # quiet for more than two seconds
    assert [c.raw for c in request] == [H(h) for h in (1, 2, 3, 4, 5, 6)]
    assert [c.ts for c in request] == [1000.0] * 3 + [1000.5] * 2 + [1000.9]
    assert g.take(1100.0) == [] and len(g) == 0


def test_grouper_keeps_interleaved_requests_apart_and_releases_them_in_start_order():
    g = RequestGrouper(link_s=2.0)
    g.add(chunks(1000.0, [1, 2]))
    g.add(chunks(1000.1, [11, 12]))
    g.add(chunks(1000.4, [13], parent=12, depth=2))
    g.add(chunks(1000.6, [3], parent=2, depth=2))
    done = g.take(1010.0)
    assert [[c.raw for c in r] for r in done] == [[H(1), H(2), H(3)], [H(11), H(12), H(13)]]


def test_grouper_releases_a_request_once_it_has_been_quiet_and_not_before():
    g = RequestGrouper(link_s=2.0)
    g.add(chunks(1000.0, [1, 2]))
    assert g.add(chunks(1001.9, [50])) == []                          # 1.9 s later: the first may still go on
    done = g.add(chunks(1002.1, [60]))                                # 2.1 s after its last event
    assert [[c.raw for c in r] for r in done] == [[H(1), H(2)]]
    # A later event on the same chain is then a request of its own (lineage sees a continuation).
    assert g.add(chunks(1010.0, [3], parent=2, depth=2)) == [[*chunks(1001.9, [50])], [*chunks(1002.1, [60])]]
    assert [[c.raw for c in r] for r in g.take(0.0, everything=True)] == [[H(3)]]


def test_grouper_passes_on_at_once_only_what_is_not_counted():
    g = RequestGrouper(link_s=2.0)
    nobody = chunks(1000.0, [5, 6], tenant=None)                      # not counted at all
    assert g.add(nobody) == [nobody] and len(g) == 0
    named = chunks(1000.0, [1, 2], session="chat-1")                  # a stated session is held like the rest
    assert g.add(named) == [] and len(g) == 1


def test_a_request_whose_first_events_do_not_name_the_session_is_still_that_sessions():
    # SGLang v0.5.23 with its session cache: the events for KV loaded back from the host tier
    # carry no session ID; the events for what the request then computes do.
    g = RequestGrouper(link_s=2.0)
    lin = Lineage(TPC, k_sessions=2)
    first = lin.observe_run(chunks(1000.0, [1, 2, 3], session="chat-1"))
    assert g.add(chunks(1100.0, [1, 2, 3], kind=RELOAD)) == []        # loaded back: no session on the event
    assert g.add(chunks(1100.1, [4], parent=3, depth=3, session="chat-1")) == []
    (request,) = g.take(1110.0)
    assert [c.raw for c in request] == [H(1), H(2), H(3), H(4)]
    assert lin.observe_run(request)[:2] == (first[0], 2)              # one request, the session's second turn
    lin.sweep(1200.0)
    templates, apps = take(lin)
    assert templates == {}                                            # its history stayed private
    assert apps[("t-a", None, 2)].tok_reloaded == 3 * TPC and apps[("t-a", None, 2)].tok_first == TPC


def test_grouper_keeps_two_requests_that_end_on_the_same_chunk_and_is_bounded():
    g = RequestGrouper(link_s=2.0, max_pending=2)
    g.add(chunks(1000.0, [1, 2]))
    done = g.add(chunks(1000.1, [1, 2]))                              # the same prompt again, concurrently
    assert len(done) == 1 and len(g) == 1
    g.add(chunks(1000.2, [11]))
    done = g.add(chunks(1000.3, [21]))                                # a third pending request: the oldest goes
    assert [[c.raw for c in r] for r in done] == [[H(1), H(2)]]
    assert len(g) == 2


def recompute_in_steps(c, seq, t, hashes, steps, salt=SALT_A, gap=0.45):
    """What vLLM sends when a prompt is prefilled over several scheduling steps: one BlockStored
    per step, each starting where the previous one ended."""
    at, parent = 0, None
    for n in steps:
        part = hashes[at:at + n]
        c.handle(0, seq, payload(t, v_stored(part, parent=parent, salt=salt if parent is None else None)))
        seq, t, at, parent = seq + 1, t + gap, at + n, part[-1]
    return seq


def test_a_returning_session_recomputed_over_several_steps_is_one_turn_of_that_session(make_collector, deployment_spec, tmp_path):
    # vLLM v0.34.0 stores a long prompt over several scheduling steps: here a 237-block prompt
    # arrives as three events of 21, 128 and 88 blocks, 0.45 s apart. Its history has been evicted,
    # so the first two events re-store the middle of the session's chain, far from its tail.
    capture = tmp_path / "capture.jsonl"
    c, fwd, clock = make_collector(deployment_spec, capture_path=str(capture), k_sessions=2)
    history = list(range(1, 237))                                     # 236 chunks
    seq = recompute_in_steps(c, 0, 1000.0, history, [236])
    c.handle(0, seq, payload(1001.0, removed(history, "GPU")))        # all of it is evicted
    seq += 1
    clock.t = 1050.0
    c.flush()
    # The session returns 100 s later with one more chunk; the engine computes everything again.
    seq = recompute_in_steps(c, seq, 1100.0, history + [237], [21, 128, 88])
    clock.t = 1200.0
    batch = flush_one(c, fwd)

    lines = [json.loads(line) for line in capture.read_text().splitlines()]
    assert [(len(x["chain"]), x["turn"]) for x in lines] == [(236, 1), (237, 2)]
    assert lines[0]["session"] == lines[1]["session"]                 # one session, not three more
    assert batch.templates == []                                      # its history stayed private
    apps = by_key(batch.apps)
    assert set(apps) == {("t-a", None, 1), ("t-a", None, 2)}
    assert apps[("t-a", None, 1)].returned == vec((3, 1))             # back after 100 s
    second = apps[("t-a", None, 2)]
    assert (second.tok_recomputed, second.tok_first, second.turn_ends) == (236 * TPC, TPC, 1)


def test_without_grouping_the_same_events_would_have_split_the_session():
    # The reason for RequestGrouper, shown on Lineage alone: event by event, the first steps look
    # like other sessions on a shared prefix.
    lin = Lineage(TPC, k_sessions=2)
    first = lin.observe_run(chunks(1000.0, list(range(1, 11))))
    a = lin.observe_run(chunks(1100.0, [1, 2, 3], kind=RECOMPUTE))
    b = lin.observe_run(chunks(1100.5, [4, 5, 6, 7], parent=3, depth=3, kind=RECOMPUTE))
    assert a[0] != first[0] and b[0] != first[0]
    # As one request, it is the first session's second turn.
    lin = Lineage(TPC, k_sessions=2)
    first = lin.observe_run(chunks(1000.0, list(range(1, 11))))
    whole = chunks(1100.0, list(range(1, 12)), kind=[RECOMPUTE] * 10 + [FIRST])
    assert lin.observe_run(whole)[:2] == (first[0], 2)


def test_tail_slack_lets_a_returning_turn_replace_the_last_chunk(make_collector, deployment_spec, monkeypatch, tmp_path):
    # A Mooncake trace's last chunk is a partial block, so the next turn replaces it. An engine
    # reports full blocks only, which is why the default is 0.
    def sessions(slack):
        lin = Lineage(TPC, k_sessions=2, tail_slack=slack)
        one = lin.observe_run(chunks(1000.0, [1, 2, 3, 4]))
        two = lin.observe_run(chunks(1100.0, [40, 5], parent=3, depth=3))   # chunk 4 became chunk 40
        return one[0] == two[0]

    assert sessions(0) is False and sessions(1) is True
    assert CollectorConfig(deployment=deployment_spec, replica="r", analyzer_url="http://x").tail_slack == 0
    dep = tmp_path / "deployment.json"
    dep.write_text(json.dumps({"name": "d", "model_id": "m", "block_size": 16}))
    for name in [n for n in os.environ if n.startswith("FHR3_")]:
        monkeypatch.delenv(name)
    monkeypatch.setenv("FHR3_DEPLOYMENT_FILE", str(dep))
    monkeypatch.setenv("FHR3_ANALYZER_URL", "http://analyzer:8080")
    monkeypatch.setenv("FHR3_TAIL_SLACK", "1")
    monkeypatch.setenv("FHR3_RUN_LINK_S", "3.5")
    monkeypatch.setenv("FHR3_EVENT_DUMP_PATH", "/work/events.jsonl")
    cfg = CollectorConfig.from_env()
    assert (cfg.tail_slack, cfg.run_link_s, cfg.event_dump_path) == (1, 3.5, "/work/events.jsonl")


def test_the_event_dump_holds_every_frame_and_is_off_by_default(make_collector, deployment_spec, tmp_path):
    c, fwd, clock = make_collector(deployment_spec)
    assert c._dump is None
    dump = tmp_path / "events.jsonl"
    c, fwd, clock = make_collector(deployment_spec, event_dump_path=str(dump))
    first = payload(1000.0, v_stored([1, 2], salt=SALT_A))
    c.handle(0, 0, first)
    c.handle(0, 0, first)                                             # a duplicate is still a frame
    c.handle(0, 1, b"\xc1 not msgpack")
    c._dump.close()
    rows = [json.loads(line) for line in dump.read_text().splitlines()]
    assert [(r["rank"], r["seq"], r["replaying"]) for r in rows] == [(0, 0, False), (0, 0, False), (0, 1, False)]
    assert base64.b64decode(rows[0]["payload"]) == first


def test_sessions_of_two_replicas_do_not_collide_when_their_captures_are_merged(keys_file, deployment_spec,
                                                                                sglang_spec, tmp_path):
    # Each collector numbers its sessions from one, so without the replica in the ID the merged
    # capture of two replicas would put different conversations into one "session".
    def capture_of(replica: str, spec, event) -> list[dict]:
        path = tmp_path / f"{replica}-{spec.engine}-{len(list(tmp_path.iterdir()))}.jsonl"
        cfg = CollectorConfig(deployment=spec, replica=replica, analyzer_url="http://127.0.0.1:9",
                              keys_path=keys_file, replay_base_port=None, capture_path=str(path), turn_gap_s=2.0)
        clock = Clock(1000.0)
        c = Collector(cfg, forwarder=FakeForwarder(), clock=clock)
        c.handle(0, 0, payload(1000.0, event))
        clock.t = 1100.0
        c.flush()
        c._capture.close()
        return [json.loads(line) for line in path.read_text().splitlines()]

    plain = v_stored([1, 2], salt=SALT_A)                               # vLLM: no session on the event
    a, b = capture_of("pod-a", deployment_spec, plain), capture_of("pod-b", deployment_spec, plain)
    assert a[0]["chain"] == b[0]["chain"]                              # the same chunks, the same prefix IDs
    assert a[0]["session"] != b[0]["session"]                          # but each replica's own session
    assert capture_of("pod-a", deployment_spec, plain)[0]["session"] == a[0]["session"]   # stable for one replica
    named = s_stored([1, 2], salt=SALT_A, session_id="chat-7")         # SGLang: the engine names the session
    one, two = capture_of("pod-a", sglang_spec, named), capture_of("pod-b", sglang_spec, named)
    assert one[0]["session"] == two[0]["session"]                      # the same session on every replica


def test_event_and_replay_port_ranges_may_not_overlap(deployment_spec):
    """vLLM adds a data-parallel rank's number to both ports. With 5557 and 5558, rank 1 would
    publish its events on rank 0's replay port."""
    import pytest

    def cfg(**kw):
        return CollectorConfig(deployment=deployment_spec, replica="r", analyzer_url="http://x", **kw)

    assert cfg().replay_base_port - cfg().base_port >= 64               # the default leaves room for many ranks
    assert cfg(base_port=5557, replay_base_port=5558).ranks == 1        # one rank: adjacent ports are fine
    with pytest.raises(ValueError, match="overlap"):
        cfg(base_port=5557, replay_base_port=5558, ranks=2)
    with pytest.raises(ValueError, match="overlap"):
        cfg(base_port=5560, replay_base_port=5557, ranks=4)
    assert cfg(base_port=5557, replay_base_port=5559, ranks=2).ranks == 2
    assert cfg(base_port=5557, replay_base_port=None, ranks=8).ranks == 8   # no replay socket: nothing to collide with
    with pytest.raises(ValueError):
        cfg(ranks=0)


def test_rendered_engine_settings_keep_the_replay_port_clear_of_the_event_ports():
    import re
    from fhr3.configurator.render import EVENTS
    port = lambda url: int(re.search(r":(\d+)$", url).group(1))        # noqa: E731
    assert port(EVENTS["replay_endpoint"]) - port(EVENTS["endpoint"]) >= 64
    assert port(EVENTS["replay_endpoint"]) == CollectorConfig.replay_base_port
    assert port(EVENTS["endpoint"]) == CollectorConfig.base_port


def test_the_pause_after_an_unrecoverable_gap_is_configurable(tmp_path, monkeypatch, deployment_spec):
    """The ten-minute pause after a loss that cannot be replayed costs the capture every request
    sent while it lasts. An operator who prefers a shorter pause can set one."""
    assert CollectorConfig(deployment=deployment_spec, replica="r", analyzer_url="http://x").refill_window_s == 600.0
    dep = tmp_path / "deployment.json"
    dep.write_text(json.dumps({"name": "d", "model_id": "m", "block_size": 16}))
    for name in [n for n in os.environ if n.startswith("FHR3_")]:
        monkeypatch.delenv(name)
    monkeypatch.setenv("FHR3_DEPLOYMENT_FILE", str(dep))
    monkeypatch.setenv("FHR3_ANALYZER_URL", "http://x")
    monkeypatch.setenv("FHR3_REFILL_WINDOW_S", "120")
    assert CollectorConfig.from_env().refill_window_s == 120.0


def test_the_configured_pause_reaches_the_classifier(make_collector, deployment_spec):
    c, _fwd, _clock = make_collector(deployment_spec, refill_window_s=45.0)
    assert c.classifier._refill_window == 45.0


def test_the_collector_publishes_its_counters_and_the_policys_for_a_scraper(make_collector, deployment_spec, tmp_path):
    """Beside each engine, the collector is where FHR's engine-side counters can be scraped in the
    Prometheus format: what it received and passed on, and what FHR's cache policy did."""
    import urllib.request

    from fhr3.collector.service import MetricsServer

    def series(page):
        return {line.rsplit(" ", 1)[0]: float(line.rsplit(" ", 1)[1]) for line in page.splitlines() if line and not line.startswith("#")}

    stats = tmp_path / "policy_stats.json"
    c, fwd, clock = make_collector(deployment_spec, policy_stats_path=str(stats))
    m = series(c.metrics_page())
    assert m["fhr_policy_active"] == 0 and "fhr_policy_requests_total" not in m          # the policy has written nothing
    assert m["fhr_collector_event_batches_total"] == 0 and m["fhr_collector_backlog_batches"] == 0
    assert m[f'fhr_collector_info{{deployment="{deployment_spec.name}",engine="{deployment_spec.engine}",replica="pod-0",version="{fhr3.__version__}"}}'] == 1
    stats.write_text(json.dumps({"requests": 130, "stores_skipped": 7, "evicted": 41, "released_evicted": 5, "returns_after_done": 2,
                                 "done_marks": 11, "templates_aged": 3, "sessions": 4, "templates": 6, "held_chunks": 9,
                                 "over_budget_sessions": 0, "degraded": False, "written_at": clock() - 20.0}))
    flush_one(c, fwd)
    m = series(c.metrics_page())
    assert m["fhr_policy_active"] == 1 and m["fhr_policy_stats_age_seconds"] == 20.0
    assert (m["fhr_policy_requests_total"], m["fhr_policy_stores_refused_total"], m["fhr_policy_evicted_chunks_total"]) == (130, 7, 41)
    assert (m["fhr_policy_evicted_released_chunks_total"], m["fhr_policy_returns_after_end_total"], m["fhr_policy_ended_sessions_total"]) == (5, 2, 11)
    assert (m["fhr_policy_sessions"], m["fhr_policy_shared_chunks"], m["fhr_policy_held_chunks"], m["fhr_policy_degraded"]) == (4, 6, 9, 0)
    assert m["fhr_collector_record_batches_sent_total"] == 1 and m["fhr_collector_record_batches_rejected_total"] == 0
    clock.t += 500.0                                                                       # the engine stopped writing
    assert series(c.metrics_page())["fhr_policy_active"] == 0

    server = MetricsServer("127.0.0.1", 0, c.metrics_page)
    server.start()
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{server.port}/metrics", timeout=5) as r:
            assert r.headers["Content-Type"] == "text/plain; version=0.0.4; charset=utf-8"
            assert "# TYPE fhr_policy_requests_total counter" in r.read().decode()
        with urllib.request.urlopen(f"http://127.0.0.1:{server.port}/healthz", timeout=5) as r:
            assert r.status == 200
        try:
            urllib.request.urlopen(f"http://127.0.0.1:{server.port}/anything-else", timeout=5)
            raise AssertionError("expected 404")
        except urllib.error.HTTPError as e:
            assert e.code == 404
    finally:
        server.stop()
    assert c.cfg.metrics_port == 0                                                         # off unless FHR3_METRICS_PORT is set


# =============================================================================================
# What is left to gain, and why
#
# The counts by application say how much was computed again and not why, and they leave out every
# chunk two sessions share until twenty do. These tests protect the counts that close that gap,
# from the engine's events to the batch a collector sends.
# =============================================================================================

@pytest.fixture
def gpu_only(keyring, clock) -> Classifier:
    """A pod with no host memory or storage for KV blocks (Dynamo's pods as HyperPod creates them)."""
    spec = DeploymentSpec(name="gpu-only", model_id="meta/llama-test", block_size=4, gpu_cache_tokens=4000)
    return Classifier(spec, lambda: keyring, clock=clock)


def test_a_recomputed_chunk_names_the_tier_that_let_it_go_and_when(classifier):
    """An eviction leaves more than "it is gone": the tier and the time are kept, so a chunk host
    memory evicted, one storage removed and one never written below the GPU are three different
    findings."""
    run_of(classifier, gpu([1, 2, 3, 4]), ts=1000.0)
    run_of(classifier, lower([1, 2], TIER_HOST), lower([3], TIER_STORAGE), ts=1001.0)
    run_of(classifier, Removed([1, 2, 3, 4], TIER_GPU), ts=1100.0)
    run_of(classifier, Removed([2], TIER_HOST), ts=1200.0)
    run_of(classifier, Removed([3], TIER_STORAGE), ts=1300.0)
    (run,) = run_of(classifier, gpu([1, 2, 3, 4]), ts=1400.0)
    assert [(c.kind, c.cause, c.evicted_at) for c in run] == [
        (RELOAD, None, None), (RECOMPUTE, HOST_EVICTED, 1200.0), (RECOMPUTE, STORAGE_EVICTED, 1300.0),
        (RECOMPUTE, NEVER_STORED, 1100.0)]
    assert {c.cause for c in run if c.kind == RECOMPUTE} <= set(LOST_CAUSES)


def test_host_memory_that_dropped_a_chunk_before_gpu_memory_did_is_still_the_cause(classifier):
    """With host memory about the size of the GPU's own KV room either tier may let a chunk go
    first. The cause is the lowest tier that held it either way, because its remedy is the one
    that applies: more host memory would have kept it."""
    run_of(classifier, gpu([1]), ts=1000.0)
    run_of(classifier, lower([1], TIER_HOST), ts=1001.0)
    run_of(classifier, Removed([1], TIER_HOST), ts=1050.0)       # host memory first
    run_of(classifier, Removed([1], TIER_GPU), ts=1300.0)        # GPU memory later
    (run,) = run_of(classifier, gpu([1]), ts=1400.0)
    assert (run[0].kind, run[0].cause, run[0].evicted_at) == (RECOMPUTE, HOST_EVICTED, 1050.0)
    # Its next life is judged afresh: this time it never reached host memory.
    run_of(classifier, Removed([1], TIER_GPU), ts=1500.0)
    (run,) = run_of(classifier, gpu([1]), ts=1600.0)
    assert (run[0].cause, run[0].evicted_at) == (NEVER_STORED, 1500.0)


def test_on_a_pod_without_a_lower_tier_the_cause_is_eviction_from_gpu_memory(gpu_only):
    """"Never stored" comes with advice to change an engine setting. A pod that has no host memory
    for KV blocks at all must not get it: its chunks were evicted from GPU memory, the only place."""
    run_of(gpu_only, gpu([1, 2]), ts=1000.0)
    run_of(gpu_only, Removed([1, 2], TIER_GPU), ts=1100.0)
    (run,) = run_of(gpu_only, gpu([1, 2]), ts=1200.0)
    assert [(c.kind, c.cause, c.evicted_at) for c in run] == [(RECOMPUTE, GPU_EVICTED, 1100.0)] * 2
    # From the first store on host memory the pod is known to have a lower tier.
    run_of(gpu_only, lower([9], TIER_HOST))
    run_of(gpu_only, Removed([1], TIER_GPU), ts=1300.0)
    (run,) = run_of(gpu_only, gpu([1]), ts=1400.0)
    assert run[0].cause == NEVER_STORED


def test_a_store_fhrs_policy_declined_is_not_read_as_never_stored(deployment_spec, keyring, clock):
    """A store FHR's own policy refused must not read as "never stored", which comes with advice
    to change a vLLM setting. Once the policy names what it declined, the cause says so, and the
    older "never written by the engine" mark is not set."""
    c = Classifier(deployment_spec, lambda: keyring, clock=clock, refused_capacity=2)
    run_of(c, gpu([1, 2, 3, 4]), ts=1000.0)
    run_of(c, lower([1], TIER_HOST), ts=1001.0)
    c.mark_refused([H(2), 4])                                    # canonical bytes or the engine's own form
    run_of(c, Removed([1, 2, 3, 4], TIER_GPU), ts=1100.0)
    run_of(c, Removed([1], TIER_HOST), ts=1150.0)
    (run,) = run_of(c, gpu([1, 2, 3, 4]), ts=1200.0)
    assert [(x.cause, x.unstored) for x in run] == [(HOST_EVICTED, False), (REFUSED, False), (NEVER_STORED, True),
                                                    (REFUSED, False)]
    # A refusal explains one loss. Lost again without a new refusal, the chunk is "never stored".
    run_of(c, Removed([2], TIER_GPU), ts=1300.0)
    assert run_of(c, gpu([2], parent=1), ts=1400.0)[0][0].cause == NEVER_STORED
    # A chunk that reached host memory after all is no longer a refusal.
    c.mark_refused([3])
    run_of(c, lower([3], TIER_HOST), ts=1500.0)
    run_of(c, Removed([3], TIER_GPU), Removed([3], TIER_HOST), ts=1600.0)
    assert run_of(c, gpu([3], parent=2), ts=1700.0)[0][0].cause == HOST_EVICTED
    # What is remembered is bounded: of three refusals the oldest is forgotten.
    c.mark_refused([21, 22, 23])
    run_of(c, gpu([21, 22, 23]), ts=1800.0)
    run_of(c, Removed([21, 22, 23], TIER_GPU), ts=1900.0)
    (run,) = run_of(c, gpu([21, 22, 23]), ts=2000.0)
    assert [x.cause for x in run] == [NEVER_STORED, REFUSED, REFUSED]


def test_a_chunk_lost_to_a_restart_or_a_cleared_cache_is_not_blamed_on_a_tier(classifier, clock):
    """A restart empties GPU and host memory at once. Read as an eviction it would be charged to a
    tier's size, and no amount of memory avoids it."""
    run_of(classifier, gpu([1, 2]), ts=1000.0)
    run_of(classifier, lower([1], TIER_HOST), ts=1001.0)
    clock.t = 1500.0
    classifier.mark_restart()                                    # GPU and host memory are empty
    (run,) = run_of(classifier, gpu([1, 2]), ts=1600.0)
    assert [(c.kind, c.cause, c.evicted_at) for c in run] == [(RECOMPUTE, RESET, 1500.0)] * 2
    run_of(classifier, Cleared(), ts=1700.0)                     # the engine's cache was reset on request
    (run,) = run_of(classifier, gpu([1, 2]), ts=1800.0)
    assert [(c.kind, c.cause, c.evicted_at) for c in run] == [(RECOMPUTE, RESET, 1700.0)] * 2


def test_an_evictions_time_and_tier_cost_no_memory_per_chunk(classifier):
    """vLLM publishes one event per evicted block; a (time, tier) pair of its own for each would
    add 56 bytes to every remembered chunk, and the collector's memory would grow with them. All
    chunks removed in one batch share one pair."""
    run_of(classifier, gpu([1, 2, 3]))
    run_of(classifier, lower([3], TIER_HOST))
    run_of(classifier, Removed([1], TIER_GPU), Removed([2], TIER_GPU), Removed([3], TIER_GPU), Removed([3], TIER_HOST),
           ts=1100.0)
    scope = classifier._scopes[(0, 0)]
    notes = [scope.removed.get(H(h)) for h in (1, 2, 3)]
    assert notes[0] == (1100.0, TIER_GPU) and notes[0] is notes[1] is notes[2]
    assert scope.lower_removed.get(H(3)) == (1100.0, TIER_HOST)
    run_of(classifier, Removed([1], TIER_GPU), ts=1200.0)        # another batch, another time
    assert scope.removed.get(H(1)) == (1200.0, TIER_GPU) and scope.removed.get(H(2)) is notes[1]


def test_computed_chunks_that_no_run_carries_are_counted_so_the_report_can_say_what_it_is_short_of(
        deployment_spec, keyring, clock):
    """The pod's own count includes chunks no application can be charged with: no tenant, too deep,
    or computed while the collector was paused. Counted apart, they explain a difference in the check
    against the pods' counters instead of hiding in it."""
    c = Classifier(dataclasses.replace(deployment_spec, max_depth=1), lambda: keyring, clock=clock)
    run_of(c, gpu([1, 2, 3, 4]))                                 # chunks 3 and 4 are deeper than is tracked
    run_of(c, gpu([11, 12], salt="somebody-else"))               # a tenant nobody mapped
    run_of(c, gpu([1, 2]))                                       # reuse: nothing computed
    assert c.take_unattributed() == 4 and c.take_unattributed() == 0
    c.mark_gap()
    assert run_of(c, gpu([21, 22])) == []                        # paused after lost events
    assert c.take_unattributed() == 2
    assert c.take_counters()[0] == 8                             # the pod's count holds all of them


# -- lineage: every chunk, by class, by how it was obtained, by cause and idle time ---------------

def gain(lin: Lineage) -> dict:
    """Lineage's rows of "what is left to gain" since the last take, by (tenant, application)."""
    lin.take(fake_id)
    return {(g.tenant, g.root): g for g in lin.take_gain()}


def cell(g: GainDelta, cls: str, kind: str) -> int:
    return g.counts()[CLASSES.index(cls) * len(KINDS) + KINDS.index(kind)]


def lost(g: GainDelta, cause: str) -> list[int]:
    """Recomputed tokens of one cause, per idle-time bucket."""
    row = LOST_CAUSES.index(cause) * N_IDLE
    return (g.lost or [0] * (len(LOST_CAUSES) * N_IDLE))[row:row + N_IDLE]


def computed(g: GainDelta) -> int:
    return sum(cell(g, cls, kind) for cls in CLASSES for kind in (FIRST, RECOMPUTE))


def because(run: list[Chunk], cause: str) -> list[Chunk]:
    """The run with the cause the classifier would have set on its computed chunks."""
    for c in run:
        if c.kind in (FIRST, RECOMPUTE):
            c.cause = cause
    return run


def in_bucket(tokens: int, bucket: int) -> list[int]:
    return [tokens if i == bucket else 0 for i in range(N_IDLE)]


def test_a_chunk_two_sessions_share_stays_in_the_applications_counts():
    """A chunk used by two conversations leaves the older per-application counts and is reported
    there only once twenty share it. Here two conversations share two chunks and one computes
    them again: the older counts show nothing of that, the gain rows all of it."""
    lin = Lineage(TPC, k_sessions=20)
    lin.observe_run(chunks(1000.0, [1, 2, 101]))
    lin.observe_run(chunks(1010.0, [1, 2, 201], kind=[RECOMPUTE, RECOMPUTE, FIRST]))
    lin.sweep(1100.0)
    templates, apps = take(lin)
    assert templates == {} and sum(a.tok_recomputed for a in apps.values()) == 0     # the older counts: lost
    (g,) = lin.take_gain()
    assert (g.tenant, g.root) == ("t-a", None)
    assert cell(g, "few", RECOMPUTE) == 2 * TPC and cell(g, "private", FIRST) == 4 * TPC
    assert computed(g) == 6 * TPC                                                    # every chunk that was computed


def test_every_chunk_is_counted_in_one_of_three_classes_under_its_requests_application():
    """Private to one session, shared by a few, template (k sessions or more): the class a chunk has
    when it is used, and every use of it under the application of the request that used it."""
    lin = Lineage(TPC, k_sessions=3)
    lin.observe_run(chunks(1000.0, [1, 2, 101]))                      # one conversation: private
    lin.observe_run(chunks(1010.0, [102], parent=2, depth=2))         # a second builds on chunks 1 and 2: shared by a few
    lin.observe_run(chunks(1020.0, [103], parent=2, depth=2))         # a third: a template from here on (k = 3)
    lin.observe_run(chunks(1030.0, [1, 2, 104], kind=[RELOAD, RECOMPUTE, FIRST]))   # a fourth loads one and computes one again
    lin.sweep(1100.0)
    rows = gain(lin)
    assert set(rows) == {("t-a", ID(2))}                              # the four conversations' application
    g = rows[("t-a", ID(2))]
    assert [cell(g, "private", k) for k in KINDS] == [6 * TPC, 0, 0, 0]
    assert [cell(g, "few", k) for k in KINDS] == [0, 2 * TPC, 0, 0]                 # served from GPU memory, no event
    assert [cell(g, "template", k) for k in KINDS] == [0, 2 * TPC, TPC, TPC]
    assert sum(g.by_class) == 12 * TPC and g.unclassed == 0           # 3 + 3 + 3 + 3 chunks used: none fell out


@pytest.mark.parametrize("idle_s, bucket", [(59.0, 0), (60.0, 1), (299.0, 1), (300.0, 2), (899.0, 2), (900.0, 3),
                                            (3599.0, 3), (3600.0, 4), (90_000.0, 4)])
def test_recomputed_tokens_are_counted_by_cause_and_by_how_long_the_chunk_had_been_idle(idle_s, bucket):
    """Under 1 minute, 1 to 5, 5 to 15, 15 to 60, over 60. Set beside how long a tier keeps an unused
    chunk, the buckets say what a tier twice the size would have kept, without a replay."""
    lin = Lineage(TPC, k_sessions=3)
    lin.observe_run(chunks(1000.0, [1, 2]))
    lin.observe_run(because(chunks(1000.0 + idle_s, [1, 2], kind=RECOMPUTE), HOST_EVICTED))
    (g,) = gain(lin).values()
    assert lost(g, HOST_EVICTED) == in_bucket(2 * TPC, bucket)
    assert sum(g.lost) == cell(g, "private", RECOMPUTE) == 2 * TPC    # every recomputed token has a cause


def test_idle_time_runs_from_the_last_request_that_used_the_chunk_not_from_its_store():
    """A conversation's history is served from GPU memory turn after turn with no event. Measured
    from the store, its first chunks would look idle for the whole conversation."""
    lin = Lineage(TPC, k_sessions=3)
    lin.observe_run(chunks(1000.0, [1, 2]))
    lin.observe_run(chunks(1500.0, [3], parent=2, depth=2))           # turn 2 uses chunks 1 and 2 from cache
    lin.observe_run(chunks(2000.0, [4], parent=3, depth=3))           # turn 3 uses 1, 2 and 3
    lin.observe_run(because(chunks(2030.0, [1, 2, 3, 4, 5], kind=[RECOMPUTE] * 4 + [FIRST]), GPU_EVICTED))
    (g,) = gain(lin).values()
    assert lost(g, GPU_EVICTED) == in_bucket(4 * TPC, 0)              # 30 s, though chunk 1 was stored 1,030 s before
    # A chunk lineage has no memory of was computed before all the same; how long ago is not known.
    lin.observe_run(because(chunks(3000.0, [7], kind=RECOMPUTE), NEVER_STORED))
    assert lost(gain(lin)[("t-a", None)], NEVER_STORED) == in_bucket(TPC, IDLE_UNKNOWN)


def test_a_chunks_last_use_is_kept_as_one_reference_to_the_events_time():
    """What idle time costs: one slot (8 bytes) on each remembered chunk, pointing at the float all
    chunks of the event batch share. No dictionary per chunk, no float per chunk."""
    lin = Lineage(TPC, k_sessions=3)
    run = chunks(1234.5, [1, 2, 3])
    lin.observe_run(run)
    held = [lin._chunks[H(h)] for h in (1, 2, 3)]
    assert all(ci.last is run[0].ts for ci in held)
    assert "last" in type(held[0]).__slots__ and not hasattr(held[0], "__dict__")


def test_a_requests_cached_beginning_is_counted_as_served_from_gpu_memory_once_per_turn():
    """Neither engine reports a hit in GPU memory. Without these tokens "tokens used" would be the
    computed ones alone, and an application that reuses nearly everything would look like one that
    reuses nothing."""
    lin = Lineage(TPC, k_sessions=3, turn_gap_s=5.0)
    lin.observe_run(chunks(1000.0, [1, 2, 3]))
    lin.observe_run(chunks(1100.0, [4], parent=3, depth=3))           # turn 2: three chunks from cache, one new
    lin.observe_run(chunks(1101.0, [5], parent=4, depth=4))           # the same turn goes on
    (g,) = gain(lin).values()
    assert [cell(g, "private", k) for k in KINDS] == [5 * TPC, 3 * TPC, 0, 0]
    # With vLLM told to report reuse, the hits arrive as events from the prompt's first chunk on: once, not twice.
    lin.observe_run(chunks(1200.0, [1, 2, 3, 4, 5, 6], kind=[REUSE] * 5 + [FIRST]))
    (g,) = gain(lin).values()
    assert [cell(g, "private", k) for k in KINDS] == [TPC, 5 * TPC, 0, 0]


def test_the_part_of_a_cached_beginning_that_is_no_longer_remembered_is_still_counted():
    """The collector remembers a bounded number of chunks. What it has forgotten of a prompt's cached
    beginning cannot be put in a class, but it was used: it is counted, apart."""
    lin = Lineage(TPC, k_sessions=3, max_chunks=3)
    lin.observe_run(chunks(1000.0, [1, 2, 3, 4]))                     # room for three: chunk 1 is forgotten
    lin.observe_run(chunks(1100.0, [5], parent=4, depth=4))           # four chunks from cache; three are known
    (g,) = gain(lin).values()
    assert cell(g, "private", REUSE) == 3 * TPC and g.unclassed == TPC
    assert sum(g.by_class) + g.unclassed == 9 * TPC                   # 4 + 5 chunks used


def test_first_computed_tokens_say_whether_the_fleet_had_computed_them_before():
    """"First" is judged on each pod by itself. The service asks the fleet's filter and marks each
    first chunk new or computed elsewhere; with no filter to ask, the chunk says so too."""
    lin = Lineage(TPC, k_sessions=3)
    run = chunks(1000.0, [1, 2, 3])
    run[0].cause, run[1].cause = NEW, ELSEWHERE                       # the third was not tested
    lin.observe_run(run)
    (g,) = gain(lin).values()
    assert (cell(g, "private", FIRST), g.elsewhere, g.untested) == (3 * TPC, TPC, TPC)


def test_gain_rows_are_named_like_the_application_rows_and_are_deltas():
    """One naming for both kinds of row, so the analyzer can set them side by side, and the same
    privacy rule: a chunk fewer than k sessions share is never named."""
    lin = Lineage(TPC, k_sessions=2)
    lin.observe_run(chunks(1000.0, [1, 2, 101]))
    lin.observe_run(chunks(1001.0, [102], parent=2, depth=2))         # chunks 1 and 2 now have two sessions
    lin.observe_run(chunks(1002.0, [11, 12]))                         # an application of one session
    lin.observe_run(chunks(1003.0, [21], tenant="t-b"))
    lin.sweep(1100.0)
    _, apps = take(lin)
    rows = {(g.tenant, g.root): g for g in lin.take_gain()}
    assert set(rows) == {("t-a", ID(2)), ("t-a", None), ("t-b", None)} == {(t, r) for (t, r, _turn) in apps}
    assert computed(rows[("t-a", ID(2))]) == 4 * TPC and computed(rows[("t-a", None)]) == 2 * TPC
    assert {g.root for g in rows.values()} <= {None, ID(2)}           # no chunk below the bar is named
    assert lin.take_gain() == []                                      # handed over once
    take(lin)
    assert lin.take_gain() == []                                      # and nothing new since


def test_tokens_of_a_turn_in_progress_are_in_the_next_gain_rows_and_not_again():
    """A long request must not hold its tokens back until it ends, and must not be counted twice
    when it does."""
    lin = Lineage(TPC, k_sessions=3)
    lin.observe_run(chunks(1000.0, [1, 2]))
    (g,) = gain(lin).values()                                         # the turn is still open
    assert computed(g) == 2 * TPC
    lin.observe_run(chunks(1001.0, [3], parent=2, depth=2))
    lin.sweep(1100.0)
    (g,) = gain(lin).values()
    assert computed(g) == TPC


def test_gain_rows_nobody_fetched_are_merged_not_piled_up():
    """A caller that takes the older records and never asks for these must not make them grow:
    what waits is one row per application."""
    lin = Lineage(TPC, k_sessions=3)
    for turn in range(50):
        lin.observe_run(chunks(1000.0 + 10.0 * turn, [turn + 1], parent=turn or None, depth=turn))
        take(lin)
    assert len(lin._gain_out) == 1
    (g,) = lin.take_gain()
    assert cell(g, "private", FIRST) == 50 * TPC and cell(g, "private", REUSE) == sum(range(50)) * TPC


def test_events_that_arrive_after_their_turn_was_closed_are_still_counted():
    """The collector's clock closes a turn; an event stamped by the engine a moment earlier can
    arrive after that. Left to wait for a next turn, its tokens would be lost with a session that
    never has one."""
    lin = Lineage(TPC, k_sessions=3, turn_gap_s=5.0)
    lin.observe_run(chunks(1000.0, [1, 2]))
    lin.sweep(1010.0)                                                 # closed
    lin.observe_run(chunks(1003.0, [3], parent=2, depth=2))           # the same turn, by the engine's time
    lin.sweep(1000.0 + IDLE_FORGET_S + 100.0)                         # the session is forgotten
    _, apps = take(lin)
    assert (apps[("t-a", None, 1)].tok_first, apps[("t-a", None, 1)].turn_ends) == (3 * TPC, 1)
    (g,) = lin.take_gain()
    assert cell(g, "private", FIRST) == 3 * TPC


# -- the service: what a collector sends ----------------------------------------------------------

def gain_batches(fwd) -> list:
    return [gain_batch_decoder.decode(b) for b in fwd.sent]


def test_the_collector_sends_what_is_left_to_gain_and_an_older_analyzer_still_reads_the_batch(make_collector, deployment_spec, tenant_keys):
    """From engine events to the batch on the wire: every chunk in a row or counted as chargeable to
    nobody, the new fields optional, and nothing but counts and prefix IDs in them."""
    c, fwd, clock = make_collector(deployment_spec)
    pid = lambda tenant, h: prefix_id(tenant_keys[tenant], deployment_spec.fingerprint(), H(h))     # noqa: E731
    for seq, body in vllm_stream():
        c.handle(0, seq, body)
    c.handle(0, 4, payload(1050.0, removed([A3, A4, A5], "GPU")))            # conversation 1's own chunks are evicted
    c.handle(0, 5, payload(1090.0, v_stored([A3, A4, A5], parent=T2)))       # and computed again 50 s after their last use
    clock.t = 1100.0
    c.flush(final=True)
    (batch,) = gain_batches(fwd)
    rows = {(g.tenant, g.root): g for g in batch.gain}
    assert set(rows) == {("t-a", pid("t-a", T2)), ("t-b", None)}
    g = rows[("t-a", pid("t-a", T2))]
    assert [cell(g, "private", k) for k in KINDS] == [7 * TPC, 2 * TPC, 0, 3 * TPC]   # reused: A3, A4 on its second turn
    assert cell(g, "template", REUSE) == 6 * TPC                             # two sessions share it (k = 2); used from cache three times
    assert lost(g, NEVER_STORED) == in_bucket(3 * TPC, 0)                    # the fixture's pod has host memory: nothing was written to it
    assert g.untested == 7 * TPC and g.elsewhere == 0                        # no fleet filter to ask
    # The pod's own count: 13 chunks computed, one of them for a tenant nobody mapped.
    assert batch.tier.gpu_computed_chunks == 13 and batch.pod.unattributed_chunks == 1
    assert sum(computed(g) for g in batch.gain) == (13 - 1) * TPC
    assert not batch.pod.engine_read and not batch.pod.refusals_published
    # An analyzer from before these fields reads the same bytes and sees what it always saw.
    old = batch_decoder.decode(fwd.sent[0])
    assert type(old) is RecordBatch and old.tier.gpu_computed_chunks == 13 and len(old.apps) == len(batch.apps)
    for secret in (SALT_A.encode(), *(H(h) for h in (T1, T2, A3, A4, A5, B3, B4, C1, C2))):
        assert secret not in fwd.sent[0]                                     # counts and prefix IDs only, as before


def engine_stream(rng: random.Random, requests: int):
    """(time, events) of a small engine: conversations on a shared template, a GPU cache that evicts
    at random, and host memory that holds some of what was stored."""
    resident, chains, t = set(), {}, 1000.0
    for n in range(requests):
        conv = rng.randrange(12)
        salt = (SALT_A, SALT_B, "somebody-else")[conv % 3]
        chain = chains.setdefault(conv, [900_000 + conv % 3, 900_100 + conv % 3])    # each tenant's template
        chain += [1_000_000 * (conv + 1) + len(chain) + i for i in range(rng.randrange(1, 4))]
        miss = next(i for i, h in enumerate(chain) if h not in resident)
        evs = [v_stored(chain[miss:], parent=chain[miss - 1] if miss else None, salt=salt if not miss else None)]
        resident.update(chain[miss:])
        if rng.random() < 0.5:
            evs.append(s_stored(rng.sample(chain, 2), medium="CPU"))
        for h in rng.sample(sorted(resident), min(len(resident), rng.randrange(0, 4))):
            resident.discard(h)
            evs.append(removed([h], "GPU"))
            if rng.random() < 0.5:
                evs.append(removed([h], "CPU"))
        yield t, evs
        t += rng.choice([0.5, 3.0, 20.0, 90.0])


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_every_chunk_the_pod_computed_is_in_the_gain_rows_or_counted_as_unattributed(make_collector, deployment_spec, seed):
    """The check the report makes against the pods' counters starts here: over any stream, what the
    rows count as computed plus what could be charged to nobody is exactly what the pod computed."""
    c, fwd, clock = make_collector(deployment_spec, k_sessions=3)
    for seq, (t, evs) in enumerate(engine_stream(random.Random(seed), 300)):
        clock.t = t
        c.handle(0, seq, payload(t, *evs))
        if seq % 40 == 39:
            c.flush()
    c.flush(final=True)
    batches = gain_batches(fwd)
    pod_chunks = sum(b.tier.gpu_computed_chunks for b in batches)
    unattributed = sum(b.pod.unattributed_chunks for b in batches)
    rows = [g for b in batches for g in b.gain]
    shared_again = sum(cell(g, cls, RECOMPUTE) for g in rows for cls in ("few", "template"))
    assert pod_chunks > 300 and unattributed > 0 and shared_again > 0        # the stream has what the older counts lost
    assert sum(computed(g) for g in rows) == (pod_chunks - unattributed) * TPC
    assert all(sum(g.lost) == sum(cell(g, cls, RECOMPUTE) for cls in CLASSES) for g in rows)   # each with a cause
    assert all(g.elsewhere + g.untested <= sum(cell(g, cls, FIRST) for cls in CLASSES) for g in rows)


FILTER_KEY = b"F" * 32


@pytest.fixture
def filter_collector(make_collector, deployment_spec, keys_file, keys_data):
    """A collector that reports to the fleet's "computed before" filter: 4,096 bits and a filter key."""
    with open(keys_file, "w") as f:
        json.dump(dict(keys_data, filter_key=base64.b64encode(FILTER_KEY).decode()), f)
    return make_collector(deployment_spec, seen_filter_bits=4096)


def fleet_doc(spec, hashes, expires_at, m=4096) -> dict:
    """The analyzer's filter document when other pods computed ``hashes``."""
    bloom = Bloom(m)
    for h in hashes:
        bloom.add(prefix_id(FILTER_KEY, spec.fingerprint(), H(h)))
    return dict(bloom.to_doc(), deployment=spec.name, generated_at=expires_at - 600.0, expires_at=expires_at)


def test_a_chunk_first_on_this_pod_that_the_fleet_had_computed_is_routed_elsewhere_not_new(filter_collector, deployment_spec):
    """"Computed for the first time" is judged per pod, so a chunk held on another pod would count
    as new text that no cache could avoid. The fleet's filter, which the storage tier uses too,
    says otherwise."""
    c, fwd, clock = filter_collector
    c.set_fleet_filter(fleet_doc(deployment_spec, [T1, T2], expires_at=1600.0))   # another pod computed the template
    c.handle(0, 0, payload(1000.0, v_stored([T1, T2, A3, A4], salt=SALT_A)))
    clock.t = 1010.0
    c.flush(final=True)
    (g,) = gain_batches(fwd)[0].gain
    assert (cell(g, "private", FIRST), g.elsewhere, g.untested) == (4 * TPC, 2 * TPC, 0)
    # What this pod computed is asked before it is added: its own report does not make it "elsewhere".
    c.handle(0, 1, payload(1020.0, v_stored([C1, C2], salt=SALT_B)))
    clock.t = 1030.0
    c.flush(final=True)
    (g,) = gain_batches(fwd)[1].gain
    assert (cell(g, "private", FIRST), g.elsewhere, g.untested) == (2 * TPC, 0, 0)


def test_without_a_current_fleet_filter_first_chunks_are_marked_as_not_tested(filter_collector, deployment_spec):
    """"Not in the filter" must mean the fleet had not computed the chunk. With no copy, a copy of
    another shape or one that has expired, the collector does not know, and says that instead."""
    c, fwd, clock = filter_collector

    def first_two(seq, hashes, t):
        clock.t = t
        c.handle(0, seq, payload(t, v_stored(hashes, salt=SALT_A)))
        c.flush(final=True)
        (g,) = gain_batches(fwd)[-1].gain
        return g.elsewhere, g.untested

    assert first_two(0, [1, 2], 1000.0) == (0, 2 * TPC)                           # none pulled yet
    c.set_fleet_filter(fleet_doc(deployment_spec, [3, 4], expires_at=1100.0, m=8192))
    assert first_two(1, [3, 4], 1010.0) == (0, 2 * TPC)                           # another shape: positions do not match
    c.set_fleet_filter(fleet_doc(deployment_spec, [5, 6], expires_at=1100.0))
    assert first_two(2, [5, 6], 1020.0) == (2 * TPC, 0)
    c.set_fleet_filter({"m": 4096, "k": 7})                                       # not a filter: the copy in hand stays
    assert first_two(3, [5, 7], 1030.0) == (0, 0)                                 # 5 is cached; 7 is new, and tested
    assert first_two(4, [8, 9], 1200.0) == (0, 2 * TPC)                           # the copy has expired: the analyzer is away


def test_the_fleet_filter_is_pulled_from_the_analyzer_also_when_no_file_is_wanted(analyzer, filter_collector, deployment_spec,
                                                                                    make_collector):
    """Two pods and a real analyzer: what pod-a computed is "routed elsewhere" when pod-b computes it."""
    svc, url = analyzer
    a, a_fwd, a_clock = filter_collector
    a.forwarder = Forwarder(url, None, None, None)
    a.handle(0, 0, payload(1000.0, v_stored([T1, T2, A3], salt=SALT_A)))
    a_clock.t = 1010.0
    a.flush(final=True)
    svc.refresh()                                                                 # the analyzer merges the pods' reports
    b, b_fwd, b_clock = make_collector(deployment_spec, seen_filter_bits=4096)
    assert [(p.path, p._on_doc) for p in b.pullers] == [(None, b.set_fleet_filter)]   # no file asked for: memory only
    assert TablePuller(url, "llama-test", None, None, kind="seen-filter", on_doc=b.set_fleet_filter).once() == "updated"
    b.handle(0, 0, payload(1020.0, v_stored([T1, T2, B3], salt=SALT_A)))
    b_clock.t = 1030.0
    b.flush(final=True)
    (g,) = gain_batches(b_fwd)[0].gain
    assert (cell(g, "private", FIRST), g.elsewhere, g.untested) == (3 * TPC, 2 * TPC, 0)
    # A collector with a file to keep for the storage tier and no filter of its own asks nothing.
    plain, _, _ = make_collector(deployment_spec, seen_filter_path="/nowhere/seen.json")
    assert [(p.path, p._on_doc) for p in plain.pullers] == [("/nowhere/seen.json", None)]


ENGINE_PAGE = """# HELP vllm:prompt_tokens_total Number of prefill tokens processed.
# TYPE vllm:prompt_tokens_total counter
vllm:prompt_tokens_total{{model_name="m"}} {prompt}.0
vllm:prompt_tokens_created{{model_name="m"}} 1.7e+09
vllm:prompt_tokens_cached_total{{model_name="m"}} {cached}.0
vllm:generation_tokens_total{{model_name="m"}} {generated}.0
vllm:request_success_total{{finished_reason="stop",model_name="m"}} {stop}.0
vllm:request_success_total{{finished_reason="length",model_name="m"}} {length}.0
"""


def test_metric_sum_adds_a_metrics_label_sets_and_nothing_else():
    """vLLM publishes one series per label set, and names that begin alike (prompt_tokens_total,
    prompt_tokens_cached_total, prompt_tokens_created): a prefix match would add them together."""
    page = ENGINE_PAGE.format(prompt=1000, cached=400, generated=90, stop=7, length=2)
    assert metric_sum(page, "vllm:prompt_tokens_total") == 1000.0                 # not prompt_tokens_cached_total
    assert metric_sum(page, "vllm:request_success_total") == 9.0
    assert metric_sum(page, "vllm:nothing_total") == 0.0


def test_the_engines_own_counters_are_sent_as_deltas_from_the_first_read_on(make_collector, deployment_spec):
    """The report's total is checked against what the engine says it computed. The first read is the
    starting point, a failed read loses nothing, and counters that start over are a new starting point."""
    values = {"prompt": 1000, "cached": 400, "generated": 90, "stop": 7, "length": 2}
    engine = MetricsServer("127.0.0.1", 0, lambda: ENGINE_PAGE.format(**values))
    engine.start()
    try:
        c, fwd, clock = make_collector(deployment_spec, engine_metrics_url=f"http://127.0.0.1:{engine.port}/metrics")

        def pod():
            c.flush()
            p = gain_batches(fwd)[-1].pod
            return p.engine_read, p.engine_prompt_tokens, p.engine_cached_tokens, p.engine_generated_tokens, p.engine_requests

        assert pod() == (False, 0, 0, 0, 0)                                       # the starting point
        values.update(prompt=1600, cached=700, generated=150, stop=10)
        assert pod() == (True, 600, 300, 60, 3)
        assert pod() == (True, 0, 0, 0, 0)
        good, c.cfg.engine_metrics_url = c.cfg.engine_metrics_url, f"http://127.0.0.1:{free_port()}/metrics"
        values.update(prompt=1700)
        assert pod() == (True, 0, 0, 0, 0)                                        # not reachable: covered by the next read
        c.cfg.engine_metrics_url = good
        values.update(prompt=1900)
        assert pod() == (True, 300, 0, 0, 0)
        values.update(prompt=50, cached=0, generated=5, stop=1, length=0)         # the engine restarted
        assert pod() == (True, 0, 0, 0, 0)                                        # never a whole count added again
        values.update(prompt=80, generated=9, stop=2)
        assert pod() == (True, 30, 0, 4, 1)
    finally:
        engine.stop()
    off, off_fwd, _ = make_collector(deployment_spec)
    off.flush()
    assert off.cfg.engine_metrics_url is None and not gain_batches(off_fwd)[0].pod.engine_read


def test_the_engines_metrics_address_comes_from_the_environment(monkeypatch, tmp_path, keys_file, deployment_spec):
    """Reading the engine's counters is off unless the operator names the address: the collector
    makes no HTTP call it was not asked to make."""
    spec_file = tmp_path / "deployment.json"
    spec_file.write_text(json.dumps(dataclasses.asdict(deployment_spec)))
    monkeypatch.setenv("FHR3_DEPLOYMENT_FILE", str(spec_file))
    monkeypatch.setenv("FHR3_ANALYZER_URL", "http://127.0.0.1:9")
    monkeypatch.delenv("FHR3_ENGINE_METRICS_URL", raising=False)
    assert CollectorConfig.from_env().engine_metrics_url is None                  # off unless set
    monkeypatch.setenv("FHR3_ENGINE_METRICS_URL", "http://127.0.0.1:8000/metrics")
    assert CollectorConfig.from_env().engine_metrics_url == "http://127.0.0.1:8000/metrics"


def test_chunks_the_policy_names_as_refused_reach_the_classifier_once(make_collector, deployment_spec, tmp_path):
    """What FHR's policies write (fhr3.policy.refusals; tested from their side in test_policy.py and
    test_reuse_policy.py). ``total`` counts every chunk declined since the engine started; ``hashes``
    holds the latest, oldest first."""
    stats = tmp_path / "policy_stats.json"
    c, fwd, clock = make_collector(deployment_spec, policy_stats_path=str(stats))

    def publish(total, hashes, **more):
        stats.write_text(json.dumps({"requests": 10, "stores_skipped": 3, "written_at": 1.0, **more, "refused": {
            "total": total, "hash_bytes": 8, "hashes": base64.b64encode(b"".join(H(h) for h in hashes)).decode()}}))

    def causes_after_eviction(seq, t, hashes):
        c.handle(0, seq, payload(t, removed(hashes, "GPU")))
        c.handle(0, seq + 1, payload(t + 1.0, v_stored(hashes, salt=SALT_A)))
        clock.t = t + 10.0
        c.flush(final=True)
        g = next(g for g in gain_batches(fwd)[-1].gain if g.tenant == "t-a")
        return sum(lost(g, REFUSED)), sum(lost(g, NEVER_STORED))

    c.handle(0, 0, payload(1000.0, v_stored([1, 2, 3], salt=SALT_A)))
    publish(2, [1, 2])
    c.flush()                                                                     # the collector reads the file
    assert gain_batches(fwd)[-1].pod.refusals_published and gain_batches(fwd)[-1].policy["stores_skipped"] == 3
    assert causes_after_eviction(1, 1100.0, [1, 2, 3]) == (2 * TPC, TPC)
    # The same file read again names nothing new: chunk 1, lost again, was not refused again.
    assert causes_after_eviction(3, 1200.0, [1, 2, 3]) == (0, 3 * TPC)
    publish(3, [1, 2, 3])                                                         # one more since: the last in the list
    c.flush()
    assert causes_after_eviction(5, 1300.0, [1, 2, 3]) == (TPC, 2 * TPC)
    publish(1, [2])                                                               # counted from zero again: the engine restarted
    c.flush()
    assert causes_after_eviction(7, 1400.0, [1, 2, 3]) == (TPC, 2 * TPC)
    # A file without the list, or with one that cannot be read, says the policy does not name its refusals.
    stats.write_text(json.dumps({"requests": 20, "stores_skipped": 9, "written_at": 1.0}))
    c.flush()
    assert not gain_batches(fwd)[-1].pod.refusals_published
    stats.write_text(json.dumps({"requests": 30, "stores_skipped": 9, "refused": {"total": 4, "hashes": "AAAA"}}))
    c.flush()
    assert not gain_batches(fwd)[-1].pod.refusals_published


def _series(page):
    return {line.rsplit(" ", 1)[0]: float(line.rsplit(" ", 1)[1]) for line in page.splitlines() if line and not line.startswith("#")}


def test_the_monitoring_page_shows_what_is_left_to_gain_on_this_pod(make_collector, deployment_spec):
    """The report says it per application for the fleet; a dashboard needs it per pod, as it happens."""
    c, fwd, clock = make_collector(deployment_spec)
    m = _series(c.metrics_page())
    assert m['fhr_collector_tokens_total{how="computed_first"}'] == 0 and m["fhr_collector_tokens_computed_elsewhere_total"] == 0
    for seq, body in vllm_stream():
        c.handle(0, seq, body)
    c.handle(0, 4, payload(1050.0, removed([A3, A4, A5], "GPU")))
    c.handle(0, 5, payload(1090.0, v_stored([A3, A4, A5], parent=T2)))       # computed again: the pod's host memory never got them
    clock.t = 1100.0
    c.flush(final=True)
    rows = gain_batches(fwd)[-1].gain
    m = _series(c.metrics_page())
    first = sum(cell(g, cls, FIRST) for g in rows for cls in CLASSES)
    assert m['fhr_collector_tokens_total{how="computed_first"}'] == first > 0
    assert m['fhr_collector_tokens_total{how="computed_again"}'] == 3 * TPC
    assert m['fhr_collector_tokens_total{how="served_from_gpu_memory"}'] == sum(cell(g, cls, REUSE) for g in rows for cls in CLASSES) + sum(g.unclassed for g in rows)
    assert m['fhr_collector_tokens_computed_again_total{cause="never_stored"}'] == 3 * TPC
    assert m['fhr_collector_tokens_computed_again_total{cause="evicted_from_host_memory"}'] == 0
    assert sum(v for k, v in m.items() if k.startswith("fhr_collector_tokens_computed_again_total")) == m['fhr_collector_tokens_total{how="computed_again"}']
    c.flush(final=True)                                                      # nothing new: the totals stay (they are counters)
    assert _series(c.metrics_page())['fhr_collector_tokens_total{how="computed_again"}'] == 3 * TPC


def test_the_monitoring_page_shows_the_storage_tiers_counters(make_collector, deployment_spec, tmp_path, monkeypatch):
    """FHR's storage tier inside vLLM writes its counters to a file; the collector beside it publishes them."""
    from fhr3.collector.service import CollectorConfig
    from fhr3.policy.vllm_second_write_tier import write_counters

    stats = tmp_path / "tier_stats.json"
    c, fwd, clock = make_collector(deployment_spec, tier_stats_path=str(stats))
    m = _series(c.metrics_page())
    assert m["fhr_tier_active"] == 0 and "fhr_tier_lookups_total" not in m                    # the tier has written nothing
    stats.write_text(json.dumps({"lookups": 900, "index_hits": 300, "index_misses": 590, "store_lookups": 10, "guard_refused": 40,
                                 "fetches": 25, "fetched_chunks": 260, "fetched_bytes": 238_551_040, "fetch_ms_total": 1234.5,
                                 "fetch_failures": 1, "written": 700, "skipped": 80, "already_stored": 60, "chore_errors": 0,
                                 "job_id_clashes": 0, "fetch_ms_per_chunk": 4.75, "guard_on": 1, "guard_open": 0,
                                 "gpu_compute_ms_per_chunk": 4.0, "guard_closed": 2, "guard_reopened": 1, "guard_probes": 3,
                                 "index_on": 1, "index_entries": 5120, "written_at": clock() - 8.0}))
    m = _series(c.metrics_page())
    assert m["fhr_tier_active"] == 1 and m["fhr_tier_stats_age_seconds"] == 8.0
    assert (m["fhr_tier_lookups_total"], m["fhr_tier_index_hits_total"], m["fhr_tier_index_misses_total"], m["fhr_tier_store_lookups_total"]) == (900, 300, 590, 10)
    assert (m["fhr_tier_guard_refused_total"], m["fhr_tier_fetched_chunks_total"], m["fhr_tier_fetch_milliseconds_total"]) == (40, 260, 1234.5)
    assert (m["fhr_tier_written_chunks_total"], m["fhr_tier_skipped_chunks_total"], m["fhr_tier_already_stored_chunks_total"]) == (700, 80, 60)
    assert (m["fhr_tier_fetch_milliseconds_per_chunk"], m["fhr_tier_gpu_compute_milliseconds_per_chunk"]) == (4.75, 4.0)
    assert (m["fhr_tier_guard_on"], m["fhr_tier_guard_open"], m["fhr_tier_index_on"], m["fhr_tier_index_entries"]) == (1, 0, 1, 5120)
    assert (m["fhr_tier_guard_closed_total"], m["fhr_tier_guard_reopened_total"], m["fhr_tier_guard_probes_total"]) == (2, 1, 3)
    # A tier that has not fetched yet has no time per chunk to show, and one that stopped writing is not active.
    write_counters(str(stats), {"lookups": 1, "fetch_ms_per_chunk": None, "guard_on": 0, "guard_open": 1})
    clock.t += 3600.0
    m = _series(c.metrics_page())
    assert m["fhr_tier_lookups_total"] == 1 and "fhr_tier_fetch_milliseconds_per_chunk" not in m
    # Without the setting the page has no fhr_tier_ series at all; the setting is read from the environment.
    assert not any(k.startswith("fhr_tier_") for k in _series(make_collector(deployment_spec)[0].metrics_page()))
    dep = tmp_path / "deployment.json"
    dep.write_text(json.dumps({"name": "llama-env", "model_id": "m", "block_size": 32}))
    for name in [n for n in os.environ if n.startswith("FHR3_")]:
        monkeypatch.delenv(name)
    monkeypatch.setenv("FHR3_DEPLOYMENT_FILE", str(dep))
    monkeypatch.setenv("FHR3_ANALYZER_URL", "https://analyzer.example:8443")
    assert CollectorConfig.from_env().tier_stats_path is None
    monkeypatch.setenv("FHR3_TIER_STATS_PATH", "/run/fhr3/tier_stats.json")
    assert CollectorConfig.from_env().tier_stats_path == "/run/fhr3/tier_stats.json"
