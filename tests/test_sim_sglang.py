"""The SGLang tier model, on small traces where the right answer follows from SGLang's documented rules."""

import pytest

from fhr3.signals import Signal
from fhr3.sim.engine import SimConfig, simulate
from fhr3.sim.trace import Request


def c(*names):
    return [n.encode().ljust(8, b".") for n in names]


def run(reqs, **kw):
    kw.setdefault("gpu_chunks", 2)
    kw.setdefault("host_chunks", 8)
    kw.setdefault("prefetch_threshold_tokens", 16)
    return simulate(reqs, SimConfig(tokens_per_chunk=16, engine="sglang", **kw))


THREE = [Request(0, c("a", "b")), Request(1, c("x", "y")), Request(2, c("a", "b"))]


def test_write_through_backs_up_on_first_store_so_an_evicted_page_reloads_from_the_host():
    r = run(THREE)
    assert r.host_hit_tokens == 2 * 16 and r.recomputed_tokens == 0


def test_selective_backs_up_only_a_page_reused_while_still_on_the_device():
    lost = run(THREE, admission_threshold=2)
    assert lost.host_hit_tokens == 0 and lost.recomputed_tokens == 2 * 16      # evicted before its second use
    kept = run([Request(0, c("a", "b")), Request(1, c("a", "b")), Request(2, c("x", "y")), Request(3, c("a", "b"))],
               admission_threshold=2)
    assert kept.gpu_hit_tokens == 2 * 16 and kept.host_hit_tokens == 2 * 16    # second use on the device, then reload


def test_write_back_copies_at_device_eviction():
    r = run(THREE, write_policy="write_back")
    assert r.host_hit_tokens == 2 * 16


def test_device_eviction_trims_a_chain_from_its_tail():
    reqs = [Request(0, c("a", "b", "d")), Request(1, c("x")), Request(2, c("a", "b", "d"))]
    r = run(reqs, gpu_chunks=3, host_chunks=0)
    assert r.gpu_hit_tokens == 2 * 16 and r.recomputed_tokens == 16            # only the tail page was lost


def test_host_copies_of_device_pages_use_host_capacity():
    reqs = [Request(0, c("a", "b")), Request(1, c("x", "y")), Request(2, c("p", "q")), Request(3, c("a", "b"))]
    assert run(reqs, host_chunks=2).host_hit_tokens == 0          # the host is full of copies it cannot evict
    assert run(reqs, host_chunks=6).host_hit_tokens == 2 * 16


def test_storage_prefetch_needs_a_long_enough_hit():
    reqs = [Request(0, c("a", "b")), Request(1, c("p", "q")), Request(2, c("r", "s")), Request(3, c("t", "u")),
            Request(4, c("a", "b"))]
    hit = run(reqs, host_chunks=2, storage_chunks=64)
    assert hit.storage_hit_tokens == 2 * 16 and hit.storage_writes >= 2
    short = run(reqs, host_chunks=2, storage_chunks=64, prefetch_threshold_tokens=256)
    assert short.storage_hit_tokens == 0                           # a 32-token hit is below the threshold


def test_shared_storage_reaches_the_other_replica():
    reqs = [Request(0, c("a", "b")), Request(1, c("a", "b"))]
    assert run(reqs, replicas=2, storage_chunks=8).cached_share == 0
    assert run(reqs, replicas=2, storage_chunks=8, storage_shared=True).storage_hit_tokens == 2 * 16


def test_open_session_is_kept_over_closed_and_unmarked_traffic():
    live = [Request(0, c("L1", "L2"), session="L", signal=Signal(done=False)),
            Request(100, c("L1", "L2", "L3"), session="L", signal=Signal(done=False))]
    noise = [Request(10.0 + i, c(f"o{i}a", f"o{i}b"), session=f"O{i}", signal=Signal(done=True)) for i in range(20)]
    reqs = sorted(live + noise, key=lambda r: r.ts)
    plain = run(reqs, gpu_chunks=4, host_chunks=4)
    held = run(reqs, gpu_chunks=4, host_chunks=4, session_cache=True, signals="full")
    assert plain.cached_share == 0 and held.cached_tokens == 2 * 16


def test_session_hold_ends_at_expiry():
    reqs = [Request(0, c("L1", "L2"), session="L", signal=Signal(expires_s=30.0))]
    reqs += [Request(50.0 + i, c(f"o{i}a", f"o{i}b")) for i in range(20)]
    reqs.append(Request(100, c("L1", "L2"), session="L"))
    r = run(reqs, gpu_chunks=4, host_chunks=4, session_cache=True, signals="full")
    assert r.cached_share == 0                                     # the adapter closed the session at 30 s


def test_bad_combinations_are_refused():
    with pytest.raises(ValueError):
        SimConfig(gpu_chunks=1, host_chunks=1, engine="sglang", host_policy="return")
    with pytest.raises(ValueError):
        run(THREE, write_policy="sometimes")


def test_open_sessions_are_evicted_last_not_never():
    # A page's place in the eviction queue is renewed when a session takes a reference to it.
    # Otherwise open sessions would pin the device and later requests could not be cached at all.
    opened = [Request(float(i), c(f"s{i}a", f"s{i}b"), session=f"s{i}", signal=Signal(session=f"s{i}"))
              for i in range(6)]                                  # six open sessions, twelve pages, two device slots
    back = [Request(10.0 + i, c(f"s{i}a", f"s{i}b", f"s{i}c"), session=f"s{i}", signal=Signal(session=f"s{i}"))
            for i in range(6)]
    r = run(opened + back, gpu_chunks=3, host_chunks=64, session_cache=True, signals="full")
    assert r.stores_skipped == 0                                  # every request found room on the device
    assert r.host_hit_tokens + r.gpu_hit_tokens == 6 * 2 * 16     # and every session's history was still there
    assert r.recomputed_tokens == 0
