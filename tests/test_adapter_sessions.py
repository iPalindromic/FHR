"""The session table: turn counts, expiry, the per-tenant cap and the size bound."""

from __future__ import annotations

import pytest

from fhr3.adapter.sessions import SessionTable


class Clock:
    def __init__(self, now: float = 1000.0) -> None:
        self.now = now

    def __call__(self) -> float:
        return self.now


@pytest.fixture
def clock() -> Clock:
    return Clock()


def request(
    table: SessionTable, session_id: str, hold_s: float | None, tenant: str | None = None
) -> bool:
    """One whole request that names its session to the engine; True if that opened it."""
    table.record_request(session_id, tenant)
    opened = table.hold(session_id, hold_s)
    table.request_finished(session_id)
    return opened


def test_turns_count_up_per_session(clock):
    table = SessionTable(clock=clock)
    assert table.record_request("a", "t1", "app") == 1
    clock.now = 1010.0
    assert table.record_request("a", "t1", "app") == 2
    assert table.record_request("b") == 1

    record = table.get("a")
    assert (record.tenant, record.app, record.turns) == ("t1", "app", 2)
    assert (record.first_seen, record.last_seen) == (1000.0, 1010.0)
    assert len(table) == 2


def test_tenant_is_fixed_by_the_first_request_and_app_follows_the_latest(clock):
    table = SessionTable(clock=clock)
    table.record_request("a", "t1", "app-1")
    table.record_request("a", "t2", "app-2")
    table.record_request("a")
    record = table.get("a")
    assert (record.tenant, record.app) == ("t1", "app-2")


def test_a_request_after_done_clears_done(clock):
    table = SessionTable(clock=clock)
    table.record_request("a")
    table.mark_done("a")
    assert table.get("a").done is True
    table.record_request("a")
    assert table.get("a").done is False
    table.mark_done("never-seen")  # unknown sessions are ignored, not created
    assert table.get("never-seen") is None


def test_finish_reason_is_kept_per_session(clock):
    table = SessionTable(clock=clock)
    table.record_request("a")
    table.record_finish("a", "tool_calls")
    table.record_finish("gone", "stop")
    assert table.get("a").finish_reason == "tool_calls"


def test_hold_reports_whether_it_opened_the_session(clock):
    table = SessionTable(clock=clock)
    assert request(table, "a", 60) is True
    assert request(table, "a", 60) is False
    assert table.is_open("a")


def test_hold_time_starts_when_the_request_finishes(clock):
    table = SessionTable(clock=clock)
    table.record_request("a")
    table.hold("a", 30)
    assert table.get("a").expires_at is None
    assert table.expired(now=9999.0) == []      # however long the response takes

    clock.now = 1100.0
    table.request_finished("a")
    assert table.get("a").expires_at == 1130.0
    assert table.expired(now=1129.9) == []
    assert table.expired(now=1130.0) == ["a"]


def test_hold_time_waits_for_the_last_of_overlapping_requests(clock):
    table = SessionTable(clock=clock)
    table.record_request("a")
    table.hold("a", 30)
    table.record_request("a")
    table.hold("a", 45)

    clock.now = 1010.0
    table.request_finished("a")
    assert table.expired(now=9999.0) == []
    clock.now = 1020.0
    table.request_finished("a")
    assert table.get("a").expires_at == 1065.0      # the latest request's hold time

    table.request_finished("a")                     # one too many: ignored
    table.request_finished("unknown")
    assert table.get("a").expires_at == 1065.0


def test_expired_lists_sessions_once_their_expiry_passes(clock):
    table = SessionTable(clock=clock)
    for session_id, hold_s in (("short", 30), ("long", 300), ("open-ended", None)):
        request(table, session_id, hold_s)

    assert table.expired() == []
    assert table.expired(now=1029.9) == []
    assert table.expired(now=1030.0) == ["short"]
    clock.now = 1400.0
    assert sorted(table.expired()) == ["long", "short"]


def test_expiry_is_exact_within_a_second(clock):
    table = SessionTable(clock=clock)
    request(table, "a", 30.5)
    assert table.expired(now=1030.4) == []
    assert table.expired(now=1030.5) == ["a"]


def test_a_later_request_replaces_the_expiry(clock):
    table = SessionTable(clock=clock)
    request(table, "a", 30)
    clock.now = 1020.0
    request(table, "a", 30)
    assert table.expired(now=1040.0) == []
    assert table.expired(now=1050.0) == ["a"]


def test_closed_sessions_are_no_longer_listed_and_can_reopen(clock):
    table = SessionTable(clock=clock)
    request(table, "a", 30)

    assert table.mark_closed("a") is True
    record = table.get("a")
    assert (record.open, record.close_sent, record.expires_at) == (False, True, None)
    assert table.expired(now=2000.0) == []
    assert table.mark_closed("a") is False       # nothing left to tell the engine
    assert table.mark_closed("unknown") is False

    assert request(table, "a", 30) is True
    assert (record.open, record.close_sent, record.turns) == (True, False, 2)
    assert record.expires_at == 1030.0


def test_a_session_closed_mid_request_gets_no_expiry(clock):
    table = SessionTable(clock=clock)
    table.record_request("a")
    table.hold("a", 30)
    table.mark_closed("a")
    table.request_finished("a")
    assert table.get("a").expires_at is None
    assert table.expired(now=9999.0) == []


def test_a_session_never_held_needs_no_close(clock):
    table = SessionTable(clock=clock)
    table.record_request("one-off")
    table.request_finished("one-off")
    assert table.is_open("one-off") is False
    assert table.mark_closed("one-off") is False
    assert table.get("one-off").close_sent is False


def test_tenant_cap_closes_the_least_recently_held(clock):
    table = SessionTable(max_open_sessions_per_tenant=2, clock=clock)
    for session_id, tenant in (("a", "t1"), ("b", "t1"), ("x", "t2"), ("y", None)):
        request(table, session_id, 60, tenant)
    request(table, "a", 60, "t1")       # "a" is now more recent than "b"
    assert table.take_evicted() == []

    request(table, "c", 60, "t1")

    assert table.take_evicted() == ["b"]
    assert table.take_evicted() == []
    assert not table.is_open("b") and table.get("b").close_sent
    assert all(table.is_open(session_id) for session_id in ("a", "c", "x", "y"))


def test_size_bound_drops_the_least_recently_seen(clock):
    table = SessionTable(max_sessions=2, clock=clock)
    table.record_request("a")
    table.record_request("b")
    table.record_request("a")
    table.record_request("c")
    assert len(table) == 2
    assert table.get("b") is None and table.get("a") is not None
    assert table.take_evicted() == []   # "b" was never open on the engine


def test_an_open_session_dropped_by_the_size_bound_must_still_be_closed(clock):
    table = SessionTable(max_sessions=2, clock=clock)
    request(table, "a", 30, "t1")
    table.record_request("b")
    table.record_request("c")

    assert table.get("a") is None
    assert table.take_evicted() == ["a"]
    assert table.expired(now=5000.0) == []      # and it left the expiry index
    assert table.is_open("a") is False


def test_bounds_must_be_positive():
    with pytest.raises(ValueError):
        SessionTable(max_sessions=0)
    with pytest.raises(ValueError):
        SessionTable(max_open_sessions_per_tenant=0)
