"""Session table: what the router filter remembers about each session.

The filter needs a turn count to choose defaults, and on SGLang it must also know which
sessions it has left open on the engine so that it can close them: at expiry, when a tenant
holds too many (the signal budget), and when the table itself forgets them.

The table is in memory, bounded, and does no I/O: it decides which sessions to close and the
proxy tells the engine. Session identity stays here and is never logged.
"""

from __future__ import annotations

import math
import time
from collections import OrderedDict
from collections.abc import Callable
from dataclasses import dataclass
from itertools import islice

DEFAULT_MAX_SESSIONS = 100_000
DEFAULT_MAX_OPEN_PER_TENANT = 10_000


@dataclass
class SessionRecord:
    """One session as the filter has seen it."""

    tenant: str | None
    app: str | None
    first_seen: float
    last_seen: float
    turns: int = 0
    expires_at: float | None = None    # when to stop holding; set while open and idle
    done: bool = False                 # the client said the session will not return
    finish_reason: str | None = None   # of the last non-streamed response
    open: bool = False                 # the engine holds a session that will need closing
    close_sent: bool = False           # the engine was told to close it
    in_flight: int = 0                 # requests holding the session that have not finished
    route_key: str | None = None       # the key its last routable request carried, for the router
    hold_s: float | None = None        # how long to hold once the last of them has


class SessionTable:
    """Sessions by identity, least recently seen first.

    A record's tenant is the one seen on its first request, so that a session cannot be moved
    between tenants' budgets later.
    """

    def __init__(
        self,
        max_sessions: int = DEFAULT_MAX_SESSIONS,
        max_open_sessions_per_tenant: int = DEFAULT_MAX_OPEN_PER_TENANT,
        clock: Callable[[], float] = time.time,
    ) -> None:
        if max_sessions < 1 or max_open_sessions_per_tenant < 1:
            raise ValueError("session bounds must be at least 1")
        self._max_sessions = max_sessions
        self._tenant_cap = max_open_sessions_per_tenant
        self._clock = clock
        self._records: OrderedDict[str, SessionRecord] = OrderedDict()
        # Open sessions per tenant, least recently held first: the order the cap evicts in.
        self._open: dict[str | None, OrderedDict[str, None]] = {}
        # Expiry of open sessions, grouped by the whole second it falls in, so that a sweep
        # costs the number of distinct seconds (at most the longest hold), not of sessions.
        self._expiring: dict[int, dict[str, float]] = {}
        self._evicted: list[str] = []

    def __len__(self) -> int:
        return len(self._records)

    def get(self, session_id: str) -> SessionRecord | None:
        return self._records.get(session_id)

    def is_open(self, session_id: str) -> bool:
        """True while the engine holds the session open and no close has been decided.

        A close that is still queued must be dropped if this turns True again: the session
        came back in the meantime.
        """
        record = self._records.get(session_id)
        return record is not None and record.open

    def record_request(
        self, session_id: str, tenant: str | None = None, app: str | None = None
    ) -> int:
        """Count one request of the session and return its turn number, starting at 1.

        A request from a session that was marked done shows it was not: ``done`` is cleared.
        """
        now = self._clock()
        record = self._records.get(session_id)
        if record is None:
            record = self._records[session_id] = SessionRecord(tenant, app, now, now)
            self._trim()
        record.turns += 1
        record.last_seen = now
        record.done = False
        if app is not None:
            record.app = app
        self._records.move_to_end(session_id)
        return record.turns

    def hold(self, session_id: str, expires_s: float | None) -> bool:
        """Note that a request is opening, or keeping open, this session on the engine.

        The session cannot expire while the request is in flight: closing it then would
        release exactly what the hold is for. ``expires_s`` starts to run when
        ``request_finished`` reports the request over; None holds until the session is done
        or loses its place.

        Returns True if the session was not open before. Sessions this pushes over the
        tenant's cap are closed here and reported by ``take_evicted``.
        """
        record = self._records[session_id]
        opened = not record.open
        record.open, record.close_sent = True, False
        record.in_flight += 1
        record.hold_s = expires_s
        self._set_expiry(session_id, record, None)
        order = self._open.setdefault(record.tenant, OrderedDict())
        order[session_id] = None
        order.move_to_end(session_id)
        self._enforce_cap(record.tenant)
        return opened

    def request_finished(self, session_id: str) -> None:
        """Note that a request which held the session is over, however it ended.

        When it was the last one in flight, the session's hold time starts.
        """
        record = self._records.get(session_id)
        if record is None or record.in_flight == 0:
            return
        record.in_flight -= 1
        if record.in_flight == 0 and record.open:
            self._set_expiry(session_id, record, record.hold_s)

    def mark_done(self, session_id: str) -> None:
        record = self._records.get(session_id)
        if record is not None:
            record.done = True

    def mark_closed(self, session_id: str) -> bool:
        """Note that the engine is being told to close the session.

        Returns False, and changes nothing, when the engine holds no such session open: there
        is then nothing to tell it.
        """
        record = self._records.get(session_id)
        if record is None or not record.open:
            return False
        self._release(session_id, record)
        record.close_sent = True
        return True

    def record_finish(self, session_id: str, finish_reason: str) -> None:
        record = self._records.get(session_id)
        if record is not None:
            record.finish_reason = finish_reason

    def expired(self, now: float | None = None) -> list[str]:
        """Open sessions whose expiry has passed. They stay listed until ``mark_closed``."""
        now = self._clock() if now is None else now
        return [
            session_id
            for second, due in self._expiring.items()
            if second <= now
            for session_id, expires_at in due.items()
            if expires_at <= now
        ]

    def take_evicted(self) -> list[str]:
        """Sessions closed by a bound since the last call; the engine must be told.

        These are the ones ``hold`` pushed over a tenant's cap and the open ones the table
        dropped to stay within ``max_sessions`` (which would otherwise stay open on the engine
        for ever).
        """
        evicted, self._evicted = self._evicted, []
        return evicted

    def _set_expiry(self, session_id: str, record: SessionRecord, expires_s: float | None) -> None:
        """Set the expiry to ``expires_s`` from now (None: no expiry) and re-index it."""
        if record.expires_at is not None:
            second = math.floor(record.expires_at)
            del self._expiring[second][session_id]
            if not self._expiring[second]:
                del self._expiring[second]
        record.expires_at = None if expires_s is None else self._clock() + expires_s
        if record.expires_at is not None:
            bucket = self._expiring.setdefault(math.floor(record.expires_at), {})
            bucket[session_id] = record.expires_at

    def _release(self, session_id: str, record: SessionRecord) -> None:
        """Take the session out of the open set and both indexes."""
        record.open = False
        self._set_expiry(session_id, record, None)
        order = self._open[record.tenant]
        del order[session_id]
        if not order:
            del self._open[record.tenant]

    def _enforce_cap(self, tenant: str | None) -> None:
        """Close the tenant's least recently held sessions beyond its cap.

        A tenant that marks everything live would otherwise crowd out the others; with the
        cap its own oldest sessions pay instead.
        """
        order = self._open.get(tenant, ())
        for session_id in list(islice(order, max(len(order) - self._tenant_cap, 0))):
            self.mark_closed(session_id)
            self._evicted.append(session_id)

    def _trim(self) -> None:
        """Drop the least recently seen records beyond the bound."""
        while len(self._records) > self._max_sessions:
            session_id, record = self._records.popitem(last=False)
            if record.open:
                self._release(session_id, record)
                self._evicted.append(session_id)
