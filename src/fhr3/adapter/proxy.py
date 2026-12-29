"""The router filter as a reverse proxy.

Everything is forwarded to ``upstream_url`` as it arrives, in both directions, so streamed
responses reach the client token by token. Generation requests are first passed through
``rewrite.RequestRewriter``, which writes the session's lifecycle signal onto them.

Three rules shape the code:

* **Fail open.** If the filter raises, cannot parse a body or is given one too large to
  hold, the request goes upstream exactly as the client sent it.
* **No waiting on anything but the engine.** Profiles are looked up in memory, and the
  session calls SGLang needs (``/close_session``) are made by a background task.
* **No request text kept or logged.** The filter sees a few JSON fields of the request and
  ``finish_reason`` of small non-streamed responses; logs name exception types, never
  their messages, and never a session.
"""

from __future__ import annotations

import asyncio
import contextlib
import hmac
import json
import logging
import os
import posixpath
import time
import traceback
from collections.abc import AsyncIterator, Awaitable, Callable, Mapping
from dataclasses import asdict, dataclass
from typing import Any

import aiohttp
from aiohttp import web
from multidict import CIMultiDict, CIMultiDictProxy
from yarl import URL

from fhr3 import __version__
from fhr3.adapter.backlog import NameBacklog, Ticket, carries_a_token
from fhr3.adapter.capture import CaptureWriter
from fhr3.adapter.config import AdapterConfig
from fhr3.adapter.fields import SESSION_KEY
from fhr3.adapter.nodes import NodeChooser
from fhr3.adapter.profiles import ProfileCache
from fhr3.adapter.rewrite import UNCHANGED, RequestMeta, RequestRewriter, Rewrite
from fhr3.adapter.sessions import SessionTable
from fhr3.adapter.telemetry import Telemetry, UsageTap
from fhr3.metrics import CONTENT_TYPE as PROMETHEUS_CONTENT_TYPE

log = logging.getLogger(__name__)

HEALTH_PATH = "/fhr/healthz"
METRICS_PATH = "/fhr/metrics"

# How the application must be served (``cli`` and the tests both use these).
# Request bodies are relayed as received, so the server must not decompress them, and a
# client that goes away must cancel the upstream request or the engine generates for nobody.
RUNNER_OPTIONS: Mapping[str, Any] = {"auto_decompress": False, "handler_cancellation": True}

# Headers that describe one connection, not the message (RFC 9110, section 7.6.1).
_HOP_BY_HOP = frozenset(
    {
        "connection",
        "keep-alive",
        "proxy-authenticate",
        "proxy-authorization",
        "proxy-connection",
        "te",
        "trailer",
        "transfer-encoding",
        "upgrade",
    }
)
_CLOSE_CONCURRENCY = 16
# The upstream dropped a connection that was already open. A failure to connect is not among them.
_CONNECTION_LOST = (aiohttp.ServerDisconnectedError, aiohttp.ClientOSError, ConnectionResetError)
_MAX_FINISH_REASON_LEN = 64     # "stop", "length", "tool_calls"...: anything longer is not one

_Body = bytes | aiohttp.StreamReader | AsyncIterator[bytes] | None
_PostJson = Callable[[str, dict[str, Any]], Awaitable[int | None]]


@dataclass
class Counters:
    """Running totals reported by ``/fhr/metrics``."""

    requests: int = 0        # requests proxied
    annotated: int = 0       # forwarded with a signal written
    derived: int = 0         # of those, the session was worked out from the request itself
    stripped: int = 0        # had fields removed that the client may not send
    passthrough: int = 0     # forwarded with the body exactly as received
    filter_errors: int = 0   # filter failures (those requests were passed through)
    upstream_retries: int = 0  # requests sent again because the upstream dropped an idle connection
    closes_sent: int = 0     # SGLang sessions closed
    close_errors: int = 0    # SGLang close calls that failed


class SessionCloser:
    """Delivers SGLang ``/close_session`` calls, away from the request path.

    A session the engine is never told to close keeps its cache priority for ever, so a
    close that gets no answer is tried again on later flushes, a bounded number of times.
    """

    def __init__(
        self, post: _PostJson, table: SessionTable, counters: Counters, attempts: int
    ) -> None:
        self._post = post
        self._table = table
        self._counters = counters
        self._attempts = attempts
        self._pending: dict[str, int] = {}      # session -> failed attempts so far
        self._flushing = asyncio.Lock()

    def submit(self, session_id: str) -> None:
        self._pending.setdefault(session_id, 0)

    async def flush(self) -> None:
        """Try every queued close once, a few at a time."""
        async with self._flushing:
            queued = list(self._pending)
            for start in range(0, len(queued), _CLOSE_CONCURRENCY):
                batch = queued[start : start + _CLOSE_CONCURRENCY]
                await asyncio.gather(*(self._close(session_id) for session_id in batch))

    async def _close(self, session_id: str) -> None:
        if self._table.is_open(session_id):     # it came back before the close went out
            del self._pending[session_id]
            return
        status = await self._post("/close_session", {SESSION_KEY: session_id})
        if status is not None and 200 <= status < 300:
            self._counters.closes_sent += 1
            del self._pending[session_id]
            return
        self._counters.close_errors += 1
        self._pending[session_id] += 1
        refused = status is not None and status < 500   # asking again will not change it
        if refused or self._pending[session_id] >= self._attempts:
            del self._pending[session_id]


class Adapter:
    """The filter's state and request handlers for one deployment."""

    _http: aiohttp.ClientSession     # created by start(): it needs the running loop

    def __init__(self, config: AdapterConfig, clock: Callable[[], float] = time.time) -> None:
        self.config = config
        self.counters = Counters()
        self.telemetry = Telemetry(config.engine, config.deployment, config.metrics_max_apps, __version__)
        self.table = SessionTable(config.max_sessions, config.max_open_sessions_per_tenant, clock)
        self.profiles = ProfileCache(
            config.analyzer_url,
            config.deployment,
            refresh_s=config.profile_refresh_s,
            timeout_s=config.analyzer_timeout_s,
            clock=clock,
            ca=config.analyzer_ca,
            cert=config.analyzer_cert,
            key=config.analyzer_key,
        )
        self.rewriter = RequestRewriter(config, self.table, self.profiles, clock)
        self.closer = SessionCloser(
            self._post_json, self.table, self.counters, config.close_attempts
        )
        # In front of Dynamo: how much prompt work is waiting under each name (fhr3.adapter.backlog).
        self.backlog = NameBacklog(config.dynamo_yield_waiting_tokens, clock) if config.engine == "dynamo" else None
        self._clock = clock
        # A record of the traffic, without text, for replaying router and cache settings (fhr3.adapter.capture).
        self.capture = CaptureWriter(config.capture_path, config.capture_max_bytes) if config.capture_path else None
        self._upstream = config.upstream_url.rstrip("/")
        # Several nodes: the adapter picks the node, the node's own router the server (fhr3.adapter.nodes).
        self.nodes = (NodeChooser(config.upstreams, config.node_spill_in_work, config.node_retry_down_s)
                      if config.upstreams else None)
        self._routes = frozenset(config.generation_routes)
        self._tokens = tuple(token.encode() for token in config.trusted_tokens)
        self._not_forwarded = frozenset({"host", "expect", config.token_header.lower()}
                                        | ({config.route_header.lower()} if config.route_header else set()))
        self._wake = asyncio.Event()
        self._sweeper: asyncio.Task[None] | None = None

    # -- lifecycle ---------------------------------------------------------------------

    async def lifespan(self, app: web.Application) -> AsyncIterator[None]:
        """aiohttp cleanup context: run the adapter for as long as the application runs."""
        await self.start()
        yield
        await self.stop()

    async def start(self) -> None:
        config = self.config
        self._http = aiohttp.ClientSession(
            auto_decompress=False,                      # relay bodies as the engine sent them
            cookie_jar=aiohttp.DummyCookieJar(),        # no client may receive another's cookies
            # limit=0: never queue requests behind a pool limit. The keep-alive is shorter than the
            # engine's, so that an idle connection is dropped here before the engine closes it.
            connector=(aiohttp.TCPConnector(limit=0, force_close=True) if config.upstream_new_connection_per_request
                       else aiohttp.TCPConnector(limit=0, keepalive_timeout=config.upstream_keepalive_s)),
            skip_auto_headers=("Accept", "Accept-Encoding", "Content-Type", "User-Agent"),
            timeout=aiohttp.ClientTimeout(
                total=None, connect=config.connect_timeout_s, sock_read=config.read_timeout_s
            ),
        )
        self.profiles.start()
        if config.engine == "sglang":
            self._sweeper = asyncio.create_task(self._sweep_forever())

    async def stop(self) -> None:
        if self._sweeper is not None:
            self._sweeper.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self._sweeper
            # Closes already decided would otherwise be lost with the process.
            with contextlib.suppress(asyncio.TimeoutError):
                await asyncio.wait_for(self.closer.flush(), self.config.session_call_timeout_s)
        await self.profiles.close()
        await self._http.close()
        if self.capture is not None:
            self.capture.close()

    # -- adapter endpoints -------------------------------------------------------------

    async def healthz(self, request: web.Request) -> web.Response:
        return web.json_response({"status": "ok", "engine": self.config.engine})

    async def metrics(self, request: web.Request) -> web.Response:
        """The adapter's counters: as Prometheus text for a scraper, as JSON otherwise.

        A scraper says what it reads in ``Accept`` (Prometheus and the OpenTelemetry Collector
        send ``text/plain`` and ``application/openmetrics-text``); ``?format=prometheus`` asks
        for the same by hand. The path is not ``/metrics``: beside a server, that path is
        forwarded to the server, whose own metrics a scraper must still be able to reach.
        """
        accept = request.headers.get("Accept", "")
        if request.query.get("format") == "prometheus" or "text/plain" in accept or "openmetrics" in accept:
            return web.Response(body=self._prometheus().encode(), headers={"Content-Type": PROMETHEUS_CONTENT_TYPE})
        return web.json_response(self.snapshot())

    def _prometheus(self) -> str:
        """The page a scraper reads: the per-application series, and the totals of ``snapshot``."""
        snap, t = self.snapshot(), self.telemetry
        for name, value in snap.items():
            family = t.totals.get(name)
            if family is not None and value is not None:
                family.set(value)
        return t.registry.render()

    def snapshot(self) -> dict[str, Any]:
        """The counters, with the table size and the age of the profiles in use."""
        return {
            **asdict(self.counters),
            "sessions_tracked": len(self.table),
            "sessions_derived": self.rewriter.deriver.stats.started if self.rewriter.deriver else 0,
            "route_keys": self.rewriter.router.keyed if self.rewriter.router else 0,
            # With learn_returns: requests counted when they ended, how many of them were followed by another
            # request of their conversation, and the classes (application and kind of request) known.
            **({"capture_written": self.capture.written, "capture_dropped": self.capture.dropped} if self.capture is not None else {}),
            **({"returns_observed": self.rewriter.learner.observed, "returns_seen": self.rewriter.learner.returns,
                "return_classes": len(self.rewriter.learner)} if self.rewriter.learner is not None else {}),
            # In front of Dynamo: requests sent with their name as the session, and requests sent without it
            # because requests of the same name were still waiting for a first token.
            **({"dynamo_named": self.backlog.named, "dynamo_yielded": self.backlog.yielded,
                "dynamo_bytes_per_token": round(self.backlog.bytes_per_token, 2), "dynamo_names_waiting": len(self.backlog)}
               if self.backlog is not None else {}),
            # Several nodes: requests sent to each, and those that could not go to their key's node.
            **(self.nodes.counters() if self.nodes is not None else {}),
            "profile_age_s": self.profiles.age_s(self._clock()),
        }

    # -- proxying ----------------------------------------------------------------------

    async def handle(self, request: web.Request) -> web.StreamResponse:
        """Forward one request, writing the session's signal first if it is a generation."""
        self.counters.requests += 1
        plan, data = await self._plan(request)
        self.counters.annotated += plan.annotated
        self.counters.derived += plan.derived
        self.counters.stripped += plan.stripped
        self.counters.passthrough += plan.body is None
        app = None
        if request.body_exists and self._is_generation(request):
            app = self.telemetry.app(request.headers.get(self.config.app_header))
            session = "none" if plan.session_id is None else "derived" if plan.derived else "named"
            self.telemetry.request(app, session, bool(plan.route_key), plan.done)
        name, ticket = self._dynamo_name(plan), None
        if name is not None and self.backlog is not None:
            # Sent under its name unless requests of that name are already waiting for a first token.
            ticket = self.backlog.admit(name, len(data) if isinstance(data, bytes) else 0, plan.streamed)
            if ticket is None:
                name = None
        try:
            if plan.opens_session and self.config.explicit_open:
                await self._open_session(plan.session_id)
            return await self._relay(request, data, plan, app, name, ticket)
        finally:
            if ticket is not None and self.backlog is not None:
                self.backlog.started(ticket)        # however the request ended, it waits no longer
            self._settle(plan)

    def _node_key(self, plan: Rewrite) -> str | None:
        """What picks a request's node: the route key or the conversation, whichever ``node_key`` puts first."""
        if plan.one_off:
            return None
        first, second = (plan.route_key, plan.session_id) if self.config.node_key == "route" else (plan.session_id, plan.route_key)
        return first or second

    def _record(self, plan: Rewrite, data: _Body, status: int, sent: float, first_byte: float | None,
                reported: tuple | None, name: str | None, node: str | None = None) -> None:
        """Write the request's line of the capture. Whatever goes wrong here, the request is not touched."""
        try:
            took = time.monotonic() - sent
            row: dict[str, Any] = {"t": round(self._clock() - took, 3), "ttft": None if first_byte is None else round(first_byte, 4),
                                   "dur": round(took, 4), "status": status, "bytes": len(data) if isinstance(data, bytes) else 0,
                                   "marks": list(plan.marks or ()), "app": plan.app, "sid": plan.session_id, "key": plan.route_key}
            if reported is not None:
                row["p"], row["c"], row["o"] = reported
            if self.config.engine == "dynamo":
                row["named"] = name is not None
            if node is not None:
                row["node"] = node
            self.capture.write(row)
        except Exception as exc:        # a record is never worth a request
            log.warning("capture record failed (%s)", _where(exc))

    def _dynamo_name(self, plan: Rewrite) -> str | None:
        """What a request is named to Dynamo as its session; None for none, and for any other engine.

        With dynamo_affinity_key "route" the name is FHR's route key, otherwise the session. A one-off
        request names no session and so takes no place in Dynamo's table.
        """
        if self.config.engine != "dynamo" or plan.one_off or self.config.dynamo_affinity_key == "none":
            return None
        by_route = self.config.dynamo_affinity_key == "route"
        return (plan.route_key if by_route else None) or plan.session_id

    async def _plan(self, request: web.Request) -> tuple[Rewrite, _Body]:
        """Decide what to send upstream: the filter's rewrite, or the body as it arrives.

        Only a generation request small enough to hold is read; everything else is streamed
        through without being buffered.
        """
        if not request.body_exists:
            return UNCHANGED, None
        limit = self.config.max_body_bytes
        if not self._is_generation(request) or (request.content_length or 0) > limit:
            return UNCHANGED, request.content
        raw, complete = await _read_up_to(request.content, limit)
        if not complete:
            return UNCHANGED, _chain(raw, request.content)
        plan = self._filter(raw, request)
        return plan, raw if plan.body is None else plan.body

    def _filter(self, raw: bytes, request: web.Request) -> Rewrite:
        """Run the filter; on any failure forward the request untouched (fail open)."""
        try:
            return self.rewriter.rewrite(raw, self._meta(request.headers))
        except Exception as exc:
            self.counters.filter_errors += 1
            log.warning("request filter failed (%s); forwarding it unmodified", _where(exc))
            return UNCHANGED

    def _is_generation(self, request: web.Request) -> bool:
        return request.method == "POST" and _normal_path(request.path) in self._routes

    def _meta(self, headers: CIMultiDictProxy[str]) -> RequestMeta:
        config = self.config
        return RequestMeta(
            trusted=self._is_trusted(headers.get(config.token_header)),
            session=((headers.get(config.dynamo_session_header) if config.engine == "dynamo" else None)
                     or headers.get(config.session_header)),
            tenant=headers.get(config.tenant_header) or None,
            app=headers.get(config.app_header) or None,
            user=headers.get(config.user_header) or None,
            done=(headers.get(config.done_header, "").strip().lower() == "true"
                  or (config.engine == "dynamo" and headers.get(config.dynamo_final_header, "").strip().lower() == "true")),
        )

    def _is_trusted(self, presented: str | None) -> bool:
        """True if the client presented a token from the operator's allow list."""
        if not presented:
            return False
        given = presented.encode()
        # Compare against every token, so timing does not reveal which one came close.
        matches = [hmac.compare_digest(given, token) for token in self._tokens]
        return any(matches)

    async def _relay(
        self, request: web.Request, data: _Body, plan: Rewrite, app: str | None = None,
        name: str | None = None, ticket: Ticket | None = None,
    ) -> web.StreamResponse:
        """Send the request upstream and copy the response back as it arrives.

        An engine closes a connection that has been idle for a few seconds. If it does so just
        as the adapter reuses that connection, the request fails before any of the response has
        arrived. A request whose body is held in memory is then sent once more, on another
        connection; a streamed body has been consumed and cannot be.
        """
        response: web.StreamResponse | None = None
        resendable = data is None or isinstance(data, bytes)
        attempts = 2 if resendable else 1
        nodes, node, unreachable = self.nodes, None, []
        key = self._node_key(plan) if nodes is not None else None
        try:
            while True:
                attempts -= 1
                sent = time.monotonic()
                if nodes is not None:
                    if node is not None:
                        nodes.end(node)
                    node = nodes.choose(key, unreachable)
                    nodes.begin(node)
                try:
                    async with self._http.request(
                        request.method,
                        URL((node.url if node is not None else self._upstream) + request.rel_url.raw_path_qs, encoded=True),
                        headers=self._request_headers(request, data, plan, name),
                        data=data,
                        allow_redirects=False,
                    ) as upstream:
                        response = web.StreamResponse(
                            status=upstream.status,
                            reason=upstream.reason,
                            headers=_end_to_end(upstream.headers),
                        )
                        tap = _FinishReasonTap(upstream, self.config.max_response_bytes, plan.session_id)
                        usage = UsageTap(upstream.content_type, self.config.max_response_bytes, app is not None)
                        first_byte = None
                        await response.prepare(request)
                        try:
                            async for chunk in upstream.content.iter_any():
                                if first_byte is None:
                                    first_byte = time.monotonic() - sent
                                if ticket is not None and self.backlog is not None and carries_a_token(chunk):
                                    self.backlog.started(ticket)
                                    ticket = None
                                tap.feed(chunk)
                                usage.feed(chunk)
                                await response.write(chunk)
                            tap.record(self.table)
                        finally:
                            # Counted however the relay ends. Many clients close the connection the
                            # moment they have the last event of a stream; the write of what is left
                            # then fails, and an answer counted only after that write would go
                            # uncounted. The server's token counts arrive before that point.
                            if app is not None:
                                if plan.session_id is not None:
                                    reason = usage.finish_reason()      # of a streamed answer; a JSON answer's is read by the tap above
                                    if reason is not None:
                                        self.table.record_finish(plan.session_id, reason)
                                reported = usage.usage()
                                self.telemetry.answered(app, upstream.status, first_byte, reported)
                                if self.capture is not None and plan.marks is not None:
                                    self._record(plan, data, upstream.status, sent, first_byte, reported, name,
                                                 node.name if node is not None else None)
                                if reported is not None and self.backlog is not None and isinstance(data, bytes):
                                    self.backlog.learn(len(data), reported[0])
                        await response.write_eof()
                    return response
                except _CONNECTION_LOST as exc:
                    if (node is not None and response is None and isinstance(exc, aiohttp.ClientConnectorError)
                            and resendable and len(unreachable) + 1 < len(nodes.nodes)):
                        # The node cannot be reached: leave it out for a while and send the request to the next node
                        # in its key's order. Its KV blocks are on the node that is down, so it is computed there.
                        nodes.failed(node)
                        unreachable.append(node)
                        attempts = max(attempts, 1)
                        log.warning("node %s cannot be reached (%s); the request goes to another node", node.name, type(exc).__name__)
                        continue
                    if node is not None and isinstance(exc, aiohttp.ClientConnectorError):
                        nodes.failed(node)
                    if response is not None or attempts <= 0 or isinstance(exc, aiohttp.ClientConnectorError):
                        raise
                    self.counters.upstream_retries += 1
                    log.info("upstream closed the connection before answering (%s); sending the request "
                             "again", type(exc).__name__)
        except (aiohttp.ClientError, asyncio.TimeoutError, ConnectionResetError) as exc:
            if response is None or not response.prepared:
                log.warning("upstream gave no response (%s)", type(exc).__name__)
                return _gateway_error(exc)
            # Part of the response is out. Cutting the connection is the only way left to
            # tell the client that it is incomplete (unless it is the client that has gone).
            log.info("response cut short (%s)", type(exc).__name__)
            if request.transport is not None:
                request.transport.abort()
            return response
        finally:
            if node is not None:
                nodes.end(node)

    def _request_headers(self, request: web.Request, data: _Body, plan: Rewrite | None = None,
                         name: str | None = None) -> CIMultiDict[str]:
        """The client's headers without the adapter's token and per-connection ones.

        A body held in memory may have been rewritten, so its length is recomputed. The route
        key is the adapter's to set: one a client sent is dropped, so a client cannot pick a
        server.
        """
        drop = self._not_forwarded
        if isinstance(data, bytes):
            drop = drop | {"content-length"}
        headers = _end_to_end(request.headers, drop)
        if plan is not None and plan.route_key and self.config.route_header:
            headers[self.config.route_header] = plan.route_key
        if plan is not None and self.config.engine == "dynamo":
            # The label for Dynamo: the session, where its frontend looks for one. With session
            # affinity switched on there, the session's later requests go to the workers that
            # hold its KV. A one-off request names no session and so takes no place in Dynamo's table.
            # With dynamo_affinity_key "route" the name is FHR's route key: what a client put in
            # Dynamo's two headers is then not passed on (the key belongs to more than one conversation).
            # Nor is it when the request yields (``name`` is None though it has one): a session the
            # client named would bind the request to the worker it is being kept from.
            by_route = self.config.dynamo_affinity_key == "route"
            if by_route or (name is None and self._dynamo_name(plan) is not None):
                headers.popall(self.config.dynamo_session_header, None)
                headers.popall(self.config.dynamo_final_header, None)
            if name:
                headers[self.config.dynamo_session_header] = name
                if plan.done and not by_route:
                    headers[self.config.dynamo_final_header] = "true"
        return headers

    def _settle(self, plan: Rewrite) -> None:
        """After the response, however it ended: start the session's hold or end it (SGLang).

        A session the client declared done is closed now; any other starts counting down
        to its expiry.
        """
        if plan.session_id is None:
            return
        if plan.learn_class is not None and self.rewriter.learner is not None:
            self.rewriter.learner.ended(plan.session_id, plan.learn_class)
        if plan.holds_session:
            self.table.request_finished(plan.session_id)
        if plan.close_after and self.table.mark_closed(plan.session_id):
            self.closer.submit(plan.session_id)
            self._wake.set()

    # -- SGLang session calls ----------------------------------------------------------

    async def sweep(self) -> None:
        """Close the sessions whose time is up or that a bound pushed out.

        The background task calls this every ``sweep_interval_s`` and whenever a session is
        declared done.
        """
        for session_id in self.table.expired(self._clock()):
            if self.table.mark_closed(session_id):
                self.closer.submit(session_id)
        for session_id in self.table.take_evicted():
            self.closer.submit(session_id)
        await self.closer.flush()

    async def _sweep_forever(self) -> None:
        while True:
            with contextlib.suppress(asyncio.TimeoutError):
                await asyncio.wait_for(self._wake.wait(), self.config.sweep_interval_s)
            self._wake.clear()
            try:
                await self.sweep()
            except Exception as exc:  # one bad sweep must not end the sweeping
                log.warning("session sweep failed (%s)", _where(exc))

    async def _open_session(self, session_id: str | None) -> None:
        """Open the session explicitly, for engines that do not open one on first use."""
        payload = {**self.config.open_session_args, SESSION_KEY: session_id}
        status = await self._post_json("/open_session", payload)
        if status is None or status >= 300:
            log.warning("explicit session open failed (status %s); forwarding anyway", status)

    async def _post_json(self, path: str, payload: dict[str, Any]) -> int | None:
        """Make one of the adapter's own calls to the engine.

        Returns the status, or None if the engine did not answer in time.
        """
        try:
            async with self._http.post(
                self._upstream + path,
                data=json.dumps(payload).encode(),
                headers={**self.config.session_call_headers, "Content-Type": "application/json"},
                timeout=aiohttp.ClientTimeout(total=self.config.session_call_timeout_s),
            ) as response:
                return response.status
        except (aiohttp.ClientError, asyncio.TimeoutError):
            return None


ADAPTER_KEY = web.AppKey("fhr_adapter", Adapter)


def create_app(
    config: AdapterConfig, *, clock: Callable[[], float] = time.time
) -> web.Application:
    """Build the router filter. Serve it with ``RUNNER_OPTIONS`` (see there for why).

    ``clock`` supplies wall-clock seconds; tests replace it to move time.
    """
    adapter = Adapter(config, clock)
    app = web.Application()
    app[ADAPTER_KEY] = adapter
    app.router.add_get(HEALTH_PATH, adapter.healthz)
    app.router.add_get(METRICS_PATH, adapter.metrics)
    app.router.add_route("*", "/{path:.*}", adapter.handle)
    app.cleanup_ctx.append(adapter.lifespan)
    return app


class _FinishReasonTap:
    """Copies a small JSON response as it passes, to read ``finish_reason`` when it ends.

    Only a response declared as JSON is copied, so a streamed one (server-sent events)
    never is; nor is anything copied for a request that was not counted under a session.
    A copy that outgrows ``limit`` is dropped. The copy lives until the response ends.
    """

    def __init__(
        self, upstream: aiohttp.ClientResponse, limit: int, session_id: str | None
    ) -> None:
        wanted = session_id is not None and upstream.content_type == "application/json"
        self._session_id = session_id
        self._limit = limit
        self._size = 0
        self._chunks: list[bytes] | None = [] if wanted else None

    def feed(self, chunk: bytes) -> None:
        if self._chunks is None:
            return
        self._size += len(chunk)
        if self._size > self._limit:
            self._chunks = None
        else:
            self._chunks.append(chunk)

    def record(self, table: SessionTable) -> None:
        """Store the finish reason of the response that just ended, if it had one."""
        if self._chunks is None or self._session_id is None:
            return
        reason = _finish_reason(b"".join(self._chunks))
        if reason is not None:
            table.record_finish(self._session_id, reason)


def _finish_reason(raw: bytes) -> str | None:
    """``choices[0].finish_reason`` of an OpenAI-style response, if it has one."""
    try:
        document = json.loads(raw)
    except (ValueError, RecursionError):
        return None
    choices = document.get("choices") if isinstance(document, dict) else None
    first = choices[0] if isinstance(choices, list) and choices else None
    reason = first.get("finish_reason") if isinstance(first, dict) else None
    if isinstance(reason, str) and len(reason) <= _MAX_FINISH_REASON_LEN:
        return reason
    return None


def _end_to_end(
    headers: CIMultiDictProxy[str], drop: frozenset[str] = frozenset()
) -> CIMultiDict[str]:
    """Copy headers, leaving out ``drop`` and those that belong to a single connection."""
    named = {
        token.strip().lower()
        for value in headers.getall("Connection", ())
        for token in value.split(",")
    }
    skip = _HOP_BY_HOP | named | drop
    return CIMultiDict((name, value) for name, value in headers.items() if name.lower() not in skip)


def _normal_path(path: str) -> str:
    """Collapse ``//`` and dot segments, so a route cannot be dodged by respelling it."""
    return posixpath.normpath("/" + path.lstrip("/"))


def _where(exc: BaseException) -> str:
    """Exception type and source line. Not its message, which could quote request data."""
    frames = traceback.extract_tb(exc.__traceback__)
    if not frames:
        return type(exc).__name__
    return f"{type(exc).__name__} at {os.path.basename(frames[-1].filename)}:{frames[-1].lineno}"


def _gateway_error(exc: BaseException) -> web.Response:
    """The response when the upstream gave none: 504 if it timed out, else 502."""
    timed_out = isinstance(exc, asyncio.TimeoutError)
    return web.json_response(
        {"error": {"message": "upstream did not answer", "type": "fhr_adapter_upstream_error"}},
        status=504 if timed_out else 502,
    )


async def _read_up_to(stream: aiohttp.StreamReader, limit: int) -> tuple[bytes, bool]:
    """Read a body of at most ``limit`` bytes.

    Returns what was read and whether that is the whole body; if not, the rest is still in
    ``stream``.
    """
    body = bytearray()
    while len(body) <= limit:
        chunk = await stream.readany()
        if not chunk:
            return bytes(body), True
        body += chunk
    return bytes(body), False


async def _chain(head: bytes, rest: aiohttp.StreamReader) -> AsyncIterator[bytes]:
    """A body that was partly read: the part already taken, then the rest as it arrives."""
    yield head
    async for chunk in rest.iter_any():
        yield chunk
