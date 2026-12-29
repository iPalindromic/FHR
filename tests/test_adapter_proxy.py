"""The router filter end to end: a client, the adapter, and a fake engine and analyzer."""

from __future__ import annotations

import asyncio
import gzip
import json
import logging
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import aiohttp
import pytest
from aiohttp import web
from aiohttp.test_utils import TestClient, TestServer, unused_port
from multidict import CIMultiDict
from yarl import URL

import fhr3
from fhr3 import signals
from fhr3.adapter.backlog import NameBacklog
from fhr3.adapter.config import AdapterConfig
from fhr3.adapter.proxy import ADAPTER_KEY, RUNNER_OPTIONS, Adapter, create_app

CHAT = "/v1/chat/completions"
PROMPT = "PROMPT-TEXT-THAT-MUST-STAY-PRIVATE"
COMPLETION = "COMPLETION-TEXT-THAT-MUST-STAY-PRIVATE"
BODY = {"model": "m", "messages": [{"role": "user", "content": PROMPT}]}
SESSION_CALLS = ("/open_session", "/close_session")
HANDLED = web.AppKey("handled", list)   # paths of the requests the adapter has finished with
SSE_EVENTS = (b'data: {"choices": [{"finish_reason": null}]}\n\n', b"data: [DONE]\n\n")

PROFILES = {
    "deployment": "llama-prod",
    "generated_at": 990.0,
    "expires_at": 1600.0,
    "default": {
        "one_off": False,
        "template_tokens": 0,
        "expires_s": {"1": 580, "2": 530, "8": 300},
    },
    "apps": {
        "hr-assistant": {
            "one_off": False,
            "template_tokens": 3968,
            "expires_s": {"1": 600, "4": 420},
        },
        "ticket-triage": {"one_off": True, "template_tokens": 1536, "expires_s": {}},
    },
}


class Clock:
    def __init__(self, now: float = 1000.0) -> None:
        self.now = now

    def __call__(self) -> float:
        return self.now


@dataclass
class Seen:
    """One request as the fake engine received it."""

    method: str
    path: str
    target: str             # the request target exactly as it came over the wire
    headers: CIMultiDict
    body: bytes

    @property
    def json(self) -> Any:
        return json.loads(self.body)


class FakeEngine:
    """Stands in for vLLM or SGLang: records every request and answers plausibly."""

    def __init__(self) -> None:
        self.seen: list[Seen] = []
        self.session_call_status = 200
        self.usage: dict | None = None      # token counts to report in a JSON answer
        self.stream_chunks = SSE_EVENTS     # a streamed response: two chunks, a pause between
        self.release = asyncio.Event()      # ends that pause
        self.first = asyncio.Event()        # cleared by a test: a stream is accepted and its first chunk held back
        self.first.set()
        self.streams_finished = 0
        self.streams_cancelled = 0
        self.url = ""

    def app(self) -> web.Application:
        app = web.Application(middlewares=[self._record], client_max_size=64 * 1024 * 1024)
        for path in SESSION_CALLS:
            app.router.add_post(path, self._session_call)
        for path in (CHAT, "/v1/completions", "/generate"):
            app.router.add_post(path, self._generate)
        app.router.add_get("/v1/models", self._models)
        app.router.add_get("/cut", self._cut)
        app.router.add_route("*", "/{path:.*}", self._other)
        return app

    @property
    def generations(self) -> list[Seen]:
        return [seen for seen in self.seen if seen.path not in SESSION_CALLS]

    @property
    def closed(self) -> list[str]:
        return [seen.json["session_id"] for seen in self.seen if seen.path == "/close_session"]

    @web.middleware
    async def _record(self, request: web.Request, handler) -> web.StreamResponse:
        body = await request.read()
        self.seen.append(
            Seen(request.method, request.path, request.raw_path, CIMultiDict(request.headers), body)
        )
        return await handler(request)

    async def _session_call(self, request: web.Request) -> web.Response:
        return web.json_response({}, status=self.session_call_status)

    async def _generate(self, request: web.Request) -> web.StreamResponse:
        try:
            streamed = (await request.json()).get("stream") is True
        except (ValueError, AttributeError):
            streamed = False
        if not streamed:
            message = {"role": "assistant", "content": COMPLETION}
            document = {"choices": [{"finish_reason": "stop", "message": message}]}
            if self.usage is not None:
                document["usage"] = self.usage
            return web.json_response(document)
        response = web.StreamResponse(headers={"Content-Type": "text/event-stream"})
        await response.prepare(request)
        await self.first.wait()
        await response.write(self.stream_chunks[0])
        try:
            await self.release.wait()
        except asyncio.CancelledError:      # the connection went away mid-stream
            self.streams_cancelled += 1
            raise
        await response.write(self.stream_chunks[1])
        self.streams_finished += 1
        return response

    async def _models(self, request: web.Request) -> web.Response:
        headers = {
            "x-engine": "fake",
            "Connection": "x-internal",
            "x-internal": "1",
            "Set-Cookie": "engine-cookie=for-one-client",
        }
        return web.json_response({"data": []}, headers=headers)

    async def _cut(self, request: web.Request) -> web.StreamResponse:
        response = web.StreamResponse()
        await response.prepare(request)
        await response.write(b"partial")
        assert request.transport is not None
        request.transport.abort()
        return response

    async def _other(self, request: web.Request) -> web.Response:
        if request.path == "/missing":
            return web.json_response({"error": "no such route"}, status=404)
        if request.path == "/slow":
            await asyncio.sleep(30)
        if request.path == "/compressed":
            headers = {"Content-Encoding": "gzip", "Content-Type": "application/json"}
            return web.Response(body=gzip.compress(b'{"compressed": true}'), headers=headers)
        return web.Response(text="ok")


class FakeAnalyzer:
    def __init__(self) -> None:
        self.document: dict[str, Any] = json.loads(json.dumps(PROFILES))
        self.url = ""

    async def profiles(self, request: web.Request) -> web.Response:
        return web.json_response(self.document, headers={"ETag": '"v1"'})


@pytest.fixture
async def engine():
    fake = FakeEngine()
    server = TestServer(fake.app())
    await server.start_server(auto_decompress=False)    # record bodies as they arrive
    fake.url = str(server.make_url(""))
    yield fake
    fake.first.set()
    fake.release.set()
    await server.close()


@pytest.fixture
async def analyzer():
    fake = FakeAnalyzer()
    app = web.Application()
    app.router.add_get("/v1/profiles", fake.profiles)
    server = TestServer(app)
    await server.start_server()
    fake.url = str(server.make_url(""))
    yield fake
    await server.close()


@pytest.fixture
async def start_adapter(engine):
    """Start the adapter in front of the fake engine; returns a client for it and its state.

    Sweeps are left to the tests (the interval is an hour) unless a test says otherwise.
    """
    clients: list[TestClient] = []

    async def start(
        engine_kind: str = "vllm", clock: Callable[[], float] = time.time, **settings: Any
    ) -> tuple[TestClient, Adapter]:
        settings.setdefault("upstream_url", engine.url)
        settings.setdefault("sweep_interval_s", 3600.0)
        # Most tests here are about what the filter does with what a request says. Working out a
        # session the request does not name has its own tests, which switch it on.
        settings.setdefault("derive_sessions", False)
        # The application label has its own test, which switches it on; the others compare whole signals.
        settings.setdefault("app_label", "off")
        app = create_app(AdapterConfig(engine=engine_kind, **settings), clock=clock)
        app[HANDLED] = []
        app.middlewares.append(note_handled)
        server = TestServer(app)
        # TestServer already asks for handler cancellation itself.
        options = {k: v for k, v in RUNNER_OPTIONS.items() if k != "handler_cancellation"}
        await server.start_server(**options)
        client = TestClient(server)
        await client.start_server()
        clients.append(client)
        return client, app[ADAPTER_KEY]

    yield start
    for client in clients:
        await client.close()


@web.middleware
async def note_handled(request: web.Request, handler) -> web.StreamResponse:
    """Lets a test wait until the adapter is done with a request, not just the client."""
    try:
        return await handler(request)
    finally:
        request.app[HANDLED].append(request.path)


async def eventually(condition: Callable[[], bool], timeout: float = 5.0) -> None:
    async def poll() -> None:
        while not condition():
            await asyncio.sleep(0.005)

    await asyncio.wait_for(poll(), timeout)


async def post(client: TestClient, body: Any = BODY, path: str = CHAT, **headers: str) -> int:
    """POST a JSON body with ``x_session_id="s1"``-style headers; returns the status.

    Returns once the adapter has finished with the request, which is a moment after the
    client has the whole response.
    """
    named = {name.replace("_", "-"): value for name, value in headers.items()}
    handled = client.app[HANDLED]
    before = len(handled)
    async with client.post(path, json=body, headers=named) as response:
        await response.read()
    await eventually(lambda: len(handled) > before)
    return response.status


def as_spelt(client: TestClient, target: str) -> URL:
    """A URL for the adapter that the HTTP client will not normalise on the way out."""
    return URL(str(client.make_url("")).rstrip("/") + target, encoded=True)


def signal_of(seen: Seen) -> dict[str, Any]:
    return seen.json["kv_transfer_params"]["fhr"]


# -- forwarding ------------------------------------------------------------------------


async def test_other_routes_are_proxied_untouched(engine, start_adapter):
    client, adapter = await start_adapter("vllm")
    raw = json.dumps({"prompt": PROMPT, "kv_hints": {"x": 1}, "priority": 9}, indent=2).encode()

    target = "/v1/models?limit=5&x=%2F&y=a+b%20c"
    async with client.session.get(as_spelt(client, target)) as response:
        assert response.status == 200
        assert response.headers["x-engine"] == "fake"
        assert "x-internal" not in response.headers  # named by the engine's Connection header
        assert await response.json() == {"data": []}
    async with client.post("/tokenize", data=raw, headers={"x-session-id": "s1"}) as response:
        assert await response.text() == "ok"

    models, tokenize = engine.seen
    assert (models.method, models.target) == ("GET", target)
    assert (tokenize.method, tokenize.body) == ("POST", raw)
    assert tokenize.headers["x-session-id"] == "s1"
    assert adapter.snapshot()["passthrough"] == 2
    assert adapter.snapshot()["annotated"] == 0
    assert len(adapter.table) == 0


async def test_only_post_is_filtered_on_a_generation_route(engine, start_adapter):
    client, adapter = await start_adapter("vllm")
    raw = json.dumps({**BODY, "priority": 1}).encode()
    async with client.put(CHAT, data=raw, headers={"x-session-id": "s1"}) as response:
        await response.read()
    assert engine.seen[0].body == raw
    assert len(adapter.table) == 0


async def test_upstream_status_and_body_are_relayed(engine, start_adapter):
    client, _ = await start_adapter("vllm")
    async with client.get("/missing") as response:
        assert response.status == 404
        assert await response.json() == {"error": "no such route"}


async def test_unreachable_upstream_gives_502(start_adapter):
    client, adapter = await start_adapter("vllm", upstream_url=f"http://127.0.0.1:{unused_port()}")
    async with client.post(CHAT, json=BODY, headers={"x-session-id": "s1"}) as response:
        assert response.status == 502
        assert (await response.json())["error"]["type"] == "fhr_adapter_upstream_error"
    assert adapter.snapshot()["requests"] == 1


class DroppingUpstream:
    """A raw HTTP server that closes its first ``drops`` connections after reading the request,
    without a byte of response: what an engine does to an idle connection it has timed out."""

    def __init__(self, drops: int) -> None:
        self.drops = drops
        self.bodies: list[bytes] = []
        self.url = ""
        self._server: asyncio.AbstractServer | None = None

    async def start(self) -> None:
        self._server = await asyncio.start_server(self._serve, "127.0.0.1", 0)
        self.url = f"http://127.0.0.1:{self._server.sockets[0].getsockname()[1]}"

    async def close(self) -> None:
        assert self._server is not None
        self._server.close()
        await self._server.wait_closed()

    async def _serve(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        try:
            head = await reader.readuntil(b"\r\n\r\n")
            length = 0
            for line in head.split(b"\r\n"):
                if line.lower().startswith(b"content-length:"):
                    length = int(line.split(b":", 1)[1])
            self.bodies.append(await reader.readexactly(length))
            if len(self.bodies) > self.drops:
                payload = b'{"choices": [{"finish_reason": "stop"}]}'
                writer.write(b"HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: "
                             + str(len(payload)).encode() + b"\r\nConnection: close\r\n\r\n" + payload)
                await writer.drain()
        finally:
            writer.close()


async def test_a_request_the_engine_dropped_unanswered_is_sent_once_more(start_adapter):
    """An engine closes an idle connection after a few seconds, at times just as the adapter reuses it."""
    upstream = DroppingUpstream(drops=1)
    await upstream.start()
    try:
        client, adapter = await start_adapter("vllm", upstream_url=upstream.url)
        async with client.post(CHAT, json=BODY, headers={"x-session-id": "s1"}) as response:
            assert response.status == 200
            assert (await response.json())["choices"][0]["finish_reason"] == "stop"
        assert len(upstream.bodies) == 2 and upstream.bodies[0] == upstream.bodies[1]     # the same rewritten body
        assert json.loads(upstream.bodies[1])["kv_transfer_params"]["fhr"]["session"] == "s1"
        snapshot = adapter.snapshot()
        assert (snapshot["requests"], snapshot["annotated"], snapshot["upstream_retries"]) == (1, 1, 1)
    finally:
        await upstream.close()


async def test_a_request_dropped_twice_gives_502_after_one_retry(start_adapter):
    upstream = DroppingUpstream(drops=5)
    await upstream.start()
    try:
        client, adapter = await start_adapter("vllm", upstream_url=upstream.url)
        async with client.post(CHAT, json=BODY, headers={"x-session-id": "s1"}) as response:
            assert response.status == 502
        assert len(upstream.bodies) == 2
        assert adapter.snapshot()["upstream_retries"] == 1
    finally:
        await upstream.close()


async def test_a_streamed_body_is_not_sent_again(start_adapter):
    """A body too large to hold is streamed through; once consumed it cannot be replayed."""
    upstream = DroppingUpstream(drops=5)
    await upstream.start()
    try:
        client, adapter = await start_adapter("vllm", upstream_url=upstream.url, max_body_bytes=8)
        async with client.post(CHAT, json=BODY) as response:
            assert response.status == 502
        assert len(upstream.bodies) == 1
        assert adapter.snapshot()["upstream_retries"] == 0
    finally:
        await upstream.close()


async def test_idle_connections_are_dropped_before_the_engine_closes_them(start_adapter):
    """vLLM and SGLang close an idle connection after 5 seconds; the adapter must let go sooner."""
    _, adapter = await start_adapter("vllm")
    assert adapter.config.upstream_keepalive_s < 5.0
    assert adapter._http.connector._keepalive_timeout == adapter.config.upstream_keepalive_s


async def test_in_front_of_a_group_every_request_can_have_a_connection_of_its_own(engine, start_adapter):
    """A Kubernetes Service balances connections, not requests. An adapter that kept its connections
    would send most requests to the servers it happened to be connected to."""
    client, adapter = await start_adapter("vllm", upstream_new_connection_per_request=True)
    assert adapter._http.connector.force_close is True
    for _ in range(3):
        assert await post(client, x_session_id="s1") == 200
    assert len(engine.generations) == 3


async def test_silent_upstream_gives_504(engine, start_adapter):
    client, _ = await start_adapter("vllm", read_timeout_s=0.05)
    async with client.get("/slow") as response:
        assert response.status == 504
        assert (await response.json())["error"]["type"] == "fhr_adapter_upstream_error"


async def test_streamed_response_is_forwarded_as_it_arrives(engine, start_adapter):
    client, adapter = await start_adapter("vllm")
    request = client.post(CHAT, json={**BODY, "stream": True}, headers={"x-session-id": "s1"})
    async with request as response:
        assert response.headers["Content-Type"] == "text/event-stream"
        first = await asyncio.wait_for(response.content.readany(), 5)
        assert first == SSE_EVENTS[0]
        assert engine.streams_finished == 0     # the engine is still generating
        engine.release.set()
        rest = await asyncio.wait_for(response.content.read(), 5)
    assert rest == SSE_EVENTS[1]
    assert engine.streams_finished == 1


async def test_finish_reason_is_read_only_from_small_plain_json_responses(engine, start_adapter):
    client, adapter = await start_adapter("vllm", max_response_bytes=1024)
    await post(client, x_session_id="plain")
    assert adapter.table.get("plain").finish_reason == "stop"

    # A stream is never parsed, even one whose chunks would add up to a JSON document.
    engine.stream_chunks = (b'{"choices": [{"finish_reason":', b' "length"}]}')
    engine.release.set()
    await post(client, {**BODY, "stream": True}, x_session_id="streamed")
    assert adapter.table.get("streamed").finish_reason is None

    # Nor is a response larger than the limit (the fake engine's is over 100 bytes).
    client, adapter = await start_adapter("vllm", max_response_bytes=64)
    await post(client, x_session_id="large")
    assert adapter.table.get("large").finish_reason is None


async def test_response_cut_off_upstream_is_not_passed_off_as_complete(engine, start_adapter):
    client, _ = await start_adapter("vllm")
    with pytest.raises(aiohttp.ClientError):
        async with client.get("/cut") as response:
            await response.read()


async def test_client_that_goes_away_cancels_the_upstream_request(engine, start_adapter):
    client, _ = await start_adapter("sglang")
    headers = {"x-session-id": "s1", "x-fhr-done": "true"}
    response = await client.post(CHAT, json={**BODY, "stream": True}, headers=headers)
    await response.content.readany()
    response.close()                            # hang up mid-stream

    await eventually(lambda: engine.streams_cancelled == 1)     # the engine stops generating
    await eventually(lambda: engine.closed == ["s1"])           # and done is still honoured
    assert engine.streams_finished == 0


async def send_raw(client: TestClient, request: bytes) -> bytes:
    """Send bytes to the adapter as they are, without an HTTP client adding headers."""
    reader, writer = await asyncio.open_connection(client.host, client.port)
    writer.write(request)
    answer = await reader.read()
    writer.close()
    return answer


async def test_no_headers_are_added_to_a_request(engine, start_adapter):
    client, _ = await start_adapter("vllm")
    answer = await send_raw(
        client,
        b"POST /tokenize HTTP/1.1\r\nHost: adapter.example\r\nX-Custom: 1\r\n"
        b"Content-Length: 2\r\nConnection: close\r\n\r\n{}",
    )
    assert answer.startswith(b"HTTP/1.1 200 ")

    seen = engine.seen[-1]
    assert sorted(name.lower() for name in seen.headers) == ["content-length", "host", "x-custom"]
    assert seen.headers["Host"] != "adapter.example"    # the engine is addressed by its own name
    assert seen.body == b"{}"


async def test_one_clients_cookie_is_not_sent_for_another(engine, start_adapter):
    client, _ = await start_adapter("vllm")
    request = b"GET /v1/models HTTP/1.1\r\nHost: adapter.example\r\nConnection: close\r\n\r\n"
    assert b"engine-cookie=for-one-client" in await send_raw(client, request)
    await send_raw(client, request)
    assert all("Cookie" not in seen.headers for seen in engine.seen)


async def test_compressed_bodies_are_relayed_as_they_are(engine, start_adapter):
    client, adapter = await start_adapter("vllm")
    async with client.get("/compressed") as response:
        assert response.headers["Content-Encoding"] == "gzip"
        assert await response.json() == {"compressed": True}

    # A compressed request cannot be read by the filter, so it passes through, still compressed.
    packed = gzip.compress(json.dumps({**BODY, "priority": 1}).encode())
    headers = {"Content-Encoding": "gzip", "x-session-id": "s1"}
    async with client.post(CHAT, data=packed, headers=headers) as response:
        assert response.status == 200
    seen = engine.generations[-1]
    assert seen.body == packed and seen.headers["Content-Encoding"] == "gzip"
    assert len(adapter.table) == 0


async def test_health_and_metrics_are_answered_by_the_adapter(engine, start_adapter):
    client, _ = await start_adapter("sglang")
    await post(client, x_session_id="s1")

    async with client.get("/fhr/healthz") as response:
        assert response.status == 200
        assert await response.json() == {"status": "ok", "engine": "sglang"}
    async with client.get("/fhr/metrics") as response:
        metrics = await response.json()
    assert metrics == {
        "requests": 1,
        "annotated": 1,
        "derived": 0,
        "stripped": 0,
        "passthrough": 0,
        "filter_errors": 0,
        "upstream_retries": 0,
        "sessions_tracked": 1,
        "sessions_derived": 0,
        "route_keys": 1,
        "closes_sent": 0,
        "close_errors": 0,
        "profile_age_s": None,
    }
    assert [seen.path for seen in engine.seen] == [CHAT]

    # Only GET on those two paths belongs to the adapter.
    async with client.post("/fhr/metrics", data=b"x") as response:
        assert await response.text() == "ok"
    assert engine.seen[-1].path == "/fhr/metrics"


# -- vLLM ------------------------------------------------------------------------------


async def test_vllm_signal_is_attached_with_session_from_header(engine, start_adapter):
    client, adapter = await start_adapter("vllm", default_expires_s=300)

    for _ in range(2):
        assert await post(client, x_session_id="s1", x_fhr_tenant="t-04", x_fhr_app="chat") == 200

    first, second = engine.generations
    assert first.json == {
        **BODY,
        "session_id": "s1",
        "kv_transfer_params": {
            "fhr": {"v": 1, "session": "s1", "turn": 1, "tenant": "t-04", "expires_s": 300}
        },
    }
    assert signal_of(second)["turn"] == 2
    assert int(first.headers["Content-Length"]) == len(first.body)
    record = adapter.table.get("s1")
    assert (record.tenant, record.app, record.turns) == ("t-04", "chat", 2)
    assert record.finish_reason == "stop"
    assert adapter.snapshot()["annotated"] == 2


async def test_vllm_body_session_wins_and_other_kv_params_survive(engine, start_adapter):
    client, _ = await start_adapter("vllm")
    body = {**BODY, "session_id": "from-body", "kv_transfer_params": {"max_load_tokens": 64}}
    await post(client, body, "/v1/completions", x_session_id="from-header")

    sent = engine.generations[0].json
    assert sent["session_id"] == "from-body"
    assert sent["kv_transfer_params"] == {
        "max_load_tokens": 64,
        "fhr": {"v": 1, "session": "from-body", "turn": 1},
    }


async def test_request_without_a_session_is_forwarded_as_sent(engine, start_adapter):
    client, adapter = await start_adapter("vllm", default_expires_s=300)
    raw = json.dumps(BODY, indent=4).encode()
    async with client.post(CHAT, data=raw) as response:
        assert response.status == 200
    assert engine.generations[0].body == raw
    assert adapter.snapshot()["passthrough"] == 1
    assert len(adapter.table) == 0


@pytest.mark.parametrize("session", ["", "x" * (signals.MAX_SESSION_LEN + 1)])
async def test_unusable_session_header_is_no_identity(engine, start_adapter, session):
    client, adapter = await start_adapter("vllm")
    await post(client, x_session_id=session)
    assert "kv_transfer_params" not in engine.generations[0].json
    assert len(adapter.table) == 0


async def test_vllm_done_comes_from_the_header(engine, start_adapter):
    client, adapter = await start_adapter("vllm", default_expires_s=300)
    await post(client, x_session_id="s1")
    await post(client, x_session_id="s1", x_fhr_done="false")   # not a claim to be live
    await post(client, x_session_id="s1", x_fhr_done="TRUE")

    live, also_live, last = (signal_of(seen) for seen in engine.generations)
    assert "done" not in live and live["expires_s"] == 300
    assert "done" not in also_live
    assert last["done"] is True and "expires_s" not in last
    assert adapter.table.get("s1").done is True
    assert engine.closed == []      # vLLM has no close call


async def test_vllm_unusual_kv_transfer_params_are_left_alone(engine, start_adapter):
    client, adapter = await start_adapter("vllm")
    await post(client, {**BODY, "kv_transfer_params": "not-an-object"}, x_session_id="s1")
    assert engine.generations[0].json == {**BODY, "kv_transfer_params": "not-an-object"}
    assert adapter.snapshot()["annotated"] == 0


# -- trust -----------------------------------------------------------------------------

UNTRUSTED_EXTRAS = {
    "kv_transfer_params": {
        "fhr": {"session": "forged", "expires_s": 3600, "done": False, "turn": 99},
        "max_offload_tokens": 0,
        "max_load_tokens": 64,
    },
    "kv_hints": {"keep": True},
    "priority": 0,
}


@pytest.mark.parametrize("engine_kind", ["vllm", "sglang"])
async def test_untrusted_client_cannot_send_signals_or_hints(engine, start_adapter, engine_kind):
    client, adapter = await start_adapter(engine_kind, trusted_tokens=("tok-1",))

    await post(client, {**BODY, **UNTRUSTED_EXTRAS})                                 # no session
    await post(client, {**BODY, **UNTRUSTED_EXTRAS}, x_session_id="s1")
    await post(client, {**BODY, **UNTRUSTED_EXTRAS}, x_session_id="s1", x_fhr_client_token="tok-2")

    anonymous, *with_session = (seen.json for seen in engine.generations)
    assert anonymous == {**BODY, "kv_transfer_params": {"max_load_tokens": 64}}
    for turn, sent in enumerate(with_session, start=1):
        assert "kv_hints" not in sent and "priority" not in sent
        assert "max_offload_tokens" not in sent["kv_transfer_params"]
        assert sent["kv_transfer_params"]["max_load_tokens"] == 64
        assert sent["session_id"] == "s1"
        if engine_kind == "vllm":
            assert sent["kv_transfer_params"]["fhr"] == {"v": 1, "session": "s1", "turn": turn}
        else:
            assert "fhr" not in sent["kv_transfer_params"]
    assert adapter.snapshot()["stripped"] == 3
    assert adapter.table.get("forged") is None


async def test_emptied_kv_transfer_params_are_removed(engine, start_adapter):
    client, _ = await start_adapter("vllm")
    await post(client, {**BODY, "kv_transfer_params": {"fhr": {"done": False}}})
    assert engine.generations[0].json == BODY


async def test_trusted_client_keeps_its_signal_capped(engine, start_adapter):
    client, adapter = await start_adapter(
        "vllm", trusted_tokens=("tok-1", "tok-2"), default_expires_s=300
    )
    body = {
        **BODY,
        "session_id": "s1",
        "priority": 3,
        "kv_hints": {"keep": True},
        "kv_transfer_params": {
            "max_offload_tokens": 128,
            "fhr": {
                "session": "s1",
                "turn": 7,
                "tenant": "client-claimed",
                "done": False,
                "expected_return_s": 90,
                "expires_s": 999_999,
                "keep_tokens": 2048,
            },
        },
    }
    await post(client, body, x_fhr_client_token="tok-2", x_fhr_tenant="t-04")

    seen = engine.generations[0]
    assert "x-fhr-client-token" not in seen.headers
    assert (seen.json["priority"], seen.json["kv_hints"]) == (3, {"keep": True})
    assert seen.json["kv_transfer_params"]["max_offload_tokens"] == 128
    assert signal_of(seen) == {
        "v": 1,
        "session": "s1",
        "turn": 7,                              # the client's count, not the table's
        "tenant": "t-04",                       # the gateway's header outranks the client
        "done": False,
        "expected_return_s": 90,
        "expires_s": signals.MAX_EXPIRES_S,     # capped, and it beats the default of 300
        "keep_tokens": 2048,
    }
    assert adapter.snapshot()["stripped"] == 0


async def test_trusted_signal_without_any_session_is_still_capped(engine, start_adapter):
    client, adapter = await start_adapter("vllm", trusted_tokens=("tok-1",))
    body = {**BODY, "kv_transfer_params": {"fhr": {"ephemeral": True, "expires_s": 999_999}}}
    await post(client, body, x_fhr_client_token="tok-1")
    assert signal_of(engine.generations[0]) == {
        "v": 1, "ephemeral": True, "expires_s": signals.MAX_EXPIRES_S,
    }
    assert len(adapter.table) == 0


async def test_trusted_signal_can_name_the_session(engine, start_adapter):
    client, adapter = await start_adapter("vllm", trusted_tokens=("tok-1",))
    body = {**BODY, "kv_transfer_params": {"fhr": {"session": "s9", "done": True}}}
    await post(client, body, x_fhr_client_token="tok-1")
    sent = engine.generations[0].json
    assert sent["session_id"] == "s9"
    assert sent["kv_transfer_params"]["fhr"] == {"v": 1, "session": "s9", "turn": 1, "done": True}
    assert adapter.table.get("s9").done is True


async def test_token_header_is_removed_on_every_route(engine, start_adapter):
    client, _ = await start_adapter("vllm", trusted_tokens=("tok-1",))
    for token in ("tok-1", "wrong"):
        async with client.get("/v1/models", headers={"x-fhr-client-token": token}) as response:
            await response.read()
        await post(client, x_fhr_client_token=token)
    assert len(engine.seen) == 4
    assert all("x-fhr-client-token" not in seen.headers for seen in engine.seen)


async def test_empty_token_is_never_trusted(engine, start_adapter):
    client, _ = await start_adapter("vllm")     # no tokens configured at all
    await post(client, {**BODY, "priority": 1}, x_fhr_client_token="")
    assert "priority" not in engine.generations[0].json


async def test_repeated_keys_cannot_hide_a_field_from_the_filter(engine, start_adapter):
    """Parsers disagree on which duplicate wins; the engine must see what was checked."""
    client, adapter = await start_adapter("vllm")
    raw = b'{"prompt": "a", "nested": {"k": 1, "k": 2}, "prompt": "b"}'
    async with client.post("/v1/completions", data=raw) as response:
        await response.read()
    assert engine.generations[0].body == b'{"prompt":"b","nested":{"k":2}}'
    assert adapter.snapshot()["passthrough"] == 0


@pytest.mark.parametrize("path", ["//v1/chat/completions", "/v1/./chat/../chat/completions"])
async def test_respelled_route_is_still_filtered(engine, start_adapter, path):
    client, _ = await start_adapter("vllm")
    url = as_spelt(client, path)
    async with client.session.post(url, json={**BODY, "priority": 1}) as response:
        await response.read()
    seen = engine.generations[0]
    assert seen.target == path                  # forwarded as spelt
    assert "priority" not in seen.json


# -- profiles --------------------------------------------------------------------------


async def test_profile_supplies_the_hold_time_by_app_and_turn(engine, analyzer, start_adapter):
    clock = Clock(1000.0)
    client, adapter = await start_adapter(
        "vllm", clock, analyzer_url=analyzer.url, deployment="llama-prod", default_expires_s=45
    )
    await adapter.profiles.refresh()

    for _ in range(4):
        await post(client, x_session_id="hr", x_fhr_app="hr-assistant")
    await post(client, x_session_id="other", x_fhr_app="unknown-app")
    await post(client, x_session_id="bare")

    holds = [signal_of(seen).get("expires_s") for seen in engine.generations]
    assert holds == [600, 600, 600, 420, 580, 580]
    assert adapter.snapshot()["profile_age_s"] == 10.0

    clock.now = 1601.0      # the document has expired: only the configured fallback is left
    await post(client, x_session_id="hr", x_fhr_app="hr-assistant")
    assert signal_of(engine.generations[-1])["expires_s"] == 45


async def test_one_off_profile_on_vllm_caps_the_offload(engine, analyzer, start_adapter):
    client, adapter = await start_adapter(
        "vllm", Clock(), analyzer_url=analyzer.url, deployment="llama-prod", default_expires_s=45
    )
    await adapter.profiles.refresh()
    await post(client, x_session_id="s1", x_fhr_app="ticket-triage")

    sent = engine.generations[0].json
    assert sent["session_id"] == "s1"
    assert sent["kv_transfer_params"] == {
        "fhr": {"v": 1, "session": "s1", "turn": 1, "ephemeral": True},
        "max_offload_tokens": 1536,
    }


async def test_one_off_profile_on_sglang_sends_no_session(engine, analyzer, start_adapter):
    clock = Clock()
    client, adapter = await start_adapter(
        "sglang", clock, analyzer_url=analyzer.url, deployment="llama-prod", default_expires_s=45
    )
    await adapter.profiles.refresh()
    await post(client, {**BODY, "session_id": "s1"}, x_fhr_app="ticket-triage", x_fhr_done="true")

    assert engine.generations[0].json == BODY
    assert adapter.table.get("s1").turns == 1
    clock.now += 4000
    await adapter.sweep()
    assert engine.closed == []      # the engine never had this session open


async def test_the_learned_one_off_mark_is_for_a_conversations_first_prompt(engine, analyzer, start_adapter):
    """The analyzer marks an application one-off when its conversations do not come back. Given to every
    prompt of the application, the mark also falls on the later turns of a conversation that did come
    back: its history is then kept nowhere and computed again at every turn. With one_off_first_turn_only
    (the default) a prompt that shows the conversation continued is treated like any other."""
    client, adapter = await start_adapter(
        "vllm", Clock(), analyzer_url=analyzer.url, deployment="llama-prod", default_expires_s=45, trusted_tokens=("tok",),
        derive_sessions=True,
    )
    await adapter.profiles.refresh()
    params = lambda: engine.generations[-1].json["kv_transfer_params"]
    await post(client, x_session_id="s1", x_fhr_app="ticket-triage")                  # a first prompt: marked
    assert params() == {"fhr": {"v": 1, "session": "s1", "turn": 1, "ephemeral": True}, "max_offload_tokens": 1536}
    await post(client, x_session_id="s1", x_fhr_app="ticket-triage")                  # its session again: it did continue
    assert params() == {"fhr": {"v": 1, "session": "s1", "turn": 2, "expires_s": 530}}     # the hold time of a turn 2
    # a chat prompt that carries an earlier answer, with no session named
    await post(client, _chat("Classify this ticket.", "Category: billing.", "And its priority?"), x_fhr_app="ticket-triage")
    assert params()["fhr"]["turn"] == 2 and "ephemeral" not in params()["fhr"] and "max_offload_tokens" not in params()
    await post(client, _chat("Classify this other ticket."), x_fhr_app="ticket-triage")      # a first prompt again
    assert params()["fhr"]["turn"] == 1 and params()["fhr"]["ephemeral"] is True and params()["max_offload_tokens"] == 1536
    # what the application says itself is obeyed at any turn
    await post(client, x_session_id="s1", x_fhr_app="ticket-triage", x_fhr_done="true")
    assert params()["fhr"]["turn"] == 3 and params()["fhr"]["done"] is True
    own = {**BODY, "session_id": "s2", "kv_transfer_params": {"fhr": {"ephemeral": True}}}
    await post(client, own, x_fhr_app="ticket-triage", x_fhr_client_token="tok")
    await post(client, own, x_fhr_app="ticket-triage", x_fhr_client_token="tok")
    assert params()["fhr"]["turn"] == 2 and params()["fhr"]["ephemeral"] is True


async def test_with_the_setting_off_every_prompt_of_a_one_off_application_is_marked(engine, analyzer, start_adapter):
    """one_off_first_turn_only: false marks every prompt, for an application whose prompts all carry
    example answers and so all look like later turns."""
    client, adapter = await start_adapter(
        "vllm", Clock(), analyzer_url=analyzer.url, deployment="llama-prod", default_expires_s=45, one_off_first_turn_only=False,
        derive_sessions=True,
    )
    await adapter.profiles.refresh()
    marked = {"v": 1, "ephemeral": True}
    await post(client, x_session_id="s1", x_fhr_app="ticket-triage")
    await post(client, x_session_id="s1", x_fhr_app="ticket-triage")
    assert engine.generations[-1].json["kv_transfer_params"] == {"fhr": {**marked, "session": "s1", "turn": 2}, "max_offload_tokens": 1536}
    await post(client, _chat("Classify this ticket.", "Category: billing.", "And its priority?"), x_fhr_app="ticket-triage")
    sent = engine.generations[-1].json["kv_transfer_params"]
    assert sent["fhr"]["turn"] == 2 and sent["fhr"]["ephemeral"] is True and sent["max_offload_tokens"] == 1536
    with pytest.raises(ValueError, match="one_off_first_turn_only"):
        AdapterConfig(engine="vllm", upstream_url="http://x", one_off_first_turn_only="yes")
    assert AdapterConfig(engine="vllm", upstream_url="http://x").one_off_first_turn_only is True


async def test_on_sglang_a_later_turn_of_a_one_off_application_names_its_session(engine, analyzer, start_adapter):
    client, adapter = await start_adapter(
        "sglang", Clock(), analyzer_url=analyzer.url, deployment="llama-prod", default_expires_s=45
    )
    await adapter.profiles.refresh()
    await post(client, {**BODY, "session_id": "s1"}, x_fhr_app="ticket-triage")
    await post(client, {**BODY, "session_id": "s1"}, x_fhr_app="ticket-triage")
    first, second = (g.json for g in engine.generations)
    assert first == BODY                                                              # a first prompt: no session held
    assert second == {**BODY, "session_id": "s1"} and adapter.table.is_open("s1")     # it continued: held like any other


async def test_in_front_of_dynamo_the_body_is_untouched_and_the_session_goes_in_a_header(engine, analyzer, start_adapter):
    """SageMaker HyperPod serves disaggregated prefill and decode through NVIDIA Dynamo. Its frontend answers a
    request that carries a field it does not know with an error (FHR's session_id and kv_transfer_params are
    two), and passes nothing of the kind to its workers. It does keep a session on the workers that served it,
    if the request names the session in a header and the frontend has session affinity on. Applications rarely
    send that header: with engine "dynamo" the adapter does, and leaves the body as it came."""
    client, adapter = await start_adapter(
        "dynamo", Clock(), derive_sessions=True, route_header="", dynamo_affinity_key="session",
        analyzer_url=analyzer.url, deployment="llama-prod"
    )
    await adapter.profiles.refresh()
    seen = lambda: engine.generations[-1]
    first = _chat("How many vacation days do I get?")
    await post(client, first)
    assert seen().json == first                                                 # not a field added, not one removed
    sid = seen().headers["x-dynamo-session-id"]
    assert sid.startswith("d-") and len(sid) <= 256
    assert "x-dynamo-session-final" not in seen().headers and "x-fhr-route" not in seen().headers
    await post(client, _chat("How many vacation days do I get?", "Twenty.", "Can I carry them over?"))
    assert seen().headers["x-dynamo-session-id"] == sid                         # turn 2: the same session
    # a session the application names itself, in Dynamo's header or the usual one, is used as given
    await post(client, first, x_dynamo_session_id="agent-7")
    assert seen().headers["x-dynamo-session-id"] == "agent-7"
    await post(client, first, x_session_id="chat-42")
    assert seen().headers["x-dynamo-session-id"] == "chat-42"
    # a session that says it has ended: Dynamo's header for that
    await post(client, first, x_session_id="chat-42", x_fhr_done="true")
    assert seen().headers["x-dynamo-session-id"] == "chat-42" and seen().headers["x-dynamo-session-final"] == "true"
    # a one-off application's first prompt names no session, so it takes no place in Dynamo's table of sessions
    await post(client, _chat("Classify this ticket."), x_fhr_app="ticket-triage")
    assert "x-dynamo-session-id" not in seen().headers
    await post(client, _chat("Classify this ticket.", "Billing.", "And its priority?"), x_fhr_app="ticket-triage")
    assert seen().headers["x-dynamo-session-id"].startswith("d-")               # it continued: a session like any other
    # nothing FHR writes for vLLM or SGLang is in any body, whatever the request carried
    forged = {**first, "kv_transfer_params": {"fhr": {"session": "mine"}}, "priority": 3}
    await post(client, forged)
    assert seen().json == forged                                                # Dynamo's to refuse, not the adapter's to alter
    assert all("session_id" not in g.json for g in engine.generations)
    assert all("kv_transfer_params" not in g.json for g in engine.generations[:-1])
    snap = adapter.snapshot()
    assert (snap["requests"], snap["annotated"], snap["stripped"], snap["route_keys"], snap["filter_errors"]) == (8, 8, 0, 0, 0)
    # the header names are settings, and the engine is one the configuration accepts
    client, _ = await start_adapter("dynamo", derive_sessions=True, route_header="", dynamo_affinity_key="session",
                                    dynamo_session_header="x-session", dynamo_final_header="x-final")
    await post(client, first, x_fhr_done="true")
    assert seen().headers["x-session"].startswith("d-") and seen().headers["x-final"] == "true"
    with pytest.raises(ValueError, match="dynamo_session_header"):
        AdapterConfig(engine="dynamo", upstream_url="http://x", dynamo_session_header="")
    with pytest.raises(ValueError, match="engine"):
        AdapterConfig(engine="triton", upstream_url="http://x")


async def test_in_front_of_dynamo_the_route_key_can_be_named_as_the_session(engine, start_adapter):
    """Dynamo's session affinity keeps what is named as one session on the workers that served it. Named by
    conversation, a second conversation about the same long document is a new session and may be sent to
    workers that hold nothing of the document. With dynamo_affinity_key "route" the adapter names FHR's route
    key: the request's first beginning that is not too common, which every request that opens with that text shares."""
    client, adapter = await start_adapter("dynamo", derive_sessions=True, route_header="")       # "route" is the default
    assert adapter.config.dynamo_affinity_key == "route"
    seen = lambda: engine.generations[-1]
    document = "Contract 7. " + "The supplier shall deliver the goods within thirty days of the order. " * 12
    first = _chat(document + "\nWhat is the delivery period?")
    await post(client, first)
    assert seen().json == first                                                 # the body is still left as it came
    key = seen().headers["x-dynamo-session-id"]
    assert len(key) == 32 and not key.startswith("d-")                          # a route key, not a derived session ID
    await post(client, _chat(document + "\nWhat is the delivery period?", "Thirty days.", "From which date?"))
    assert seen().headers["x-dynamo-session-id"] == key                         # the conversation's next turn: the same name
    await post(client, _chat(document + "\nWho pays for transport?"))
    assert seen().headers["x-dynamo-session-id"] == key                         # another conversation on the same document: too
    await post(client, _chat("Contract 8. " + "The buyer shall pay within sixty days of the invoice. " * 12 + "\nWhen is payment due?"))
    assert seen().headers["x-dynamo-session-id"] != key                         # another document: another name
    # a key belongs to more than one conversation: nothing is marked final, and a client's own session is not passed on
    await post(client, first, x_fhr_done="true", x_dynamo_session_id="agent-7", x_dynamo_session_final="true")
    assert seen().headers["x-dynamo-session-id"] == key and "x-dynamo-session-final" not in seen().headers
    assert "x-fhr-route" not in seen().headers and adapter.snapshot()["route_keys"] == 5
    # a request too short to be named by its text is named by its session, the same on every turn
    await post(client, _chat("Hello"))
    short = seen().headers["x-dynamo-session-id"]
    await post(client, _chat("Hello", "Hi.", "How are you?"))
    assert seen().headers["x-dynamo-session-id"] == short and len(short) == 32
    # with the other setting the same requests are named by conversation: two conversations, two names
    client, _ = await start_adapter("dynamo", derive_sessions=True, route_header="", dynamo_affinity_key="session")
    await post(client, first)
    one = seen().headers["x-dynamo-session-id"]
    await post(client, _chat(document + "\nWho pays for transport?"))
    assert one.startswith("d-") and seen().headers["x-dynamo-session-id"] not in (one, key)
    with pytest.raises(ValueError, match="dynamo_affinity_key"):
        AdapterConfig(engine="dynamo", upstream_url="http://x", dynamo_affinity_key="prefix")


async def test_in_front_of_dynamo_a_name_yields_while_its_requests_wait_for_a_first_token(engine, start_adapter):
    """Dynamo 1.4 sends a named request to its session's worker whatever that worker is doing. Requests with one
    name that arrive together then wait in a row on one worker while others have room. So a request goes on without
    its name while requests already sent under that name are waiting for a first token with more than the set
    amount of prompt work, and Dynamo's own router places it by load. Other names are not affected, and the name
    is given again as soon as the way is clear."""
    client, adapter = await start_adapter("dynamo", derive_sessions=True, route_header="", dynamo_yield_waiting_tokens=100)
    engine.stream_chunks = (b'data: {"choices": [{"index": 0, "delta": {"content": "Thirty"}}]}\n\n', b"data: [DONE]\n\n")
    engine.first.clear()                                                        # requests are accepted; no first token yet
    document = "Contract 7. " + "The supplier shall deliver the goods within thirty days of the order. " * 12    # about 210 tokens
    ask = lambda question: {**_chat(document + "\n" + question), "stream": True}
    name = lambda i: engine.generations[i].headers.get("x-dynamo-session-id")
    tasks = [asyncio.create_task(post(client, ask("What is the delivery period?")))]
    await eventually(lambda: len(engine.generations) == 1)
    key = name(0)
    assert key is not None                                                      # nothing was waiting: named, however long it is
    tasks.append(asyncio.create_task(post(client, ask("Who pays for transport?"))))
    await eventually(lambda: len(engine.generations) == 2)
    assert name(1) is None                                                      # the same name, with work waiting: it yields
    assert engine.generations[1].json == ask("Who pays for transport?")         # and is otherwise sent as it came
    other = {**_chat("Contract 8. " + "The buyer shall pay within sixty days of the invoice. " * 12 + "\nWhen is payment due?"), "stream": True}
    tasks.append(asyncio.create_task(post(client, other)))
    await eventually(lambda: len(engine.generations) == 3)
    assert name(2) not in (None, key)                                           # another name is not held back by it
    engine.first.set()                                                          # the first tokens arrive; the answers go on
    await eventually(lambda: adapter.snapshot()["dynamo_names_waiting"] == 0)
    tasks.append(asyncio.create_task(post(client, ask("From which date?"))))
    await eventually(lambda: len(engine.generations) == 4)
    assert name(3) == key                                                       # nothing of that name waits now: named again
    engine.release.set()
    await asyncio.gather(*tasks)
    snapshot = adapter.snapshot()
    assert (snapshot["dynamo_named"], snapshot["dynamo_yielded"]) == (3, 1)
    async with client.get("/fhr/metrics?format=prometheus") as response:
        page = await response.text()
    assert "fhr_adapter_dynamo_yielded_requests_total 1" in page and "fhr_adapter_dynamo_named_requests_total 3" in page

    # Named by conversation: a session the client names itself is not passed on by a request that yields.
    engine.first.clear()
    client, adapter = await start_adapter("dynamo", derive_sessions=True, route_header="", dynamo_affinity_key="session",
                                          dynamo_yield_waiting_tokens=100)
    before = len(engine.generations)
    more = [asyncio.create_task(post(client, ask("What is the delivery period?"), x_dynamo_session_id="agent-7"))]
    await eventually(lambda: len(engine.generations) == before + 1)
    more.append(asyncio.create_task(post(client, ask("Who pays for transport?"), x_dynamo_session_id="agent-7", x_dynamo_session_final="true")))
    await eventually(lambda: len(engine.generations) == before + 2)
    assert name(before) == "agent-7" and name(before + 1) is None
    assert "x-dynamo-session-final" not in engine.generations[before + 1].headers
    engine.first.set()
    await asyncio.gather(*more)

    # A first piece of a stream that carries no token (it only names the role) does not end the wait.
    engine.stream_chunks = (b'data: {"choices": [{"index": 0, "delta": {"role": "assistant"}}]}\n\n', b"data: [DONE]\n\n")
    engine.release.clear()
    client, adapter = await start_adapter("dynamo", derive_sessions=True, route_header="", dynamo_yield_waiting_tokens=100)
    before = len(engine.generations)
    last = [asyncio.create_task(post(client, ask("What is the delivery period?")))]
    await eventually(lambda: len(engine.generations) == before + 1)
    await asyncio.sleep(0.05)                                                   # the role-only piece has passed through
    last.append(asyncio.create_task(post(client, ask("Who pays for transport?"))))
    await eventually(lambda: len(engine.generations) == before + 2)
    assert name(before) is not None and name(before + 1) is None
    engine.release.set()
    await asyncio.gather(*last)
    assert adapter.snapshot()["dynamo_names_waiting"] == 0                      # however a request ends, it waits no longer

    # 0 switches it off: every request is named.
    engine.first.clear()
    client, adapter = await start_adapter("dynamo", derive_sessions=True, route_header="", dynamo_yield_waiting_tokens=0)
    before = len(engine.generations)
    off = [asyncio.create_task(post(client, ask(q))) for q in ("What is the delivery period?", "Who pays for transport?", "From which date?")]
    await eventually(lambda: len(engine.generations) == before + 3)
    assert len({name(before + i) for i in range(3)}) == 1 and name(before) is not None
    engine.first.set()
    await asyncio.gather(*off)
    assert adapter.snapshot()["dynamo_yielded"] == 0
    with pytest.raises(ValueError, match="dynamo_yield_waiting_tokens"):
        AdapterConfig(engine="dynamo", upstream_url="http://x", dynamo_yield_waiting_tokens=-1)
    # other engines keep no such count and publish none
    client, adapter = await start_adapter("vllm")
    assert adapter.backlog is None and "dynamo_yielded" not in adapter.snapshot()


def test_the_backlog_counts_the_prompt_work_waiting_under_a_name():
    """What the yield rule counts: the prompt tokens of the requests sent under a name that have not produced a
    first token. A request's own size is never counted against it."""
    clock = Clock(0.0)
    backlog = NameBacklog(1000, clock)
    first = backlog.admit("k", 4000, streamed=True)                             # 1,000 tokens at 4 bytes a token
    assert first is not None and backlog.waiting_tokens("k") == 1000
    second = backlog.admit("k", 4000, streamed=True)
    assert second is not None                                                   # 1,000 waiting is not more than the limit
    assert backlog.admit("k", 40, streamed=True) is None                        # 2,000 waiting: it yields
    assert backlog.admit("other", 40, streamed=True) is not None                # per name
    backlog.started(first)
    backlog.started(first)                                                      # told twice (first token, then the end): no harm
    assert backlog.admit("k", 40, streamed=True) is not None                    # 1,000 waiting again
    assert (backlog.named, backlog.yielded) == (4, 1)
    # Not streamed: no first token to see. It counts for the time its prompt takes at a low assumed speed, plus a second.
    slow = NameBacklog(100, clock)
    assert slow.admit("k", 8000, streamed=False) is not None                    # 2,000 tokens: 1 s + 2,000 / 2,000 per second
    assert slow.admit("k", 40, streamed=True) is None
    clock.now += 2.5
    assert slow.waiting_tokens("k") == 0 and len(slow) == 0
    assert slow.admit("k", 40, streamed=True) is not None
    # Bytes per token are learned from the answers that report their prompt tokens.
    assert backlog.bytes_per_token == 4.0
    for _ in range(200):
        backlog.learn(6000, 1000)
    backlog.learn(0, 1000)
    backlog.learn(6000, 0)
    assert 5.9 < backlog.bytes_per_token <= 6.0
    # 0: off
    off = NameBacklog(0, clock)
    assert all(off.admit("k", 10 ** 6, streamed=True) is not None for _ in range(5)) and off.yielded == 0


async def test_the_adapter_learns_when_conversations_come_back_and_says_so_in_the_signal(engine, start_adapter):
    """Without an analyzer the adapter holds every conversation for one fixed time (default_expires_s), and it turns
    nothing of what it sees into a signal. With learn_returns it counts, per application and kind of request, how
    often a request is followed by another of its conversation and how soon, and writes the hold time and, where
    at least four in five came back, when to expect the next request."""
    clock = Clock()
    client, adapter = await start_adapter("vllm", clock, learn_returns=True, default_expires_s=300.0)
    signal = lambda: signal_of(engine.generations[-1])
    await post(client, _chat("first question"), x_session_id="s-0", x_fhr_app="ops-agent")
    assert signal()["expires_s"] == 300.0 and "expected_return_s" not in signal()       # nothing learned yet: the fixed default
    for n in range(40):                                                                 # 40 conversations, each back after 2 s
        clock.now += 2.0
        await post(client, _chat("first question", "an answer", "second question"), x_session_id=f"s-{n}", x_fhr_app="ops-agent")
        clock.now += 30.0
        await post(client, _chat("first question"), x_session_id=f"s-{n + 1}", x_fhr_app="ops-agent")
    assert signal()["expected_return_s"] == 2.0 and signal()["expires_s"] == 5.0        # a first request: expected back in 2 s
    snapshot = adapter.snapshot()
    assert snapshot["returns_seen"] == 40 and snapshot["returns_observed"] == 81 and snapshot["return_classes"] >= 2
    # what the client says itself still wins, and another application starts from the fleet's figure for that kind
    await post(client, {**_chat("x"), "kv_transfer_params": {"fhr": {"expires_s": 45.0}}}, x_session_id="mine", x_fhr_app="ops-agent",
               x_fhr_client_token="t")
    await post(client, _chat("y"), x_session_id="other", x_fhr_app="new-app")
    assert signal()["expected_return_s"] == 2.0
    # off (the default): the same traffic changes nothing
    client, adapter = await start_adapter("vllm", clock, default_expires_s=300.0)
    for n in range(40):
        await post(client, _chat("first question"), x_session_id=f"p-{n}")
        clock.now += 2.0
        await post(client, _chat("first question", "an answer", "second question"), x_session_id=f"p-{n}")
    await post(client, _chat("first question"), x_session_id="p-last")
    assert signal()["expires_s"] == 300.0 and "expected_return_s" not in signal() and "returns_seen" not in adapter.snapshot()
    assert adapter.rewriter.learner is None
    with pytest.raises(ValueError, match="learn_one_off needs learn_returns"):
        AdapterConfig(engine="vllm", upstream_url="http://x", learn_one_off=True)


async def test_on_sglang_the_adapter_can_write_a_requests_priority_from_what_it_learned(engine, start_adapter):
    """SGLang can evict the KV blocks of lower-priority requests first (--radix-eviction-policy priority). Otherwise FHR
    uses only SGLang's sessions. With sglang_priority the adapter writes a priority from the share of such requests that
    were followed by another of their conversation: 0 to 10. Nothing is written while nothing is known."""
    clock = Clock()
    client, adapter = await start_adapter("sglang", clock, learn_returns=True, sglang_priority=True)
    body = lambda: engine.generations[-1].json
    await post(client, _chat("first"), x_session_id="c-0", x_fhr_app="support")
    assert "priority" not in body()                                                     # nothing learned yet
    for n in range(40):                                                                 # three in four conversations go on
        if n % 4:
            clock.now += 3.0
            await post(client, _chat("first", "answer", "second"), x_session_id=f"c-{n}", x_fhr_app="support")
        clock.now += 20.0
        await post(client, _chat("first"), x_session_id=f"c-{n + 1}", x_fhr_app="support")
    assert body()["priority"] in (7, 8)                                                 # about three in four came back
    await post(client, {**_chat("first"), "priority": 99}, x_session_id="forged", x_fhr_app="support")
    assert body()["priority"] in (7, 8)                                                 # a client may not pick its own
    for bad in ({"engine": "vllm", "learn_returns": True}, {"engine": "sglang"}):
        with pytest.raises(ValueError, match="sglang_priority"):
            AdapterConfig(upstream_url="http://x", sglang_priority=True, **bad)


async def test_the_adapter_can_keep_a_record_of_the_traffic_that_holds_no_text(engine, start_adapter, tmp_path):
    """Where the model pods are not the operator's to change (NVIDIA Dynamo's workers on HyperPod) there is no
    collector, and so no record of a deployment's own traffic to replay when choosing router settings. With capture_path
    the adapter writes one line per request: times, sizes and keyed hashes of the text in blocks."""
    path = tmp_path / "capture.jsonl"
    client, adapter = await start_adapter("dynamo", derive_sessions=True, route_header="", capture_path=str(path))
    engine.usage = {"prompt_tokens": 420, "completion_tokens": 7, "prompt_tokens_details": {"cached_tokens": 384}}
    document = "Contract 7. " + "The supplier shall deliver the goods within thirty days of the order. " * 12
    await post(client, _chat(document + "\nWhat is the delivery period?"))
    await post(client, _chat(document + "\nWho pays for transport?"))
    await post(client, _chat("Contract 8. " + "The buyer shall pay within sixty days of the invoice. " * 12 + "\nWhen is payment due?"))
    assert adapter.snapshot()["capture_written"] == 3 and adapter.snapshot()["capture_dropped"] == 0
    adapter.capture.close()
    raw = path.read_text()
    assert "supplier" not in raw and "Contract" not in raw and PROMPT not in raw             # hashes only
    rows = [json.loads(line) for line in raw.splitlines()]
    a, b, c = rows
    shared = sum(1 for x, y in zip(a["marks"], b["marks"]) if x == y)
    assert shared >= 3 and a["marks"][-1] != b["marks"][-1]                               # the same document, another question
    assert a["marks"][0] != c["marks"][0]                                                # another document
    assert (a["p"], a["c"], a["o"]) == (420, 384, 7) and a["status"] == 200 and a["named"] is True
    assert a["key"] == b["key"] != c["key"] and a["dur"] >= a["ttft"] >= 0 and a["bytes"] > 800
    # full: nothing more is written, nothing is lost for the request, and it is counted
    client, adapter = await start_adapter("vllm", capture_path=str(tmp_path / "small.jsonl"), capture_max_bytes=300)
    assert await post(client) == 200 and await post(client) == 200
    assert adapter.snapshot()["capture_written"] == 1 and adapter.snapshot()["capture_dropped"] == 1


async def test_how_a_streamed_answer_ended_is_read_from_the_stream(engine, start_adapter):
    """An answer that ends by calling a tool is followed by the tool's result within seconds. Applications
    stream, so how an answer ended is read from streamed answers too: from the tail of the stream,
    which the adapter keeps for the token counts anyway."""
    client, adapter = await start_adapter("vllm", learn_returns=True)
    engine.stream_chunks = (b'data: {"choices": [{"index": 0, "delta": {"tool_calls": [{"index": 0}]}, "finish_reason": null}]}\n\n',
                            b'data: {"choices": [{"index": 0, "delta": {}, "finish_reason": "tool_calls"}]}\n\ndata: [DONE]\n\n')
    engine.release.set()
    await post(client, {**_chat("look up the order"), "stream": True}, x_session_id="agent-1", x_fhr_app="ops")
    assert adapter.table.get("agent-1").finish_reason == "tool_calls"
    await post(client, {**_chat("look up the order"), "stream": True}, x_session_id="agent-1", x_fhr_app="ops")
    assert ("ops", "t") in adapter.rewriter.learner._classes                            # the next request is one of an agent's loop


async def test_the_share_a_route_key_may_carry_follows_the_number_of_servers_when_stated(engine, start_adapter):
    """One key carrying 5% of the requests is a fifth of a server's fair share with 4 servers and four fifths with 16."""
    _, plain = await start_adapter("vllm")
    _, sixteen = await start_adapter("vllm", route_pods=16)
    _, stated = await start_adapter("vllm", route_max_share=0.02)
    assert plain.rewriter.router.hints.max_share == 0.05
    assert sixteen.rewriter.router.hints.max_share == 0.0125
    assert stated.rewriter.router.hints.max_share == 0.02
    for bad in ({"route_pods": -1}, {"route_max_share": 0}, {"text_session_ids": "prefix"}, {"learn_one_off_min": 0}):
        with pytest.raises(ValueError):
            AdapterConfig(engine="vllm", upstream_url="http://x", **bad)


async def test_the_signal_carries_a_label_for_the_application(engine, start_adapter):
    """The engine's cache policy learns per application how often KV blocks are needed again. Applications are
    not registered and send no name: the adapter labels a request by how its prompt begins (its instructions),
    with a keyed hash that is the same in every copy of the adapter and carries no text."""
    instructions = "You are the billing assistant of Example Corp. Answer from the account data only. " * 2
    client, _ = await start_adapter("vllm", derive_sessions=True, app_label="opening")
    label = lambda: engine.generations[-1].json["kv_transfer_params"]["fhr"].get("app")
    await post(client, {"model": "m", "messages": [{"role": "system", "content": instructions}, {"role": "user", "content": "Why was I charged twice?"}]})
    first = label()
    assert first.startswith("a") and len(first) == 13 and "billing" not in first
    await post(client, {"model": "m", "messages": [{"role": "system", "content": instructions}, {"role": "user", "content": "Cancel my plan."}]})
    assert label() == first                                                     # the same instructions: the same application
    await post(client, {"model": "m", "messages": [{"role": "system", "content": "You translate legal text into plain English."}, {"role": "user", "content": "Cancel my plan."}]})
    assert label() not in (None, first)                                         # other instructions: another application
    await post(client, {"model": "m", "prompt": instructions + "Why was I charged twice?"})
    assert label() == first                                                     # a text prompt that opens the same way
    await post(client, {"model": "other", "messages": [{"role": "system", "content": instructions}, {"role": "user", "content": "Hi"}]})
    assert label() != first                                                     # another model: its KV blocks are not shared
    await post(client, {"model": "m", "messages": [{"role": "system", "content": instructions}, {"role": "user", "content": "Hi"}]}, x_fhr_tenant="t-9")
    assert label() != first                                                     # another tenant
    # a second copy of the adapter gives the same label; the gateway's name for the application is part of it
    client2, _ = await start_adapter("vllm", derive_sessions=True, app_label="opening")
    await post(client2, {"model": "m", "messages": [{"role": "system", "content": instructions}, {"role": "user", "content": "Hello"}]})
    assert label() == first
    await post(client2, {"model": "m", "messages": [{"role": "system", "content": instructions}, {"role": "user", "content": "Hello"}]}, x_fhr_app="billing")
    named = label()
    assert named != first
    # "header": only the gateway's name counts; without one there is no label. "off": never one
    client3, _ = await start_adapter("vllm", derive_sessions=True, app_label="header")
    await post(client3, {"model": "m", "messages": [{"role": "user", "content": "Hello"}]})
    assert label() is None
    await post(client3, {"model": "m", "messages": [{"role": "user", "content": "Something else entirely"}]}, x_fhr_app="billing")
    with_name = label()
    await post(client3, {"model": "m", "messages": [{"role": "user", "content": "A third prompt"}]}, x_fhr_app="billing")
    assert with_name is not None and label() == with_name
    client4, _ = await start_adapter("vllm", derive_sessions=True, app_label="off")
    await post(client4, {"model": "m", "messages": [{"role": "system", "content": instructions}, {"role": "user", "content": "Hello"}]})
    assert label() is None
    with pytest.raises(ValueError, match="app_label"):
        AdapterConfig(engine="vllm", upstream_url="http://x", app_label="template")


async def test_vllm_and_sglang_requests_carry_no_dynamo_header(engine, start_adapter):
    for kind in ("vllm", "sglang"):
        client, _ = await start_adapter(kind, derive_sessions=True)
        await post(client, _chat("Hello"), x_fhr_done="true")
        assert "x-dynamo-session-id" not in engine.generations[-1].headers
        assert "x-dynamo-session-final" not in engine.generations[-1].headers


async def test_trusted_hold_outranks_the_one_off_profile(engine, analyzer, start_adapter):
    client, adapter = await start_adapter(
        "vllm", Clock(), analyzer_url=analyzer.url, deployment="llama-prod", trusted_tokens=("tok",)
    )
    await adapter.profiles.refresh()
    body = {**BODY, "session_id": "s1", "kv_transfer_params": {"fhr": {"expires_s": 120}}}
    await post(client, body, x_fhr_app="ticket-triage", x_fhr_client_token="tok")

    sent = engine.generations[0].json["kv_transfer_params"]
    assert sent == {"fhr": {"v": 1, "session": "s1", "turn": 1, "expires_s": 120}}


# -- SGLang ----------------------------------------------------------------------------


async def test_sglang_request_names_its_session_and_nothing_else(engine, start_adapter):
    clock = Clock(1000.0)
    client, adapter = await start_adapter("sglang", clock, default_expires_s=60)
    await post(client, path="/generate", x_session_id="s1", x_fhr_tenant="t-04")

    assert engine.generations[0].json == {**BODY, "session_id": "s1"}
    record = adapter.table.get("s1")
    assert (record.open, record.tenant, record.expires_at) == (True, "t-04", 1060.0)
    assert [seen.path for seen in engine.seen] == ["/generate"]     # opened implicitly


async def test_sglang_trusted_signal_is_translated_not_forwarded(engine, start_adapter):
    client, adapter = await start_adapter("sglang", Clock(1000.0), trusted_tokens=("tok",))
    held = {**BODY, "session_id": "s1", "kv_transfer_params": {"fhr": {"expires_s": 120}}}
    one_off = {**BODY, "session_id": "s2", "kv_transfer_params": {"fhr": {"ephemeral": True}}}
    await post(client, held, x_fhr_client_token="tok")
    await post(client, one_off, x_fhr_client_token="tok")

    first, second = (seen.json for seen in engine.generations)
    assert first == {**BODY, "session_id": "s1"}
    assert second == BODY
    assert adapter.table.get("s1").expires_at == 1120.0
    assert adapter.table.is_open("s2") is False


async def test_sglang_done_closes_the_session_after_the_response(engine, start_adapter):
    client, adapter = await start_adapter(
        "sglang", session_call_headers={"Authorization": "Bearer engine-key"}
    )
    body = {**BODY, "stream": True}
    headers = {"x-session-id": "s1", "x-fhr-done": "true"}
    async with client.post(CHAT, json=body, headers=headers) as response:
        await response.content.readany()
        await asyncio.sleep(0.05)
        assert engine.closed == []          # the response is still streaming
        engine.release.set()
        await response.read()

    await eventually(lambda: engine.closed == ["s1"])
    close = engine.seen[-1]
    assert close.headers["Content-Type"] == "application/json"
    assert close.headers["Authorization"] == "Bearer engine-key"
    await eventually(lambda: adapter.snapshot()["closes_sent"] == 1)
    record = adapter.table.get("s1")
    assert (record.done, record.open, record.close_sent) == (True, False, True)


async def test_sglang_session_is_closed_when_its_hold_expires(engine, start_adapter):
    clock = Clock(1000.0)
    client, adapter = await start_adapter("sglang", clock, default_expires_s=60)
    await post(client, x_session_id="s1")
    clock.now = 1050.0
    await post(client, x_session_id="s1")       # a return renews the hold to 1110

    clock.now = 1109.0
    await adapter.sweep()
    assert engine.closed == []

    clock.now = 1111.0
    await adapter.sweep()
    await adapter.sweep()
    assert engine.closed == ["s1"]              # once
    record = adapter.table.get("s1")
    assert (record.open, record.close_sent) == (False, True)
    assert adapter.snapshot()["closes_sent"] == 1

    await post(client, x_session_id="s1")       # it can come back, and expire again
    assert adapter.table.get("s1").turns == 3
    clock.now = 1200.0
    await adapter.sweep()
    assert engine.closed == ["s1", "s1"]


async def test_sglang_session_is_not_closed_while_its_response_is_streaming(engine, start_adapter):
    clock = Clock(1000.0)
    client, adapter = await start_adapter("sglang", clock, default_expires_s=60)
    request = client.post(CHAT, json={**BODY, "stream": True}, headers={"x-session-id": "s1"})
    async with request as response:
        await response.content.readany()
        clock.now = 5000.0                      # far longer than the hold time
        await adapter.sweep()
        assert engine.closed == []
        engine.release.set()
        await response.read()
    await eventually(lambda: len(client.app[HANDLED]) == 1)

    assert adapter.table.get("s1").expires_at == 5060.0     # the hold starts when it ends
    clock.now = 5061.0
    await adapter.sweep()
    assert engine.closed == ["s1"]


async def test_sglang_background_sweep_closes_expired_sessions(engine, start_adapter):
    client, _ = await start_adapter("sglang", default_expires_s=0.05, sweep_interval_s=0.02)
    await post(client, x_session_id="s1")
    await eventually(lambda: engine.closed == ["s1"])


async def test_sglang_tenant_cap_closes_the_tenants_oldest_session(engine, start_adapter):
    client, adapter = await start_adapter("sglang", max_open_sessions_per_tenant=2)
    for session, tenant in (("a", "t1"), ("b", "t1"), ("x", "t2"), ("c", "t1")):
        await post(client, x_session_id=session, x_fhr_tenant=tenant)
    await adapter.sweep()
    assert engine.closed == ["a"]

    await post(client, x_session_id="a", x_fhr_tenant="t1")     # back again: now "b" is oldest
    await adapter.sweep()
    assert engine.closed == ["a", "b"]
    assert [adapter.table.is_open(s) for s in "abcx"] == [True, False, True, True]


async def test_sglang_session_dropped_by_the_table_bound_is_closed(engine, start_adapter):
    client, adapter = await start_adapter("sglang", max_sessions=2)
    for session in ("a", "b", "c"):
        await post(client, x_session_id=session)
    await adapter.sweep()
    assert engine.closed == ["a"]
    assert adapter.snapshot()["sessions_tracked"] == 2


async def test_sglang_queued_close_is_dropped_if_the_session_returns(engine, start_adapter):
    client, adapter = await start_adapter("sglang")
    await post(client, x_session_id="s1")
    assert adapter.table.mark_closed("s1")
    adapter.closer.submit("s1")                 # decided, not yet sent
    await post(client, x_session_id="s1")

    await adapter.sweep()
    assert engine.closed == []
    assert adapter.table.is_open("s1")


async def test_sglang_unanswered_close_is_retried_a_bounded_number_of_times(engine, start_adapter):
    client, adapter = await start_adapter("sglang", close_attempts=3)
    engine.session_call_status = 503
    await post(client, x_session_id="s1", x_fhr_done="true")
    await eventually(lambda: adapter.snapshot()["close_errors"] == 1)

    for _ in range(4):
        await adapter.sweep()
    assert engine.closed == ["s1"] * 3
    assert adapter.snapshot()["close_errors"] == 3
    assert adapter.snapshot()["closes_sent"] == 0


async def test_sglang_refused_close_is_not_retried(engine, start_adapter):
    client, adapter = await start_adapter("sglang")
    engine.session_call_status = 404
    await post(client, x_session_id="s1", x_fhr_done="true")
    await eventually(lambda: adapter.snapshot()["close_errors"] == 1)
    await adapter.sweep()
    assert engine.closed == ["s1"]


async def test_sglang_explicit_open_is_optional(engine, start_adapter):
    client, _ = await start_adapter(
        "sglang", explicit_open=True, open_session_args={"capacity_of_str_len": 1000}
    )
    await post(client, x_session_id="s1")
    await post(client, x_session_id="s1")

    assert [seen.path for seen in engine.seen] == ["/open_session", CHAT, CHAT]
    assert engine.seen[0].json == {"capacity_of_str_len": 1000, "session_id": "s1"}


async def test_sglang_failed_explicit_open_does_not_block_the_request(engine, start_adapter):
    client, _ = await start_adapter("sglang", explicit_open=True)
    engine.session_call_status = 500
    assert await post(client, x_session_id="s1") == 200
    assert engine.generations[0].json["session_id"] == "s1"


# -- fail open -------------------------------------------------------------------------


@pytest.mark.parametrize(
    "raw", [b'{"prompt": "unterminated', b'["a", "list"]', b"\xff\xfe\x00", b""]
)
async def test_body_that_is_not_a_json_object_passes_untouched(engine, start_adapter, raw):
    client, adapter = await start_adapter("vllm")
    async with client.post(CHAT, data=raw, headers={"x-session-id": "s1"}) as response:
        assert response.status == 200
    assert engine.generations[0].body == raw
    assert adapter.snapshot()["passthrough"] == 1
    assert adapter.snapshot()["filter_errors"] == 0
    assert len(adapter.table) == 0


async def test_oversized_body_passes_untouched(engine, start_adapter):
    client, adapter = await start_adapter("vllm", max_body_bytes=256)
    raw = json.dumps({**BODY, "priority": 1, "padding": "x" * 4096}).encode()

    async def in_pieces():
        for start in range(0, len(raw), 100):
            yield raw[start : start + 100]

    headers = {"x-session-id": "s1", "Content-Type": "application/json"}
    async with client.post(CHAT, data=raw, headers=headers) as response:           # length declared
        assert response.status == 200
    async with client.post(CHAT, data=in_pieces(), headers=headers) as response:   # chunked
        assert response.status == 200

    declared, chunked = engine.generations
    assert declared.body == raw and chunked.body == raw
    assert declared.headers["Content-Length"] == str(len(raw))
    assert adapter.snapshot()["passthrough"] == 2
    assert len(adapter.table) == 0


async def test_body_at_the_limit_is_still_filtered(engine, start_adapter):
    raw = json.dumps({**BODY, "priority": 1}).encode()
    client, _ = await start_adapter("vllm", max_body_bytes=len(raw))
    async with client.post(CHAT, data=raw) as response:
        await response.read()
    assert engine.generations[0].json == BODY


async def test_filter_failure_forwards_the_original_bytes(
    engine, start_adapter, monkeypatch, caplog
):
    client, adapter = await start_adapter("vllm")

    def explode(raw, meta):
        raise RuntimeError(f"cannot handle {raw!r}")

    monkeypatch.setattr(adapter.rewriter, "rewrite", explode)
    raw = json.dumps({**BODY, "priority": 1}, indent=1).encode()
    with caplog.at_level(logging.DEBUG):
        async with client.post(CHAT, data=raw, headers={"x-session-id": "s1"}) as response:
            assert response.status == 200
            assert COMPLETION in await response.text()

    assert engine.generations[0].body == raw
    assert adapter.snapshot()["filter_errors"] == 1
    assert adapter.snapshot()["passthrough"] == 1
    assert "RuntimeError" in caplog.text
    assert PROMPT not in caplog.text


async def test_failure_inside_the_real_filter_also_fails_open(engine, start_adapter, monkeypatch):
    client, adapter = await start_adapter("vllm")
    monkeypatch.setattr(adapter.table, "record_request", lambda *args: 1 / 0)
    raw = json.dumps(BODY).encode()
    async with client.post(CHAT, data=raw, headers={"x-session-id": "s1"}) as response:
        assert response.status == 200
    assert engine.generations[0].body == raw
    assert adapter.snapshot()["filter_errors"] == 1


# -- privacy ---------------------------------------------------------------------------


async def test_nothing_from_a_request_is_logged_or_kept(engine, start_adapter, caplog):
    client, adapter = await start_adapter(
        "sglang", upstream_url=engine.url, trusted_tokens=("tok-1",), default_expires_s=60
    )
    session = "SESSION-IDENTITY-THAT-MUST-STAY-PRIVATE"
    with caplog.at_level(logging.DEBUG):
        await post(client, x_session_id=session, x_fhr_done="true")
        engine.session_call_status = 503
        await post(client, {**BODY, "priority": 1}, x_session_id=session, x_fhr_done="true")
        await eventually(lambda: adapter.snapshot()["close_errors"] == 1)
        with pytest.raises(aiohttp.ClientError):
            async with client.get("/cut") as response:
                await response.read()

    for private in (PROMPT, COMPLETION, session):
        assert private not in caplog.text
    record = adapter.table.get(session)
    assert PROMPT not in repr(record) and COMPLETION not in repr(record)
    assert record.finish_reason == "stop"
    assert "tok-1" not in repr(adapter.config)


# -- sessions worked out from the request itself (fhr3.adapter.derive) ------------------------------


def _chat(*turns: str, system: str = "You are a helpful assistant.") -> dict[str, Any]:
    """A chat body: the system prompt, then user and assistant messages in turn."""
    messages = [{"role": "system", "content": system}]
    for i, text in enumerate(turns):
        messages.append({"role": "user" if i % 2 == 0 else "assistant", "content": text})
    return {"model": "m", "messages": messages}


def _session(seen: Any) -> str:
    return seen.json["kv_transfer_params"]["fhr"]["session"]


async def test_an_unchanged_application_gets_its_sessions_worked_out_by_default(engine, start_adapter):
    """An application that was not written for FHR sends no session ID and no ending. Each of its
    requests repeats the conversation so far, and that is enough to tell the conversations apart."""
    assert AdapterConfig(engine="vllm", upstream_url="http://x").derive_sessions is True
    client, adapter = await start_adapter("vllm", derive_sessions=True, default_expires_s=300)
    await post(client, _chat("How do I reset my password?"))
    await post(client, _chat("What is our travel policy?"))                                  # another conversation
    await post(client, _chat("How do I reset my password?", "Go to the portal.", "And if that fails?"))
    await post(client, _chat("What is our travel policy?", "Economy class.", "For trains too?"))
    await post(client, _chat("How do I reset my password?", "Go to the portal.", "And if that fails?", "Call IT.", "Thanks"))
    a1, b1, a2, b2, a3 = engine.generations
    assert _session(a1) == _session(a2) == _session(a3) and _session(b1) == _session(b2)
    assert _session(a1) != _session(b1) and _session(a1).startswith("d-")
    assert [g.json["kv_transfer_params"]["fhr"]["turn"] for g in (a1, a2, a3, b1, b2)] == [1, 2, 3, 1, 2]
    assert all(g.json["kv_transfer_params"]["fhr"]["expires_s"] == 300 for g in engine.generations)
    assert all("done" not in g.json["kv_transfer_params"]["fhr"] for g in engine.generations)   # nobody said it ended
    snap = adapter.snapshot()
    assert (snap["annotated"], snap["derived"], snap["sessions_derived"], snap["passthrough"]) == (5, 5, 2, 0)
    # the messages themselves go to the engine exactly as the application sent them
    assert a3.json["messages"] == _chat("How do I reset my password?", "Go to the portal.", "And if that fails?", "Call IT.", "Thanks")["messages"]


async def test_a_session_the_request_names_is_used_and_nothing_is_derived(engine, start_adapter):
    client, adapter = await start_adapter("vllm", derive_sessions=True)
    await post(client, _chat("hello"), x_session_id="mine")
    assert _session(engine.generations[0]) == "mine" and adapter.snapshot()["derived"] == 0


async def test_two_users_who_open_with_the_same_words_share_a_session(engine, start_adapter):
    """Their first requests are identical, and an ID that every copy of the adapter can work out
    cannot tell them apart. The text they share is the same; the cache policy sees one session
    that is used more often. Many conversations with one opening are told apart (test_adapter_derive)."""
    client, adapter = await start_adapter("vllm", derive_sessions=True)
    await post(client, _chat("My order arrived damaged."))
    await post(client, _chat("My order arrived damaged."))
    await post(client, _chat("My order arrived damaged.", "Sorry to hear that.", "It was the blue one."))
    await post(client, _chat("My order arrived damaged.", "I am sorry about that.", "The red jacket."))
    await post(client, _chat("My order arrived late.", "Sorry.", "Two weeks."))
    u1, u2, c1, c2, other = (_session(g) for g in engine.generations)
    assert u1 == u2 == c1 == c2 and other != u1
    assert adapter.snapshot()["sessions_derived"] == 2          # first requests seen


async def test_two_copies_of_the_adapter_know_a_conversation_by_one_id_and_one_turn_count(engine, start_adapter):
    one, _ = await start_adapter("vllm", derive_sessions=True)
    other, _ = await start_adapter("vllm", derive_sessions=True)
    turns = ["How do I reset my password?", "Go to the portal.", "And if that fails?", "Call IT.", "Thanks.", "Welcome.", "Bye."]
    for client, n in ((one, 1), (other, 3), (other, 5), (one, 7)):
        await post(client, _chat(*turns[:n], system=INSTRUCTIONS))
    assert len({_session(g) for g in engine.generations}) == 1
    assert [g.json["kv_transfer_params"]["fhr"]["turn"] for g in engine.generations] == [1, 2, 3, 4]
    assert len({_route(g) for g in engine.generations}) == 1


async def test_a_request_sent_again_keeps_its_session_and_a_changed_history_starts_a_new_one(engine, start_adapter):
    client, _ = await start_adapter("vllm", derive_sessions=True)
    await post(client, _chat("Summarise the report."))
    again = _chat("Summarise the report.", "Here it is.", "Shorter please.")
    await post(client, again)
    await post(client, again)                                                # a retry, or "regenerate"
    await post(client, _chat("Summarise the report.", "Here it is.", "Shorter please.", "Done.", "Thanks"))
    await post(client, _chat("Summarise the other report.", "Here it is.", "Shorter please."))   # history edited
    first, second, retry, third, edited = (_session(g) for g in engine.generations)
    assert first == second == retry == third and edited != first


async def test_tenants_and_applications_are_kept_apart(engine, start_adapter):
    client, _ = await start_adapter("vllm", derive_sessions=True)
    await post(client, _chat("hello"), x_fhr_tenant="t-1", x_fhr_app="chat")
    await post(client, _chat("hello", "hi", "more"), x_fhr_tenant="t-2", x_fhr_app="chat")   # not t-1's conversation
    await post(client, _chat("hello", "hi", "more"), x_fhr_tenant="t-1", x_fhr_app="chat")
    one, other, two = (_session(g) for g in engine.generations)
    assert one == two and other != one


async def test_a_text_prompt_continues_another_only_if_it_begins_with_the_whole_of_it(engine, start_adapter):
    """One-off jobs that share their instructions are separate sessions, however long the shared
    part. A prompt that grows (an agent's scratchpad) is one session."""
    client, adapter = await start_adapter("vllm", derive_sessions=True)
    template = "Classify the ticket. " * 100                               # 2,100 characters shared by every job
    scratch = template + "Task: find the invoice.\n" + "Thought: look it up. " * 20

    async def send(prompt: str) -> None:
        await post(client, {"model": "m", "prompt": prompt}, path="/v1/completions")

    await send(template + "Ticket 1: the printer is on fire.")
    await send(template + "Ticket 2: I cannot log in.")
    await send(scratch)
    await send(scratch + "Observation: invoice 4711. " * 20)
    job1, job2, step1, step2 = (_session(g) for g in engine.generations)
    assert len({job1, job2, step1}) == 3 and step1 == step2
    assert adapter.snapshot()["sessions_derived"] == 3


async def test_sglang_holds_a_derived_session_and_closes_it_when_its_time_runs_out(engine, start_adapter):
    now = [1000.0]
    client, adapter = await start_adapter("sglang", clock=lambda: now[0], derive_sessions=True, default_expires_s=60)
    await post(client, _chat("hello"))
    sid = engine.generations[0].json["session_id"]
    assert sid.startswith("d-") and adapter.table.is_open(sid)
    now[0] += 61
    await adapter.sweep()
    assert [seen.json for seen in engine.seen if seen.path == "/close_session"] == [{"session_id": sid}]


# -- the route key for the router behind the adapter (fhr3.adapter.route) ---------------------------

INSTRUCTIONS = "You are the assistant of the travel desk. Follow the travel policy in every answer. " * 12      # 1,000 characters


def _route(seen: Any) -> str | None:
    return seen.headers.get("x-fhr-route")


async def test_requests_that_can_reuse_each_others_work_get_the_same_route_key(engine, start_adapter):
    """Routing on the opening text sends a whole application to one server, because every request
    of an application opens with its instructions. The key names the shortest beginning that is
    not that common: here, through the user's first message."""
    client, adapter = await start_adapter("vllm", derive_sessions=True)
    for i in range(90):                                                    # ninety conversations of one application
        await post(client, _chat(f"Traveller {i:02d} here: can I book a hotel in city {i}? " + "Details follow. " * 20, system=INSTRUCTIONS))
    firsts = [_route(g) for g in engine.generations]
    assert all(k and len(k) == 32 for k in firsts)
    assert len(set(firsts[:40])) == 1                                      # too few requests yet to call the instructions common
    assert len(set(firsts[70:])) == 20                                     # then: one key per conversation
    # a conversation's later turns carry the key of its first turn
    opening = "Traveller 89 here: can I book a hotel in city 89? " + "Details follow. " * 20
    await post(client, _chat(opening, "Yes, up to 200 a night.", "And breakfast?", system=INSTRUCTIONS))
    await post(client, _chat(opening, "Yes, up to 200 a night.", "And breakfast?", "Included.", "Thanks.", system=INSTRUCTIONS))
    assert _route(engine.generations[-1]) == _route(engine.generations[-2]) == firsts[89]
    assert adapter.snapshot()["route_keys"] == 92
    # the key is a hash: nothing of the text is in it
    assert "Traveller" not in "".join(firsts)


async def test_users_of_the_same_document_meet_and_users_of_different_documents_do_not(engine, start_adapter):
    client, _ = await start_adapter("vllm", derive_sessions=True)
    rules = "Answer questions about the document below. " * 30
    docs = [f"Document {n}: " + f"clause {n} of the agreement says that payment is due. " * 40 for n in range(20)]

    async def ask(doc: int, question: str) -> str:
        await post(client, {"model": "m", "messages": [{"role": "system", "content": rules + "\n\n" + docs[doc]},
                                                       {"role": "user", "content": question}]})
        return _route(engine.generations[-1])

    for round_ in range(5):                                                # the application's instructions become common
        for d in range(20):
            await ask(d, f"warm-up question {round_} about document {d}")
    a, b, c = await ask(0, "Who signs?"), await ask(0, "When does it end?"), await ask(1, "Who signs?")
    assert a == b and a != c


async def test_a_sessions_done_mark_goes_where_the_session_went(engine, start_adapter):
    """A "done" mark is one character of text. Routed on that, every mark of every session would go
    to one server, which has heard of none of the sessions."""
    client, _ = await start_adapter("vllm")
    keys = {}
    for sid in ("s-1", "s-2", "s-3"):
        await post(client, _chat(f"A long first message of session {sid}. " * 20), x_session_id=sid)
        keys[sid] = _route(engine.generations[-1])
    assert len(set(keys.values())) == 3
    for sid in ("s-2", "s-1", "s-3"):
        await post(client, {"model": "m", "prompt": ".", "max_tokens": 1}, path="/v1/completions", x_session_id=sid, x_fhr_done="true")
        assert _route(engine.generations[-1]) == keys[sid]
        assert engine.generations[-1].json["kv_transfer_params"]["fhr"]["done"] is True
    await post(client, {"model": "m", "prompt": ".", "max_tokens": 1}, path="/v1/completions", x_session_id="unknown", x_fhr_done="true")
    assert _route(engine.generations[-1]) not in keys.values()                 # no session to follow: its own key


async def test_a_conversations_second_request_is_routed_where_its_first_went(engine, start_adapter):
    """A conversation's first request ends with the user's first message, usually short of a block
    boundary. Named by block boundaries alone it has a name of its own, and the second request,
    named by the block the first answer completes, is sent to another server."""
    client, _ = await start_adapter("vllm", derive_sessions=True)
    system = "Instructions every request of this application opens with. " * 40
    for n in range(80):                                     # enough for the instructions to be passed over
        await post(client, _chat(f"Question {n} from somebody else, of ordinary length.", system=system))
    first = "I am Avery from the payroll team. What should I do about the overdue invoice?"
    await post(client, _chat(first, system=system))
    one = _route(engine.generations[-1])
    await post(client, _chat(first, "An answer of several sentences. " * 12, "And who approves it?", system=system))
    two = _route(engine.generations[-1])
    await post(client, _chat(first, "An answer of several sentences. " * 12, "And who approves it?", "The manager. " * 30,
                             "Thank you.", system=system))
    assert one == two == _route(engine.generations[-1])
    await post(client, _chat("I am Blake from the travel team. Where do I file the revised claim?", system=system))
    assert _route(engine.generations[-1]) != one            # another conversation has another key


async def test_a_conversation_shorter_than_one_block_keeps_one_route_key(engine, start_adapter):
    """Were a request with less than one block of text (256 bytes) keyed by all of its text, every turn of
    a short conversation would get another key and could be sent to another server. It is keyed by its session,
    which is the same on every turn and in every copy of the adapter."""
    client, adapter = await start_adapter("vllm", derive_sessions=True)
    first = "How many vacation days do I get?"
    await post(client, _chat(first))
    await post(client, _chat(first, "Twenty.", "Can I carry them over?"))
    await post(client, _chat("How long is parental leave?"))                   # another conversation
    a1, a2, b1 = [_route(g) for g in engine.generations]
    assert a1 == a2 and b1 != a1 and len(a1) == 32
    assert _session(engine.generations[0]) not in a1                           # a hash of the ID, not the ID
    other, _ = await start_adapter("vllm", derive_sessions=True)               # a second copy that has seen nothing
    await post(other, _chat(first, "Twenty.", "Can I carry them over?"))
    assert _route(engine.generations[-1]) == a1
    assert adapter.snapshot()["route_keys"] == 3


async def test_the_adapter_can_ask_vllm_to_report_reuse_from_gpu_memory(engine, start_adapter):
    """vLLM publishes no event for KV used straight from GPU memory unless the request asks for it, so FHR's
    collector counts no reused tokens. report_reuse adds that request option; it is off unless set."""
    client, _ = await start_adapter("vllm", derive_sessions=True)
    await post(client, _chat("Hello"))
    assert "vllm_xargs" not in engine.generations[-1].json
    client, _ = await start_adapter("vllm", derive_sessions=True, report_reuse=True)
    await post(client, _chat("Hello"))
    assert engine.generations[-1].json["vllm_xargs"] == {"kv_cache_report_mode": "full"}
    await post(client, dict(_chat("Hello"), vllm_xargs={"other": 1}))                # a client's own options are kept
    assert engine.generations[-1].json["vllm_xargs"] == {"other": 1, "kv_cache_report_mode": "full"}
    await post(client, dict(_chat("Hello"), vllm_xargs={"kv_cache_report_mode": "off"}))
    assert engine.generations[-1].json["vllm_xargs"] == {"kv_cache_report_mode": "off"}
    client, _ = await start_adapter("sglang", derive_sessions=True, report_reuse=True)
    await post(client, _chat("Hello"))
    assert "vllm_xargs" not in engine.generations[-1].json                           # a vLLM option only


async def test_a_request_that_names_its_end_user_gets_a_session_of_its_own(engine, start_adapter):
    client, _ = await start_adapter("vllm", derive_sessions=True)
    await post(client, _chat("Hello"))
    await post(client, dict(_chat("Hello"), user="ann"))                       # the API's own field
    await post(client, _chat("Hello"), x_fhr_user="bob")                       # the gateway's header
    await post(client, dict(_chat("Hello", "Hi Ann.", "And my leave?"), user="ann"))
    ids = [_session(g) for g in engine.generations]
    assert len(set(ids[:3])) == 3 and ids[3] == ids[1]
    assert engine.generations[1].json["user"] == "ann"                         # forwarded as it came


async def test_copies_of_one_adapter_give_the_same_text_the_same_route_key(engine, start_adapter):
    """Two adapters in front of one router. With a key each made for itself, the same conversation
    would be sent to one server by one adapter and to another server by the other. So copies with
    the same configuration agree without being given anything, and a configured key replaces the
    default one."""
    body = _chat("The same first message, long enough to be routed on its own text. " * 8)
    keys = []
    for settings in ({}, {}, {"hash_key": "shared-secret"}, {"hash_key": "shared-secret"}, {"hash_key": "another"},
                     {"deployment": "another-deployment"}):
        client, _ = await start_adapter("vllm", derive_sessions=True, **settings)
        await post(client, body)
        keys.append(_route(engine.generations[-1]))
    assert keys[0] == keys[1] and keys[2] == keys[3]
    assert len({keys[0], keys[2], keys[4], keys[5]}) == 4
    assert "shared-secret" not in repr(AdapterConfig(engine="vllm", upstream_url="http://x", hash_key="shared-secret"))


async def test_a_route_key_from_the_client_is_dropped_and_the_header_can_be_switched_off(engine, start_adapter):
    client, _ = await start_adapter("vllm", derive_sessions=True)
    await post(client, _chat("hello " * 100), x_fhr_route="server-of-my-choice")
    assert _route(engine.generations[0]) not in (None, "server-of-my-choice")
    off, _ = await start_adapter("vllm", derive_sessions=True, route_header="")
    await post(off, _chat("hello " * 100), x_fhr_route="server-of-my-choice")
    assert _route(engine.generations[-1]) == "server-of-my-choice"          # not FHR's header any more: passed through
    with pytest.raises(ValueError, match="route_header"):
        AdapterConfig(engine="vllm", upstream_url="http://x", route_header=7)


# -- what the adapter publishes for monitoring systems (fhr3.adapter.telemetry) ---------------------

def _series(page: str) -> dict:
    """A Prometheus text page as {series: value}."""
    return {line.rsplit(" ", 1)[0]: float(line.rsplit(" ", 1)[1]) for line in page.splitlines() if line and not line.startswith("#")}


async def _scrape(client: TestClient) -> dict:
    async with client.get("/fhr/metrics", headers={"Accept": "application/openmetrics-text;version=1.0.0,text/plain;version=0.0.4;q=0.5"}) as r:
        assert r.status == 200 and r.headers["Content-Type"] == "text/plain; version=0.0.4; charset=utf-8"
        return _series(await r.text())


async def test_the_adapter_publishes_what_it_did_per_application_in_the_prometheus_format(engine, start_adapter):
    """Enterprises watch their servers with Prometheus-format metrics. A JSON document of totals is
    read by no monitoring system, and does not say which application."""
    client, adapter = await start_adapter("vllm", derive_sessions=True, deployment="prod")
    engine.usage = {"prompt_tokens": 1000, "completion_tokens": 20, "prompt_tokens_details": {"cached_tokens": 900}}
    await post(client, _chat("A first question about travel.", system=INSTRUCTIONS), x_fhr_app="chat")
    await post(client, _chat("A first question about travel.", "An answer.", "And trains?", system=INSTRUCTIONS), x_fhr_app="chat")
    engine.usage = {"prompt_tokens": 400, "completion_tokens": 5, "prompt_tokens_details": None}       # vLLM: nothing was reused
    await post(client, _chat("Classify this ticket.", system=INSTRUCTIONS), x_fhr_app="triage", x_session_id="t-1", x_fhr_done="true")
    engine.usage = None
    await post(client, _chat("No usage comes back for this one.", system=INSTRUCTIONS))             # and no application header
    async with client.get("/v1/models") as r:                                                        # not a generation request
        assert r.status == 200
    m = await _scrape(client)
    assert m['fhr_adapter_generation_requests_total{app="chat",session="derived"}'] == 2
    assert m['fhr_adapter_generation_requests_total{app="triage",session="named"}'] == 1
    assert m['fhr_adapter_generation_requests_total{app="unknown",session="derived"}'] == 1
    assert m['fhr_adapter_routed_requests_total{app="chat"}'] == 2 and m['fhr_adapter_ended_sessions_total{app="triage"}'] == 1
    assert 'fhr_adapter_ended_sessions_total{app="chat"}' not in m
    assert (m['fhr_adapter_prompt_tokens_total{app="chat"}'], m['fhr_adapter_cached_prompt_tokens_total{app="chat"}']) == (2000, 1800)
    assert m['fhr_adapter_prompt_tokens_total{app="triage"}'] == 400 and 'fhr_adapter_cached_prompt_tokens_total{app="triage"}' not in m
    assert m['fhr_adapter_completion_tokens_total{app="chat"}'] == 40 and m["fhr_adapter_cache_reported"] == 1
    assert m['fhr_adapter_usage_reports_total{app="chat",usage="reported"}'] == 2
    assert m['fhr_adapter_usage_reports_total{app="unknown",usage="none"}'] == 1
    assert m['fhr_adapter_responses_total{app="chat",code="2xx"}'] == 2
    assert m['fhr_adapter_first_byte_seconds_count{app="chat"}'] == 2 and m['fhr_adapter_first_byte_seconds_bucket{app="chat",le="+Inf"}'] == 2
    assert m["fhr_adapter_requests_total"] == 5 and m["fhr_adapter_annotated_requests_total"] == 4       # the totals, under scraper names
    assert m["fhr_adapter_sessions_tracked"] == 3 and m["fhr_adapter_filter_errors_total"] == 0
    assert m['fhr_adapter_info{engine="vllm",deployment="prod",version="%s"}' % fhr3.__version__] == 1 and m["fhr_adapter_start_time_seconds"] > 1.7e9
    # nothing of a request's text or its session ID is a label
    page = "\n".join(m)
    assert "travel" not in page and "t-1" not in page
    # without a scraper's Accept header the endpoint answers in JSON, and ?format=prometheus asks by hand
    async with client.get("/fhr/metrics") as r:
        assert (await r.json())["requests"] == 5
    async with client.get("/fhr/metrics?format=prometheus") as r:
        assert "# TYPE fhr_adapter_generation_requests_total counter" in await r.text()


async def test_token_counts_are_read_from_the_end_of_a_streamed_answer(engine, start_adapter):
    client, _ = await start_adapter("vllm", derive_sessions=True)
    engine.stream_chunks = (b'data: {"choices":[{"delta":{"content":"Hel"}}]}\n\n' + b'data: {"choices":[{"delta":{"content":"lo"}}],"usage":null}\n\n' * 400,
                            b'data: {"choices":[],"usage":{"prompt_tokens":3000,"completion_tokens":7,"prompt_tokens_details":{"cached_tokens":2816}}}\n\ndata: [DONE]\n\n')
    engine.release.set()
    assert await post(client, dict(_chat("Stream this, please.", system=INSTRUCTIONS), stream=True), x_fhr_app="chat") == 200
    m = await _scrape(client)
    assert (m['fhr_adapter_prompt_tokens_total{app="chat"}'], m['fhr_adapter_cached_prompt_tokens_total{app="chat"}']) == (3000, 2816)
    assert m['fhr_adapter_completion_tokens_total{app="chat"}'] == 7


async def test_an_answer_is_counted_when_the_client_leaves_before_its_end(engine, start_adapter):
    """Many clients close the connection as soon as they have read the last event. An answer that
    is counted only after all of it has been written would then be missing from the token
    counts."""
    client, _ = await start_adapter("vllm", derive_sessions=True)
    engine.stream_chunks = (b'data: {"choices":[],"usage":{"prompt_tokens":3000,"completion_tokens":7,"prompt_tokens_details":{"cached_tokens":2816}}}\n\n',
                            b"data: [DONE]\n\n" * 2000)
    response = await client.post(CHAT, json=dict(_chat("Stream this, please.", system=INSTRUCTIONS), stream=True), headers={"x-fhr-app": "chat"})
    await response.content.readany()                            # the usage has arrived
    response.close()                                            # and the client hangs up
    engine.release.set()
    await eventually(lambda: len(client.app[HANDLED]) == 1)
    m = await _scrape(client)
    assert m['fhr_adapter_responses_total{app="chat",code="2xx"}'] == 1
    assert (m['fhr_adapter_prompt_tokens_total{app="chat"}'], m['fhr_adapter_cached_prompt_tokens_total{app="chat"}']) == (3000, 2816)


async def test_the_number_of_application_series_is_bounded(engine, start_adapter):
    """The application's name comes from a header. A client that invents names must not be able to
    flood the monitoring system with series."""
    client, _ = await start_adapter("vllm", derive_sessions=True, metrics_max_apps=2)
    for name in ("a", "b", "c", "d", "a"):
        await post(client, _chat(f"A question from application {name}.", system=INSTRUCTIONS), x_fhr_app=name)
    m = await _scrape(client)
    counted = {k: v for k, v in m.items() if k.startswith("fhr_adapter_generation_requests_total")}
    assert counted == {'fhr_adapter_generation_requests_total{app="a",session="derived"}': 2,
                       'fhr_adapter_generation_requests_total{app="b",session="derived"}': 1,
                       'fhr_adapter_generation_requests_total{app="other",session="derived"}': 2}
