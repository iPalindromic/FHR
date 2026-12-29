"""The client library: what it writes onto a request for each engine."""

from __future__ import annotations

import asyncio
import json
import subprocess
import sys

import pytest
from aiohttp import web
from aiohttp.test_utils import TestServer, unused_port

from fhr3 import signals
from fhr3.adapter import FhrSession, client, one_off

BODY = {"model": "m", "messages": [{"role": "user", "content": "hello"}]}


def test_importing_the_client_does_not_need_aiohttp():
    code = (
        "import sys; sys.modules['aiohttp'] = None\n"
        "import fhr3.adapter, fhr3.adapter.client\n"
        "assert not any(m == 'aiohttp' or m.startswith('aiohttp.') for m in sys.modules "
        "if sys.modules[m] is not None)\n"
    )
    subprocess.run([sys.executable, "-c", code], check=True)


def test_session_id_is_generated_and_distinct():
    first, second = FhrSession("vllm"), FhrSession("vllm")
    assert first.session_id and first.session_id != second.session_id


@pytest.mark.parametrize("bad", ["", "x" * (signals.MAX_SESSION_LEN + 1), 7])
def test_unusable_session_id_is_refused(bad):
    with pytest.raises(ValueError):
        FhrSession("vllm", session_id=bad)


def test_unknown_engine_is_refused():
    with pytest.raises(ValueError):
        FhrSession("triton")  # type: ignore[arg-type]


def test_vllm_signal_travels_in_kv_transfer_params():
    session = FhrSession("vllm", session_id="s-1", tenant="t-04")
    out = session.annotate(BODY, expected_return_s=90, expires_s=600, keep_tokens=2048)

    assert out["session_id"] == "s-1"
    assert out["messages"] == BODY["messages"]
    assert signals.parse(out["kv_transfer_params"]) == signals.Signal(
        session="s-1",
        turn=1,
        tenant="t-04",
        done=False,
        expected_return_s=90.0,
        expires_s=600.0,
        keep_tokens=2048,
    )
    assert out["kv_transfer_params"]["fhr"]["v"] == signals.SIGNAL_VERSION


def test_annotate_returns_a_new_body_and_counts_turns():
    session = FhrSession("vllm", session_id="s-1")
    body = {"prompt": "p", "kv_transfer_params": {"other": 1}}

    first = session.annotate(body)
    second = session.annotate(body)

    assert body == {"prompt": "p", "kv_transfer_params": {"other": 1}}
    assert first["kv_transfer_params"]["other"] == 1
    assert first["kv_transfer_params"]["fhr"]["turn"] == 1
    assert second["kv_transfer_params"]["fhr"]["turn"] == 2
    assert session.turns == 2


def test_vllm_done_rides_on_the_last_request():
    out = FhrSession("vllm", session_id="s-1").annotate(BODY, done=True)
    assert out["kv_transfer_params"]["fhr"]["done"] is True


def test_values_are_capped_or_dropped_like_the_reader_would():
    out = FhrSession("vllm", session_id="s-1").annotate(
        BODY, expires_s=10 * signals.MAX_EXPIRES_S, expected_return_s=-5, keep_tokens=-1
    )
    signal = out["kv_transfer_params"]["fhr"]
    assert signal["expires_s"] == signals.MAX_EXPIRES_S
    assert "expected_return_s" not in signal and "keep_tokens" not in signal


def test_vllm_ephemeral_caps_the_offload_at_the_template():
    out = FhrSession("vllm", session_id="s-1").annotate(BODY, ephemeral=True, template_tokens=1536)
    assert out["kv_transfer_params"]["max_offload_tokens"] == 1536
    assert out["kv_transfer_params"]["fhr"]["ephemeral"] is True
    assert "done" not in out["kv_transfer_params"]["fhr"]


def test_vllm_template_length_is_only_used_for_ephemeral_requests():
    out = FhrSession("vllm", session_id="s-1").annotate(BODY, template_tokens=1536)
    assert "max_offload_tokens" not in out["kv_transfer_params"]
    out = FhrSession("vllm", session_id="s-1").annotate(BODY, ephemeral=True)
    assert "max_offload_tokens" not in out["kv_transfer_params"]


def test_sglang_request_names_its_session_and_nothing_else():
    out = FhrSession("sglang", session_id="s-1", tenant="t-04").annotate(BODY, expires_s=600)
    assert out == {**BODY, "session_id": "s-1"}


def test_sglang_ephemeral_request_carries_no_session():
    body = {**BODY, "session_id": "left-over"}
    out = FhrSession("sglang", session_id="s-1").annotate(body, ephemeral=True, template_tokens=9)
    assert out == BODY
    assert body["session_id"] == "left-over"


def test_one_off_on_both_engines():
    vllm = one_off("vllm", BODY, template_tokens=1536)
    assert vllm["kv_transfer_params"]["max_offload_tokens"] == 1536
    assert vllm["kv_transfer_params"]["fhr"]["ephemeral"] is True
    assert vllm["session_id"] == vllm["kv_transfer_params"]["fhr"]["session"]

    assert one_off("sglang", BODY, template_tokens=1536) == BODY


def test_close_on_vllm_makes_no_call():
    # On SGLang this URL would raise ValueError: on vLLM it is not even looked at.
    assert FhrSession("vllm").close("not a url") is False


@pytest.fixture
def direct_connections(monkeypatch):
    """Keep urllib away from any proxy the machine is configured with."""
    monkeypatch.setenv("no_proxy", "*")


async def _engine(status: int, received: list) -> TestServer:
    async def close_session(request: web.Request) -> web.Response:
        received.append((request.content_type, await request.json()))
        return web.json_response({}, status=status)

    app = web.Application()
    app.router.add_post("/close_session", close_session)
    server = TestServer(app)
    await server.start_server()
    return server


async def test_close_on_sglang_posts_close_session(direct_connections):
    received: list = []
    server = await _engine(200, received)
    try:
        session = FhrSession("sglang", session_id="s-1")
        url = str(server.make_url("/"))  # a trailing slash must not double up
        assert await asyncio.to_thread(session.close, url) is True
    finally:
        await server.close()
    assert received == [("application/json", {"session_id": "s-1"})]


async def test_close_reports_refusal_and_unreachable_engine(direct_connections):
    received: list = []
    server = await _engine(500, received)
    try:
        session = FhrSession("sglang", session_id="s-1")
        assert await asyncio.to_thread(session.close, str(server.make_url(""))) is False
    finally:
        await server.close()
    assert len(received) == 1

    nowhere = f"http://127.0.0.1:{unused_port()}"
    assert await asyncio.to_thread(session.close, nowhere, 1.0) is False


def test_close_refuses_non_http_urls():
    with pytest.raises(ValueError):
        FhrSession("sglang").close("file:///etc/passwd")


async def test_close_on_vllm_sends_one_token_marked_done_and_off_host_memory(direct_connections):
    """vLLM has no close call, and a chat application learns that its user has left only after the
    last answer. One character as a text prompt, marked done, carries the ending. Other forms
    cost more: repeating the conversation makes vLLM copy every ended conversation back to the
    GPU; one fixed prompt that uses host memory makes the closes queue behind each other; and
    one character as a chat message costs about fourteen computed tokens a close, because the
    chat template fills no cache block."""
    received: list = []

    async def answer(request: web.Request) -> web.Response:
        received.append((request.path, await request.json()))
        return web.json_response({"choices": [{"finish_reason": "length"}]})

    app = web.Application()
    app.router.add_post("/v1/chat/completions", answer)
    app.router.add_post("/v1/completions", answer)
    server = TestServer(app)
    await server.start_server()
    try:
        session = FhrSession("vllm", session_id="s-9", tenant="t-1")
        history = [{"role": "system", "content": "a long system prompt " * 200}, {"role": "user", "content": "hello"}]
        last = session.annotate({"model": "m", "messages": history, "max_tokens": 200, "cache_salt": "salt-1",
                                 "stream": True, "stream_options": {"include_usage": True},
                                 "tools": [{"type": "function", "function": {"name": "lookup"}}]})
        assert await asyncio.to_thread(session.close, str(server.make_url("")), 5.0, last) is True
        chat_session = FhrSession("vllm", session_id="s-10")
        chat_last = chat_session.annotate({"model": "m", "messages": history, "max_tokens": 50})
        assert await asyncio.to_thread(chat_session.close, str(server.make_url("")), 5.0, chat_last, "/v1/chat/completions") is True
    finally:
        await server.close()
    (path, sent), (chat_path, chat_sent) = received
    assert path == "/v1/completions" and sent["prompt"] == "." and "messages" not in sent     # one token, not the conversation
    assert (sent["model"], sent["cache_salt"]) == ("m", "salt-1")                    # same model, same tenant's cache
    assert (sent["max_tokens"], sent["stream"]) == (1, False)
    assert not {"stream_options", "tools"} & set(sent)
    assert len(json.dumps(sent)) < 400
    assert (sent["kv_transfer_params"]["max_load_tokens"], sent["kv_transfer_params"]["max_offload_tokens"]) == (0, 0)
    signal = sent["kv_transfer_params"]["fhr"]
    assert (signal["session"], signal["done"], signal["turn"], signal["tenant"]) == ("s-9", True, 2, "t-1")
    assert last["max_tokens"] == 200 and last["kv_transfer_params"]["fhr"]["done"] is False   # the caller's body is untouched
    assert last["messages"] is history and "max_load_tokens" not in last["kv_transfer_params"]
    # the caller may name the endpoint: a chat path gets the character as a chat message
    assert chat_path == "/v1/chat/completions" and chat_sent["messages"] == [{"role": "user", "content": "."}] and "prompt" not in chat_sent
    assert chat_sent["kv_transfer_params"]["fhr"]["session"] == "s-10" and chat_sent["kv_transfer_params"]["fhr"]["done"] is True
    assert (chat_sent["kv_transfer_params"]["max_load_tokens"], chat_sent["kv_transfer_params"]["max_offload_tokens"]) == (0, 0)


async def test_close_on_vllm_falls_back_to_chat_where_there_is_no_text_endpoint(direct_connections):
    received: list = []

    async def chat(request: web.Request) -> web.Response:
        received.append((request.path, await request.json()))
        return web.json_response({"choices": [{"finish_reason": "length"}]})

    async def broken(request: web.Request) -> web.Response:
        received.append((request.path, await request.json()))
        return web.json_response({"error": "boom"}, status=500)

    chat_only, failing = web.Application(), web.Application()
    chat_only.router.add_post("/v1/chat/completions", chat)                           # no /v1/completions: 404
    failing.router.add_post("/v1/completions", broken)
    failing.router.add_post("/v1/chat/completions", chat)
    servers = [TestServer(chat_only), TestServer(failing)]
    for server in servers:
        await server.start_server()
    try:
        url, bad = str(servers[0].make_url("")), str(servers[1].make_url(""))
        last = {"model": "m", "messages": [{"role": "user", "content": "hello"}]}
        first = FhrSession("vllm", session_id="s-1")
        assert await asyncio.to_thread(first.close, url, 5.0, last) is True          # tried text, got 404, used chat
        assert [p for p, _ in received] == ["/v1/chat/completions"]
        assert received[0][1]["messages"] == [{"role": "user", "content": "."}]
        assert received[0][1]["kv_transfer_params"]["fhr"]["turn"] == 1               # the retry is the same mark, not another turn
        assert url in client._chat_only
        second = FhrSession("vllm", session_id="s-2")
        assert await asyncio.to_thread(second.close, url, 5.0, last) is True         # and remembers: chat straight away
        assert [p for p, _ in received] == ["/v1/chat/completions"] * 2
        # an error that is not "no such endpoint" is a failed close, not a reason to send it twice
        received.clear()
        assert await asyncio.to_thread(FhrSession("vllm").close, bad, 5.0, last) is False
        assert [p for p, _ in received] == ["/v1/completions"] and bad not in client._chat_only
    finally:
        client._chat_only.discard(url)
        for server in servers:
            await server.close()


async def test_close_on_vllm_without_a_body_or_a_server_is_false_and_never_raises():
    last = {"model": "m", "messages": [{"role": "user", "content": "hello"}]}
    assert FhrSession("vllm").close("http://127.0.0.1:1") is False
    assert await asyncio.to_thread(FhrSession("vllm").close, f"http://127.0.0.1:{unused_port()}", 1.0, last) is False
