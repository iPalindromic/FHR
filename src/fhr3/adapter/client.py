"""Client library: lifecycle signals from the application itself.

An application or agent framework knows what no server can see: that a tool call is pending
and roughly how long it takes, that a task has ended, that a request is one-off. This module
writes that knowledge onto the requests it already sends::

    session = FhrSession("vllm", tenant="t-04")
    body = session.annotate(body, expected_return_s=90, expires_s=600)   # before a tool call
    ...
    body = session.annotate(body, done=True)                             # the last request
    ...
    session.close(base_url, last_body=body)                              # or afterwards: the user left

It only builds request bodies; sending them stays with the caller's own HTTP client. The one
call it makes itself is ``close``. Standard library only.
"""

from __future__ import annotations

import http.client
import json
import secrets
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Mapping
from typing import Any, Literal

from fhr3 import signals
from fhr3.adapter.fields import (
    ENGINES,
    KV_PARAMS_KEY,
    LOAD_CAP_KEY,
    OFFLOAD_CAP_KEY,
    SESSION_KEY,
    is_token_count,
    valid_session_id,
)

Engine = Literal["vllm", "sglang"]

# What ``close`` sends to vLLM in place of the conversation: one character as a plain text prompt,
# in a request that is told to read nothing from host memory and write nothing to it. vLLM hands
# every finished request to its cache policy, with or without a cache block, so the mark needs no
# more than this. Other forms cost more. Repeating the session's last request makes vLLM copy the
# ended conversation back to the GPU. One fixed prompt that uses host memory makes the closes wait
# for each other: vLLM holds a request back while a block it needs is still being written, and
# every close needs the same blocks. One character as a chat message costs about fourteen computed
# tokens a close, because the chat template around it does not fill a cache block; as a text
# prompt it is one token.
CLOSE_TEXT = "."
TEXT_PATH = "/v1/completions"
CHAT_PATH = "/v1/chat/completions"
_chat_only: set[str] = set()            # servers that answered 404 or 405 on the text endpoint
_CLOSE_KEEPS = ("model", "cache_salt", "kv_transfer_params", "user")


class FhrSession:
    """One conversation or agent task, as the engine's cache should see it.

    ``turns`` counts the requests annotated so far, because the cache policy ranks a session
    by how far along it is.
    """

    def __init__(
        self, engine: Engine, session_id: str | None = None, tenant: str | None = None
    ) -> None:
        if engine not in ENGINES:
            raise ValueError(f"engine must be one of {ENGINES}, not {engine!r}")
        if session_id is None:
            session_id = secrets.token_hex(16)
        elif not valid_session_id(session_id):
            raise ValueError(
                "session_id must be a non-empty string of at most "
                f"{signals.MAX_SESSION_LEN} characters"
            )
        self.engine: Engine = engine
        self.session_id = session_id
        self.tenant = tenant
        self.turns = 0

    def annotate(
        self,
        body: Mapping[str, Any],
        *,
        done: bool = False,
        ephemeral: bool = False,
        expected_return_s: float | None = None,
        expires_s: float | None = None,
        keep_tokens: int | None = None,
        template_tokens: int | None = None,
    ) -> dict[str, Any]:
        """Return a new request body carrying this session's signal; ``body`` is not modified.

        The values are hints, so a bad one never fails the request: it is dropped or capped
        exactly as the engine side would on reading it (``signals.from_dict``).

        On SGLang only ``ephemeral`` changes the request, because SGLang takes the rest
        through session calls: say ``done`` there by calling ``close`` once the last response
        has arrived.
        """
        self.turns += 1
        out = dict(body)
        if self.engine == "sglang":
            _write_sglang(out, self.session_id, ephemeral)
            return out
        signal = _checked(
            {
                "session": self.session_id,
                "turn": self.turns,
                "tenant": self.tenant,
                "done": _done_claim(done, ephemeral),
                "ephemeral": ephemeral,
                "expected_return_s": expected_return_s,
                "expires_s": expires_s,
                "keep_tokens": keep_tokens,
            }
        )
        _write_vllm(out, signal, template_tokens)
        return out

    def close(
        self,
        base_url: str,
        timeout: float = 5.0,
        last_body: Mapping[str, Any] | None = None,
        path: str | None = None,
    ) -> bool:
        """Tell the engine the session will not return. True if the engine accepted the call.

        SGLang: ``POST /close_session``.

        vLLM has no such call: a signal reaches its cache only on a request. An application
        that knows at the time that a request is the session's last passes ``done=True`` to
        ``annotate``. One that learns it afterwards (the user closed the window) passes the
        body of the session's last request here as ``last_body``. One character is then sent
        as a text prompt to ``/v1/completions`` for a single token, marked done, with the model
        and cache salt of ``last_body`` and with vLLM's request options that keep it away from
        host memory (``max_load_tokens`` and ``max_offload_tokens`` of 0). It costs the engine
        one token. A server that has no text endpoint (it answers 404 or 405) is sent the same
        character as a chat message from then on, which costs about fourteen tokens a close;
        pass ``path`` to choose the endpoint yourself. The conversation itself is not sent
        again. Without ``last_body`` this returns False on vLLM.

        It blocks for at most ``timeout`` seconds and does not raise for a network failure,
        because a missed close only costs cache priority, never correctness.
        """
        if self.engine != "sglang":
            if last_body is None:
                return False
            mark = self.annotate({key: last_body[key] for key in _CLOSE_KEEPS if key in last_body}, done=True)
            mark[KV_PARAMS_KEY].update({LOAD_CAP_KEY: 0, OFFLOAD_CAP_KEY: 0})
            mark.update(max_tokens=1, stream=False, temperature=0)
            if path is not None:
                paths = [path]
            elif base_url in _chat_only:
                paths = [CHAT_PATH]
            else:
                paths = [TEXT_PATH, CHAT_PATH]
            for target in paths:
                if target.rstrip("/").endswith("/chat/completions"):
                    body = dict(mark, messages=[{"role": "user", "content": CLOSE_TEXT}])
                else:
                    body = dict(mark, prompt=CLOSE_TEXT)
                request = urllib.request.Request(
                    _endpoint(base_url, target),
                    data=json.dumps(body).encode(),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                try:
                    with urllib.request.urlopen(request, timeout=timeout) as response:
                        response.read()
                        return 200 <= response.status < 300
                except urllib.error.HTTPError as error:
                    if error.code in (404, 405) and path is None and target == TEXT_PATH:
                        _chat_only.add(base_url)                # no text endpoint here: use chat from now on
                        continue
                    return False
                except (OSError, http.client.HTTPException):
                    return False
            return False
        request = urllib.request.Request(
            _endpoint(base_url, "/close_session"),
            data=json.dumps({SESSION_KEY: self.session_id}).encode(),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:
                return 200 <= response.status < 300
        except (OSError, http.client.HTTPException):  # URLError and HTTPError are OSErrors
            return False


def one_off(
    engine: Engine, body: Mapping[str, Any], template_tokens: int | None = None
) -> dict[str, Any]:
    """Annotate a request that belongs to no conversation, so its private tail is not kept.

    ``template_tokens`` is the length of the shared prompt template, if known: on vLLM the
    template is still offloaded for the next request to reuse and only the tail is skipped.
    """
    return FhrSession(engine).annotate(body, ephemeral=True, template_tokens=template_tokens)


def _done_claim(done: bool, ephemeral: bool) -> bool | None:
    """Map the caller's flag onto the signal's three states.

    Holding an ``FhrSession`` and not saying ``done`` is a statement that the session is
    live, which is what lets the policy tell live sessions from finished ones. A one-off
    request makes no such statement.
    """
    if done:
        return True
    return None if ephemeral else False


def _checked(fields: dict[str, Any]) -> signals.Signal:
    """Validate the way a reader of the signal will, so what is sent is what is understood."""
    signal = signals.from_dict(fields)
    assert signal is not None  # from_dict refuses only non-dict input
    return signal


def _write_vllm(out: dict[str, Any], signal: signals.Signal, template_tokens: int | None) -> None:
    """vLLM carries the signal in ``kv_transfer_params``, which it hands to the offload tier."""
    existing = out.get(KV_PARAMS_KEY)
    params = signals.attach(existing if isinstance(existing, dict) else None, signal)
    if signal.ephemeral and is_token_count(template_tokens):
        params[OFFLOAD_CAP_KEY] = template_tokens
    out[KV_PARAMS_KEY] = params
    out[SESSION_KEY] = signal.session


def _write_sglang(out: dict[str, Any], session_id: str, ephemeral: bool) -> None:
    """SGLang keeps what an open session references, so a one-off request must name none."""
    if ephemeral:
        out.pop(SESSION_KEY, None)
    else:
        out[SESSION_KEY] = session_id


def _endpoint(base_url: str, path: str) -> str:
    """Join ``path`` to an http(s) base URL; other schemes (``file:``) are refused."""
    if urllib.parse.urlsplit(base_url).scheme not in ("http", "https"):
        raise ValueError("base_url must be an http:// or https:// URL")
    return base_url.rstrip("/") + path
