"""Configuration loading and the command line of the router filter."""

from __future__ import annotations

import asyncio
import json
import subprocess
import sys

import aiohttp
import pytest
from aiohttp import web
from aiohttp.test_utils import TestServer, unused_port

from fhr3.adapter import cli
from fhr3.adapter.config import DEFAULT_GENERATION_ROUTES, AdapterConfig, load_config

MINIMAL = {"engine": "vllm", "upstream_url": "http://127.0.0.1:8000"}


def write(tmp_path, document) -> str:
    path = tmp_path / "adapter.json"
    path.write_text(document if isinstance(document, str) else json.dumps(document))
    return str(path)


def test_defaults(tmp_path):
    config = load_config(write(tmp_path, MINIMAL))
    assert config == AdapterConfig(engine="vllm", upstream_url="http://127.0.0.1:8000")
    assert (config.listen_host, config.listen_port) == ("0.0.0.0", 8080)
    assert (config.analyzer_url, config.deployment, config.default_expires_s) == (None, None, None)
    assert config.session_header == "x-session-id"
    assert config.tenant_header == "x-fhr-tenant"
    assert config.app_header == "x-fhr-app"
    assert config.done_header == "x-fhr-done"
    assert config.token_header == "x-fhr-client-token"
    assert config.trusted_tokens == ()
    assert config.generation_routes == DEFAULT_GENERATION_ROUTES
    assert config.generation_routes == ("/v1/completions", "/v1/chat/completions", "/generate")
    assert config.max_body_bytes == 32 * 1024 * 1024
    assert config.max_response_bytes == 1024 * 1024
    assert config.max_sessions == 100_000
    assert config.max_open_sessions_per_tenant == 10_000
    assert config.profile_refresh_s == 30.0
    assert config.explicit_open is False


def test_every_field_can_be_set(tmp_path):
    document = {
        "engine": "sglang",
        "upstream_url": "http://engine:30000",
        "listen_host": "127.0.0.1",
        "listen_port": 9000,
        "analyzer_url": "https://analyzer.internal",
        "deployment": "llama-prod",
        "profile_refresh_s": 10,
        "default_expires_s": 300,
        "session_header": "x-conversation",
        "tenant_header": "x-tenant",
        "app_header": "x-app",
        "done_header": "x-done",
        "token_header": "x-token",
        "trusted_tokens": ["a", "b"],
        "generation_routes": ["/generate"],
        "max_body_bytes": 1024,
        "max_response_bytes": 2048,
        "max_sessions": 10,
        "max_open_sessions_per_tenant": 5,
        "connect_timeout_s": 1,
        "read_timeout_s": 120,
        "analyzer_timeout_s": 2,
        "session_call_timeout_s": 3,
        "sweep_interval_s": 0.5,
        "close_attempts": 2,
        "explicit_open": True,
        "open_session_args": {"capacity_of_str_len": 1000},
        "session_call_headers": {"Authorization": "Bearer k"},
    }
    config = load_config(write(tmp_path, document))
    assert config.trusted_tokens == ("a", "b")
    assert config.generation_routes == ("/generate",)
    assert {name: getattr(config, name) for name in document if name not in
            ("trusted_tokens", "generation_routes")} == {
        name: value for name, value in document.items() if name not in
        ("trusted_tokens", "generation_routes")
    }


def test_secrets_stay_out_of_the_repr():
    config = AdapterConfig(
        **MINIMAL,
        trusted_tokens=("tok-secret",),
        session_call_headers={"Authorization": "key-secret"},
    )
    assert "secret" not in repr(config)


@pytest.mark.parametrize(
    "change, complaint",
    [
        ({"engine": "triton"}, "engine"),
        ({"upstream_url": "ftp://engine"}, "upstream_url"),
        ({"upstream_url": "engine:8000"}, "upstream_url"),
        ({"listen_port": 70000}, "listen_port"),
        ({"listen_port": "8080"}, "listen_port"),
        ({"analyzer_url": "http://analyzer"}, "deployment"),
        ({"analyzer_url": "analyzer", "deployment": "d"}, "analyzer_url"),
        ({"default_expires_s": 7200}, "default_expires_s"),
        ({"default_expires_s": -1}, "default_expires_s"),
        ({"token_header": ""}, "token_header"),
        ({"trusted_tokens": [""]}, "trusted_tokens"),
        ({"trusted_tokens": "tok"}, "trusted_tokens"),
        ({"generation_routes": ["generate"]}, "generation_routes"),
        ({"max_body_bytes": 0}, "max_body_bytes"),
        ({"max_open_sessions_per_tenant": 0}, "max_open_sessions_per_tenant"),
        ({"max_sessions": 1.5}, "max_sessions"),
        ({"sweep_interval_s": 0}, "sweep_interval_s"),
        ({"read_timeout_s": -1}, "read_timeout_s"),
        ({"explicit_open": "yes"}, "explicit_open"),
        ({"open_session_args": []}, "open_session_args"),
        ({"session_call_headers": {"Authorization": 5}}, "session_call_headers"),
        ({"trusted_token": ["typo"]}, "unknown configuration keys: trusted_token"),
    ],
)
def test_bad_values_are_errors(change, complaint):
    with pytest.raises(ValueError, match=complaint):
        AdapterConfig.from_dict({**MINIMAL, **change})


@pytest.mark.parametrize("document", [[], {"engine": "vllm"}, {"upstream_url": "http://e"}])
def test_incomplete_configuration_is_an_error(document):
    with pytest.raises(ValueError):
        AdapterConfig.from_dict(document)


def test_main_reports_a_missing_or_broken_config(tmp_path, capsys):
    assert cli.main(["--config", str(tmp_path / "absent.json")]) == 2
    assert cli.main(["--config", write(tmp_path, "{not json")]) == 2
    assert cli.main(["--config", write(tmp_path, {**MINIMAL, "engine": "triton"})]) == 2
    errors = capsys.readouterr().err
    assert errors.count("fhr3.adapter: cannot use") == 3
    assert "engine must be one of" in errors


def test_main_requires_a_config():
    with pytest.raises(SystemExit) as stopped:
        cli.main([])
    assert stopped.value.code == 2


def test_main_runs_the_server_with_the_loaded_config(tmp_path, monkeypatch):
    served: list[AdapterConfig] = []

    async def serve(config: AdapterConfig) -> None:
        served.append(config)

    monkeypatch.setattr(cli, "serve", serve)
    assert cli.main(["--config", write(tmp_path, MINIMAL), "--log-level", "WARNING"]) == 0
    assert served == [AdapterConfig(**MINIMAL)]


def test_main_reports_an_address_it_cannot_listen_on(tmp_path, monkeypatch, capsys):
    async def serve(config: AdapterConfig) -> None:
        raise OSError("address already in use")

    monkeypatch.setattr(cli, "serve", serve)
    assert cli.main(["--config", write(tmp_path, MINIMAL)]) == 1
    assert "cannot serve: address already in use" in capsys.readouterr().err


def test_module_entry_point_prints_help():
    result = subprocess.run(
        [sys.executable, "-m", "fhr3.adapter", "--help"], capture_output=True, text=True, check=True
    )
    assert "--config PATH" in result.stdout


async def test_command_line_serves_until_terminated(tmp_path):
    async def models(request: web.Request) -> web.Response:
        return web.json_response({"data": ["m"]})

    engine_app = web.Application()
    engine_app.router.add_get("/v1/models", models)
    engine = TestServer(engine_app)
    await engine.start_server()
    port = unused_port()
    config = {
        "engine": "vllm",
        "upstream_url": str(engine.make_url("")),
        "listen_host": "127.0.0.1",
        "listen_port": port,
    }

    async def listening() -> None:
        while True:
            try:
                _, writer = await asyncio.open_connection("127.0.0.1", port)
            except OSError:
                await asyncio.sleep(0.02)
            else:
                writer.close()
                return

    process = await asyncio.create_subprocess_exec(
        sys.executable, "-m", "fhr3.adapter", "--config", write(tmp_path, config)
    )
    try:
        await asyncio.wait_for(listening(), 30)
        async with aiohttp.ClientSession() as http:
            for path, expected in (
                ("/fhr/healthz", {"status": "ok", "engine": "vllm"}),
                ("/v1/models", {"data": ["m"]}),
            ):
                async with http.get(f"http://127.0.0.1:{port}{path}") as response:
                    assert await response.json() == expected
        process.terminate()
        assert await asyncio.wait_for(process.wait(), 30) == 0
    finally:
        if process.returncode is None:
            process.kill()
        await engine.close()
