"""Shared fixtures: a tenant key file and small deployment specs.

Only fixtures live here (nothing is autouse and nothing is patched), so test modules that do
not ask for them are unaffected.
"""

from __future__ import annotations

import base64
import json
import socket
import threading

import pytest

from fhr3.ids import DeploymentSpec, KeyRing

# Two tenants. ``t-a`` has rotated its key once, ``t-b`` has not.
TENANT_KEYS = {
    "t-a": {"current": (2, b"A" * 32), "previous": (1, b"a" * 32)},
    "t-b": {"current": (1, b"B" * 32)},
}
SALT_MAP_KEY = b"S" * 32
# The raw cache salts the tenants send. They are never stored: the file holds keyed digests.
TENANT_SALTS = {"t-a": "salt-of-tenant-a", "t-b": "salt-of-tenant-b"}


def _b64(raw: bytes) -> str:
    return base64.b64encode(raw).decode()


def build_keys_data(unsalted_tenant: str | None = None) -> dict:
    """The key file of the ``KeyRing`` docstring, as a dictionary."""
    tenants = {
        tenant: {slot: {"version": version, "key": _b64(key)} for slot, (version, key) in slots.items()}
        for tenant, slots in TENANT_KEYS.items()
    }
    data = {"tenants": tenants, "salt_map_key": _b64(SALT_MAP_KEY), "salt_map": {}, "unsalted_tenant": unsalted_tenant}
    digest = KeyRing(data).salt_digest
    data["salt_map"] = {digest(salt): tenant for tenant, salt in TENANT_SALTS.items()}
    return data


@pytest.fixture
def keys_data() -> dict:
    return build_keys_data()


@pytest.fixture
def keys_file(tmp_path, keys_data) -> str:
    """Path of a key file with two tenants, a ``salt_map_key`` and a ``salt_map`` of salt digests."""
    path = tmp_path / "keys.json"
    path.write_text(json.dumps(keys_data))
    return str(path)


@pytest.fixture
def keyring(keys_data) -> KeyRing:
    return KeyRing(keys_data)


@pytest.fixture
def tenant_salts() -> dict:
    """Tenant name -> the raw cache salt its requests carry."""
    return dict(TENANT_SALTS)


@pytest.fixture
def tenant_keys() -> dict:
    """Tenant name -> its current HMAC key."""
    return {tenant: slots["current"][1] for tenant, slots in TENANT_KEYS.items()}


@pytest.fixture
def deployment_spec() -> DeploymentSpec:
    """A small vLLM deployment: 4-token blocks, so chunk arithmetic is easy to read."""
    return DeploymentSpec(
        name="llama-test", model_id="meta/llama-test", engine="vllm", block_size=4,
        bytes_per_token=1000, gpu_cache_tokens=4000, host_bytes=400_000, storage_bytes=4_000_000,
    )


@pytest.fixture
def sglang_spec() -> DeploymentSpec:
    """The same deployment served by SGLang (a different fingerprint, so different prefix IDs)."""
    return DeploymentSpec(
        name="llama-test-sgl", model_id="meta/llama-test", engine="sglang", block_size=4,
        bytes_per_token=1000, gpu_cache_tokens=4000, host_bytes=400_000, storage_bytes=4_000_000,
    )


def _stop_analyzer_service(svc) -> None:
    """``AnalyzerService.stop()`` without the half second ``serve_forever`` takes to notice it.

    ``stop()`` waits for the accept loop, which looks at its stop flag only when it wakes up
    (every 0.5 s, or when a connection arrives). So connect to it until it has stopped.
    """
    if svc.httpd is None:
        svc.stop()
        return
    stopper = threading.Thread(target=svc.stop, daemon=True)
    stopper.start()
    while stopper.is_alive():
        try:
            socket.create_connection(svc.httpd.server_address, timeout=1.0).close()
        except OSError:
            pass
        stopper.join(0.01)
    svc.httpd.server_close()


@pytest.fixture(scope="session")
def stop_analyzer_service():
    """A function that stops an ``AnalyzerService`` started with ``serve(block=False)`` and closes its socket."""
    return _stop_analyzer_service
