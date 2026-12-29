"""Identifiers: canonical block hashes, deployment fingerprints, prefix IDs, tenant keys.

A prefix ID is ``HMAC-SHA256(tenant_key, fingerprint || canonical_hash)[:16]``. Raw block hashes
never leave the engine's pod; only prefix IDs do.
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import os
import threading
from dataclasses import dataclass, field
from typing import Iterable

ID_LEN = 16
ENGINES = ("vllm", "sglang")


def canonical_hash(h: bytes | int, hash_form: str = "int64") -> bytes:
    """Return the form of a block hash that every FHR component in the pod agrees on.

    vLLM publishes the low 64 bits of each hash as an unsigned integer by default
    (``VLLM_KV_EVENTS_USE_INT_BLOCK_HASHES=1``) and the full bytes otherwise. SGLang publishes
    the first 64 bits of its page hash as a signed integer. With ``hash_form`` "int64" (the
    default) both reduce to 8 big-endian bytes; with "bytes" the full hash is kept.
    """
    if isinstance(h, int):
        if hash_form != "int64":
            raise ValueError("integer block hash received but hash_form is 'bytes'")
        return (h & 0xFFFFFFFFFFFFFFFF).to_bytes(8, "big")
    if hash_form == "int64":
        return bytes(h[-8:])
    return bytes(h)


@dataclass(frozen=True)
class DeploymentSpec:
    """Everything that makes block hashes comparable, plus the tier sizing the analyzer needs."""

    name: str
    model_id: str
    engine: str = "vllm"
    model_revision: str = ""
    tokenizer_revision: str = ""
    block_size: int = 64                 # tokens per GPU block (vLLM) or page (SGLang)
    hash_block_size: int | None = None
    hash_algo: str = "sha256"
    hash_seed: str = "vllm-none-hash"
    blocks_per_chunk: int = 1
    lora_name: str | None = None
    event_format: str = "default"        # SGLang: "default" or "dynamo"
    # Sizing, used by the fill-time estimate and the replay.
    bytes_per_token: int = 0
    gpu_cache_tokens: int = 0
    host_bytes: int = 0                  # vLLM cpu_bytes_to_use; SGLang HiCache host size
    storage_bytes: int = 0               # 0 = no storage tier
    storage_shared: bool = False
    admission_threshold: int = 0         # 0/1 = store everything; 2 = on second computation
    max_tracker_size: int = 64_000
    replicas: int = 1
    # roundrobin | affinity | cacheaware, or a router's own rule as the replay models it: prefixaware (the
    # open-source vLLM router's prefix-aware rule) | dynamo-kv (NVIDIA Dynamo's KV-aware router)
    routing: str = "roundrobin"
    # As deployed today, so that the replay's "current" row is the deployment and not the engines' defaults.
    host_policy: str = "lru"             # vLLM: what orders host memory: lru | arc | reuse | return (FHR's)
    router_prefix_min_match: int = 0     # prefixaware: the router's --prefix-min-match-length, in characters
    router_prefill_load_scale: float = 1.0   # dynamo-kv: --router-prefill-load-scale
    router_overlap_credit: float = 1.0       # dynamo-kv: --router-kv-overlap-score-credit
    router_overlap_credit_decay: float = 0.0  # dynamo-kv: --router-kv-overlap-score-credit-decay
    # dynamo-kv: what a KV block in a worker's host memory, and on a worker's disk, counts against one in GPU memory
    # (--router-host-cache-hit-weight, --router-disk-cache-hit-weight). 0 and 0: the router is not told what a worker
    # holds behind GPU memory, which is the case for vLLM's file tier up to Dynamo 1.4 and for any worker that does not
    # publish self-describing KV events. Dynamo's own defaults, where it is told, are 0.75 and 0.25.
    router_host_hit_weight: float = 0.0
    router_disk_hit_weight: float = 0.0
    # Engine cores in one replica (vLLM --data-parallel-size). Each has its own GPU cache and CPU
    # tier of the sizes above, and vLLM spreads a replica's requests over them itself.
    data_parallel: int = 1
    max_depth: int = 4096                # chunks from the start of the prompt that are tracked

    def __post_init__(self) -> None:
        if self.engine not in ENGINES:
            raise ValueError(f"engine must be one of {ENGINES}")

    def fingerprint(self) -> bytes:
        material = {
            "engine": self.engine,
            "model_id": self.model_id,
            "model_revision": self.model_revision,
            "tokenizer_revision": self.tokenizer_revision,
            "block_size": self.block_size,
            "hash_block_size": self.hash_block_size or self.block_size,
            "hash_algo": self.hash_algo,
            "hash_seed": self.hash_seed,
            "blocks_per_chunk": self.blocks_per_chunk,
            "lora_name": self.lora_name,
            "event_format": self.event_format,
        }
        blob = json.dumps(material, sort_keys=True, separators=(",", ":")).encode()
        return hashlib.sha256(blob).digest()[:16]

    @property
    def tokens_per_chunk(self) -> int:
        return (self.hash_block_size or self.block_size) * self.blocks_per_chunk

    @property
    def bytes_per_chunk(self) -> int:
        return self.bytes_per_token * self.tokens_per_chunk

    @property
    def gpu_chunks(self) -> int:
        return self.gpu_cache_tokens // self.tokens_per_chunk if self.tokens_per_chunk else 0

    @property
    def host_chunks(self) -> int:
        return self.host_bytes // self.bytes_per_chunk if self.bytes_per_chunk else 0

    @property
    def storage_chunks(self) -> int:
        return self.storage_bytes // self.bytes_per_chunk if self.bytes_per_chunk else 0

    @classmethod
    def from_dict(cls, d: dict) -> "DeploymentSpec":
        known = {f for f in cls.__dataclass_fields__}
        unknown = set(d) - known
        if unknown:
            raise ValueError(f"unknown deployment fields: {sorted(unknown)}")
        return cls(**d)


def prefix_id(key: bytes, fingerprint: bytes, canonical: bytes) -> bytes:
    return hmac.new(key, fingerprint + canonical, hashlib.sha256).digest()[:ID_LEN]


@dataclass(frozen=True)
class TenantKey:
    tenant: str
    version: int
    key: bytes


class KeyRing:
    """Per-tenant HMAC keys and the salt-to-tenant map.

    Loaded from a JSON file mounted from AWS Secrets Manager (for example by the
    Secrets Store CSI driver). Format::

        {
          "tenants": {
            "t-04": {"current": {"version": 3, "key": "<base64>"},
                     "previous": {"version": 2, "key": "<base64>"}}
          },
          "salt_map_key": "<base64>",
          "salt_map": {"<hex HMAC-SHA256(salt_map_key, salt)>": "t-04"},
          "unsalted_tenant": null
        }

    Raw salts are never stored: the map holds keyed digests of them.
    ``unsalted_tenant`` names the tenant for requests without a salt, or null
    to ignore such requests.
    """

    def __init__(self, data: dict):
        self._current: dict[str, TenantKey] = {}
        self._previous: dict[str, TenantKey] = {}
        for tenant, entry in data.get("tenants", {}).items():
            cur = entry["current"]
            self._current[tenant] = TenantKey(
                tenant, int(cur["version"]), base64.b64decode(cur["key"])
            )
            if entry.get("previous"):
                prev = entry["previous"]
                self._previous[tenant] = TenantKey(
                    tenant, int(prev["version"]), base64.b64decode(prev["key"])
                )
        self._salt_key = base64.b64decode(data.get("salt_map_key", "")) or None
        self._salt_map: dict[str, str] = dict(data.get("salt_map", {}))
        self.unsalted_tenant: str | None = data.get("unsalted_tenant")
        # Optional deployment-wide key for the "computed before" filter (storage write policy).
        self.filter_key: bytes | None = base64.b64decode(data.get("filter_key", "")) or None

    @classmethod
    def load(cls, path: str) -> "KeyRing":
        with open(path) as f:
            return cls(json.load(f))

    def tenants(self) -> Iterable[str]:
        return self._current.keys()

    def current(self, tenant: str) -> TenantKey | None:
        return self._current.get(tenant)

    def by_version(self, tenant: str, version: int) -> TenantKey | None:
        for ring in (self._current, self._previous):
            k = ring.get(tenant)
            if k is not None and k.version == version:
                return k
        return None

    def salt_digest(self, salt: str) -> str:
        if self._salt_key is None:
            raise ValueError("salt_map_key is not configured")
        return hmac.new(self._salt_key, salt.encode(), hashlib.sha256).hexdigest()

    def tenant_for_salt(self, salt: str | None) -> str | None:
        if salt is None:
            return self.unsalted_tenant
        if self._salt_key is None:
            return None
        return self._salt_map.get(self.salt_digest(salt))


class ReloadingKeyRing:
    """A KeyRing that reloads when its file changes (key rotation)."""

    def __init__(self, path: str, check_every_s: float = 30.0):
        self.path = path
        self._check_every = check_every_s
        self._lock = threading.Lock()
        self._mtime = -1.0
        self._checked = 0.0
        self._ring = KeyRing({})
        self.get(now=0.0, force=True)

    def get(self, now: float, force: bool = False) -> KeyRing:
        if not force and now - self._checked < self._check_every:
            return self._ring
        with self._lock:
            self._checked = now
            try:
                mtime = os.stat(self.path).st_mtime
            except FileNotFoundError:
                return self._ring
            if mtime != self._mtime:
                self._ring = KeyRing.load(self.path)
                self._mtime = mtime
        return self._ring
