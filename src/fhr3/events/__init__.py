"""KV cache events from both engines, decoded into one engine-neutral model.

vLLM and SGLang publish the same shape: ZeroMQ multipart frames ``(topic, seq, payload)`` where
``seq`` is 8 bytes big-endian and ``payload`` is msgpack of a positional batch
``[ts, events, rank]``. Each event is a msgpack map tagged with ``"type"``.

The decoders declare only the fields FHR uses. msgspec skips undeclared map fields, so prompt
token IDs are never turned into Python objects unless ``with_tokens=True`` is asked for (the
prompt-shape analysis, which runs inside the pod).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Union

TIER_GPU, TIER_HOST, TIER_STORAGE = "gpu", "host", "storage"
BlockHash = Union[bytes, int]


@dataclass(slots=True)
class Stored:
    hashes: list[BlockHash]            # as published; canonicalised by the classifier
    parent: BlockHash | None
    tier: str
    session: str | None = None
    salt: str | None = None            # vLLM: first block of a chain only. SGLang: every event
    salt_known: bool = False           # True when ``salt`` is authoritative for this event
    lora: str | None = None
    group: int = 0
    tokens: list | None = None         # only with with_tokens=True


@dataclass(slots=True)
class Removed:
    hashes: list[BlockHash]
    tier: str
    group: int = 0


@dataclass(slots=True)
class Cleared:
    pass


@dataclass(slots=True)
class Batch:
    ts: float
    rank: int
    events: list


def decode_seq(seq_bytes: bytes) -> int:
    return int.from_bytes(seq_bytes, "big")


END_SEQ = (-1).to_bytes(8, "big", signed=True)   # last frame of a replay response


def decoder(engine: str, with_tokens: bool = False):
    """Return ``decode(payload: bytes) -> Batch`` for the engine."""
    if engine == "vllm":
        from . import vllm as mod
    elif engine == "sglang":
        from . import sglang as mod
    else:
        raise ValueError(f"unknown engine {engine!r}")
    return mod.make_decoder(with_tokens)
