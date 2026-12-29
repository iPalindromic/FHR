"""SGLang KV cache events (``sglang/srt/disaggregation/kv_events.py``).

Differences from vLLM that matter here:

* block hashes are signed 64-bit integers;
* every ``BlockStored`` carries the raw ``cache_salt`` (vLLM carries it on the first block only);
* media are ``GPU``, ``CPU_PINNED`` (host), ``DISK`` and ``EXTERNAL`` (storage);
* the batch's rank field is ``attn_dp_rank``;
* nothing is emitted when a request matches cached KV, so reuse is not visible in events.
"""

from __future__ import annotations

from typing import Any, Union

import msgspec

from . import TIER_GPU, TIER_HOST, TIER_STORAGE, Batch, Cleared, Removed, Stored


class BlockStored(msgspec.Struct, tag=True, omit_defaults=True, gc=False):
    block_hashes: list[int]
    parent_block_hash: int | None = None
    block_size: int = 0
    medium: str | None = None
    cache_salt: str | None = None
    session_id: str | None = None
    lora_name: str | None = None


class BlockStoredWithTokens(BlockStored, tag="BlockStored"):
    token_ids: list[Any] | None = None


class BlockRemoved(msgspec.Struct, tag=True, omit_defaults=True, gc=False):
    block_hashes: list[int]
    medium: str | None = None


class AllBlocksCleared(msgspec.Struct, tag=True, omit_defaults=True, gc=False):
    pass


class KVEventBatch(msgspec.Struct, array_like=True, omit_defaults=True, gc=False):
    ts: float
    events: list[Union[BlockStored, BlockRemoved, AllBlocksCleared]]
    attn_dp_rank: int | None = None


class KVEventBatchWithTokens(msgspec.Struct, array_like=True, omit_defaults=True, gc=False):
    ts: float
    events: list[Union[BlockStoredWithTokens, BlockRemoved, AllBlocksCleared]]
    attn_dp_rank: int | None = None


def tier_of(medium: str | None) -> str:
    if medium is None or medium == "GPU":
        return TIER_GPU
    if medium == "CPU_PINNED":
        return TIER_HOST
    return TIER_STORAGE


def make_decoder(with_tokens: bool = False):
    dec = msgspec.msgpack.Decoder(KVEventBatchWithTokens if with_tokens else KVEventBatch)

    def decode(payload: bytes) -> Batch:
        b = dec.decode(payload)
        out = []
        for e in b.events:
            if isinstance(e, BlockStored):
                out.append(Stored(
                    hashes=e.block_hashes, parent=e.parent_block_hash, tier=tier_of(e.medium),
                    session=e.session_id, salt=e.cache_salt, salt_known=True, lora=e.lora_name,
                    tokens=getattr(e, "token_ids", None),
                ))
            elif isinstance(e, BlockRemoved):
                out.append(Removed(e.block_hashes, tier_of(e.medium)))
            else:
                out.append(Cleared())
        return Batch(b.ts, b.attn_dp_rank or 0, out)

    return decode
