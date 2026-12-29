"""vLLM KV cache events (``vllm/distributed/kv_events.py``)."""

from __future__ import annotations

from typing import Any, Union

import msgspec

from . import TIER_GPU, TIER_HOST, TIER_STORAGE, Batch, BlockHash, Cleared, Removed, Stored


class BlockStored(msgspec.Struct, tag=True, omit_defaults=True, gc=False):
    block_hashes: list[BlockHash]
    parent_block_hash: BlockHash | None = None
    block_size: int = 0
    medium: str | None = None
    lora_name: str | None = None
    extra_keys: list[Any] | None = None
    group_idx: int | None = None
    session_id: str | None = None


class BlockStoredWithTokens(BlockStored, tag="BlockStored"):
    token_ids: list[Any] | None = None


class BlockRemoved(msgspec.Struct, tag=True, omit_defaults=True, gc=False):
    block_hashes: list[BlockHash]
    medium: str | None = None
    group_idx: int | None = None


class AllBlocksCleared(msgspec.Struct, tag=True, omit_defaults=True, gc=False):
    pass


class KVEventBatch(msgspec.Struct, array_like=True, omit_defaults=True, gc=False):
    ts: float
    events: list[Union[BlockStored, BlockRemoved, AllBlocksCleared]]
    data_parallel_rank: int | None = None


class KVEventBatchWithTokens(msgspec.Struct, array_like=True, omit_defaults=True, gc=False):
    ts: float
    events: list[Union[BlockStoredWithTokens, BlockRemoved, AllBlocksCleared]]
    data_parallel_rank: int | None = None


def tier_of(medium: str | None) -> str:
    # Older vLLM versions publish no medium; those events come from the GPU pool. The file
    # and object-store tiers publish the coarse medium "STORAGE".
    if medium is None or medium == "GPU":
        return TIER_GPU
    if medium == "CPU":
        return TIER_HOST
    return TIER_STORAGE


def extract_salt(first_block_extra: Any, lora_name: str | None) -> str | None:
    """Return the cache salt from the first block's event extra keys.

    vLLM publishes each block's keys untagged, in this order: the LoRA name (a string, when
    ``lora_name`` is set), multimodal ``(identifier, offset)`` pairs (arrays), the cache salt
    (a string, first block only) and prompt-embedding digests (bytes).
    """
    if not first_block_extra:
        return None
    items = list(first_block_extra)
    if lora_name is not None and items and items[0] == lora_name:
        items = items[1:]
    for item in items:
        if isinstance(item, str):
            return item
    return None


def make_decoder(with_tokens: bool = False):
    dec = msgspec.msgpack.Decoder(KVEventBatchWithTokens if with_tokens else KVEventBatch)

    def decode(payload: bytes) -> Batch:
        b = dec.decode(payload)
        out = []
        for e in b.events:
            if isinstance(e, BlockStored):
                first = e.parent_block_hash is None
                salt = extract_salt(e.extra_keys[0] if e.extra_keys else None, e.lora_name) if first else None
                out.append(Stored(
                    hashes=e.block_hashes, parent=e.parent_block_hash, tier=tier_of(e.medium),
                    session=e.session_id, salt=salt, salt_known=first, lora=e.lora_name,
                    group=e.group_idx or 0, tokens=getattr(e, "token_ids", None),
                ))
            elif isinstance(e, BlockRemoved):
                out.append(Removed(e.block_hashes, tier_of(e.medium), e.group_idx or 0))
            else:
                out.append(Cleared())
        return Batch(b.ts, b.data_parallel_rank or 0, out)

    return decode
