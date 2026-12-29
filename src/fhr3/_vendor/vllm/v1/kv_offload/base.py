# SPDX-License-Identifier: Apache-2.0
# Stand-in for vllm/v1/kv_offload/base.py, used only when vLLM is not installed
# (tests and the offline replay simulator). It reproduces the parts of the
# upstream module that the vendored cache policies import: OffloadKey, the key
# helpers and ReqContext's state and position methods. The upstream module
# imports torch, so it is not vendored as is.
from dataclasses import dataclass, field
from typing import Any, NewType, TypeVar

OffloadKey = NewType("OffloadKey", bytes)

_T = TypeVar("_T")


def make_offload_key(block_hash: bytes, group_idx: int) -> OffloadKey:
    return OffloadKey(block_hash + group_idx.to_bytes(4, "big", signed=False))


def get_offload_block_hash(key: OffloadKey) -> bytes:
    return key[:-4]


def get_offload_group_idx(key: OffloadKey) -> int:
    return int.from_bytes(key[-4:], "big", signed=False)


@dataclass(slots=True)
class ReqContext:
    req_id: str
    kv_transfer_params: dict[str, Any] | None = None
    kv_hints: Any = None
    _state: dict[type, Any] = field(default_factory=dict, repr=False, init=False)
    _offload_key_positions: dict[OffloadKey, int] = field(
        default_factory=dict, repr=False, init=False
    )

    def set_state(self, val: Any) -> None:
        self._state[type(val)] = val

    def get_state(self, cls: type[_T]) -> _T | None:
        return self._state.get(cls)

    def set_offload_key_position(self, key: OffloadKey, end_token: int) -> None:
        self._offload_key_positions[key] = end_token

    def get_offload_key_position(self, key: OffloadKey) -> int | None:
        return self._offload_key_positions.get(key)
