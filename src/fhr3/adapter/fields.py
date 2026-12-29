"""The request fields the adapter reads and writes, shared by both of its forms.

These are the only parts of a request body the adapter looks at. Standard library only,
because the client library imports it.
"""

from __future__ import annotations

from typing import Any

from fhr3 import signals

# "dynamo": the adapter stands in front of an NVIDIA Dynamo frontend (what SageMaker HyperPod deploys for
# disaggregated prefill and decode), whatever engine the workers behind it run. Dynamo refuses request
# fields it does not know, so for it the request body is left as it came and the session goes in a header.
ENGINES: tuple[str, ...] = ("vllm", "sglang", "dynamo")

SESSION_KEY = "session_id"              # accepted by both engines
KV_PARAMS_KEY = "kv_transfer_params"    # vLLM: free-form, handed to the offload tier
OFFLOAD_CAP_KEY = "max_offload_tokens"  # vLLM: inside kv_transfer_params; 0 disables offload
LOAD_CAP_KEY = "max_load_tokens"        # vLLM: inside kv_transfer_params; 0 loads nothing from the offload tier
# Hints for the engine that an untrusted client may not send. The adapter sets none of them, with one exception an
# operator switches on: SGLang's request priority, from which SGLang's "priority" eviction order keeps KV blocks.
ENGINE_HINT_KEYS: tuple[str, ...] = ("kv_hints", "priority")
PRIORITY_KEY = "priority"


def valid_session_id(value: Any) -> bool:
    """True if ``value`` can identify a session: the bound every reader of a signal applies."""
    return isinstance(value, str) and 0 < len(value) <= signals.MAX_SESSION_LEN


def is_token_count(value: Any) -> bool:
    """True for a non-negative integer (JSON ``true`` is not a count)."""
    return isinstance(value, int) and not isinstance(value, bool) and value >= 0
