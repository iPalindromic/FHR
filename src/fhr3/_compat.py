"""Make vLLM's cache-policy modules importable.

Inside a vLLM image the installed package is used. Elsewhere (tests, the replay simulator) the
vendored copies under ``fhr3/_vendor`` are used: vLLM's LRU, ARC, policy base and factory files,
unmodified, plus a small stand-in for ``vllm.v1.kv_offload.base`` (the upstream module imports
torch). The vendored commit is recorded in ``_vendor/VLLM_COMMIT``.
"""

from __future__ import annotations

import importlib
import os
import sys

_VENDOR_DIR = os.path.join(os.path.dirname(__file__), "_vendor")


def ensure_vllm() -> bool:
    """Return True if the installed vLLM is used, False if the vendored copy is."""
    try:
        importlib.import_module("vllm.v1.kv_offload.cpu.policies.base")
        return "_vendor" not in (sys.modules["vllm"].__file__ or "")
    except ImportError:
        pass
    for name in [m for m in sys.modules if m == "vllm" or m.startswith("vllm.")]:
        del sys.modules[name]
    if _VENDOR_DIR not in sys.path:
        sys.path.insert(0, _VENDOR_DIR)
    importlib.import_module("vllm.v1.kv_offload.cpu.policies.base")
    return False


def vendored_commit() -> str:
    with open(os.path.join(_VENDOR_DIR, "VLLM_COMMIT")) as f:
        return f.read().strip()
