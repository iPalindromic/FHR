"""Host-memory policies the replay can run, by name.

Why a registry. A policy to be judged should not have to be written into the pod model by hand,
and "the best any policy could do" belongs beside the real ones. Policies are looked up by name:

``lru``     vLLM's own least-recently-used order (the vendored ``LRUCachePolicy``, unmodified)
``arc``     vLLM's own ARC order (the vendored ``ARCCachePolicy``, unmodified)
``return``  FHR 3.0.1's ``ReturnAwarePolicy``: will this conversation come back
``reuse``   FHR 3.1's ``ReuseAwarePolicy``: will this chunk be loaded again, by any request
``bound``   no policy at all: the fewest prompt tokens each pod could have computed, knowing the
            future (``fhr3.analyzer.ceiling.pod_bound``). The pods are replayed under ``lru`` so
            that a router which looks at what pods hold places the requests somewhere defined;
            the result's figures are then replaced by the bound for that placement

Every policy is the real class, driven the way vLLM's host-memory manager drives it. A new one is
added with ``register_policy`` and needs no change to the pod model.
"""

from __future__ import annotations

from typing import Callable

from .._compat import ensure_vllm

ensure_vllm()

from vllm.v1.kv_offload.cpu.policies.factory import CachePolicyFactory  # noqa: E402

from ..policy.vllm_return_policy import PolicySettings, ReturnAwarePolicy  # noqa: E402
from ..policy.vllm_reuse_policy import ReuseAwarePolicy, ReuseSettings  # noqa: E402

BOUND = "bound"
# A factory takes the tier's size in chunks, the replay's configuration and its clock.
PolicyFactory = Callable[[int, object, Callable[[], float]], object]

_REGISTRY: dict[str, PolicyFactory] = {}


def register_policy(name: str, factory: PolicyFactory) -> None:
    """Make a policy selectable as ``SimConfig(host_policy=name)``."""
    if name in _REGISTRY:
        raise ValueError(f"host policy {name!r} is already registered")
    _REGISTRY[name] = factory


def policy_names() -> tuple[str, ...]:
    return tuple(_REGISTRY)


def make_policy(name: str, chunks: int, cfg, clock: Callable[[], float]):
    """A new policy object for one engine core's host memory of ``chunks`` chunks."""
    if name not in _REGISTRY:
        raise ValueError(f"host_policy must be one of {policy_names()}")
    return _REGISTRY[name](chunks, cfg, clock)


def _vllm(name: str) -> PolicyFactory:
    return lambda chunks, cfg, clock: CachePolicyFactory.get_cache_policy_cls(name)(chunks)


def _return(chunks: int, cfg, clock):
    return ReturnAwarePolicy(chunks, settings=PolicySettings(refresh_s=cfg.policy_refresh_s), clock=clock, background=False)


def _reuse(chunks: int, cfg, clock):
    # Rule 6 (a store is refused if it would evict chunks worth more) is on where host memory is the last tier and off
    # where a storage tier lies behind it, as a deployment is to be set (FHR3_POLICY_REFUSE_STORES); a configuration
    # can say otherwise, to show what the other setting costs.
    refuses = getattr(cfg, "policy_refuses_stores", None)
    if refuses is None:
        refuses = getattr(cfg, "storage_chunks", 0) <= 0
    return ReuseAwarePolicy(chunks, settings=ReuseSettings(refresh_s=cfg.policy_refresh_s, refuse_stores=refuses), clock=clock,
                            background=False)


register_policy("lru", _vllm("lru"))
register_policy("arc", _vllm("arc"))
register_policy("return", _return)
register_policy("reuse", _reuse)
register_policy(BOUND, _vllm("lru"))
