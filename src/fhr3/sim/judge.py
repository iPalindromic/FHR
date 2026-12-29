"""One call that judges candidate settings on a trace: a router and its settings, a host-memory
policy, the pods' memory and their number.

Why it exists. The cached share alone does not judge a setting: a router setting can change how
much of the work one pod has to do (``routers``), and a rule can reuse a great deal while one
pod gets most of the work. ``judge_settings`` returns both figures an operator needs for a
candidate: the prompt tokens the pods would compute, and each pod's share of the prompt tokens.
It runs the same replay as everything else in ``fhr3.sim``, so a candidate is judged on the real
policy code.

The routers that draw at random ("prefixaware", "dynamo-kv", "random") give a different placement
with each seed. Give several seeds to see how far a figure moves between two draws.
"""

from __future__ import annotations

from dataclasses import replace
from typing import Iterable

from .engine import SimConfig, pod_shares, simulate
from .trace import Request


def judge_settings(reqs: list[Request], *, pods: int, gpu_chunks: int, host_chunks: int, policy: str = "lru",
                   router: str = "roundrobin", router_settings: dict | None = None, tokens_per_chunk: int = 16,
                   seeds: Iterable[int] = (5,), **more) -> dict:
    """Replay ``reqs`` under one candidate and return what it costs and how it loads the pods.

    ``router`` is a name from ``fhr3.sim.routers`` and ``router_settings`` its settings, by the
    names ``SimConfig`` gives them: ``prefix_min_match_chars`` and ``chars_per_token`` for
    "prefixaware"; ``prefill_load_scale``, ``overlap_credit`` and ``router_affinity`` for
    "dynamo-kv"; ``affinity_chunks`` for "prefix". ``policy`` is a name from ``fhr3.sim.policies``
    ("bound" gives the fewest tokens any policy could compute with that placement).
    ``gpu_chunks`` and ``host_chunks`` are one pod's room. ``more`` passes any other ``SimConfig``
    field (``signals``, ``engine``, the per-chunk times, ...). FHR's policies need
    ``signals="identity"`` to be told which requests belong to one conversation.

    Returns the means over ``seeds``::

        {"computed_tokens": ..., "prompt_tokens": ..., "computed_share": ...,
         "pod_prompt_shares": [busiest first], "busiest_pod_prompt_share": ...,
         "pod_computed_shares": [busiest first], "prompt_ms": ..., "runs": [one dict per seed]}

    The shares are sorted, busiest first, because a pod's index means nothing across draws.
    """
    base = SimConfig(gpu_chunks=gpu_chunks, host_chunks=host_chunks, tokens_per_chunk=tokens_per_chunk, host_policy=policy,
                     replicas=pods, routing=router, **{**(router_settings or {}), **more})
    runs = []
    for seed in seeds:
        res = simulate(reqs, replace(base, seed=seed))
        runs.append({"seed": seed, "computed_tokens": res.computed_tokens, "prompt_tokens": res.prompt_tokens,
                     "prompt_ms": res.prompt_ms,
                     "pod_prompt_shares": sorted(pod_shares(res, base.ranks), reverse=True),
                     "pod_computed_shares": sorted(pod_shares(res, base.ranks, "computed_tokens"), reverse=True)})
    if not runs:
        raise ValueError("give at least one seed")

    def mean(key: str) -> float:
        return sum(r[key] for r in runs) / len(runs)

    def mean_shares(key: str) -> list[float]:
        return [sum(r[key][p] for r in runs) / len(runs) for p in range(pods)]

    prompt = mean("prompt_tokens")
    shares = mean_shares("pod_prompt_shares")
    return {"computed_tokens": mean("computed_tokens"), "prompt_tokens": prompt,
            "computed_share": mean("computed_tokens") / prompt if prompt else 0.0,
            "pod_prompt_shares": shares, "busiest_pod_prompt_share": shares[0],
            "pod_computed_shares": mean_shares("pod_computed_shares"), "prompt_ms": mean("prompt_ms"), "runs": runs}
