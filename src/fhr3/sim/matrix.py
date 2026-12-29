"""The replay matrix: the deployment's own traffic under alternative settings.

Rather than every combination, the matrix walks the levers in the order they are pulled:

A. host tier: admission (store everything / threshold) by host-tier size; on vLLM also its other
   order for host memory (ARC), and KV blocks in 8 bits (twice the room in the same memory);
B. routing, at the deployment's size (fleet captures only): another rule, and the settings of the
   deployment's own rule where the replay models it (the open-source vLLM router's minimum match
   length, NVIDIA Dynamo's two weights);
C. a storage tier: per replica, or shared by the fleet, at several sizes and both write policies;
D. FHR's own orders for vLLM's host memory: reuse-aware (FHR 3.1) and return-aware (FHR 3.0) with
   session identity, and with the signals the capture carries.

The engines' and routers' own settings are tried before FHR's. vLLM's ARC order can compute fewer
prompt tokens than LRU, and it is a setting, with no FHR code. A configurator that does not try it
recommends FHR's policy against the wrong baseline. The same holds for a router's own settings,
such as NVIDIA Dynamo's weights.

**Matched load.** A capture from one replica is replayed through one replica at that replica's
real sizes. Routing and a shared store can only be evaluated from a capture of the whole fleet,
replayed through the real number of replicas at their real sizes. Giving each simulated replica
a full-size cache for a share of the traffic reverses the admission result.
"""

from __future__ import annotations

from dataclasses import asdict, replace

from ..ids import DeploymentSpec
from .engine import SimConfig, simulate
from .routers import router_candidates
from .trace import Request

HOST_MULTIPLES = (0.5, 1, 2, 4)
STORAGE_MULTIPLES = (4, 16, 64)            # of one replica's host tier
# A deployment with no host tier today (SGLang without its hierarchical cache, vLLM without the
# offloading connector) has nothing to take multiples of: sizes are then multiples of the GPU
# cache, and a storage tier is tried behind the middle one, because both engines put storage
# behind a host tier.
HOST_ADD_MULTIPLES = (1, 4, 16)
# vLLM's 8-bit KV cache (--kv-cache-dtype fp8) halves the bytes of a chunk. Host memory of the same size therefore holds
# twice the chunks. GPU memory does not: with 8-bit blocks vLLM (0.34.0) switches to another attention backend that takes
# GPU memory of its own, so the engine reports less than twice the room. The replay takes 1.6 times, an estimate: the room
# an engine reports when it starts is the figure to go by.
FP8_GPU_FACTOR = 1.6
FP8_ROW = "8-bit KV blocks: 1.6 times the room in GPU memory, twice in host memory, in the same bytes"


def base_config(spec: DeploymentSpec, scope: str) -> SimConfig:
    """The deployment as it runs today."""
    if scope not in ("replica", "fleet"):
        raise ValueError("scope must be 'replica' (capture of one replica) or 'fleet' (all replicas)")
    fleet = scope == "fleet"
    routing = {"affinity": "prefix"}.get(spec.routing, spec.routing)
    vllm = spec.engine == "vllm"
    return SimConfig(
        host_policy=spec.host_policy if vllm else "lru",
        signals="identity" if vllm and spec.host_policy in ("reuse", "return") else "none",
        prefix_min_match_chars=spec.router_prefix_min_match, prefill_load_scale=spec.router_prefill_load_scale,
        overlap_credit=spec.router_overlap_credit, overlap_credit_decay=spec.router_overlap_credit_decay,
        router_host_hit_weight=spec.router_host_hit_weight, router_disk_hit_weight=spec.router_disk_hit_weight,
        gpu_chunks=spec.gpu_chunks, host_chunks=spec.host_chunks, tokens_per_chunk=spec.tokens_per_chunk,
        admission_threshold=spec.admission_threshold, max_tracker_size=spec.max_tracker_size,
        storage_chunks=spec.storage_chunks, storage_shared=spec.storage_shared and fleet,
        replicas=spec.replicas if fleet else 1, routing=routing if fleet else "roundrobin", name="current",
        engine=spec.engine, ranks=max(1, spec.data_parallel) if spec.engine == "vllm" else 1,
    )


def build_matrix(spec: DeploymentSpec, scope: str, has_sessions: bool, has_signals: bool) -> list[SimConfig]:
    cur = base_config(spec, scope)
    fleet = scope == "fleet" and cur.replicas > 1
    out = [cur]

    def add(name: str, **kw) -> None:
        cfg = replace(cur, name=name, **kw)
        if not any(_same(cfg, o) for o in out):
            out.append(cfg)

    sglang = spec.engine == "sglang"
    if cur.host_chunks > 0:
        host_sizes = [(f"host {m}x", max(1, int(cur.host_chunks * m))) for m in HOST_MULTIPLES]
        behind, storage_label = cur.host_chunks, "storage {m}x"
    else:
        host_sizes = [(f"add a host tier {m}x the GPU cache", max(1, cur.gpu_chunks * m)) for m in HOST_ADD_MULTIPLES]
        behind = max(1, cur.gpu_chunks * HOST_ADD_MULTIPLES[1])
        storage_label = f"add a host tier {HOST_ADD_MULTIPLES[1]}x the GPU cache and storage {{m}}x that"
    # A. admission by host-tier size, no storage tier
    for label, size in host_sizes:
        for thr in (0, 2):
            add(f"{label}, {'threshold' if thr else 'store all'}", host_chunks=size,
                admission_threshold=thr, storage_chunks=0, storage_shared=False)
        if sglang:
            add(f"{label}, write back", host_chunks=size, write_policy="write_back",
                admission_threshold=0, storage_chunks=0, storage_shared=False)
    if not sglang:
        # vLLM's other order for host memory, at today's size: a setting, no FHR code.
        if cur.host_chunks > 0 and cur.host_policy != "arc":
            add("host memory ordered by ARC (vLLM's own)", host_policy="arc", signals="none", admission_threshold=0,
                storage_chunks=0, storage_shared=False)
        # KV blocks in 8 bits instead of 16: the same GPU and host memory hold more chunks (FP8_GPU_FACTOR above). It
        # changes the model's answers, so the recommendation takes this row only when told to (Budget.allow_fp8_kv).
        if cur.kv_dtype != "fp8":
            add(FP8_ROW, kv_dtype="fp8", gpu_chunks=int(cur.gpu_chunks * FP8_GPU_FACTOR), host_chunks=cur.host_chunks * 2,
                storage_chunks=0, storage_shared=False)
    # B. routing
    if fleet:
        for routing in ("roundrobin", "hinted", "prefix", "cacheaware"):
            for thr in (0, 2):
                add(f"routing {routing}, {'threshold' if thr else 'store all'}", routing=routing,
                    admission_threshold=thr, storage_chunks=0, storage_shared=False)
        # ... and the settings of the deployment's own router, where the replay models its rule
        for label, settings in router_candidates(cur.routing):
            add(f"router: {label}", storage_chunks=0, storage_shared=False, **settings)
    # C. storage tier (a threshold and a storage tier do not combine)
    for m in STORAGE_MULTIPLES:
        size = max(1, int(behind * m))
        label = storage_label.format(m=m)
        for write in (("all",) if sglang else ("all", "second")):
            add(f"{label} per replica, write {write}", host_chunks=behind, storage_chunks=size, storage_shared=False,
                storage_write=write, admission_threshold=0)
            if fleet:
                add(f"{label} shared, write {write}", host_chunks=behind, storage_chunks=size * cur.replicas,
                    storage_shared=True, storage_write=write, admission_threshold=0)
    # D. lifecycle signals
    if has_sessions and sglang:                      # SGLang: its own session cache does the holding
        if has_signals:
            for routing in (("hinted", "prefix", "session") if fleet else (cur.routing,)):
                add(f"session cache, captured signals, routing {routing}", session_cache=True, signals="full",
                    routing=routing, admission_threshold=0, storage_chunks=0, storage_shared=False)
    elif has_sessions:
        routings = ("hinted", "prefix", "session") if fleet else (cur.routing,)
        if cur.routing not in routings:
            routings = (cur.routing, *routings)      # FHR's policy behind the deployment's own router first
        for routing in routings:
            if cur.host_chunks > 0:
                add(f"reuse-aware (FHR 3.1), session identity, routing {routing}", host_policy="reuse", signals="identity",
                    routing=routing, admission_threshold=0, storage_chunks=0, storage_shared=False)
            add(f"return-aware, session identity, routing {routing}", host_policy="return", signals="identity",
                routing=routing, admission_threshold=0, storage_chunks=0, storage_shared=False)
            if has_signals:
                add(f"return-aware, captured signals, routing {routing}", host_policy="return", signals="full",
                    routing=routing, admission_threshold=0, storage_chunks=0, storage_shared=False)
    return out


def _same(a: SimConfig, b: SimConfig) -> bool:
    da, db = asdict(a), asdict(b)
    da.pop("name"); db.pop("name")
    return da == db


def _load(r, cfg: SimConfig) -> dict:
    """How unevenly a configuration spreads the work over the replicas.

    A routing rule can reuse a great deal and still be unusable: one that sends each application
    to one replica reuses much and can give one replica most of the work. The busiest replica's
    share of the requests and of the tokens to compute are what an operator needs beside the
    reuse. A replica of several engine cores counts as one.
    """
    if cfg.replicas <= 1 or not r.per_replica:
        return {"busiest_request_share": 1.0, "busiest_computed_share": 1.0, "replicas": 1}
    per = [r.per_replica[p * cfg.ranks:(p + 1) * cfg.ranks] for p in range(cfg.replicas)]
    requests = [sum(x.requests for x in pod) for pod in per]
    computed = [sum(x.computed_tokens for x in pod) for pod in per]
    return {"busiest_request_share": max(requests) / max(1, sum(requests)),
            "busiest_computed_share": max(computed) / max(1, sum(computed)), "replicas": cfg.replicas}


def run_matrix(reqs: list[Request], configs: list[SimConfig], spec: DeploymentSpec | None = None) -> list[dict]:
    """Replay every configuration. Rows carry the settings, the result and the cost figures."""
    duration = max(1e-9, reqs[-1].ts - reqs[0].ts) if len(reqs) > 1 else 1.0
    bpc = spec.bytes_per_chunk if spec is not None else 0
    rows = []
    for cfg in configs:
        r = simulate(reqs, cfg)
        pt = r.prompt_tokens or 1
        row_bpc = bpc // 2 if cfg.kv_dtype == "fp8" else bpc         # an 8-bit chunk is half the bytes
        rows.append({
            "name": cfg.name,
            "config": asdict(cfg),
            "cached_share": r.cached_share,
            "gpu_share": r.gpu_hit_tokens / pt,
            "host_share": r.host_hit_tokens / pt,
            "storage_share": r.storage_hit_tokens / pt,
            "recomputed_share": r.recomputed_tokens / pt,
            "storage_write_share": r.storage_writes * cfg.tokens_per_chunk / pt,
            "host_bytes": cfg.host_chunks * row_bpc,
            "storage_bytes": cfg.storage_chunks * bpc,
            "storage_write_bytes_s": r.storage_writes * bpc / duration,
            "stores_skipped": r.stores_skipped,
            **_load(r, cfg),
        })
    return rows
