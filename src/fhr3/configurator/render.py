"""Turn a recommended configuration into the settings each engine and router takes.

Every key written here was checked against the engines' sources (vLLM ``main`` at ``607ebf6``,
SGLang ``main`` at ``69de3ef``) and against the releases vLLM v0.34.0 and SGLang v0.5.23.
SGLang's ``--hicache-size`` is given in gigabytes.
"""

from __future__ import annotations

import json
import math

from ..ids import DeploymentSpec

EVENTS = {"publisher": "zmq", "endpoint": "tcp://127.0.0.1:5557", "replay_endpoint": "tcp://127.0.0.1:5657"}
SHM_HEADROOM = 1 << 30      # /dev/shm beyond the CPU tier, for vLLM's own shared memory
# FHR's own orders for vLLM's host memory: name in a configuration -> (class, module vLLM loads it from).
# "reuse" is FHR 3.1's (how likely is a KV block to be needed again, by any request); "return" is FHR 3.0's
# (will the conversation come back).
FHR_POLICIES = {"reuse": ("ReuseAwarePolicy", "fhr3.policy.vllm_reuse_policy"),
                "return": ("ReturnAwarePolicy", "fhr3.policy.vllm_return_policy")}
ROUTER_NAMES = {            # FHR name -> (generic description, SageMaker HyperPod strategy)
    "roundrobin": ("round-robin", "roundrobin"),
    "prefix": ("prefix affinity", "prefixaware"),
    "hinted": ("session affinity on the header x-fhr-route, which FHR's adapter sets", "session"),
    "session": ("session affinity", "session"),
    "cacheaware": ("cache-aware", "kvaware"),
    "random": ("random", "roundrobin"),
    "prefixaware": ("the open-source vLLM router's prefix-aware rule", "prefixaware"),
    "dynamo-kv": ("NVIDIA Dynamo's KV-aware router", "kvaware"),
}
SGLANG_EVICTION = ("lru", "lfu", "slru", "priority", "tlru")      # --radix-eviction-policy in SGLang v0.5.23


def vllm_settings(spec: DeploymentSpec, cfg: dict, storage_root: str = "/mnt/fhr3-kv", storage_index: bool = False,
                  storage_guard_ms: float | None = None, admission_window: int = 0) -> dict:
    """vLLM's settings for one configuration.

    ``storage_index`` and ``storage_guard_ms`` concern a storage tier only (FHR 3.1, fhr3.storemgr.index and
    .guard). With the index, a pod knows from memory what the store holds, so a lookup never touches the file
    system (on a shared file system a lookup can take longer than computing the chunk again). With the guard,
    the tier answers "not here" while fetching a chunk takes longer than ``storage_guard_ms``, the time the GPU
    needs to compute one, and tries again now and then.
    """
    fp8 = cfg.get("kv_dtype") == "fp8"
    bpc = spec.bytes_per_chunk // 2 if fp8 else spec.bytes_per_chunk
    # By default vLLM writes only the prompt to host memory (offload_prompt_only), so the answer
    # it generates is computed again when the conversation's next turn sends it back. The replay
    # assumes every computed chunk is offered to the host tier, so the settings it stands behind
    # must say so.
    # Host-memory events: without them the collector sees a chunk leave the GPU and come back, and
    # cannot tell a load from host memory from a recomputation.
    extra: dict = {"cpu_bytes_to_use": cfg["host_chunks"] * bpc, "offload_prompt_only": False,
                   "self_describing_kv_events": True}
    if spec.blocks_per_chunk > 1:
        # vLLM 0.34.0 reads this key in build_offloading_config (kv_connector/v1/offloading/config.py); its default
        # is 1, and it may not be given together with "block_size". Without it the engine offloads single GPU
        # blocks while the deployment description, and with it every size FHR prints, assumes larger chunks.
        extra["blocks_per_chunk"] = spec.blocks_per_chunk
    cores = max(1, spec.data_parallel)
    shm = cfg["host_chunks"] * bpc * cores + SHM_HEADROOM
    if cfg["host_policy"] in FHR_POLICIES:
        extra["eviction_policy"], extra["cache_policy_module_path"] = FHR_POLICIES[cfg["host_policy"]]
    else:
        extra["eviction_policy"] = cfg["host_policy"]
    # vLLM keeps the CPU tier in /dev/shm, and a pod whose /dev/shm is smaller than the tier does
    # not start ("OSError: Bad address", or vLLM's own free-space check).
    notes = [f"vLLM keeps the CPU tier in /dev/shm, once per engine core (data-parallel rank): mount a memory-backed "
             f"volume there of at least {shm} bytes" + (f" for this replica's {cores} cores" if cores > 1 else "")
             + ", and count it in the pod's memory limit.",
             'vLLM also writes the answers it generates to host memory ("offload_prompt_only": false; its default '
             "writes prompts only). Leave that on where a later request sends earlier answers back, as chat and "
             "agent turns do. Where the chat template drops them (reasoning text removed from earlier turns), the "
             "writes are wasted: `fhr3 report` shows no tokens under \"never written below the GPU\" either way, "
             "and the setting can be removed."]
    if cfg["storage_chunks"] > 0:
        notes.append("With a storage tier, vLLM 0.34.0 leaves the CPU tier's file (/dev/shm/vllm_offload_<id>.mmap) behind when "
                     "the engine stops or fails to start. If the pod restarts the engine, each restart takes the tier's size "
                     "again and the engine cannot start once /dev/shm is full: remove vllm_offload_*.mmap before the engine "
                     "starts (deploy/k8s/vllm-worker.yaml does, with a postStart hook).")
        extra["spec_name"] = "TieringOffloadingSpec"
        extra["secondary_tiers"] = [{"type": "fs", "root_dir": storage_root, "enable_kv_events": True,
                                     "locality": "REMOTE" if cfg["storage_shared"] else "LOCAL"}]
        notes.append("vLLM's file tier has no size limit: run `fhr3 store-manager` on " + storage_root
                     + f" with a budget of {cfg['storage_chunks'] * bpc} bytes.")
        if cfg["storage_shared"]:
            notes.append("Mount the same volume at " + storage_root + " on every replica.")
        second = cfg["storage_write"] == "second"
        if second or storage_index or storage_guard_ms is not None:
            entry = {"type": "SecondWriteTier", "module_path": "fhr3.policy.vllm_second_write_tier",
                     "inner": extra["secondary_tiers"][0]}
            if not second:
                entry["write"] = "all"
            if storage_index:
                entry["index"] = True
                entry["index_max_chunks"] = max(1000, int(1.2 * cfg["storage_chunks"]))
            if storage_guard_ms is not None:
                entry["gpu_compute_ms_per_chunk"] = storage_guard_ms
            extra["secondary_tiers"][0] = entry
            notes.append("This storage tier uses the FHR plug-in: build the image from deploy/Dockerfile.vllm, set "
                         "FHR3_DEPLOYMENT_FILE on the vLLM container, and run tests/test_second_write_live.py in the image first. "
                         "Its counters are written to FHR3_TIER_STATS_PATH (default /run/fhr3/tier_stats.json).")
        if second:
            notes.append("Writing on second computation needs the collector's filter: set FHR3_SEEN_FILTER_BITS and "
                         "FHR3_SEEN_FILTER_PATH on the collector and add a filter_key to the keys secret.")
        if storage_index:
            notes.append("The index must be on in every replica that writes to the store: a replica with the index answers "
                         "\"not here\" for anything written without it. A new or restarted replica reads the store's manifest "
                         "once and can then use what the others wrote. Set index_ttl_s in the tier's entry a little below the "
                         "store manager's time-to-live, so that a chunk the manager deleted is not asked for.")
        if storage_guard_ms is not None:
            notes.append(f"The tier stops fetching while a chunk takes longer than {storage_guard_ms:g} ms to come back "
                         "(the GPU computes it again in that time) and tries one request every 30 s.")
        if spec.blocks_per_chunk == 1:
            notes.append("Each stored object is one chunk of " + str(spec.tokens_per_chunk) + " tokens, so a long prompt is many "
                         "small files. vLLM can offload chunks of several GPU blocks (256 tokens is what its own tests use). To "
                         "use that, state it in the deployment description (blocks_per_chunk, for example "
                         + str(max(2, 256 // max(1, spec.tokens_per_chunk))) + ") and print the settings again: FHR then writes "
                         "the engine's \"blocks_per_chunk\" setting and its hashes, sizes and time per chunk agree with it.")
    elif cfg["admission_threshold"] >= 2:
        extra["store_threshold"] = cfg["admission_threshold"]
        extra["max_tracker_size"] = cfg["max_tracker_size"]
    if cfg["host_policy"] == "return":
        notes.append("Requests must carry session identity: deploy the signal adapter or the client library.")
    elif cfg["host_policy"] == "reuse":
        notes.append("FHR's reuse-aware policy (FHR 3.1) needs FHR's code in the vLLM image (deploy/Dockerfile.vllm). "
                     "It learns per application how often KV blocks are needed again: put FHR's adapter in front, which "
                     "labels each request with its application and conversation. Without the adapter the policy still "
                     "runs, with every request as its own conversation and no application label.")
        if cfg["storage_chunks"] > 0:
            notes.append("With a storage tier behind host memory, set FHR3_POLICY_REFUSE_STORES=0 on the vLLM container. As "
                         "shipped the policy refuses a store that would evict KV blocks worth more; vLLM brings a block back "
                         "from the storage tier through host memory by the same call, and a refusal there makes the pod "
                         "compute a block it holds on disk.")
    transfer = {"kv_connector": "OffloadingConnector", "kv_role": "kv_both", "kv_connector_extra_config": extra}
    events = dict(EVENTS, enable_kv_cache_events=True)
    more: list = []
    if fp8:
        more += ["--kv-cache-dtype", "fp8"]
        notes.append("KV blocks in 8 bits (--kv-cache-dtype fp8): host memory of the same size holds twice the tokens (the "
                     "host-memory size above is in 8-bit blocks) and GPU memory about 1.6 times. The model's answers change, "
                     "more so for a model that was not calibrated for it: compare answers on your own prompts before and "
                     "after. Every replica must run with it, since 8-bit and 16-bit blocks cannot be shared, and a shared "
                     "store must be emptied first. The figure for GPU memory is an estimate (with 8-bit blocks vLLM uses "
                     "another attention backend, which takes GPU memory of its own): read the room the engine reports "
                     "when it starts on one pod before relying on it.")
    if admission_window > 0:
        more += ["--cache-aware-admission-window", str(admission_window)]
        notes.append(f"Among the first {admission_window} waiting requests, vLLM admits those whose beginning is already in "
                     "GPU memory before those that would have to compute theirs (--cache-aware-admission-window, vLLM "
                     "0.34.0; it needs the default first-come-first-served scheduling and applies once the KV cache is "
                     "half used). This changes the order inside a pod, not what is kept: the replay does not model waiting, "
                     "so FHR predicts nothing for it. Judge it with `fhr3 compare` on two replicas.")
    # Settings that vLLM does not take as arguments: FHR's policy reads them from the engine container's environment.
    env: dict = {}
    if cfg["host_policy"] == "reuse" and cfg["storage_chunks"] > 0:
        env["FHR3_POLICY_REFUSE_STORES"] = "0"
    return {
        "engine": "vllm",
        "env": env,
        "args": ["--kv-transfer-config", json.dumps(transfer, separators=(",", ":")),
                 "--kv-events-config", json.dumps(events, separators=(",", ":")), *more],
        "kv_transfer_config": transfer, "kv_events_config": events, "notes": notes, "shm_bytes": shm,
    }


def sglang_settings(spec: DeploymentSpec, cfg: dict, storage_root: str = "/mnt/fhr3-kv", eviction: str = "lru") -> dict:
    if eviction not in SGLANG_EVICTION:
        raise ValueError(f"SGLang's eviction order must be one of {SGLANG_EVICTION}")
    # SGLang sizes the host tier either as a ratio of its device pool or in whole gigabytes.
    # The ratio gives exactly the size that was simulated (a 3.67 GB tier would otherwise become
    # 4 GB).
    if spec.gpu_chunks > 0:
        size = ["--hicache-ratio", f"{cfg['host_chunks'] / spec.gpu_chunks:.4f}"]
    else:
        size = ["--hicache-size", str(max(1, math.ceil(cfg["host_chunks"] * spec.bytes_per_chunk / 2 ** 30)))]
    args = ["--enable-hierarchical-cache", *size,
            "--hicache-write-policy", cfg.get("write_policy") or (
                "write_through_selective" if cfg["admission_threshold"] >= 2 else "write_through"),
            "--radix-eviction-policy", eviction, "--enable-cache-report", "--enable-metrics",
            "--kv-events-config", json.dumps(EVENTS, separators=(",", ":"))]
    notes = []
    if eviction == "priority":
        notes.append("SGLang evicts the KV blocks of requests with the lowest priority first, and among equals the least "
                     "recently used. FHR's adapter can set each request's priority from how often requests of its kind "
                     "are followed by another of the same conversation (adapter settings learn_returns and "
                     "sglang_priority); a priority the client sends is kept. Without the adapter every request has "
                     "priority 0 and the order is least recently used.")
    elif eviction != "lru":
        notes.append(f"SGLang's own eviction order \"{eviction}\" (--radix-eviction-policy). The replay models SGLang's "
                     "least-recently-used order only, so its figures do not show what this order changes: judge it "
                     "with `fhr3 compare` on two replicas.")
    if cfg["storage_chunks"] > 0:
        # SGLang's file backend limits its own size: each replica evicts, least recently used first,
        # the files it wrote or found at start. A shared store therefore gets an equal part per replica.
        total = cfg["storage_chunks"] * spec.bytes_per_chunk
        shared = cfg["storage_shared"] and cfg["replicas"] > 1
        cap = total // cfg["replicas"] if shared else total
        args += ["--hicache-storage-backend", "file", "--hicache-storage-backend-extra-config",
                 json.dumps({"file_storage_path": storage_root, "max_size": cap}, separators=(",", ":"))]
        notes.append(f"SGLang's file backend keeps {storage_root} under max_size itself"
                     + (f" ({cap} bytes on each of {cfg['replicas']} replicas, {total} in all)" if shared else "")
                     + ". Run `fhr3 store-manager` on it only for an age limit or a tenant purge.")
        if cfg["storage_shared"]:
            notes.append("Mount the same volume at " + storage_root + " on every replica. SGLang v0.5.23 names each "
                         "stored page by model and tensor-parallel rank, so replicas share pages only if they have "
                         "the same model and the same parallel layout; that release has no "
                         "--hicache-storage-key-scheme option.")
    if cfg.get("session_cache") or cfg["host_policy"] == "return":
        args += ["--enable-session-radix-cache"]
        notes.append("Lifecycle signals on SGLang use its session cache: the signal adapter sets session_id and "
                     "calls /close_session. Ranking live sessions by expected return is not available.")
    return {"engine": "sglang", "args": args, "notes": notes}


def render(spec: DeploymentSpec, cfg: dict, storage_root: str = "/mnt/fhr3-kv", storage_index: bool = False,
           storage_guard_ms: float | None = None, admission_window: int = 0, sglang_eviction: str = "lru") -> dict:
    """Settings for the engine and the router, for one row's ``config``."""
    eng = (vllm_settings(spec, cfg, storage_root, storage_index, storage_guard_ms, admission_window) if spec.engine == "vllm"
           else sglang_settings(spec, cfg, storage_root, sglang_eviction))
    generic, hyperpod = ROUTER_NAMES[cfg["routing"]]
    eng["router"] = {"strategy": generic, "hyperpod_strategy": hyperpod} if cfg["replicas"] > 1 else None
    if cfg["replicas"] > 1 and cfg["routing"] == "prefixaware":
        n = int(cfg.get("prefix_min_match_chars", 0))
        eng["router"].update(vllm_router_args=["--routing-logic", "prefixaware", "--prefix-min-match-length", str(n)])
        eng["notes"].append(
            f"Router: prefix-aware with a minimum match of {n:,} characters (--prefix-min-match-length). With a shorter "
            "match, requests that share only their opening instructions all follow the first of them to one replica; "
            "with a longer one, requests that share less than that are placed by load alone. The value was chosen by "
            "replaying this deployment's requests; `fhr3 router-advice` repeats that on the adapter's record of them.")
    if cfg["replicas"] > 1 and cfg["routing"] == "dynamo-kv":
        scale, credit, decay = cfg.get("prefill_load_scale", 1.0), cfg.get("overlap_credit", 1.0), cfg.get("overlap_credit_decay", 0.0)
        args = ["--router-prefill-load-scale", f"{scale:g}", "--router-kv-overlap-score-credit", f"{credit:g}"]
        if decay > 0:
            args += ["--router-kv-overlap-score-credit-decay", f"{decay:g}"]
        eng["router"].update(dynamo_frontend_args=args)
        eng["notes"].append(
            f"Router: NVIDIA Dynamo's KV-aware router with {' '.join(args)} on the frontend (SageMaker HyperPod: "
            "dynamoSpec.frontend.args). As shipped (1 and 1) the router puts load first and spreads requests that begin alike "
            "over all workers; with the prefill load scale raised, a worker that already holds a request's beginning is "
            "preferred while the router still counts what is queued there. Set these before adding FHR's routing key in "
            "front of Dynamo: the router's own settings can do as well without it.")
        if credit > 1:
            eng["notes"].append(
                f"The overlap credit is above 1 ({credit:g}). That reuses more, and it hides a worker's queue from the router "
                "once the worker holds most of a request's beginning: requests that begin alike then queue on that worker "
                "while others are idle, and the slowest requests wait longer. Use it "
                "only where GPU work matters more than waiting and no single family of long requests that begin alike is "
                "more than one worker's even share of the traffic; keep --router-kv-overlap-score-credit-decay on with it. "
                "The replay counts tokens and load, not waiting: watch the time to first token on the deployment.")
    if cfg["replicas"] > 1 and cfg["routing"] == "hinted":
        eng["router"].update(session_key="x-fhr-route", vllm_router_args=["--routing-logic", "session", "--session-key", "x-fhr-route"])
        eng["notes"].append(
            "Routing: put FHR's adapter in front of the router. It adds the header x-fhr-route to every request, naming "
            "the first text that tells the application's requests apart (the document, the file, the first message). "
            "Set the router to session affinity on that header. Do not use prefix-aware routing here: requests of one "
            "application open with the same instructions, and it would send each application to one replica.")
    eng["sizes"] = {"host_bytes": cfg["host_chunks"] * spec.bytes_per_chunk,
                    "storage_bytes": cfg["storage_chunks"] * spec.bytes_per_chunk,
                    "storage_shared": cfg["storage_shared"]}
    return eng
