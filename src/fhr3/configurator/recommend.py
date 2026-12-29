"""Choose a configuration from the replay matrix, inside the operator's budget.

The answer is always one of the engines' own settings. Levers are pulled in order and each is
gated: a storage tier must add at least ``gate_storage`` points over the best configuration
without one, lifecycle signals at least ``gate_signals`` over the best without them, and nothing
is recommended at all unless the best row beats the current one by ``min_gain``.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from ..ids import DeploymentSpec


@dataclass
class Budget:
    max_host_bytes: int | None = None            # per replica
    max_storage_bytes: int | None = None         # per replica, or in total for a shared store
    max_storage_write_bytes_s: float | None = None
    allow_routing_change: bool = True
    allow_signals: bool = True                   # lever 3: needs session identity and, on vLLM, the plug-in
    allow_second_write: bool = False             # needs the SecondWriteTier plug-in in the vLLM image
    # vLLM's 8-bit KV cache (--kv-cache-dtype fp8) holds more chunks in the same memory (twice in host memory, about
    # 1.6 times in GPU memory) and changes the model's answers. It is a decision about answer quality, so it is
    # never taken unasked.
    allow_fp8_kv: bool = False
    # A storage tier pays only if a chunk comes back from it sooner than the GPU computes it again.
    # Both are measured on the deployment: `fhr3 tier-speed` times the tier, and the time to first
    # token against the tokens computed gives the GPU's (scripts/gpu_compute_speed.py). Without
    # the two figures no storage tier is recommended: a tier inside the size and write-rate
    # budgets can still give a chunk back slower than the GPU computes it, and requests then
    # queue behind the fetches.
    storage_fetch_ms_per_chunk: float | None = None
    gpu_compute_ms_per_chunk: float | None = None
    # A routing rule is refused if it gives one replica more than this many times its even share
    # of the requests or of the tokens to compute. Reuse bought by overloading one replica is not a gain.
    max_load_factor: float = 1.5
    # Cache-aware routing needs a router that follows what every replica holds, moment by moment
    # (from the engines' KV events). Affinity on a header, which "hinted" routing uses, any router has.
    allow_cache_aware_router: bool = True
    min_gain: float = 0.01                       # below this, leave the deployment alone
    gate_measure: float = 0.05                   # phase 0: room needed before anything is worth doing
    gate_storage: float = 0.05                   # phase 2 entry
    gate_signals: float = 0.03                   # phase 3 entry


@dataclass
class Recommendation:
    deployment: str
    action: str                                  # "stop" | "keep" | "configure" | "storage" | "signals"
    phase: int
    current_share: float
    predicted_share: float
    row: dict | None
    ceiling_share: float | None = None
    simulator_validated: bool = False
    reasons: list = field(default_factory=list)
    rejected: list = field(default_factory=list)  # (name, why) for rows the budget or the engine rules out

    def as_dict(self) -> dict:
        return dict(self.__dict__)


def _lever(row: dict) -> int:
    c = row["config"]
    if c["host_policy"] in ("return", "reuse") or c.get("session_cache"):
        return 3
    if c["storage_chunks"] > 0:
        return 2
    return 1


def _router(c: dict) -> tuple:
    """The routing rule with its own settings: two rows with the same tuple place requests alike."""
    return (c["routing"], c.get("prefix_min_match_chars", 0), c.get("prefill_load_scale", 1.0), c.get("overlap_credit", 1.0),
            c.get("overlap_credit_decay", 0.0))


def _busiest(row: dict) -> float:
    return max(row.get("busiest_request_share", 0.0), row.get("busiest_computed_share", 0.0))


def _infeasible(row: dict, spec: DeploymentSpec, budget: Budget, current: dict) -> str | None:
    c = row["config"]
    if c.get("kv_dtype") == "fp8" and not budget.allow_fp8_kv:
        return ("8-bit KV blocks change the model's answers: compare answers on your own prompts first, then allow "
                "it explicitly (--allow-fp8-kv)")
    if spec.engine == "vllm" and c["storage_chunks"] > 0 and c["admission_threshold"] >= 2:
        return "vLLM rejects an admission threshold together with a storage tier"
    if c["storage_chunks"] > 0 and c["storage_write"] == "second":
        if spec.engine == "sglang":
            return "SGLang has no fleet-wide second-use write policy"
        if not budget.allow_second_write:
            return "writing on second computation needs the SecondWriteTier plug-in (allow it explicitly)"
    if budget.max_host_bytes is not None and row["host_bytes"] > budget.max_host_bytes:
        return "host tier above the memory budget"
    if c["storage_chunks"] > 0:
        if budget.max_storage_bytes is not None and row["storage_bytes"] > budget.max_storage_bytes:
            return "storage tier above the size budget"
        if (budget.max_storage_write_bytes_s is not None
                and row["storage_write_bytes_s"] > budget.max_storage_write_bytes_s):
            return "storage write rate above the budget"
        if row is not current:                       # a tier already deployed is not judged here
            fetch, compute = budget.storage_fetch_ms_per_chunk, budget.gpu_compute_ms_per_chunk
            if fetch is None or compute is None:
                return (f"{SPEED_UNKNOWN}: measure how fast a chunk comes back from the tier and how fast the GPU "
                        "computes one (--storage-fetch-ms-per-chunk, --gpu-compute-ms-per-chunk)")
            if fetch >= compute:
                return (f"{SPEED_TOO_SLOW}: a chunk comes back from the tier in {fetch:.1f} ms and the GPU computes "
                        f"it again in {compute:.1f} ms")
    if not budget.allow_routing_change and c["routing"] != current["config"]["routing"]:
        return "routing changes are not allowed"
    if c["routing"] == "cacheaware" and not budget.allow_cache_aware_router and current["config"]["routing"] != "cacheaware":
        return "needs a router that follows what each replica holds"
    replicas = row.get("replicas", 1)
    if replicas > 1:
        busiest = _busiest(row)
        if busiest > budget.max_load_factor / replicas and _router(c) != _router(current["config"]):
            return (f"would give one of {replicas} replicas {busiest:.0%} of the work "
                    f"(even share {1 / replicas:.0%}): each application's requests open alike")
    if (c["host_policy"] in ("return", "reuse") or c.get("session_cache")) and not budget.allow_signals:
        return "lifecycle signals are not enabled for this deployment"
    return None


def _spreads_the_load(current: dict, feasible: list[dict], budget: Budget) -> dict | None:
    """Where today's router gives one replica more than the load limit: the mildest other setting of the same
    routing rule that does not, and reuses as much (within ``SAME_RESULT``). None if today's is within the limit."""
    replicas = current.get("replicas", 1)
    if replicas <= 1 or _busiest(current) <= budget.max_load_factor / replicas:
        return None
    c0 = current["config"]
    same_rule = [r for r in feasible if r is not current and _lever(r) == 1 and r["config"]["routing"] == c0["routing"]
                 and _router(r["config"]) != _router(c0)
                 and all(r["config"].get(k) == c0.get(k) for k in ("host_chunks", "gpu_chunks", "host_policy", "kv_dtype",
                                                                   "admission_threshold", "storage_chunks"))
                 and _busiest(r) <= budget.max_load_factor / replicas
                 and r["cached_share"] >= current["cached_share"] - SAME_RESULT]
    return min(same_rule, key=_cost) if same_rule else None


SPEED_UNKNOWN = "storage fetch speed not measured"
SPEED_TOO_SLOW = "storage tier slower than recomputing"


def _write_cost(spec: DeploymentSpec, choice: dict, rows: list[dict]) -> str:
    """What the chosen storage row writes, and the cheaper row beside it if there is one.

    The write rate, not the size, can be the limit of a storage tier: each chunk is a file, and
    a filesystem can run out of metadata operations. So a storage recommendation always says
    what it writes.
    """
    rate = choice["storage_write_bytes_s"]
    line = (f"that row writes {rate / 1e6:,.0f} MB/s to storage, {rate / spec.bytes_per_chunk:,.0f} chunks a second "
            "(on a file tier each chunk is a file): size the filesystem's throughput and metadata capacity for it")
    if choice["config"]["storage_write"] != "second" and spec.engine == "vllm":
        seconds = [r for r in rows if r["config"]["storage_chunks"] > 0 and r["config"]["storage_write"] == "second"
                   and r["storage_write_bytes_s"] > 0]
        if seconds:
            alt = max(seconds, key=lambda r: (r["cached_share"], -r["storage_bytes"]))
            if alt["storage_write_bytes_s"] * 2 <= rate:
                line += (f"; writing on second computation ({alt['name']}) reaches {alt['cached_share']:.1%} with "
                         f"{rate / alt['storage_write_bytes_s']:.0f} times fewer writes (--allow-second-write)")
    return line


# What a routing rule asks of the router. Affinity on a header is something every router has;
# cache-aware routing needs a router that follows what each replica holds, moment by moment.
_ROUTING_EFFORT = {"roundrobin": 0, "random": 0, "session": 1, "hinted": 1, "prefix": 2, "prefixaware": 2, "cacheaware": 3,
                   "dynamo-kv": 3}
SAME_RESULT = 0.01          # rows this close in cached share do equally well: the simulator is no finer


def _cost(row: dict) -> tuple:
    """Among rows that do equally well, prefer the cheaper and the less invasive."""
    c = row["config"]
    return (_lever(row), 1 if c.get("kv_dtype") else 0, row["storage_bytes"], row["host_bytes"], row["storage_write_bytes_s"],
            _ROUTING_EFFORT.get(c["routing"], 9),
            # a router's own setting: the mildest that does as well (the first of fhr3.sim.routers' candidates). For Dynamo a
            # credit above 1 comes after any scale: it hides a worker's queue from the router, the scale does not.
            max(c.get("overlap_credit", 1.0), 1.0), c.get("prefill_load_scale", 1.0), c.get("prefix_min_match_chars", 0), -row["cached_share"])


def recommend(spec: DeploymentSpec, rows: list[dict], budget: Budget | None = None,
              ceiling_share: float | None = None, simulator_validated: bool = False) -> Recommendation:
    budget = budget or Budget()
    current = next((r for r in rows if r["name"] == "current"), rows[0])
    cur = current["cached_share"]
    rec = Recommendation(spec.name, "keep", 1, cur, cur, None, ceiling_share, simulator_validated)
    feasible, over_budget, unfetchable = [], [], []
    for r in rows:
        why = _infeasible(r, spec, budget, current)
        if why is None:
            feasible.append(r)
        else:
            rec.rejected.append((r["name"], why))
            if "budget" in why:
                over_budget.append((r, why))
            elif why.startswith((SPEED_UNKNOWN, SPEED_TOO_SLOW)):
                unfetchable.append((r, why))
    # Phase 0 asks what there is to gain at all, whatever the budget: the best replayed row, or
    # the ceiling. The budget then decides how much of it this deployment can take.
    best_any = max((r["cached_share"] for r in rows), default=cur)
    room = max(best_any, ceiling_share or 0.0) - cur
    if room < budget.gate_measure:
        rec.action, rec.phase = "stop", 0
        rec.reasons.append(f"at most {room:.1%} of prompt tokens to gain; below the {budget.gate_measure:.0%} gate")
        return rec

    def best(lever: int) -> dict | None:
        cand = [r for r in feasible if _lever(r) == lever]
        if not cand:
            return None
        top = max(r["cached_share"] for r in cand)
        return min((r for r in cand if r["cached_share"] >= top - SAME_RESULT), key=_cost)

    b1, b2, b3 = best(1), best(2), best(3)
    choice, share = (b1, b1["cached_share"]) if b1 is not None else (current, cur)
    rec.reasons.append(f"best stock configuration: {choice['name']} at {share:.1%} (current {cur:.1%})")
    if b2 is not None:
        gain = b2["cached_share"] - share
        if gain >= budget.gate_storage:
            choice, share = b2, b2["cached_share"]
            rec.reasons.append(f"storage tier adds {gain:.1%}: {b2['name']}")
        else:
            rec.reasons.append(f"storage tier adds {gain:.1%}, below the {budget.gate_storage:.0%} gate")
    if b3 is not None:
        gain = b3["cached_share"] - share
        if gain >= budget.gate_signals:
            choice, share = b3, b3["cached_share"]
            rec.reasons.append(f"lifecycle signals add {gain:.1%}: {b3['name']}")
        elif gain > 0:
            rec.reasons.append(f"lifecycle signals add {gain:.1%}, below the {budget.gate_signals:.0%} gate")
        else:
            rec.reasons.append(f"lifecycle signals add nothing to that: the best with them is {b3['name']} "
                               f"at {b3['cached_share']:.1%}")
    if over_budget:                                  # what the budget is costing, so it can be reconsidered
        top, why = max(over_budget, key=lambda rw: rw[0]["cached_share"])
        if top["cached_share"] - share >= budget.min_gain:
            rec.reasons.append(f"outside the budget: {top['name']} would reach {top['cached_share']:.1%} ({why})")
    if unfetchable:                                  # what a storage tier would add, and why it is not offered
        top, why = max(unfetchable, key=lambda rw: rw[0]["cached_share"])
        if top["cached_share"] - share >= budget.min_gain:
            rec.reasons.append(f"not offered: {top['name']} would reach {top['cached_share']:.1%} in the replay ({why}). "
                               "The replay counts a chunk fetched from storage as free; it is not")
    if share - cur < budget.min_gain or choice is current:
        spread = _spreads_the_load(current, feasible, budget)
        if spread is not None:
            # The deployment's router overloads one replica today, and another setting of the same router does not,
            # at the same reuse. That is worth a change although no more tokens come from cache.
            rec.action, rec.phase, rec.row, rec.predicted_share = "configure", 1, spread, spread["cached_share"]
            rec.reasons.append(f"the router gives one of {current.get('replicas', 1)} replicas {_busiest(current):.0%} of the work "
                               f"today; {spread['name']} gives the busiest {_busiest(spread):.0%} and serves "
                               f"{spread['cached_share']:.1%} from cache (today {cur:.1%})")
            if not simulator_validated:
                rec.reasons.append("the simulator has not been validated against this deployment's live counters; "
                                   "verify on a canary before relying on the prediction")
            return rec
        rec.reasons.append("no change is worth making inside the budget" if over_budget
                           else "no change is worth making")
        return rec
    lever = _lever(choice)
    rec.action = {1: "configure", 2: "storage", 3: "signals"}[lever]
    rec.phase, rec.row, rec.predicted_share = lever, choice, share
    if choice["config"]["storage_chunks"] > 0:
        rec.reasons.append(_write_cost(spec, choice, rows))
        if budget.storage_fetch_ms_per_chunk is not None and budget.gpu_compute_ms_per_chunk is not None:
            rec.reasons.append(f"a chunk comes back from the tier in {budget.storage_fetch_ms_per_chunk:.1f} ms, against "
                               f"{budget.gpu_compute_ms_per_chunk:.1f} ms to compute it again; measure both again under load "
                               "on a canary, where requests queue behind fetches")
        if spec.engine == "sglang":
            rec.reasons.append("the SGLang storage model has not been checked against live SGLang; treat this as "
                               "a hypothesis and confirm it with `fhr3 compare` on two replicas")
    if not simulator_validated:
        rec.reasons.append("the simulator has not been validated against this deployment's live counters; "
                           "verify on a canary before relying on the prediction")
    return rec
