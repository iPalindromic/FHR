"""Reports for the platform team and for application teams. Counts and prefix IDs only.

``left_to_gain`` says how much of what the pods computed a cache could have avoided, and why it
did not. The other sections cannot: they count a KV block for an application only while one
conversation uses it, judge "computed for the first time" on each pod by itself, and know one
cause ("never stored"). Per application ``left_to_gain`` gives:

* ``tokens``: the tokens in every KV block the application's requests used.
* ``computed``: the part the pods computed, split into ``new_text`` (first on its pod, and not
  computed anywhere in the fleet before: prompt text nobody had sent and answers the model
  generated, which no cache can avoid) and ``avoidable`` (computed before, on this pod or
  another). Lower ``avoidable`` is better.
* ``avoidable_by_cause``: where each avoidable token went (``CAUSES`` below), and
  ``recomputed_by_idle_time``: how long its block had been unused when it was needed again. Set
  beside a tier's fill time (``replicas``), the idle times say what a tier twice the size would
  have kept, without a replay.

What these figures are not. A KV block holds prompt tokens or the tokens of an answer the model
generated, and the engines' events do not say which, so ``computed`` and ``new_text`` include the
generated tokens. A request that stores no block at all is not seen, so ``tokens`` is a lower
bound. ``routed_elsewhere`` is a lower bound too, and needs the fleet's filter (see
``collector.service``).

``reconciliation`` sets the report's computed total beside what the pods counted themselves, and
says so when the two differ by more than 2%.
"""

from __future__ import annotations

from ..collector.classify import (ELSEWHERE, GPU_EVICTED, HOST_EVICTED, LOST_CAUSES, NEVER_STORED, REFUSED, RESET,
                                  STORAGE_EVICTED)
from ..collector.lineage import CLASSES, G_ELSEWHERE, G_LOST, G_UNCLASSED, G_UNTESTED, KINDS, N_IDLE
from .profiles import app_sessions, applications, build_profile
from .state import (POD_ATTRIBUTED, POD_ATTRIBUTED_ENGINE, POD_ENGINE_CACHED, POD_ENGINE_GENERATED, POD_ENGINE_PROMPT,
                    POD_ENGINE_REQUESTS, POD_EVENTS, POD_UNATTRIBUTED, AnalyzerConfig, Deployment, gain_computed)


#: A replica not heard from for this long is gone (a pod that was replaced): it is left out of
#: reports, and it does not make a deployment look like a fleet.
REPLICA_SILENT_S = 1800.0


def active_replicas(d: Deployment, now: float) -> list[str]:
    return [name for name, r in d.replicas.items() if now - r.last_ts <= REPLICA_SILENT_S]


def fill_times(d: Deployment, now: float) -> dict:
    """Per replica: how long each tier takes to replace all of its contents, in seconds."""
    out = {}
    for name in active_replicas(d, now):
        r = d.replicas[name]
        secs, computed, host, storage = r.c.at(now, 600.0)
        if secs <= 0:
            continue
        host_ps, storage_ps, computed_ps = host / secs, storage / secs, computed / secs
        out[name] = {
            "engine": r.engine,
            "computed_chunks_per_s": round(computed / secs, 3),
            # Everything the engine computes passes through the GPU cache: this is how long a chunk
            # that is never used again stays there. The only turnover a deployment without a host tier has.
            "gpu_fill_s": round(d.spec.gpu_chunks / computed_ps, 1) if computed_ps > 0 and d.spec.gpu_chunks else None,
            "host_fill_s": round(d.spec.host_chunks / host_ps, 1) if host_ps > 0 and d.spec.host_chunks else None,
            "storage_fill_s": round(d.spec.storage_chunks / storage_ps, 1) if storage_ps > 0 and d.spec.storage_chunks else None,
            "events_dropped": r.dropped,
            "engine_restarts": r.restarts,
        }
        if r.policy:
            out[name]["policy"] = dict(r.policy)      # engine-side cache policy counters, summed
    return out


def piece_rows(d: Deployment, cfg: AnalyzerConfig, now: float, tenant: str | None, limit: int) -> list[dict]:
    """The repeated pieces of prompt text that cost the most, by keyed fingerprint.

    A team finds which of its own text a fingerprint stands for with ``fhr3 prefix-id --pieces``.
    """
    rows = []
    for (t, fp), st in d.pieces.items():
        if tenant is not None and t != tenant:
            continue
        times = st.c.at(now, cfg.half_life_s)[0]
        if times >= 1.0:
            rows.append({"tenant": t, "fingerprint": fp.hex(), "tokens": st.tokens, "times_computed": round(times, 1),
                         "tokens_computed": round(times * st.tokens)})
    rows.sort(key=lambda r: -r["tokens_computed"])
    return rows[:limit]


def shape_rows(d: Deployment, cfg: AnalyzerConfig, now: float, tenant: str | None) -> list[dict]:
    rows = []
    for (t, root), st in d.shape.items():
        if tenant is not None and t != tenant:
            continue
        requests, repeated, computed, off_sum, off_n = st.c.at(now, cfg.half_life_s)
        if requests < cfg.k_sessions or computed <= 0 or repeated / computed < 0.05:
            continue
        rows.append({
            "tenant": t, "application": d.names.get((t, root)) or (root.hex() if root else "(no shared template)"),
            "first_turns": round(requests), "computed_tokens": round(computed),
            "repeated_but_computed_tokens": round(repeated), "share": round(repeated / computed, 4),
            "typical_offset_tokens": round(off_sum / off_n) if off_n else None,
            "finding": "tokens that repeat across sessions are recomputed on every request; something "
                       "before them in the prompt varies. Move per-request values after the shared text.",
        })
    return sorted(rows, key=lambda r: -r["repeated_but_computed_tokens"])


def application_rows(d: Deployment, cfg: AnalyzerConfig, now: float, tenant: str | None, limit: int) -> list[dict]:
    rows = []
    for t, root in applications(d):
        if tenant is not None and t != tenant:
            continue
        if app_sessions(d, t, root) < cfg.k_sessions:
            continue                                   # too few sessions to describe without exposing one
        p = build_profile(d, cfg, t, root, now)
        st = d.templates.get(root)
        uses, losses, reloads = st.c.at(now, cfg.half_life_s) if st else (0.0, 0.0, 0.0)
        rows.append({
            "tenant": t, "application": d.names.get((t, root)) or root.hex(), "root": root.hex(),
            "template_tokens": p["template_tokens"], "one_off": p["one_off"],
            "first_turns": p["first_turns"], "return_chance": p["return_chance"],
            "gap_p50_s": p["gap_p50_s"], "gap_p90_s": p["gap_p90_s"], "hold_s": p["expires_s"],
            "template_uses": round(uses, 1), "template_recomputed": round(losses, 1),
            # Tokens, like the figures beside it: every chunk of the template, each time it was recomputed.
            # The count above (recomputations of the one last chunk) is not tokens and cannot be added to them.
            "template_tokens_recomputed": round(_template_losses(d, t, root, now, cfg.half_life_s) * d.spec.tokens_per_chunk),
            "private_tokens": p["private_tokens"],
        })
    rows.sort(key=lambda r: -(r["private_tokens"]["recomputed"] + r["template_tokens_recomputed"]))
    return rows[:limit]


def _template_losses(d: Deployment, tenant: str, root: bytes, now: float, half_life_s: float) -> float:
    """Recomputations of an application's shared template, in chunks: its own chunk and every chunk before it."""
    total, seen, pid = 0.0, set(), root
    while pid is not None and pid not in seen:
        seen.add(pid)
        st = d.templates.get(pid)
        if st is None or st.tenant != tenant:
            break
        total += st.c.at(now, half_life_s)[1]
        pid = st.parent
    return total


# Why a token was computed although it had been computed before: the collector's cause, the
# report's key, the column heading, and what it means.
CAUSES = (
    (ELSEWHERE, "routed_elsewhere", "Routed elsewhere",
     "first on the pod that computed it, but a pod of the fleet had computed it within the last hour"),
    (GPU_EVICTED, "evicted_from_gpu_memory", "Evicted from GPU memory",
     "the pod kept it in GPU memory only, has no host memory or storage in use, and evicted it"),
    (HOST_EVICTED, "evicted_from_host_memory", "Evicted from host memory",
     "the pod's host memory held it and evicted it"),
    (STORAGE_EVICTED, "evicted_from_storage", "Evicted from storage", "the storage tier held it and removed it"),
    (REFUSED, "refused_by_fhr_policy", "Refused by FHR's policy",
     "FHR's cache policy declined to copy it to host memory"),
    (NEVER_STORED, "never_stored", "Never stored",
     "the pod has host memory or storage in use, and the engine never wrote it there"),
    (RESET, "engine_reset", "Engine reset", "the engine restarted or its cache was cleared"),
)
IDLE_LABELS = ("under 1 min", "1 to 5 min", "5 to 15 min", "15 to 60 min", "over 60 min", "not known")
CLASS_KEYS = ("private", "shared_by_a_few", "template")        # the collector's CLASSES, in its order
UNNAMED = "(no shared template)"
RECONCILE_WITHIN = 0.02         # the report's computed total and the pods' own may differ by this much
FILTER_ERROR_NOTED = 0.01       # a fleet filter that misreads this share of new text gets a note


def _lost(v) -> dict:
    """The recomputed tokens of a gain row: cause -> tokens per idle-time bucket."""
    return {cause: v[G_LOST + i * N_IDLE:G_LOST + (i + 1) * N_IDLE] for i, cause in enumerate(LOST_CAUSES)}


def gain_row(v) -> dict:
    """One row of "what is left to gain": tokens used, computed, unavoidable, and avoidable by cause."""
    n = len(KINDS)
    first, reused, reloaded, recomputed = (sum(v[c * n + k] for c in range(len(CLASSES))) for k in range(n))
    reused += v[G_UNCLASSED]
    lost = _lost(v)
    by_cause = {ELSEWHERE: v[G_ELSEWHERE], **{cause: sum(buckets) for cause, buckets in lost.items()}}
    computed, avoidable = first + recomputed, v[G_ELSEWHERE] + recomputed
    return {
        "tokens": round(first + reused + reloaded + recomputed),
        "served_from_gpu_memory": round(reused), "loaded_from_host_or_storage": round(reloaded),
        "computed": round(computed),
        "new_text": round(first - v[G_ELSEWHERE]),
        "avoidable": round(avoidable),
        "avoidable_share_of_computed": round(avoidable / computed, 4) if computed > 0 else None,
        "avoidable_by_cause": {key: round(by_cause[cause]) for cause, key, _title, _meaning in CAUSES},
        "recomputed_by_idle_time": [round(sum(buckets[i] for buckets in lost.values())) for i in range(N_IDLE)],
        # First on its pod, with no fleet filter to ask: counted in new_text, though some of it may not be.
        "not_tested_against_fleet": round(v[G_UNTESTED]),
    }


def block_classes(v) -> dict:
    """Every block in one of three classes, by how many conversations share it, and how it was obtained."""
    n = len(KINDS)
    out = {key: {"computed_first": round(v[i * n]), "computed_again": round(v[i * n + 3]),
                 "loaded_from_host_or_storage": round(v[i * n + 2]), "served_from_gpu_memory": round(v[i * n + 1])}
           for i, key in enumerate(CLASS_KEYS)}
    # Blocks at the start of a prompt that the collector no longer remembered when a request used them.
    out["class_not_known"] = {"served_from_gpu_memory": round(v[G_UNCLASSED])}
    return out


def idle_times(v) -> dict:
    lost = _lost(v)
    return {"buckets": list(IDLE_LABELS),
            "all": [round(sum(buckets[i] for buckets in lost.values())) for i in range(N_IDLE)],
            "by_cause": {key: [round(x) for x in lost[cause]] for cause, key, _title, _meaning in CAUSES if cause in lost}}


def fleet_filter_error(d: Deployment, cfg: AnalyzerConfig, now: float) -> float | None:
    """The share of new text that the fleet's filter reads as computed before, from how full it is.

    A Bloom filter errs one way only. With 8,388,608 bits (1 MiB) and 7 hashes it reads 0.05%
    of new blocks as seen once it holds 500,000 blocks, 1.9% at a million and 23% at two million (a
    million blocks is 16 million tokens computed in the hour the filter covers). With twice the bits
    it holds twice the blocks at the same error. None if no collector reports a filter.
    """
    live = [f for start, f in d.seen if now - start < cfg.seen_window_s * cfg.seen_windows]
    if not live:
        return None
    merged = 0
    for f in live:
        merged |= int.from_bytes(f.bits, "little")
    return (merged.bit_count() / live[0].m) ** live[0].k


def unnamed_refusals(d: Deployment) -> int:
    """Stores FHR's cache policy declined on pods where it does not say which KV blocks they were.
    There a refused block cannot be told from one the engine never wrote."""
    return sum(r.policy.get("stores_skipped", 0) for name, r in d.replicas.items()
               if not (name in d.pods and d.pods[name].refusals_published))


def gain_notes(d: Deployment, now: float, total, tenant: str | None, filter_error: float | None = None) -> list[str]:
    """What a reader must know before trusting the split by cause."""
    notes = []
    fleet = max(len(active_replicas(d, now)), d.spec.replicas) > 1 or d.spec.data_parallel > 1
    if fleet and total[G_UNTESTED] >= 1:
        notes.append(f"{round(total[G_UNTESTED]):,} tokens were first on their pod and could not be tested against the "
                     "rest of the fleet, because the collector had no fleet filter (FHR3_SEEN_FILTER_BITS, and a "
                     "filter_key in the keys secret). They are counted as new text, so \"routed elsewhere\" is too low.")
    unnamed = unnamed_refusals(d)
    if unnamed:
        notes.append(f"FHR's cache policy declined {unnamed:,} stores to host memory and does not say which KV blocks "
                     "they were. Tokens lost that way are counted under \"never stored\", not under \"refused\".")
    if tenant is None:
        silent = sorted(name for name in active_replicas(d, now) if name not in d.pods)
        if silent:
            notes.append("These pods run a collector that does not report these counts, and are left out: "
                         + ", ".join(silent) + ".")
    if filter_error is not None and filter_error >= FILTER_ERROR_NOTED:
        new = sum(total[c * len(KINDS)] for c in range(len(CLASSES))) - total[G_ELSEWHERE] - total[G_UNTESTED]
        notes.append(f"The fleet's filter is full enough to read {filter_error:.1%} of new text as computed before: "
                     f"about {round(new * filter_error / (1.0 - filter_error)):,} of the tokens under \"routed "
                     "elsewhere\" are new text. A larger filter (FHR3_SEEN_FILTER_BITS, the same on every collector) "
                     "lowers this.")
    return notes


def left_to_gain(d: Deployment, cfg: AnalyzerConfig, now: float, tenant: str | None, limit: int) -> dict | None:
    """How much of what was computed a cache could have avoided, per application, and why it did not.

    An application with fewer than ``k_sessions`` sessions is not named: its tokens are counted with
    its tenant's unnamed rest, so that nothing falls out of the total.
    """
    h, merged = cfg.half_life_s, {}
    for (t, root), st in d.gain.items():
        if tenant is not None and t != tenant:
            continue
        if root is not None and app_sessions(d, t, root) < cfg.k_sessions:
            root = None
        v, cur = st.c.at(now, h), merged.get((t, root))
        merged[(t, root)] = v if cur is None else [x + y for x, y in zip(cur, v)]
    if not merged:
        return None
    total = [sum(column) for column in zip(*merged.values())]
    filter_error = fleet_filter_error(d, cfg, now) if tenant is None else None    # the filter is the whole fleet's
    rows = [{"tenant": t, "application": (d.names.get((t, root)) or root.hex()) if root is not None else UNNAMED,
             "root": root.hex() if root is not None else None, **gain_row(v)} for (t, root), v in merged.items()]
    rows.sort(key=lambda r: (-r["avoidable"], -r["computed"]))
    return {
        "total": gain_row(total),
        "applications": rows[:limit],
        "applications_not_listed": max(0, len(rows) - limit),          # they are in the total
        "by_block_class": block_classes(total),
        "recomputed_by_idle_time": idle_times(total),
        "causes": {key: meaning for _cause, key, _title, meaning in CAUSES},
        "notes": gain_notes(d, now, total, tenant, filter_error),
        # Platform view: the share of new text the fleet's filter misreads as "routed elsewhere"; None without a filter.
        "fleet_filter_error": round(filter_error, 4) if filter_error is not None else None,
    }


def reconciliation(d: Deployment, cfg: AnalyzerConfig, now: float) -> dict | None:
    """The report's computed total beside the pods' own count, and whether they agree within 2%.

    A pod's own count is its engine's counters where its collector reads them
    (``FHR3_ENGINE_METRICS_URL``): prompt tokens not served from cache, plus tokens generated, because
    a KV block holds either. Elsewhere it is the collector's count of every block it saw computed.
    The engine counts tokens and the report whole blocks: each request ends with up to a block less
    one token that fills no block, half that on average, which is allowed for as an estimate.
    """
    if not d.pods:
        return None
    h, tpc = cfg.half_life_s, d.spec.tokens_per_chunk
    table = sum(gain_computed(st.c.at(now, h)) for st in d.gain.values())
    pods, unchecked, partial, unattributed, per_pod, sources = 0.0, 0.0, 0.0, 0.0, {}, set()
    engine = [0.0, 0.0, 0.0, 0.0]                              # prompt tokens, served from cache, generated, requests
    for name, totals in sorted(d.pods.items()):
        c = totals.c.at(now, h)
        by_engine = c[POD_ATTRIBUTED_ENGINE] > 0 or c[POD_ENGINE_PROMPT] + c[POD_ENGINE_GENERATED] > 0
        if by_engine:
            own = c[POD_ENGINE_PROMPT] - c[POD_ENGINE_CACHED] + c[POD_ENGINE_GENERATED]
            counted, ends = c[POD_ATTRIBUTED_ENGINE], c[POD_ENGINE_REQUESTS] * (tpc - 1) / 2.0
            engine = [x + y for x, y in zip(engine, c[POD_ENGINE_PROMPT:POD_ENGINE_REQUESTS + 1])]
        else:
            own, counted, ends = c[POD_EVENTS], c[POD_ATTRIBUTED], 0.0
        source = "engine counters" if by_engine else "collector's count of KV blocks computed"
        sources.add(source)
        pods, partial, unattributed = pods + own, partial + ends, unattributed + c[POD_UNATTRIBUTED]
        unchecked += c[POD_ATTRIBUTED] - counted
        per_pod[name] = {"source": source,
                         "report_tokens": round(counted), "outside_whole_blocks_tokens": round(ends),
                         "pods_tokens": round(own), "difference": _difference(counted + ends, own)}
    compared = table - unchecked + partial
    diff = _difference(compared, pods)
    ok = None if diff is None else abs(diff) <= RECONCILE_WITHIN
    lost = sum(r.dropped for r in d.replicas.values())
    if ok is None:
        finding = "The pods have counted nothing yet, so there is nothing to check the report against."
    elif ok:
        finding = "The report's computed tokens agree with the pods' own count to within 2%."
    else:
        finding = (f"The report's computed tokens are {abs(diff):.1%} {'below' if diff < 0 else 'above'} the pods' own "
                   "count: more than the 2% allowed, so the figures of \"what is left to gain\" are "
                   f"{'incomplete' if diff < 0 else 'too high'}. Known gaps: {round(unattributed):,} tokens in KV blocks "
                   f"that could be charged to no application, and {lost:,} batches of cache events lost.")
    return {
        "report_tokens": round(table),                           # what "left_to_gain" adds up to
        "not_checked_tokens": round(unchecked),                  # of those, counted before a pod's own counters were read
        "outside_whole_blocks_tokens": round(partial),           # estimate: ends of requests that fill no KV block
        "pods_tokens": round(pods),
        "pods_source": " and ".join(sorted(sources)),
        # What the engines' counters said, where they were read: pods_tokens is prompt - cached + generated of these.
        "engine_counters": {"prompt_tokens": round(engine[0]), "prompt_tokens_from_cache": round(engine[1]),
                            "generated_tokens": round(engine[2]), "requests": round(engine[3])} if any(engine) else None,
        "difference": diff, "within_2_percent": ok,
        "unattributed_tokens": round(unattributed), "event_batches_lost": lost,
        "finding": finding, "replicas": per_pod,
    }


def _difference(counted: float, own: float) -> float | None:
    """How far the report is from the pods' own count, as a share of that count; None with nothing to compare."""
    return round((counted - own) / own, 4) if own > 0 else None


def report(d: Deployment, cfg: AnalyzerConfig, now: float, tenant: str | None = None, limit: int = 100) -> dict:
    """``tenant`` None is the platform view; a tenant name limits every row to that tenant."""
    limit = max(1, min(int(limit), 500))
    h = cfg.half_life_s
    tok = [0.0] * 6
    for (t, _r, _turn), st in d.apps.items():
        if tenant is None or t == tenant:
            tok = [x + y for x, y in zip(tok, st.c.at(now, h))]
    tpl_losses = sum(st.c.at(now, h)[1] for st in d.templates.values() if tenant is None or st.tenant == tenant)
    out = {
        "deployment": d.spec.name, "engine": d.spec.engine, "tenant": tenant, "generated_at": now,
        "private_tokens": {"first": round(tok[1]), "reused": round(tok[2]), "reloaded": round(tok[3]),
                           "recomputed": round(tok[4]), "never_stored": round(tok[5])},
        "never_stored": never_stored(d.spec.engine, tok[4], tok[5], unnamed_refusals(d)),
        "template_tokens_recomputed": round(tpl_losses * d.spec.tokens_per_chunk),
        "applications": application_rows(d, cfg, now, tenant, limit),
        "prompt_shape": shape_rows(d, cfg, now, tenant)[:limit],
        "prompt_pieces": piece_rows(d, cfg, now, tenant, min(limit, 50)),
        # vLLM publishes no event when a chunk is used straight from GPU memory, unless the request
        # asks for it (the adapter's report_reuse setting). A zero here then means "not reported".
        "reuse_reported": tok[2] > 0,
        "note": ("Reuse served from GPU memory was reported by the engine for these requests. " if tok[2] > 0 else
                 "Reuse served from GPU memory was not reported by the engine, so \"reused\" is 0 here and is not a "
                 "measurement. The totals are in the engine's own counters (vllm:prompt_tokens_cached_total) and in "
                 "the adapter's (fhr_adapter_cached_prompt_tokens_total); the adapter setting report_reuse makes vLLM "
                 "report it per request. ") + "Recomputed tokens are exact.",
    }
    out["fleet_note"] = fleet_note(d, now)
    out["left_to_gain"] = left_to_gain(d, cfg, now, tenant, limit)
    if tenant is None:
        out["replicas"] = fill_times(d, now)
        out["simulator_validated"] = d.validated
        out["turnover"] = turnover(d, cfg, now, out["replicas"])
        out["reconciliation"] = reconciliation(d, cfg, now)       # the pods' own counts are not per tenant
    return out


NEVER_STORED_SHARE = 0.2        # of the recomputed session tokens, before it is worth a finding
NEVER_STORED_MIN_TOKENS = 10_000


def never_stored(engine: str, recomputed: float, unstored: float, refused_stores: int = 0) -> dict | None:
    """Session tokens computed again because the engine had never written them below the GPU.

    vLLM v0.34 writes only prompts to host memory unless ``offload_prompt_only`` is false, so
    each answer it generates is computed a second time on the conversation's next turn, with or
    without a better rule for what to discard. More memory does not help either: the chunks
    are never in the tier to be kept.

    A store FHR's own cache policy declined leaves the same trace in the engine's events: none.
    With ``refused_stores`` above zero the finding says so, instead of blaming the engine's setting
    for what the policy may have done.
    """
    if unstored < NEVER_STORED_MIN_TOKENS or unstored < NEVER_STORED_SHARE * recomputed:
        return None
    if engine == "sglang":
        setting = ("With --hicache-write-policy write_through_selective SGLang writes a block to host memory only "
                   "after it has been used twice; write_through writes every block.")
    else:
        setting = ('By default vLLM writes only the prompt to host memory, not the answer it generates, so the next '
                   'turn of a conversation computes that answer again. Set "offload_prompt_only": false in '
                   'kv_connector_extra_config. A store_threshold above 1 has the same effect on blocks seen once.')
    out = {"tokens": round(unstored), "share_of_recomputed": round(unstored / recomputed, 3) if recomputed else 0.0,
           "finding": "these tokens were lost from the GPU and the engine had never written them to host memory "
                      "or storage. Neither more memory nor a different order of eviction brings them back; "
                      "a setting does. " + setting}
    if refused_stores > 0:
        out["refused_stores"] = refused_stores
        out["finding"] = ("these tokens were lost from the GPU and had never been written to host memory or storage. "
                          f"FHR's own cache policy declined {refused_stores:,} stores to host memory in the same "
                          "period, and the engine's events do not say which KV blocks those were: these tokens are "
                          "the policy's refusals, the engine's setting, or both. Look at the policy first "
                          "(fhr_policy_stores_refused_total). If the engine's setting is the cause: " + setting)
    return out


def turnover(d: Deployment, cfg: AnalyzerConfig, now: float, replicas: dict) -> dict | None:
    """How long the cache keeps a chunk nobody uses, against how soon sessions come back.

    This decides what a rule for what to keep can add: where the cache turns over sooner than
    sessions return, a policy with end-of-session signals has something to save; where the cache
    outlives the sessions, what returns is still held and the same policy adds little.
    """
    fills = []
    for r in replicas.values():
        parts = [x for x in (r.get("gpu_fill_s"), r.get("host_fill_s")) if x]
        if parts:
            fills.append(sum(parts))                      # a chunk passes the GPU cache, then the host tier
    pooled = build_profile(d, cfg, None, None, now)
    p50, p90 = pooled["gap_p50_s"], pooled["gap_p90_s"]
    if not fills or p50 is None or p90 is None:
        return None
    fill = min(fills)                                     # the replica under the most pressure
    if fill >= 2 * p90:
        verdict = ("the cache outlives the sessions: what returns is still held, and a rule for what to keep has "
                   "little to add. Look at prompt shape and, for a fleet, routing and a shared store")
    elif fill < p50:
        verdict = ("chunks are discarded before most sessions return: a larger host tier, a shared store or "
                   "lifecycle signals will be reused. Run `fhr3 replay` on a capture for the figures")
    else:
        verdict = ("some sessions return after their chunks are gone: `fhr3 replay` on a capture says how much "
                   "each lever would recover")
    return {"fill_s": round(fill, 1), "gap_p50_s": p50, "gap_p90_s": p90, "verdict": verdict}


def fleet_note(d: Deployment, now: float) -> str | None:
    """What the session figures of a fleet leave out, when its routing splits conversations.

    Each collector follows a conversation by its hashes on its own replica. Under routing that
    does not keep a conversation on one replica, a turn that lands elsewhere looks like the first
    turn of a new session there, and the report shows fewer conversations coming back than did.
    """
    n = max(len(active_replicas(d, now)), d.spec.replicas)
    if n < 2 or d.spec.routing not in ("roundrobin", "random"):
        return None
    return (f"{n} replicas behind {d.spec.routing} routing: a conversation whose turns reach different replicas "
            "is counted as a new session on each, unless requests carry session identity. Returns and recomputed "
            "tokens above are then too low. Judge routing and a shared store with `fhr3 replay --scope fleet` on "
            "the replicas' merged captures.")


def render_markdown(rep: dict) -> str:
    lines = [f"# FHR report: {rep['deployment']}" + (f" (tenant {rep['tenant']})" if rep.get("tenant") else ""), ""]
    pt = rep["private_tokens"]
    lines += [f"Session history: {pt['recomputed']:,} tokens recomputed, {pt['reloaded']:,} reloaded from a lower tier, "
              f"{pt['first']:,} computed for the first time.",
              f"Shared templates: {rep['template_tokens_recomputed']:,} tokens recomputed.", ""]
    if rep.get("reuse_reported") is False:
        lines += ["Reuse straight from GPU memory is not in these figures: the engine did not report it. "
                  "The totals are in the engine's own counters and the adapter's.", ""]
    lines += _gain_markdown(rep.get("left_to_gain")) + _reconciliation_markdown(rep.get("reconciliation"))
    ns = rep.get("never_stored")
    if ns:
        lines += ["## Recomputed because never written below the GPU", "",
                  f"{ns['tokens']:,} of the recomputed session tokens ({ns['share_of_recomputed']:.0%}): "
                  + ns["finding"][0].upper() + ns["finding"][1:], ""]
    if rep["applications"]:
        lines += ["## Applications", "",
                  "| Application | Template tokens | One-off | First turns | Return after turn 1 | Median gap (s) | Recomputed tokens |",
                  "|---|---|---|---|---|---|---|"]
        for a in rep["applications"]:
            rc = a["return_chance"].get("1")
            lines.append(f"| {a['application']} | {a['template_tokens']:,} | {'yes' if a['one_off'] else 'no'} | "
                         f"{a['first_turns']:,.0f} | {f'{rc:.0%}' if rc is not None else 'n/a'} | "
                         f"{a['gap_p50_s'] or 'n/a'} | {a['private_tokens']['recomputed'] + a['template_tokens_recomputed']:,} |")
        lines.append("")
    if rep.get("fleet_note"):
        lines += ["Note: " + rep["fleet_note"], ""]
    if rep["prompt_shape"]:
        lines += ["## Prompts that cannot be reused as written", "",
                  "| Application | First turns | Repeated but computed | Share of computed | Typical offset (tokens) |",
                  "|---|---|---|---|---|"]
        for s in rep["prompt_shape"]:
            lines.append(f"| {s['application']} | {s['first_turns']:,} | {s['repeated_but_computed_tokens']:,} | "
                         f"{s['share']:.0%} | {s['typical_offset_tokens'] if s['typical_offset_tokens'] is not None else 'n/a'} |")
        lines += ["", "Tokens that repeat across sessions are being recomputed on every request: something before "
                  "them in the prompt varies. Move per-request values (dates, names, IDs) after the shared text.", ""]
    if rep.get("prompt_pieces"):
        lines += ["### Repeated pieces", "",
                  "Match these against your own templates with `fhr3 prefix-id --pieces`.", "",
                  "| Fingerprint | Tokens | Times computed | Tokens computed |", "|---|---|---|---|"]
        for p in rep["prompt_pieces"]:
            lines.append(f"| {p['fingerprint']} | {p['tokens']:,} | {p['times_computed']:,.0f} | {p['tokens_computed']:,} |")
        lines.append("")
    t = rep.get("turnover")
    if t:
        lines += ["## Cache turnover against returns", "",
                  f"A chunk nobody uses again stays cached for about {t['fill_s']:,.0f} s. Half of the sessions that return "
                  f"do so within {t['gap_p50_s']:,.0f} s, nine in ten within {t['gap_p90_s']:,.0f} s. So {t['verdict']}.", ""]
    if rep.get("replicas"):
        lines += ["## Replicas", ""]
    for name, r in (rep.get("replicas") or {}).items():
        line = (f"- Replica {name}: GPU cache fill time {r.get('gpu_fill_s')} s, host tier fill time {r['host_fill_s']} s, "
                f"events dropped {r['events_dropped']}, engine restarts {r.get('engine_restarts', 0)}")
        pol = r.get("policy")
        if pol:
            line += (f"; cache policy: {pol.get('requests', 0):,} requests, {pol.get('evicted', 0):,} chunks evicted, "
                     f"{pol.get('stores_skipped', 0):,} stores skipped, "
                     f"{pol.get('returns_after_done', 0):,} sessions returned after being marked done")
            if pol.get("degraded"):
                line += " (running as plain LRU: too few requests carry session identity)"
        lines.append(line)
    return "\n".join(lines) + "\n"


def _gain_markdown(gain: dict | None) -> list[str]:
    if not gain:
        return []
    total = gain["total"]
    shown = [(key, title) for _cause, key, title, _meaning in CAUSES
             if key not in ("evicted_from_storage", "engine_reset") or total["avoidable_by_cause"][key]]
    share = total["avoidable_share_of_computed"]
    lines = ["## What is left to gain, and why", "",
             f"The pods computed {total['computed']:,} tokens. {total['new_text']:,} were new, which no cache can avoid: "
             f"prompt text nobody had sent before, and the answers the model generated. {total['avoidable']:,}"
             + (f" ({share:.0%})" if share is not None else "")
             + " had been computed before and were computed again: that is what is left to gain, and lower is better.", "",
             "| Application | Tokens | Computed | New text | Avoidable | " + " | ".join(title for _key, title in shown) + " |",
             "|---" * (5 + len(shown)) + "|"]
    for name, row in [("All", total)] + [(a["application"], a) for a in gain["applications"]]:
        lines.append(f"| {name} | {row['tokens']:,} | {row['computed']:,} | {row['new_text']:,} | {row['avoidable']:,} | "
                     + " | ".join(f"{row['avoidable_by_cause'][key]:,}" for key, _title in shown) + " |")
    if gain["applications_not_listed"]:
        lines += ["", f"{gain['applications_not_listed']:,} more applications are counted in \"All\" and not listed."]
    lines += ["", "Tokens: the tokens in every KV block the requests used. Computed: the part the pods computed, the "
              "tokens of generated answers included (a KV block holds either, and the engines do not say which). "
              "New text: computed for the first time anywhere in the fleet. Avoidable: computed before, by cause:", ""]
    lines += [f"- {title}: {gain['causes'][key]}." for key, title in shown]
    lines.append("")
    for note in gain["notes"]:
        lines += [f"Note: {note}", ""]
    classes = gain["by_block_class"]
    lines += ["### KV blocks by how many conversations share them", "",
              "| Class | Computed first | Computed again | Loaded from host memory or storage | Served from GPU memory |",
              "|---|---|---|---|---|"]
    for key, title in zip(CLASS_KEYS, ("Private to one conversation", "Shared by a few conversations",
                                       "Template (shared by many)")):
        c = classes[key]
        lines.append(f"| {title} | {c['computed_first']:,} | {c['computed_again']:,} | "
                     f"{c['loaded_from_host_or_storage']:,} | {c['served_from_gpu_memory']:,} |")
    if classes["class_not_known"]["served_from_gpu_memory"]:
        lines.append(f"| Not known | 0 | 0 | 0 | {classes['class_not_known']['served_from_gpu_memory']:,} |")
    idle = gain["recomputed_by_idle_time"]
    if any(idle["all"]):
        lines += ["", "### Tokens computed again, by how long the KV block had been unused", "",
                  "| Cause | " + " | ".join(idle["buckets"]) + " |", "|---" * (1 + len(idle["buckets"])) + "|"]
        for key, title in shown:
            if any(idle["by_cause"].get(key, ())):
                lines.append(f"| {title} | " + " | ".join(f"{x:,}" for x in idle["by_cause"][key]) + " |")
        lines += ["", "How to read it: a tier keeps an unused block for about its fill time (the platform report lists "
                  "it under Replicas). A tier twice the size keeps it about twice as long, and would have held the "
                  "tokens in the columns up to that time."]
    return lines + [""]


def _reconciliation_markdown(rec: dict | None) -> list[str]:
    if not rec:
        return []
    lines = ["## Check against the pods' own counters", "",
             f"This report: {rec['report_tokens']:,} tokens computed. The pods' own count ({rec['pods_source']}): "
             f"{rec['pods_tokens']:,}."]
    e = rec["engine_counters"]
    if e:
        lines.append(f"The engines counted {e['prompt_tokens']:,} prompt tokens, {e['prompt_tokens_from_cache']:,} of them "
                     f"served from cache, and {e['generated_tokens']:,} generated tokens in {e['requests']:,} requests: "
                     f"{e['prompt_tokens'] - e['prompt_tokens_from_cache']:,} prompt tokens computed.")
    if rec["outside_whole_blocks_tokens"]:
        lines.append(f"The engines count tokens and the report whole KV blocks: about {rec['outside_whole_blocks_tokens']:,} "
                     "tokens at the ends of requests filled no block (an estimate), and are allowed for.")
    if rec["not_checked_tokens"]:
        lines.append(f"{rec['not_checked_tokens']:,} of the report's tokens were counted before a pod's counters were "
                     "read, and are left out of the check.")
    return lines + [("" if rec["within_2_percent"] is not False else "**Flag.** ") + rec["finding"], ""]
