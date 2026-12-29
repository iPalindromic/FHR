"""Canary verification.

Compare the engine's own counters before and after a window on the canary replica with the
replay's prediction. Accept if the live cached share is within tolerance of the prediction and
time to first token is not worse; otherwise revert, and record that the simulator missed.
"""

from __future__ import annotations

from dataclasses import dataclass

# Counter names. vLLM's are those of v0.34.0. SGLang's must be confirmed on the
# deployed version (SGLang documents `sglang:cache_hit_rate` as a gauge), so they can be overridden.
METRICS = {
    "vllm": {"queries": "vllm:prefix_cache_queries_total",
             "hits": ["vllm:prefix_cache_hits_total", "vllm:external_prefix_cache_hits_total"],
             "ttft": "vllm:time_to_first_token_seconds"},
    "sglang": {"queries": "sglang:prompt_tokens_total", "hits": ["sglang:cached_tokens_total"],
               "ttft": "sglang:time_to_first_token_seconds"},
}


def parse_prometheus(text: str) -> dict[str, float]:
    """Sum each metric over its label sets."""
    out: dict[str, float] = {}
    for line in text.splitlines():
        if not line or line.startswith("#"):
            continue
        try:
            name_labels, value = line.rsplit(None, 1)
            name = name_labels.split("{", 1)[0]
            out[name] = out.get(name, 0.0) + float(value)
        except ValueError:
            continue
    return out


def cached_share(engine: str, before: dict, after: dict, names: dict | None = None) -> float | None:
    """Cached share over the window between two scrapes of the engine's /metrics."""
    m = names or METRICS[engine]
    queries = after.get(m["queries"], 0.0) - before.get(m["queries"], 0.0)
    if queries <= 0:
        return None
    hits = sum(after.get(h, 0.0) - before.get(h, 0.0) for h in m["hits"])
    return hits / queries


def mean_ttft(engine: str, before: dict, after: dict, names: dict | None = None) -> float | None:
    """Mean time to first token over the window, from the engine's histogram sum and count."""
    base = (names or METRICS[engine]).get("ttft")
    if not base:
        return None
    count = after.get(base + "_count", 0.0) - before.get(base + "_count", 0.0)
    if count <= 0:
        return None
    return (after.get(base + "_sum", 0.0) - before.get(base + "_sum", 0.0)) / count


@dataclass
class Verdict:
    accept: bool
    live_share: float | None
    predicted_share: float
    control_share: float | None
    ttft_ratio: float | None
    simulator_validated: bool
    reasons: list


def verify(predicted_share: float, canary_share: float | None, control_share: float | None = None,
           predicted_control_share: float | None = None, canary_ttft_s: float | None = None,
           control_ttft_s: float | None = None, tolerance: float = 0.02, ttft_slack: float = 0.03) -> Verdict:
    """Decide whether a canary keeps its new configuration.

    ``control_share`` and ``predicted_control_share`` are the unchanged replica's live share and
    the replay's prediction for the unchanged configuration; when given, the simulator counts as
    validated only if it also predicted the control within tolerance.
    """
    reasons: list = []
    if canary_share is None:
        return Verdict(False, None, predicted_share, control_share, None, False, ["no traffic on the canary"])
    ok = abs(canary_share - predicted_share) <= tolerance
    reasons.append(f"canary share {canary_share:.1%} against a prediction of {predicted_share:.1%}"
                   + ("" if ok else f": outside {tolerance:.0%}"))
    validated = ok
    if control_share is not None and predicted_control_share is not None:
        c_ok = abs(control_share - predicted_control_share) <= tolerance
        validated = validated and c_ok
        reasons.append(f"control share {control_share:.1%} against a prediction of {predicted_control_share:.1%}"
                       + ("" if c_ok else f": outside {tolerance:.0%}"))
        if control_share >= canary_share:
            ok = False
            reasons.append("the canary did no better than the unchanged replica")
    ratio = None
    if canary_ttft_s is not None and control_ttft_s:
        ratio = canary_ttft_s / control_ttft_s
        if ratio > 1.0 + ttft_slack:
            ok = False
            reasons.append(f"time to first token is {ratio - 1:.0%} worse on the canary")
    if not ok:
        reasons.append("revert the canary" + ("" if validated else " and treat the miss as a simulator defect"))
    return Verdict(ok, canary_share, predicted_share, control_share, ratio, validated, reasons)
