"""Application profiles and the return table, built from the analyzer's counters.

An application is named by the deepest chunk at the start of its sessions' prompts that at least
``k`` sessions share; the collector reports it as the root of each application
row. Its profile says how likely a session is to come back after each turn, how long that takes,
whether the application is one-off, and how long its shared template is. The signal adapter uses profiles for defaults;
the vLLM policy uses the pooled return table as its starting estimate on a new replica.
"""

from __future__ import annotations

from ..buckets import MAX_TURN_CLASS, NB, quantile
from .state import AnalyzerConfig, Deployment


def return_chance(at_risk, returned) -> float | None:
    """Chance that a session returns at all, from per-bucket counts (a product-limit estimate)."""
    if not at_risk or at_risk[0] <= 0:
        return None
    surv = 1.0
    for a, r in zip(at_risk, returned):
        if a > 0:
            surv *= 1.0 - min(1.0, r / a)
    return 1.0 - surv


def _rounded(seconds: float | None) -> float | None:
    return None if seconds is None else round(seconds, 1)


def _pool(vectors) -> list[float]:
    out = [0.0] * NB
    for v in vectors:
        out = [x + y for x, y in zip(out, v)]
    return out


def app_sessions(d: Deployment, tenant: str, root: bytes) -> int:
    """Upper bound on distinct sessions an application has had: the sum over replicas."""
    st = d.templates.get(root)
    return sum(st.sessions.values()) if st is not None and st.tenant == tenant else 0


def template_tokens(d: Deployment, tenant: str, root: bytes, now: float = 0.0, h: float = 0.0) -> int:
    """Length of the application's shared template: everything up to and including its chunk.

    Chunks below it that k sessions share belong to other applications (their sessions are
    reported under those chunks), so the application's own chunk is where its template ends.
    """
    base = d.templates.get(root)
    if base is None or base.tenant != tenant or base.depth < 0:
        return 0
    return (base.depth + 1) * d.spec.tokens_per_chunk


def build_profile(d: Deployment, cfg: AnalyzerConfig, tenant: str | None, root: bytes | None, now: float) -> dict:
    """Profile of one application, or of everything pooled when ``root`` is None and ``tenant`` is None."""
    h = cfg.half_life_s
    by_turn: dict[int, tuple] = {}
    for (t, r, turn), st in d.apps.items():
        if (tenant is None and root is None) or (t == tenant and r == root):
            ar, rt, c = st.at_risk.at(now, h), st.returned.at(now, h), st.c.at(now, h)
            cur = by_turn.get(turn)
            by_turn[turn] = (ar, rt, c) if cur is None else (
                _pool([cur[0], ar]), _pool([cur[1], rt]), [x + y for x, y in zip(cur[2], c)])
    chance, expires = {}, {}
    all_returns = _pool([v[1] for v in by_turn.values()]) if by_turn else [0.0] * NB
    pooled_p95 = quantile(all_returns, 0.95) if sum(all_returns) >= cfg.min_returns else None
    for turn in range(1, MAX_TURN_CLASS + 1):
        if turn not in by_turn:
            continue
        ar, rt, _c = by_turn[turn]
        p = return_chance(ar, rt)
        if p is not None:
            chance[str(turn)] = round(p, 4)
        p95 = quantile(rt, 0.95) if sum(rt) >= cfg.min_returns else pooled_p95
        if p95 is not None:
            expires[str(turn)] = min(float(p95), cfg.max_expires_s)
    first = by_turn.get(1)
    first_turns = first[2][0] if first else 0.0
    one_off = bool(first and first_turns >= cfg.min_first_turns and chance.get("1", 1.0) < cfg.one_off_below)
    tok = [0.0] * 5
    for v in by_turn.values():
        tok = [x + y for x, y in zip(tok, v[2])]
    return {
        "one_off": one_off,
        "template_tokens": template_tokens(d, tenant, root, now, h) if root is not None else 0,
        "expires_s": expires,
        "expires_pooled_s": None if pooled_p95 is None else min(float(pooled_p95), cfg.max_expires_s),
        "return_chance": chance,
        "gap_p50_s": _rounded(quantile(all_returns, 0.5, interpolate=True)),
        "gap_p90_s": _rounded(quantile(all_returns, 0.9, interpolate=True)),
        "first_turns": round(first_turns, 1),
        "private_tokens": {"first": round(tok[1]), "reused": round(tok[2]), "reloaded": round(tok[3]),
                           "recomputed": round(tok[4])},
    }


def applications(d: Deployment) -> list[tuple[str, bytes]]:
    return sorted({(t, r) for (t, r, _turn) in d.apps if r is not None}, key=lambda x: (x[0], x[1]))


def profiles_document(d: Deployment, cfg: AnalyzerConfig, now: float) -> dict:
    """What the signal adapter pulls: defaults keyed by registered application name."""
    apps = {}
    for (tenant, root), name in d.names.items():
        p = build_profile(d, cfg, tenant, root, now)
        apps[name] = {"one_off": p["one_off"], "template_tokens": p["template_tokens"], "expires_s": p["expires_s"],
                      "return_chance": p["return_chance"]}
    default = build_profile(d, cfg, None, None, now)
    expires = default["expires_s"]
    if len(applications(d)) > 1 and default["expires_pooled_s"] is not None:
        # A turn count means different things in different applications: an agent's sixth step
        # comes seconds after its fifth, a chat's sixth turn minutes after. Pooled per turn, the
        # default would release one application's sessions on another's schedule. With several
        # applications the default is one time, pooled over all their returns.
        expires = {str(turn): default["expires_pooled_s"] for turn in range(1, MAX_TURN_CLASS + 1)}
    return {
        "deployment": d.spec.name, "generated_at": now, "expires_at": now + cfg.profile_ttl_s,
        "default": {"one_off": False, "template_tokens": 0, "expires_s": expires},
        "apps": apps,
    }


def return_table(d: Deployment, cfg: AnalyzerConfig, now: float) -> dict:
    """Pooled return counts by turn class: the vLLM policy's starting estimate on a new replica."""
    h = cfg.half_life_s
    classes: dict[str, dict] = {}
    for (_t, _r, turn), st in d.apps.items():
        c = classes.setdefault(str(turn), {"at_risk": [0.0] * NB, "returned": [0.0] * NB})
        c["at_risk"] = [x + y for x, y in zip(c["at_risk"], st.at_risk.at(now, h))]
        c["returned"] = [x + y for x, y in zip(c["returned"], st.returned.at(now, h))]
    for c in classes.values():
        c["at_risk"] = [round(x, 2) for x in c["at_risk"]]
        c["returned"] = [round(x, 2) for x in c["returned"]]
    return {"deployment": d.spec.name, "generated_at": now, "expires_at": now + cfg.profile_ttl_s, "classes": classes}
