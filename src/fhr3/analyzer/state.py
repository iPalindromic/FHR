"""Counters the analyzer keeps, per deployment.

Everything decays with a half-life (24 hours by default), so a profile follows what an
application does now and an application that disappears fades out.

Two tables answer "how much is left to gain, and why". ``gain`` holds, per application, the
tokens in every KV block its requests used, by class, by how each was obtained, and for the
computed ones by cause (the layout is the collector's, ``collector.lineage``). ``pods`` holds
what each pod counted itself, so that a report can show both totals side by side. They decay
alike and are saved together: one without the other would read as a difference.
"""

from __future__ import annotations

import json
import os
import tempfile
import threading
from dataclasses import dataclass, field

from ..bloom import Bloom, unpack_positions
from ..buckets import MAX_TURN_CLASS, NB
from ..collector.lineage import G_UNCLASSED, G_WIDTH, KINDS
from ..ids import DeploymentSpec
from ..records import RecordBatch

# Columns of a pod's own totals, in tokens (requests in the last).
POD_ATTRIBUTED, POD_EVENTS, POD_UNATTRIBUTED, POD_ATTRIBUTED_ENGINE = 0, 1, 2, 3
POD_ENGINE_PROMPT, POD_ENGINE_CACHED, POD_ENGINE_GENERATED, POD_ENGINE_REQUESTS = 4, 5, 6, 7
POD_WIDTH = 8


def gain_computed(v) -> float:
    """Tokens a row of ``gain`` counts as computed: first and again, in every class."""
    n = len(KINDS)
    return sum(v[i] + v[i + n - 1] for i in range(0, G_UNCLASSED, n))


@dataclass
class AnalyzerConfig:
    half_life_s: float = 86_400.0
    k_sessions: int = 20                 # sessions an application needs before a report names it
    # When an application counts as one-off (its conversations do not come back), set by the operator.
    # An application is one-off once at least ``min_first_turns`` of its conversations have been seen and
    # the share of them that sent a second prompt is below ``one_off_below``. The defaults are 100
    # conversations and 10 in 100. A higher ``one_off_below`` marks applications one-off more readily and
    # needs more of their conversations to come back before the mark is lifted; 0 never marks any.
    min_first_turns: int = 100
    one_off_below: float = 0.10
    min_returns: int = 20                # returns observed before a turn class gets its own hold time
    max_expires_s: float = 3600.0
    profile_ttl_s: float = 600.0
    max_templates: int = 1_000_000
    max_apps: int = 200_000              # (tenant, application, turn class) rows kept
    max_pieces: int = 50_000             # repeated prompt pieces kept
    max_seen_bits: int = 1 << 32         # largest "computed before" filter a collector may report
    seen_window_s: float = 600.0         # "computed before" filter: one filter per window ...
    seen_windows: int = 6                # ... and this many windows kept, so an hour by default

    def __post_init__(self) -> None:
        _check_one_off_settings(self)


def _check_one_off_settings(cfg: "AnalyzerConfig") -> None:
    """A misspelt value here changes which applications lose their place in host memory: refuse it."""
    n, share = cfg.min_first_turns, cfg.one_off_below
    if isinstance(n, bool) or not isinstance(n, int) or n < 1:
        raise ValueError(f"min_first_turns must be a whole number of conversations, 1 or more (got {n!r})")
    if isinstance(share, bool) or not isinstance(share, (int, float)) or not 0.0 <= share <= 1.0:
        raise ValueError(f"one_off_below must be a share between 0 and 1, for example 0.10 for 10 in 100 (got {share!r})")


class Decayed:
    """A vector of counts that halves every ``half_life`` seconds."""

    __slots__ = ("v", "t")

    def __init__(self, n: int = 1):
        self.v = [0.0] * n
        self.t = 0.0

    def _decay(self, now: float, h: float) -> None:
        if now > self.t and any(self.v):
            f = 2.0 ** (-(now - self.t) / h)
            self.v = [x * f for x in self.v]
        self.t = max(self.t, now)

    def add(self, now: float, h: float, values) -> None:
        self._decay(now, h)
        self.v = [x + y for x, y in zip(self.v, values)]

    def at(self, now: float, h: float) -> list[float]:
        if now <= self.t:
            return list(self.v)
        f = 2.0 ** (-(now - self.t) / h)
        return [x * f for x in self.v]


class TemplateStats:
    __slots__ = ("tenant", "depth", "parent", "root", "sessions", "c")

    def __init__(self, tenant, depth, parent, root):
        self.tenant, self.depth, self.parent, self.root = tenant, depth, parent, root
        self.sessions: dict[str, int] = {}          # replica -> distinct sessions seen there
        self.c = Decayed(3)                         # uses, losses, reloads


class AppStats:
    __slots__ = ("at_risk", "returned", "c")

    def __init__(self):
        self.at_risk = Decayed(NB)
        self.returned = Decayed(NB)
        # turn_ends, tok_first, tok_reused, tok_reloaded, tok_recomputed, tok_unstored
        self.c = Decayed(6)


class GainStats:
    __slots__ = ("c",)

    def __init__(self):
        self.c = Decayed(G_WIDTH)                   # the collector's layout: collector.lineage


class PodTotals:
    __slots__ = ("c", "refusals_published")

    def __init__(self):
        self.c = Decayed(POD_WIDTH)                 # the POD_ columns above
        self.refusals_published = False             # the pod's cache policy names the chunks it declines


class ShapeStats:
    __slots__ = ("c",)

    def __init__(self):
        self.c = Decayed(5)                         # requests, repeated, computed, offset_sum, offset_n


class PieceStats:
    __slots__ = ("tokens", "c")

    def __init__(self, tokens: int):
        self.tokens = tokens
        self.c = Decayed(1)                         # times computed


@dataclass
class ReplicaState:
    engine: str = ""
    c: Decayed = field(default_factory=lambda: Decayed(4))    # seconds, gpu computed, host stored, storage stored
    dropped: int = 0
    restarts: int = 0
    last_ts: float = 0.0
    policy: dict = field(default_factory=dict)                # counters of the engine-side cache policy, summed


@dataclass
class Deployment:
    spec: DeploymentSpec
    templates: dict = field(default_factory=dict)             # prefix id -> TemplateStats
    apps: dict = field(default_factory=dict)                  # (tenant, root id | None, turn) -> AppStats
    shape: dict = field(default_factory=dict)                 # (tenant, root id | None) -> ShapeStats
    pieces: dict = field(default_factory=dict)                # (tenant, keyed fingerprint) -> PieceStats
    replicas: dict = field(default_factory=dict)              # name -> ReplicaState
    key_versions: dict = field(default_factory=dict)
    names: dict = field(default_factory=dict)                 # (tenant, root id) -> application name
    validated: dict = field(default_factory=dict)             # what the simulator last got right (configurator)
    seen: list = field(default_factory=list)                  # [window start, Bloom], oldest first
    gain: dict = field(default_factory=dict)                  # (tenant, root id | None) -> GainStats
    pods: dict = field(default_factory=dict)                  # replica name -> PodTotals


class AnalyzerState:
    def __init__(self, cfg: AnalyzerConfig | None = None):
        self.cfg = cfg or AnalyzerConfig()
        self._deps: dict[str, Deployment] = {}
        self.lock = threading.RLock()

    def register(self, spec: DeploymentSpec, names: dict | None = None) -> None:
        """Add or update a deployment. A new fingerprint means old IDs no longer match: start fresh."""
        with self.lock:
            d = self._deps.get(spec.name)
            if d is None or d.spec.fingerprint() != spec.fingerprint():
                d = self._deps[spec.name] = Deployment(spec)
            else:
                d.spec = spec
            if names is not None:
                d.names = dict(names)

    def deployments(self) -> list[str]:
        return list(self._deps)

    def get(self, name: str) -> Deployment:
        return self._deps[name]

    def check(self, b: RecordBatch) -> None:
        """Raise ValueError for a batch that decodes but cannot be counted. Nothing is ingested
        from such a batch: a collector that retries it must not have part of it counted twice."""
        for a in b.apps:
            if not 1 <= a.turn <= MAX_TURN_CLASS:
                raise ValueError("turn class out of range")
            for v in (a.at_risk, a.returned):
                if v and len(v) != NB:                      # zip() would shorten the stored vector for good
                    raise ValueError(f"count vectors must have {NB} entries")
                if any(x < 0 for x in v):
                    raise ValueError("negative count")
        if b.seen:
            if len(b.seen) % 4:
                raise ValueError("seen filter is not a whole number of positions")
            if b.seen_m <= 0 or b.seen_m % 8 or b.seen_m > self.cfg.max_seen_bits:
                raise ValueError("seen filter size must be a positive multiple of 8 bits")
            if not 1 <= b.seen_k <= 32:
                raise ValueError("seen filter hash count out of range")
        for name, v in b.policy.items():
            if v < 0:
                raise ValueError(f"negative policy counter {name!r}")
        for g in getattr(b, "gain", ()):
            if g.unclassed < 0 or g.elsewhere < 0 or g.untested < 0 or any(x < 0 for x in g.by_class + g.lost):
                raise ValueError("negative count")
        pod = getattr(b, "pod", None)
        if pod is not None and min(pod.unattributed_chunks, pod.engine_prompt_tokens, pod.engine_cached_tokens,
                                   pod.engine_generated_tokens, pod.engine_requests) < 0:
            raise ValueError("negative pod counter")

    def ingest(self, b: RecordBatch, now: float) -> int:
        h = self.cfg.half_life_s
        with self.lock:
            d = self._deps.get(b.deployment)
            if d is None:
                raise KeyError(f"unknown deployment {b.deployment!r}")
            self.check(b)
            if b.key_versions:
                d.key_versions.update(b.key_versions)
            for t in b.templates:
                st = d.templates.get(t.id)
                if st is None:
                    st = d.templates[t.id] = TemplateStats(t.tenant, t.depth, t.parent, t.root)
                st.sessions[b.replica] = max(st.sessions.get(b.replica, 0), t.sessions)
                st.c.add(now, h, (t.uses, t.losses, t.reloads))
            for a in b.apps:
                st = d.apps.get((a.tenant, a.root, a.turn))
                if st is None:
                    st = d.apps[(a.tenant, a.root, a.turn)] = AppStats()
                if a.at_risk:
                    st.at_risk.add(now, h, a.at_risk)
                if a.returned:
                    st.returned.add(now, h, a.returned)
                st.c.add(now, h, (a.turn_ends, a.tok_first, a.tok_reused, a.tok_reloaded, a.tok_recomputed,
                                  a.tok_unstored))
            for s in b.shape:
                st = d.shape.get((s.tenant, s.root))
                if st is None:
                    st = d.shape[(s.tenant, s.root)] = ShapeStats()
                st.c.add(now, h, (s.requests, s.repeated_tokens, s.computed_tokens, s.offset_sum, s.offset_n))
            for p in b.pieces:
                st = d.pieces.get((p.tenant, p.fp))
                if st is None:
                    st = d.pieces[(p.tenant, p.fp)] = PieceStats(p.tokens)
                st.c.add(now, h, (p.computed,))
            if b.tier is not None or b.policy:
                r = d.replicas.setdefault(b.replica, ReplicaState())
                r.engine = b.engine
                if b.tier is not None:
                    dt = max(0.0, b.tier.end_ts - b.tier.start_ts)
                    r.c.add(now, 600.0, (dt, b.tier.gpu_computed_chunks, b.tier.host_stored_chunks, b.tier.storage_stored_chunks))
                    r.dropped += b.tier.events_dropped
                    r.restarts += b.tier.restarts
                    r.last_ts = b.tier.end_ts
                for name, v in b.policy.items():
                    r.policy[name] = v if name == "degraded" else r.policy.get(name, 0) + v
                if b.policy and "degraded" not in b.policy:
                    r.policy.pop("degraded", None)
            if b.seen and b.seen_m:
                self._add_seen(d, b, now)
            self._add_gain(d, b, now)
            if (len(d.templates) > self.cfg.max_templates or len(d.apps) > self.cfg.max_apps
                    or len(d.shape) > self.cfg.max_apps or len(d.pieces) > self.cfg.max_pieces
                    or len(d.gain) > self.cfg.max_apps):
                self._prune(d, now)
            return len(b.templates) + len(b.apps) + len(b.shape)

    def _add_gain(self, d: Deployment, b: RecordBatch, now: float) -> None:
        """What is left to gain, and the pod's own totals beside it. Both are optional in a batch: a
        collector from before they existed sends neither, and is then left out of both tables."""
        h, computed = self.cfg.half_life_s, 0
        for g in getattr(b, "gain", ()):
            v = g.counts()
            if v is None:
                continue                                    # a layout this analyzer does not know: the pods' totals will show the gap
            st = d.gain.get((g.tenant, g.root))
            if st is None:
                st = d.gain[(g.tenant, g.root)] = GainStats()
            st.c.add(now, h, v)
            computed += gain_computed(v)
        pod = getattr(b, "pod", None)
        if pod is None:
            return
        tpc = d.spec.tokens_per_chunk
        totals = d.pods.get(b.replica)
        if totals is None:
            totals = d.pods[b.replica] = PodTotals()
        totals.refusals_published = pod.refusals_published
        totals.c.add(now, h, (
            computed, (b.tier.gpu_computed_chunks if b.tier is not None else 0) * tpc, pod.unattributed_chunks * tpc,
            computed if pod.engine_read else 0, pod.engine_prompt_tokens, pod.engine_cached_tokens,
            pod.engine_generated_tokens, pod.engine_requests))

    def _add_seen(self, d: Deployment, b: RecordBatch, now: float) -> None:
        cfg = self.cfg
        if d.seen and (d.seen[-1][1].m, d.seen[-1][1].k) != (b.seen_m, b.seen_k):
            d.seen = []                                         # the fleet changed the filter's shape
        if not d.seen or now - d.seen[-1][0] >= cfg.seen_window_s:
            d.seen.append([now, Bloom(b.seen_m, b.seen_k)])
            d.seen = d.seen[-cfg.seen_windows:]
        d.seen[-1][1].set_positions(p for p in unpack_positions(b.seen) if p < b.seen_m)

    def seen_document(self, name: str, now: float) -> dict | None:
        """The fleet's "computed in the last hour" filter, or None if no collector reports one."""
        with self.lock:
            d = self._deps[name]
            live = [f for start, f in d.seen if now - start < self.cfg.seen_window_s * self.cfg.seen_windows]
            if not live:
                return None
            merged = Bloom(live[0].m, live[0].k, bytearray(live[0].bits))
            for f in live[1:]:
                merged.union(f)
        return dict(merged.to_doc(), deployment=name, generated_at=now, expires_at=now + self.cfg.profile_ttl_s)

    def _prune(self, d: Deployment, now: float) -> None:
        """Drop the least-used tenth of every table that is over its limit. A partial sort keeps
        this off the request path's worst case."""
        import heapq
        h = self.cfg.half_life_s

        def trim(table: dict, limit: int, weight) -> None:
            if len(table) > limit:
                for key, _ in heapq.nsmallest(max(1, len(table) // 10), table.items(), key=weight):
                    del table[key]

        trim(d.templates, self.cfg.max_templates, lambda kv: kv[1].c.at(now, h)[0])
        # An application's rows are worth what its sessions did: turns ended plus sessions at risk.
        trim(d.apps, self.cfg.max_apps, lambda kv: kv[1].c.at(now, h)[0] + kv[1].at_risk.at(now, h)[0])
        trim(d.shape, self.cfg.max_apps, lambda kv: kv[1].c.at(now, h)[0])
        trim(d.pieces, self.cfg.max_pieces, lambda kv: kv[1].tokens * kv[1].c.at(now, h)[0])
        trim(d.gain, self.cfg.max_apps, lambda kv: sum(kv[1].c.at(now, h)[:G_UNCLASSED + 1]))

    # -- snapshots -------------------------------------------------------------
    def save(self, path: str) -> None:
        with self.lock:
            blob = {}
            for name, d in self._deps.items():
                blob[name] = {
                    "fingerprint": d.spec.fingerprint().hex(),
                    "key_versions": d.key_versions,
                    "validated": d.validated,
                    "templates": [[pid.hex(), s.tenant, s.depth, s.parent.hex() if s.parent else None,
                                   s.root.hex() if s.root else None, s.sessions, s.c.v, s.c.t]
                                  for pid, s in d.templates.items()],
                    "apps": [[t, r.hex() if r else None, turn, s.at_risk.v, s.at_risk.t, s.returned.v, s.returned.t, s.c.v, s.c.t]
                             for (t, r, turn), s in d.apps.items()],
                    "shape": [[t, r.hex() if r else None, s.c.v, s.c.t] for (t, r), s in d.shape.items()],
                    "pieces": [[t, fp.hex(), s.tokens, s.c.v, s.c.t] for (t, fp), s in d.pieces.items()],
                    "gain": [[t, r.hex() if r else None, s.c.v, s.c.t] for (t, r), s in d.gain.items()],
                    "pods": [[replica, s.refusals_published, s.c.v, s.c.t] for replica, s in d.pods.items()],
                }
        fd, tmp = tempfile.mkstemp(dir=os.path.dirname(os.path.abspath(path)), prefix=".snap.")
        with os.fdopen(fd, "w") as f:
            json.dump(blob, f)
        os.replace(tmp, path)

    def load(self, path: str) -> None:
        if not os.path.exists(path):
            return
        with open(path) as f:
            blob = json.load(f)
        unhex = lambda x: bytes.fromhex(x) if x else None      # noqa: E731
        with self.lock:
            for name, dd in blob.items():
                d = self._deps.get(name)
                if d is None or d.spec.fingerprint().hex() != dd.get("fingerprint"):
                    continue                                    # configuration changed: old IDs do not match
                d.key_versions = dd.get("key_versions", {})
                d.validated = dd.get("validated", {})
                for pid, tenant, depth, parent, root, sessions, v, t in dd["templates"]:
                    st = TemplateStats(tenant, depth, unhex(parent), unhex(root))
                    st.sessions, st.c.v, st.c.t = dict(sessions), list(v), t
                    d.templates[bytes.fromhex(pid)] = st
                for tenant, root, turn, av, at, rv, rt, cv, ct in dd["apps"]:
                    st = AppStats()
                    cv = list(cv) + [0.0] * (len(st.c.v) - len(cv))        # a state file written before a column was added
                    st.at_risk.v, st.at_risk.t, st.returned.v, st.returned.t, st.c.v, st.c.t = list(av), at, list(rv), rt, cv, ct
                    d.apps[(tenant, unhex(root), turn)] = st
                for tenant, root, v, t in dd["shape"]:
                    st = ShapeStats(); st.c.v, st.c.t = list(v), t
                    d.shape[(tenant, unhex(root))] = st
                for tenant, fp, tokens, v, t in dd.get("pieces", []):
                    st = PieceStats(tokens); st.c.v, st.c.t = list(v), t
                    d.pieces[(tenant, bytes.fromhex(fp))] = st
                # Both or neither: the report sets one against the other. A file from before they
                # existed has neither; a row of another width was written with another layout.
                gain = [row for row in dd.get("gain", []) if len(row[2]) == G_WIDTH]
                pods = [row for row in dd.get("pods", []) if len(row[2]) == POD_WIDTH]
                if len(gain) == len(dd.get("gain", [])) and len(pods) == len(dd.get("pods", [])):
                    for tenant, root, v, t in gain:
                        st = GainStats(); st.c.v, st.c.t = list(v), t
                        d.gain[(tenant, unhex(root))] = st
                    for replica, published, v, t in pods:
                        st = PodTotals(); st.refusals_published, st.c.v, st.c.t = bool(published), list(v), t
                        d.pods[replica] = st
