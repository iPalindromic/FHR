"""The collector process: subscribe to the engine's events, account, forward.

Socket roles are the same on both engines: an endpoint without a wildcard (for example
``tcp://127.0.0.1:5557``) makes the engine *connect* its PUB socket, so the collector *binds* the
SUB socket on the pod's loopback address and nothing in the engine listens. One port per rank.
The replay socket is always bound by the engine; the collector connects to it after a gap.

Three things are read here for the report's "what is left to gain, and why", because only a
process in the pod can read them:

* The fleet's "computed before" filter, which the analyzer merges from every pod's reports. A
  chunk that is first on this pod and in that filter was computed somewhere in the fleet within
  the last hour: routed elsewhere, not new. The copy held here is as old as the chain that brings
  it: the other pod's flush (5 s), the analyzer's refresh (30 s) and the pull (60 s). A chunk
  another pod computed less than that long ago (95 s at worst) is still counted as new, so
  "routed elsewhere" is a lower bound. The filter also holds what this pod reported itself, so a
  chunk this collector no longer remembers (it restarted, or lost events) reads as routed
  elsewhere too. A filter's false positives (a chunk read as computed before that was not) add
  to it: the storage tier's write policy accepts the same error.
* The engine's own token counters (``FHR3_ENGINE_METRICS_URL``), so that the analyzer can check
  the report's total against them.
* The chunks FHR's cache policy declined to store, if the policy names them in its stats file.
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import http.client
import http.server
import json
import logging
import os
import ssl
import threading
import time
import urllib.error
import urllib.request
from collections import deque
from dataclasses import dataclass

import msgspec
import zmq

from .. import __version__
from .. import events as ev
from ..bloom import Bloom, pack_positions
from ..ids import DeploymentSpec, ReloadingKeyRing, prefix_id
from ..metrics import CONTENT_TYPE as METRICS_CONTENT_TYPE
from ..metrics import Registry
from ..records import TierSample, encoder
from .classify import ELSEWHERE, FIRST, NEW, RECOMPUTE, Classifier
from .classify import LOST_CAUSES
from .lineage import CLASSES, G_ELSEWHERE, G_LOST, G_UNCLASSED, G_WIDTH, KINDS, N_IDLE, GainRecordBatch, Lineage, PodDelta, Turn
from .requests import RequestGrouper
from .shape import ShapeAnalyzer

log = logging.getLogger("fhr3.collector")

RECENT_BATCHES = 256        # batches per rank whose digests are kept to tell a duplicate from a restart

# Cumulative counters in the vLLM cache policy's stats file that are forwarded as deltas.
POLICY_COUNTERS = ("requests", "stores_skipped", "evicted", "released_evicted", "returns_after_done")

# The engine's own counters the report is checked against. vLLM's names are those of v0.34.0;
# SGLang's are the ones ``configurator/verify.py`` uses and are to be confirmed on the
# deployed version.
ENGINE_COUNTERS = {
    "vllm": {"prompt": "vllm:prompt_tokens_total", "cached": "vllm:prompt_tokens_cached_total",
             "generated": "vllm:generation_tokens_total", "requests": "vllm:request_success_total"},
    "sglang": {"prompt": "sglang:prompt_tokens_total", "cached": "sglang:cached_tokens_total",
               "generated": "sglang:generation_tokens_total", "requests": "sglang:num_requests_total"},
}


def metric_sum(page: str, name: str) -> float:
    """A metric on a Prometheus text page, summed over its label sets; 0 if it is not there."""
    total, n = 0.0, len(name)
    for line in page.splitlines():
        if line.startswith(name) and line[n:n + 1] in ("{", " "):
            try:
                total += float(line.rsplit(None, 1)[1])
            except (ValueError, IndexError):
                continue
    return total


# The policy's counters under the names a monitoring system sees: (key in the stats file, metric, help).
POLICY_COUNTER_METRICS = (
    ("requests", "fhr_policy_requests_total", "Requests FHR's cache policy saw in this engine."),
    ("stores_skipped", "fhr_policy_stores_refused_total", "Writes to host memory the policy refused because nothing held there was worth less."),
    ("evicted", "fhr_policy_evicted_chunks_total", "Chunks the policy removed from host memory to make room."),
    ("released_evicted", "fhr_policy_evicted_released_chunks_total", "Of those, chunks of sessions that had ended or gone idle: the removals FHR aims for."),
    ("returns_after_done", "fhr_policy_returns_after_end_total", "Sessions that came back after the policy had taken them to be over."),
    ("done_marks", "fhr_policy_ended_sessions_total", "Sessions the policy was told had ended."),
    ("templates_aged", "fhr_policy_shared_chunks_released_total", "Chunks shared between sessions that were released after going unused."),
    # written by the reuse-aware policy (FHR 3.1)
    ("loads", "fhr_policy_host_loads_total", "Chunks loaded from host memory back to the GPU: what the tier is kept for."),
    ("evicted_then_needed", "fhr_policy_evicted_then_needed_total", "Chunks the policy had evicted or refused that a later request had to compute again."),
    ("errors", "fhr_policy_errors_total", "Times the policy's own code failed; the request was served without it."),
)
# What is left to gain, under the names the report uses (analyzer/report.py: CAUSES).
GAIN_KIND_LABELS = ("computed_first", "served_from_gpu_memory", "loaded_from_host_or_storage", "computed_again")   # lineage.KINDS, in order
GAIN_CAUSE_LABELS = {"gpu": "evicted_from_gpu_memory", "host": "evicted_from_host_memory", "storage": "evicted_from_storage",
                     "refused": "refused_by_fhr_policy", "never_stored": "never_stored", "reset": "engine_reset"}

# FHR's storage tier inside vLLM (policy/vllm_second_write_tier.py, TierFront.counters): (key in its file, metric, help).
TIER_COUNTER_METRICS = (
    ("lookups", "fhr_tier_lookups_total", "Times the engine asked the storage tier whether it holds a chunk."),
    ("index_hits", "fhr_tier_index_hits_total", "Lookups answered 'held' from the tier's index in memory, without asking the store."),
    ("index_misses", "fhr_tier_index_misses_total", "Lookups answered 'not held' from the tier's index in memory, without asking the store."),
    ("store_lookups", "fhr_tier_store_lookups_total", "Lookups that went to the store itself: one file-system call each."),
    ("guard_refused", "fhr_tier_guard_refused_total", "Lookups answered 'not held' because fetching a chunk took longer than computing it."),
    ("fetches", "fhr_tier_fetches_total", "Loads from the store."),
    ("fetched_chunks", "fhr_tier_fetched_chunks_total", "Chunks loaded from the store."),
    ("fetched_bytes", "fhr_tier_fetched_bytes_total", "Bytes loaded from the store."),
    ("fetch_ms_total", "fhr_tier_fetch_milliseconds_total", "Time spent loading from the store, in milliseconds; over fetched chunks it is the average per chunk."),
    ("fetch_failures", "fhr_tier_fetch_failures_total", "Loads from the store that failed; the chunks were computed instead."),
    ("written", "fhr_tier_written_chunks_total", "Chunks passed on to be written to the store."),
    ("skipped", "fhr_tier_skipped_chunks_total", "Chunks not written to the store: seen for the first time, or already there."),
    ("already_stored", "fhr_tier_already_stored_chunks_total", "Of the chunks not written, those the index showed the store already holds."),
    ("guard_closed", "fhr_tier_guard_closed_total", "Times the tier stopped fetching because the store was slower than the GPU."),
    ("guard_reopened", "fhr_tier_guard_reopened_total", "Times it began fetching again."),
    ("guard_probes", "fhr_tier_guard_probes_total", "Fetches let through while stopped, to see whether the store is fast again."),
    ("chore_errors", "fhr_tier_background_errors_total", "Failures of the tier's background work (reading the index, writing counters)."),
    ("job_id_clashes", "fhr_tier_job_id_clashes_total", "Transfer jobs whose identifier was reused; more than 0 means the counters cannot be trusted."),
)
TIER_GAUGE_METRICS = (
    ("fetch_ms_per_chunk", "fhr_tier_fetch_milliseconds_per_chunk", "Recent time to load one chunk from the store, in milliseconds."),
    ("gpu_compute_ms_per_chunk", "fhr_tier_gpu_compute_milliseconds_per_chunk", "Time the GPU needs to compute one chunk, as configured: the guard's limit."),
    ("guard_on", "fhr_tier_guard_on", "1 if the tier stops fetching when the store is slower than the GPU."),
    ("guard_open", "fhr_tier_guard_open", "1 while the tier fetches from the store, 0 while it has stopped."),
    ("index_on", "fhr_tier_index_on", "1 if the tier answers lookups from an index in memory."),
    ("index_entries", "fhr_tier_index_entries", "Chunks the index knows the store to hold."),
)
POLICY_GAUGE_METRICS = (
    ("sessions", "fhr_policy_sessions", "Sessions the policy currently knows."),
    ("templates", "fhr_policy_shared_chunks", "Chunks currently treated as shared between sessions."),
    ("shared_chunks", "fhr_policy_shared_chunks", "Chunks currently treated as shared between sessions."),
    ("applications", "fhr_policy_applications", "Applications whose shared prompt depth the policy has learned."),
    ("held_chunks", "fhr_policy_held_chunks", "Chunks currently held for a session expected to return."),
    ("over_budget_sessions", "fhr_policy_over_budget_sessions", "Sessions currently over their share of host memory."),
    ("degraded", "fhr_policy_degraded", "1 if the policy orders by idle age only because too few requests carry a session, else 0."),
)


class MetricsServer(threading.Thread):
    """Serves one page of Prometheus text at /metrics, for a scraper."""

    def __init__(self, host: str, port: int, page) -> None:
        super().__init__(daemon=True, name="fhr3-metrics")

        class Handler(http.server.BaseHTTPRequestHandler):
            def do_GET(self) -> None:
                if self.path.split("?", 1)[0] not in ("/metrics", "/healthz"):
                    self.send_error(404)
                    return
                try:
                    body = (page() if self.path.startswith("/metrics") else "ok\n").encode()
                except Exception as e:                      # a scrape must not take the collector down
                    log.error("metrics page failed: %s", e.__class__.__name__)
                    self.send_error(500)
                    return
                self.send_response(200)
                self.send_header("Content-Type", METRICS_CONTENT_TYPE)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, *args) -> None:
                pass

        self.httpd = http.server.ThreadingHTTPServer((host, port), Handler)
        self.port = self.httpd.server_address[1]

    def run(self) -> None:
        self.httpd.serve_forever(poll_interval=0.5)

    def stop(self) -> None:
        self.httpd.shutdown()
        self.httpd.server_close()


@dataclass
class CollectorConfig:
    deployment: DeploymentSpec
    replica: str
    analyzer_url: str                                # https://fhr3-analyzer.<ns>.svc:8443
    keys_path: str = "/var/run/secrets/fhr3/keys.json"
    bind_host: str = "127.0.0.1"
    connect: bool = False                            # True when the engine binds (a cache-aware router also subscribes)
    base_port: int = 5557
    # vLLM adds a data-parallel rank's number to both ports, so the two ranges must not meet:
    # with 5557 and 5558, rank 1 would publish its events on rank 0's replay port.
    replay_base_port: int | None = 5657
    ranks: int = 1
    topic: str = ""
    hash_form: str = "int64"
    flush_s: float = 5.0
    k_sessions: int = 20
    shape: bool = False                              # prompt-shape analysis (decodes token IDs in the pod)
    capture_path: str | None = None                  # hashed request chains for replay; capture replica only
    tls_ca: str | None = None
    tls_cert: str | None = None
    tls_key: str | None = None
    max_backlog: int = 60                            # unsent batches kept while the analyzer is away
    table_path: str | None = None                    # where to keep the return table for the vLLM policy
    seen_filter_bits: int = 0                        # 0 = off; else the Bloom size shared by the fleet
    seen_filter_path: str | None = None              # where to keep the fleet's filter for the storage tier
    turn_gap_s: float = 5.0                          # idle time that separates two turns of a session
    run_link_s: float = 2.0                          # store events of one request arrive within this of each other
    tail_slack: int = 0                              # 1 only when replaying a trace whose last chunk is a partial block
    event_dump_path: str | None = None               # staging only: raw engine events, to re-run the collector offline
    policy_stats_path: str | None = None             # counters file written by the vLLM cache policy
    engine_metrics_url: str | None = None            # the engine's /metrics in this pod, to check the report against
    tier_stats_path: str | None = None               # counters file written by FHR's storage tier inside vLLM
    metrics_port: int = 0                            # serve /metrics (Prometheus text) on this port; 0: do not
    metrics_host: str = "0.0.0.0"
    # After events are lost for good (more than the engine can replay), a rank's output pauses for
    # this long: what the engine holds is unknown, and requests would be taken for new sessions and
    # written to the capture with part of their prompt missing. The pause itself costs the capture
    # every request of that rank while it lasts, so an operator may prefer a shorter one.
    refill_window_s: float = 600.0

    def __post_init__(self) -> None:
        if self.ranks < 1:
            raise ValueError("FHR3_RANKS must be at least 1")
        r = self.replay_base_port
        if r is not None and self.base_port < r + self.ranks and r < self.base_port + self.ranks:
            raise ValueError(
                f"event ports {self.base_port}..{self.base_port + self.ranks - 1} and replay ports "
                f"{r}..{r + self.ranks - 1} overlap: the engine adds each rank's number to both, so "
                f"set FHR3_REPLAY_PORT (and the engine's replay_endpoint) at least {self.ranks} above or below "
                "FHR3_EVENTS_PORT")

    @classmethod
    def from_env(cls) -> "CollectorConfig":
        e = os.environ
        with open(e["FHR3_DEPLOYMENT_FILE"]) as f:
            spec = DeploymentSpec.from_dict(json.load(f))
        return cls(
            deployment=spec,
            replica=e.get("FHR3_REPLICA", os.uname().nodename),
            analyzer_url=e["FHR3_ANALYZER_URL"],
            keys_path=e.get("FHR3_KEYS_PATH", cls.keys_path),
            connect=e.get("FHR3_EVENTS_CONNECT", "") == "1",
            base_port=int(e.get("FHR3_EVENTS_PORT", 5557)),
            replay_base_port=int(e["FHR3_REPLAY_PORT"]) if e.get("FHR3_REPLAY_PORT") else None,
            ranks=int(e.get("FHR3_RANKS", max(1, spec.data_parallel))),
            hash_form=e.get("FHR3_HASH_FORM", "int64"),
            k_sessions=int(e.get("FHR3_K_SESSIONS", 20)),
            shape=e.get("FHR3_SHAPE", "") == "1",
            capture_path=e.get("FHR3_CAPTURE_PATH"),
            tls_ca=e.get("FHR3_TLS_CA"), tls_cert=e.get("FHR3_TLS_CERT"), tls_key=e.get("FHR3_TLS_KEY"),
            table_path=e.get("FHR3_RETURN_TABLE_PATH"),
            seen_filter_bits=int(e.get("FHR3_SEEN_FILTER_BITS", 0)),
            seen_filter_path=e.get("FHR3_SEEN_FILTER_PATH"),
            turn_gap_s=float(e.get("FHR3_TURN_GAP_S", cls.turn_gap_s)),
            run_link_s=float(e.get("FHR3_RUN_LINK_S", cls.run_link_s)),
            tail_slack=int(e.get("FHR3_TAIL_SLACK", cls.tail_slack)),
            event_dump_path=e.get("FHR3_EVENT_DUMP_PATH"),
            policy_stats_path=e.get("FHR3_POLICY_STATS_PATH"),
            engine_metrics_url=e.get("FHR3_ENGINE_METRICS_URL") or None,
            tier_stats_path=e.get("FHR3_TIER_STATS_PATH") or None,
            metrics_port=int(e.get("FHR3_METRICS_PORT", 0)),
            metrics_host=e.get("FHR3_METRICS_HOST", "0.0.0.0"),
            refill_window_s=float(e.get("FHR3_REFILL_WINDOW_S", cls.refill_window_s)),
        )


class Forwarder:
    """Posts record batches to the analyzer over (mutual) TLS.

    ``send`` returns True when the batch was accepted. After a False, ``rejected`` says whether
    the analyzer refused the batch itself (it will never be accepted, so it must not be sent
    again) or could not be reached or was not ready (send it again later).
    """

    def __init__(self, url: str, ca: str | None, cert: str | None, key: str | None):
        self.url = url.rstrip("/") + "/v1/records"
        self.rejected = False
        self._ctx = None
        if url.startswith("https://"):
            self._ctx = ssl.create_default_context(cafile=ca)
            if cert and key:
                self._ctx.load_cert_chain(cert, key)

    def send(self, body: bytes) -> bool:
        req = urllib.request.Request(self.url, data=body, method="POST",
                                     headers={"Content-Type": "application/msgpack"})
        self.rejected = False
        try:
            with urllib.request.urlopen(req, timeout=5, context=self._ctx) as r:
                return 200 <= r.status < 300
        except urllib.error.HTTPError as e:
            self.rejected = e.code in (400, 413)                         # the batch itself is unacceptable
            log.warning("forward failed: HTTP %d", e.code)
            return False
        except (OSError, http.client.HTTPException) as e:                # also a peer that does not speak HTTP
            log.warning("forward failed: %s", e.__class__.__name__)      # never log payloads
            return False


class TablePuller(threading.Thread):
    """Keeps one of the analyzer's documents on a file in the pod, for the engine-side plug-ins:
    the return table (the vLLM policy's starting estimate) or the seen filter (storage writes).
    ``on_doc`` is handed each new document as well; ``path`` may then be None (no file)."""

    def __init__(self, url: str, deployment: str, path: str | None, ctx: ssl.SSLContext | None, every_s: float = 60.0,
                 kind: str = "return-table", on_doc=None):
        super().__init__(daemon=True, name=f"fhr3-{kind}")
        from urllib.parse import quote
        self.url = url.rstrip("/") + f"/v1/{kind}?deployment=" + quote(deployment)
        self.path, self.ctx, self.every_s = path, ctx, every_s
        self._on_doc = on_doc
        self._etag: str | None = None
        self._stop_ev = threading.Event()

    def once(self) -> str:
        req = urllib.request.Request(self.url)
        if self._etag:
            req.add_header("If-None-Match", self._etag)
        try:
            with urllib.request.urlopen(req, timeout=5, context=self.ctx) as r:
                body = r.read()
                doc = json.loads(body)                    # never write a table that does not parse
                if self.path:
                    tmp = self.path + ".tmp"
                    with open(tmp, "wb") as f:
                        f.write(body)
                    os.replace(tmp, self.path)
                if self._on_doc is not None:
                    self._on_doc(doc)
                self._etag = r.headers.get("ETag")
                return "updated"
        except urllib.error.HTTPError as e:
            return "unchanged" if e.code == 304 else f"http {e.code}"
        except (OSError, ValueError, http.client.HTTPException) as e:
            return f"error {e.__class__.__name__}"        # keep the current file; it expires on its own

    def run(self) -> None:
        while not self._stop_ev.is_set():
            self.once()
            self._stop_ev.wait(self.every_s)

    def stop(self) -> None:
        self._stop_ev.set()


class Collector:
    def __init__(self, cfg: CollectorConfig, forwarder=None, clock=time.time):
        self.cfg = cfg
        self._clock = clock
        spec = cfg.deployment
        self._fp = spec.fingerprint()
        self._keys = ReloadingKeyRing(cfg.keys_path)
        self._decode = ev.decoder(spec.engine, with_tokens=cfg.shape)
        self.classifier = Classifier(spec, lambda: self._keys.get(clock()), hash_form=cfg.hash_form, clock=clock,
                                     refill_window_s=cfg.refill_window_s)
        self._capture = open(cfg.capture_path, "a", buffering=1) if cfg.capture_path else None
        self.shape = ShapeAnalyzer(k_sessions=cfg.k_sessions) if cfg.shape else None
        self.lineage = Lineage(spec.tokens_per_chunk, k_sessions=cfg.k_sessions, turn_gap_s=cfg.turn_gap_s,
                               tail_slack=cfg.tail_slack, on_turn=self._on_turn, on_close=self._on_close, clock=clock)
        self.grouper = RequestGrouper(cfg.run_link_s)
        # Raw events hold raw hashes and salts (and token IDs with shape analysis on). The dump
        # is for checking the collector against a staging engine, never for production.
        self._dump = open(cfg.event_dump_path, "a", buffering=1) if cfg.event_dump_path else None
        self.forwarder = forwarder or Forwarder(cfg.analyzer_url, cfg.tls_ca, cfg.tls_cert, cfg.tls_key)
        self._backlog: deque[bytes] = deque(maxlen=cfg.max_backlog)
        ctx = getattr(self.forwarder, "_ctx", None)
        self.pullers = []
        if cfg.table_path:
            self.pullers.append(TablePuller(cfg.analyzer_url, spec.name, cfg.table_path, ctx))
        if cfg.seen_filter_path or cfg.seen_filter_bits:
            # With a filter of its own to report to, this collector also asks the fleet's.
            self.pullers.append(TablePuller(cfg.analyzer_url, spec.name, cfg.seen_filter_path, ctx, kind="seen-filter",
                                            on_doc=self.set_fleet_filter if cfg.seen_filter_bits else None))
        self._bloom = Bloom(cfg.seen_filter_bits) if cfg.seen_filter_bits else None
        self._seen_pos: set[int] = set()
        self._fleet: tuple[Bloom, float] | None = None        # the fleet's filter and when this copy expires
        self._last_seq: dict[int, int] = {}
        # After a replay, batches the replay already delivered still arrive on the live socket.
        # Per rank: (sequence that revealed the gap, highest sequence the replay delivered).
        self._replayed: dict[int, tuple[int, int]] = {}
        self._digests: dict[int, dict[int, bytes]] = {}       # rank -> sequence -> digest of recent batches
        self._dropped = 0
        self._restarts = 0
        self.batches_rejected = 0                             # record batches the analyzer refused for good
        # Running totals for /metrics. (_dropped and _restarts above start over with every flush.)
        self.totals = {"event_batches": 0, "event_batches_lost": 0, "engine_restarts": 0, "record_batches_sent": 0}
        self._gain_total = [0] * G_WIDTH                      # what is left to gain since the collector started (lineage's layout)
        self._started = clock()
        self._policy_prev: dict[str, int] = {}
        self._refused_total: int | None = None                # refusals the policy had published at the last look
        self._refusals_published = False
        self._engine_prev: dict[str, int] | None = None       # the engine's counters at the last successful read
        self._window_start = clock()
        self._stop = threading.Event()
        self.ctx = zmq.Context.instance()

    # -- identifiers -----------------------------------------------------------
    def _id(self, tenant: str, raw: bytes) -> bytes | None:
        key = self._keys.get(self._clock()).current(tenant)
        return prefix_id(key.key, self._fp, raw) if key is not None else None

    def _session_id(self, tenant: str, session: str) -> str | None:
        key = self._keys.get(self._clock()).current(tenant)
        if key is None:
            return None
        # A session the collector numbered itself ("l:17") is this replica's own: two replicas
        # count from one, so the replica goes into the ID or their captures cannot be merged.
        # A session the engine named ("x:tenant:id") is the same session on every replica.
        scope = b"" if session.startswith("x:") else self.cfg.replica.encode() + b"\0"
        return hmac.new(key.key, b"session:" + scope + session.encode(), hashlib.sha256).hexdigest()[:32]

    def _on_close(self, session: str, turn: int, anchor: bytes | None) -> None:
        if self.shape is not None and turn == 1:
            self.shape.close(session, anchor)

    def _on_turn(self, t: Turn) -> None:
        if self._capture is None:
            return
        ids = [self._id(t.tenant, raw) for raw in t.chain]
        sid = self._session_id(t.tenant, t.session)
        if sid is None or any(i is None for i in ids):
            return
        self._capture.write(json.dumps({"ts": t.ts, "tenant": t.tenant, "session": sid, "turn": t.turn,
                                        "chain": [i.hex() for i in ids]}) + "\n")

    # -- sockets ---------------------------------------------------------------
    def _bind_subs(self) -> list[tuple[int, zmq.Socket]]:
        subs = []
        for rank in range(self.cfg.ranks):
            s = self.ctx.socket(zmq.SUB)
            s.setsockopt(zmq.RCVHWM, 100_000)
            s.setsockopt_string(zmq.SUBSCRIBE, self.cfg.topic)
            endpoint = f"tcp://{self.cfg.bind_host}:{self.cfg.base_port + rank}"
            # Normally the engine connects and the collector binds on loopback. If the engine's
            # publisher binds instead, because a router subscribes to it too, connect as a second
            # subscriber: events then already leave the pod, by the operator's choice.
            s.connect(endpoint) if self.cfg.connect else s.bind(endpoint)
            subs.append((rank, s))
        return subs

    def _replay(self, rank: int, start_seq: int) -> int | None:
        """Fetch missed batches from the engine's replay socket. Returns the first sequence
        number it delivered, or None if it delivered nothing."""
        if self.cfg.replay_base_port is None:
            return None
        d = self.ctx.socket(zmq.DEALER)
        d.setsockopt(zmq.LINGER, 0)
        d.connect(f"tcp://{self.cfg.bind_host}:{self.cfg.replay_base_port + rank}")
        try:
            d.send_multipart((b"", start_seq.to_bytes(8, "big")))
            first = None
            while d.poll(2000):
                frames = d.recv_multipart()
                if len(frames) != 4:
                    continue
                _, _topic, seq_b, payload = frames
                if seq_b == ev.END_SEQ:
                    break
                seq = int.from_bytes(seq_b, "big")
                if seq < start_seq:
                    continue
                if first is None:
                    first = seq
                self.handle(rank, seq, payload, replaying=True)
            return first
        finally:
            d.close()

    # -- processing ------------------------------------------------------------
    def handle(self, rank: int, seq: int, payload: bytes, replaying: bool = False) -> None:
        self.totals["event_batches"] += 1
        if self._dump is not None:
            self._dump.write(json.dumps({"t": self._clock(), "rank": rank, "seq": seq, "replaying": replaying,
                                         "payload": base64.b64encode(payload).decode()}) + "\n")
        last = self._last_seq.get(rank)
        digest = hashlib.blake2b(payload, digest_size=8).digest()
        recent = self._digests.setdefault(rank, {})
        restarted = False
        if last is not None and seq <= last:
            window = self._replayed.get(rank)
            if replaying or (window is not None and window[0] <= seq <= window[1]) or recent.get(seq) == digest:
                return                                    # duplicate: already delivered, live or by a replay
            # The sequence went backwards with a batch not seen before: the engine restarted,
            # with an empty cache and a new publisher that counts from the start again.
            self._restarts += 1
            self.totals["engine_restarts"] += 1
            self._replayed.pop(rank, None)
            recent.clear()
            self.classifier.mark_restart(rank)
            log.warning("event sequence of rank %d started over (%d after %d): engine restart", rank, seq, last)
            last = self._last_seq[rank] = -1
            restarted = True
        if last is not None and seq > last + 1 and not replaying:
            first = self._replay(rank, last + 1)
            high = self._last_seq.get(rank, last)
            if first is not None:
                self._replayed[rank] = (seq, high)
            missing = (first if first is not None else seq) - last - 1
            if missing > 0:                               # the replay did not reach back far enough
                self._dropped += missing
                self.totals["event_batches_lost"] += missing
                if not restarted:
                    # After a restart the cache was empty, so stores that were missed cannot be
                    # taken for something else later. In a running engine they can: pause.
                    self.classifier.mark_gap(rank)
                log.warning("lost %d event batches on rank %d", missing, rank)
            if high >= seq:
                return                                    # the replay already delivered this batch
        if not replaying:
            window = self._replayed.get(rank)
            if window is not None and seq > window[1]:
                del self._replayed[rank]                  # past what the replay delivered
        self._last_seq[rank] = max(seq, self._last_seq.get(rank, -1))
        recent[seq] = digest
        if len(recent) > RECENT_BATCHES:
            del recent[next(iter(recent))]
        try:
            batch = self._decode(payload)
        except (msgspec.DecodeError, msgspec.ValidationError, ValueError, TypeError) as e:
            # What the batch stored and removed is unknown: the same as losing it.
            self._dropped += 1
            self.totals["event_batches_lost"] += 1
            self.classifier.mark_gap(rank)
            log.error("undecodable event batch on rank %d: %s", rank, e.__class__.__name__)   # never its contents
            return
        for run in self.classifier.process(batch):
            if self._bloom is not None:
                fkey = self._keys.get(self._clock()).filter_key
                if fkey is not None:
                    fleet = self._fleet_bits()
                    for c in run:                         # what this replica had to compute
                        if c.kind in (FIRST, RECOMPUTE):
                            pos = self._bloom.positions(prefix_id(fkey, self._fp, c.raw))
                            if c.kind == FIRST and fleet is not None:
                                # First on this pod. Had the fleet computed it before? Asked before this
                                # pod's own report of it is added.
                                c.cause = ELSEWHERE if all(fleet[q >> 3] & (1 << (q & 7)) for q in pos) else NEW
                            self._seen_pos.update(pos)
            for request in self.grouper.add(run):         # held until the request's events are all in
                self._account(request)

    # -- the fleet's filter ----------------------------------------------------
    def set_fleet_filter(self, doc: dict) -> None:
        """Keep the analyzer's "computed before" filter (the puller's thread calls this). Costs the
        filter's size in memory: 1 MiB for 8,388,608 bits."""
        try:
            self._fleet = (Bloom.from_doc(doc), float(doc.get("expires_at", 0.0)))
        except (KeyError, ValueError, TypeError):
            pass                                          # keep the copy in hand; it expires on its own

    def _fleet_bits(self) -> bytearray | None:
        """The fleet filter's bits if a current copy of this collector's shape is held, else None."""
        held = self._fleet
        if held is None or self._clock() > held[1] or (held[0].m, held[0].k) != (self._bloom.m, self._bloom.k):
            return None
        return held[0].bits

    def _account(self, run: list) -> None:
        """One request: every chunk it stored, in prompt order."""
        who = self.lineage.observe_run(run)
        if who is None or self.shape is None or who[1] != 1:
            return
        for c in run:                                     # first turns only: what had to be computed
            if c.tokens and c.kind in (FIRST, RECOMPUTE):
                self.shape.feed(who[0], c.tenant, run[0].parent, c.tokens)   # the anchor is refined when the turn ends

    def _policy_delta(self) -> dict[str, int]:
        """Counters of the engine-side cache policy since the last flush, from the file it writes."""
        path = self.cfg.policy_stats_path
        if not path:
            return {}
        self._refusals_published = False
        try:
            with open(path) as f:
                doc = json.load(f)
            cur = {k: int(doc[k]) for k in POLICY_COUNTERS if isinstance(doc.get(k), (int, float))}
        except (OSError, ValueError, AttributeError):
            return {}
        self._refusals_published = self._take_refused(doc.get("refused"))
        prev = self._policy_prev
        if any(cur.get(k, 0) < v for k, v in prev.items()):
            prev = {}                                     # the engine restarted: its counters started over
        self._policy_prev = cur
        out = {k: v - prev.get(k, 0) for k, v in cur.items() if v - prev.get(k, 0) > 0}
        if doc.get("degraded") is True:
            out["degraded"] = 1
        return out

    def _take_refused(self, pub) -> bool:
        """Pass on the chunks the policy declined to store since the last look. True if it names them.

        The policy writes, in its stats file: ``"refused": {"total": N, "hash_bytes": B, "hashes": "<base64>"}``,
        where ``total`` counts every chunk it has declined since the engine started and ``hashes`` is the
        block hashes of the most recent of them, oldest first, ``B`` bytes each (the hash as the policy
        holds it, or its last 8 bytes). Both of FHR's policies write it from FHR 3.1 on
        (``fhr3.policy.refusals``); with an older policy a refused chunk cannot be told from one the
        engine never wrote, and is counted as that.
        """
        if not isinstance(pub, dict):
            return False
        try:
            total, width = int(pub["total"]), int(pub.get("hash_bytes", 8))
            blob = base64.b64decode(pub["hashes"])
        except (KeyError, ValueError, TypeError):
            return False
        if width <= 0 or len(blob) % width:
            return False
        prev = self._refused_total
        fresh = total if prev is None or total < prev else total - prev     # counted from zero again: the engine restarted
        self._refused_total = total
        n = len(blob) // width
        self.classifier.mark_refused(blob[i * width:(i + 1) * width] for i in range(n - min(fresh, n), n))
        return True

    def _engine_delta(self) -> tuple[dict[str, int], bool]:
        """The engine's own token counters since the last successful read, and whether they cover
        this window. The first read only sets the starting point. A read that fails loses nothing:
        the next one covers both windows. A counter that went down means the engine restarted, and
        that read is a new starting point: what the engine counted between its restart and the read
        (one flush interval at most) is given up, rather than risk adding a whole count twice."""
        url, prev = self.cfg.engine_metrics_url, self._engine_prev
        if not url:
            return {}, False
        try:
            with urllib.request.urlopen(url, timeout=2) as r:
                page = r.read().decode("utf-8", "replace")
            cur = {k: int(metric_sum(page, name)) for k, name in ENGINE_COUNTERS[self.cfg.deployment.engine].items()}
        except (OSError, ValueError, OverflowError, http.client.HTTPException):   # not reachable, or not a counter page
            return {}, prev is not None
        self._engine_prev = cur
        if prev is None:
            return {}, False
        if any(cur[k] < prev[k] for k in cur):
            return {}, True
        return {k: cur[k] - prev[k] for k in cur}, True

    def flush(self, final: bool = False) -> None:
        now = self._clock()
        for request in self.grouper.take(now, everything=final):
            self._account(request)
        self.lineage.sweep(now)
        templates, apps = self.lineage.take(self._id)
        ring = self._keys.get(now)
        shape, pieces = [], []
        if self.shape is not None:
            shape = self.shape.take(lambda tenant, raw: self.lineage.application(tenant, raw, self._id))
            pieces = self.shape.take_pieces(lambda tenant: getattr(ring.current(tenant), "key", None))
        computed, host, storage = self.classifier.take_counters()
        policy = self._policy_delta()
        engine, covered = self._engine_delta()
        batch = GainRecordBatch(
            deployment=self.cfg.deployment.name, replica=self.cfg.replica, engine=self.cfg.deployment.engine,
            templates=templates, apps=apps, shape=shape, pieces=pieces,
            tier=TierSample(self._window_start, now, computed, host, storage, self._dropped, self._restarts),
            key_versions={t: ring.current(t).version for t in ring.tenants()},
            policy=policy,
            gain=self._count_gain(self.lineage.take_gain()),
            pod=PodDelta(
                unattributed_chunks=self.classifier.take_unattributed(), engine_read=covered,
                engine_prompt_tokens=engine.get("prompt", 0), engine_cached_tokens=engine.get("cached", 0),
                engine_generated_tokens=engine.get("generated", 0), engine_requests=engine.get("requests", 0),
                refusals_published=self._refusals_published),
        )
        if self._bloom is not None and self._seen_pos:
            batch.seen, batch.seen_m, batch.seen_k = pack_positions(self._seen_pos), self._bloom.m, self._bloom.k
            self._seen_pos = set()
        self._window_start, self._dropped, self._restarts = now, 0, 0
        self._backlog.append(encoder.encode(batch))
        while self._backlog:
            if not self.forwarder.send(self._backlog[0]):
                if not getattr(self.forwarder, "rejected", False):
                    break                                 # the analyzer is away: keep everything, try later
                self.batches_rejected += 1                # refused for good: do not let it block the rest
                log.error("the analyzer refused a record batch; dropped")
            else:
                self.totals["record_batches_sent"] += 1
            self._backlog.popleft()

    def _count_gain(self, rows: list) -> list:
        """Add what is left to gain in this window to the totals the monitoring page shows."""
        total = self._gain_total
        for row in rows:
            counts = row.counts()
            if counts is not None:
                for i, n in enumerate(counts):
                    total[i] += n
        return rows

    # -- for monitoring systems -----------------------------------------------------
    def metrics_page(self) -> str:
        """This server's FHR counters in the Prometheus text format (fhr3.metrics).

        Two groups. ``fhr_collector_*``: what the collector received from the engine and passed
        on. ``fhr_policy_*``: what FHR's cache policy inside the engine did, read from the file
        the policy writes; ``fhr_policy_active`` is 1 while that file is being written, which is
        how a dashboard shows from when FHR's policy was deciding what this server keeps.
        """
        r, spec, now = Registry(), self.cfg.deployment, self._clock()
        r.gauge("fhr_collector_info", "Constant 1; the labels describe this collector.", ("deployment", "engine", "replica", "version")).set(
            1, (spec.name, spec.engine, self.cfg.replica or "", __version__))
        r.gauge("fhr_collector_start_time_seconds", "When this collector started, as a Unix time.").set(self._started)
        t = self.totals
        r.counter("fhr_collector_event_batches_total", "Batches of cache events received from the engine.").set(t["event_batches"])
        r.counter("fhr_collector_event_batches_lost_total", "Batches of cache events that were lost and could not be replayed.").set(t["event_batches_lost"])
        r.counter("fhr_collector_engine_restarts_total", "Times the engine's event sequence started over.").set(t["engine_restarts"])
        r.counter("fhr_collector_record_batches_sent_total", "Batches of hashed records delivered to FHR's analyzer.").set(t["record_batches_sent"])
        r.counter("fhr_collector_record_batches_rejected_total", "Batches of records the analyzer refused.").set(self.batches_rejected)
        r.gauge("fhr_collector_backlog_batches", "Batches of records waiting for the analyzer to be reachable.").set(len(self._backlog))
        g, kinds = self._gain_total, len(KINDS)
        how = r.counter("fhr_collector_tokens_total",
                        "Tokens in the KV blocks this pod's requests used, by how the pod obtained them. computed_first: never computed "
                        "on this pod before. computed_again: computed here before and lost (see fhr_collector_tokens_computed_again_total). "
                        "loaded_from_host_or_storage and served_from_gpu_memory: reused. Whole KV blocks only; generated answers included.", ("how",))
        for k, label in enumerate(GAIN_KIND_LABELS):
            how.set(sum(g[c * kinds + k] for c in range(len(CLASSES))) + (g[G_UNCLASSED] if label == "served_from_gpu_memory" else 0), (label,))
        again = r.counter("fhr_collector_tokens_computed_again_total",
                          "Tokens this pod computed although it had computed them before, by why they were no longer there. "
                          "This is what a cache setting can still avoid on this pod.", ("cause",))
        for i, cause in enumerate(LOST_CAUSES):
            again.set(sum(g[G_LOST + i * N_IDLE:G_LOST + (i + 1) * N_IDLE]), (GAIN_CAUSE_LABELS[cause],))
        r.counter("fhr_collector_tokens_computed_elsewhere_total",
                  "Of the tokens computed first on this pod, those another pod of the fleet had computed within the last hour: "
                  "what routing can still avoid. 0 unless the fleet filter is on (FHR3_SEEN_FILTER_BITS).").set(g[G_ELSEWHERE])
        self._tier_metrics(r, now)
        doc = None
        if self.cfg.policy_stats_path:
            try:
                with open(self.cfg.policy_stats_path) as f:
                    doc = json.load(f)
            except (OSError, ValueError):
                doc = None
        age = now - doc["written_at"] if isinstance(doc, dict) and isinstance(doc.get("written_at"), (int, float)) else None
        r.gauge("fhr_policy_active", "1 while FHR's cache policy in this engine is writing its counters (within the last two minutes), else 0.").set(
            1 if age is not None and age < 120.0 else 0)
        if isinstance(doc, dict):
            if age is not None:
                r.gauge("fhr_policy_stats_age_seconds", "Age of the counters below.").set(round(age, 3))
            for key, name, text in POLICY_COUNTER_METRICS:
                if isinstance(doc.get(key), (int, float)):
                    r.counter(name, text).set(int(doc[key]))
            for key, name, text in POLICY_GAUGE_METRICS:
                if isinstance(doc.get(key), (int, float, bool)):
                    r.gauge(name, text).set(int(doc[key]))
        return r.render()

    def _tier_metrics(self, r: Registry, now: float) -> None:
        """``fhr_tier_*``: what FHR's storage tier inside vLLM did, from the file it writes (FHR3_TIER_STATS_PATH)."""
        if not self.cfg.tier_stats_path:
            return
        try:
            with open(self.cfg.tier_stats_path) as f:
                doc = json.load(f)
        except (OSError, ValueError):
            doc = None
        age = now - doc["written_at"] if isinstance(doc, dict) and isinstance(doc.get("written_at"), (int, float)) else None
        r.gauge("fhr_tier_active", "1 while FHR's storage tier in this engine is writing its counters (within the last minute), else 0.").set(
            1 if age is not None and age < 60.0 else 0)
        if not isinstance(doc, dict):
            return
        if age is not None:
            r.gauge("fhr_tier_stats_age_seconds", "Age of the counters below.").set(round(age, 3))
        for key, name, text in TIER_COUNTER_METRICS:
            if isinstance(doc.get(key), (int, float)) and not isinstance(doc.get(key), bool):
                r.counter(name, text).set(doc[key] if isinstance(doc[key], int) else round(doc[key], 3))
        for key, name, text in TIER_GAUGE_METRICS:
            if isinstance(doc.get(key), (int, float)):
                r.gauge(name, text).set(doc[key] if isinstance(doc[key], float) else int(doc[key]))

    def _flush_guarded(self, final: bool = False) -> None:
        try:
            self.flush(final)
        except Exception as e:                            # a flush that fails must not stop the collector
            log.error("flush failed: %s", e.__class__.__name__)

    def run(self) -> None:
        subs = self._bind_subs()
        poller = zmq.Poller()
        for _, s in subs:
            poller.register(s, zmq.POLLIN)
        by_sock = {s: rank for rank, s in subs}
        next_flush = self._clock() + self.cfg.flush_s
        log.info("collector bound %d rank socket(s) on %s", len(subs), self.cfg.bind_host)
        for p in self.pullers:
            p.start()
        served = MetricsServer(self.cfg.metrics_host, self.cfg.metrics_port, self.metrics_page) if self.cfg.metrics_port else None
        if served is not None:
            served.start()
            log.info("collector serves /metrics on port %d", self.cfg.metrics_port)
        try:
            while not self._stop.is_set():
                for sock, _ in poller.poll(timeout=200):
                    frames = sock.recv_multipart()
                    if len(frames) != 3:
                        continue
                    _topic, seq_b, payload = frames
                    try:
                        self.handle(by_sock[sock], ev.decode_seq(seq_b), payload)
                    except Exception as e:                # never log event contents
                        log.error("bad event batch: %s", e.__class__.__name__)
                if self._clock() >= next_flush:
                    self._flush_guarded()
                    next_flush = self._clock() + self.cfg.flush_s
        finally:
            self._flush_guarded(final=True)
            if served is not None:
                served.stop()
            for p in self.pullers:
                p.stop()
            for f in (self._capture, self._dump):
                if f is not None:
                    f.close()
            for _, s in subs:
                s.close(linger=0)

    def stop(self) -> None:
        self._stop.set()
