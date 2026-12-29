"""The analyzer's HTTP API.

* ``POST /v1/records``                      msgpack ``RecordBatch`` from collectors, with or without the
                                            optional ``gain`` and ``pod`` fields (``collector.lineage``)
* ``GET  /v1/profiles?deployment=NAME``     application profiles for the signal adapter (ETag)
* ``GET  /v1/return-table?deployment=NAME`` pooled return counts for the vLLM policy (ETag)
* ``GET  /v1/seen-filter?deployment=NAME``  Bloom filter of chunks the fleet computed recently (ETag)
* ``GET  /v1/report?deployment=NAME[&tenant=T][&limit=N][&format=md]``
* ``GET  /healthz``

With ``tls_ca`` set, clients must present a certificate signed by that CA. Reports are access
controlled: the certificate's common name is looked up in ``readers`` to find the tenants the
caller may read (``"*"`` for the platform view). Without TLS, reports are refused unless
``insecure_reports`` is set, which is for local development only.

``agents`` narrows who may post records and fetch the three documents: when it is not empty,
only certificates with one of those common names may (collectors and signal adapters). Empty,
any client that passed the TLS check may, which is every holder of a certificate from the CA.

The TLS handshake runs in the connection's own thread with a time limit, so a client that
connects and says nothing holds one thread and nobody else.
"""

from __future__ import annotations

import hashlib
import json
import logging
import ssl
import threading
import time
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

import msgspec

from ..collector.lineage import gain_batch_decoder
from ..ids import DeploymentSpec
from .profiles import profiles_document, return_table
from .report import render_markdown, report
from .state import AnalyzerConfig, AnalyzerState

log = logging.getLogger("fhr3.analyzer")
MAX_BODY = 32 * 1024 * 1024
HANDSHAKE_TIMEOUT_S = 10.0
IO_TIMEOUT_S = 30.0


@dataclass
class ServiceConfig:
    host: str = "127.0.0.1"
    port: int = 8443
    deployments: list = field(default_factory=list)           # DeploymentSpec
    apps: dict = field(default_factory=dict)                  # deployment -> {name: {"tenant": t, "root": hex}}
    analyzer: AnalyzerConfig = field(default_factory=AnalyzerConfig)
    readers: dict = field(default_factory=dict)               # certificate CN -> ["*"] or [tenant, ...]
    agents: list = field(default_factory=list)                # certificate CNs of collectors and adapters; [] = any
    insecure_reports: bool = False
    refresh_s: float = 30.0
    snapshot_path: str | None = None
    snapshot_every_s: float = 300.0
    tls_cert: str | None = None
    tls_key: str | None = None
    tls_ca: str | None = None

    @classmethod
    def load(cls, path: str) -> "ServiceConfig":
        with open(path) as f:
            d = json.load(f)
        deps = [DeploymentSpec.from_dict(x) for x in d.pop("deployments", [])]
        analyzer = AnalyzerConfig(**d.pop("analyzer", {}))
        return cls(deployments=deps, analyzer=analyzer, **d)


class AnalyzerService:
    def __init__(self, cfg: ServiceConfig, clock=time.time):
        self.cfg, self.clock = cfg, clock
        self.state = AnalyzerState(cfg.analyzer)
        for spec in cfg.deployments:
            names = {(a["tenant"], bytes.fromhex(a["root"])): name for name, a in cfg.apps.get(spec.name, {}).items()}
            self.state.register(spec, names)
        if cfg.snapshot_path:
            self.state.load(cfg.snapshot_path)
        self._docs: dict[tuple, tuple[str, bytes]] = {}       # (kind, deployment) -> (etag, body)
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self.httpd: ThreadingHTTPServer | None = None

    def refresh(self) -> None:
        now = self.clock()
        for name in self.state.deployments():
            with self.state.lock:
                d = self.state.get(name)
                docs = {"profiles": profiles_document(d, self.cfg.analyzer, now),
                        "return-table": return_table(d, self.cfg.analyzer, now)}
                seen = self.state.seen_document(name, now)
                if seen is not None:
                    docs["seen-filter"] = seen
            for kind, doc in docs.items():
                body = json.dumps(doc, separators=(",", ":")).encode()
                etag = '"' + hashlib.blake2b(body, digest_size=12).hexdigest() + '"'     # of the content
                with self._lock:
                    self._docs[(kind, name)] = (etag, body)

    def document(self, kind: str, name: str) -> tuple[str, bytes] | None:
        with self._lock:
            return self._docs.get((kind, name))

    def tenants_for(self, common_name: str | None) -> list[str] | None:
        """Tenants the caller may read, ["*"] for all, or None if it may read nothing."""
        if common_name is None:
            return ["*"] if self.cfg.insecure_reports else None
        return self.cfg.readers.get(common_name)

    def is_agent(self, common_name: str | None) -> bool:
        """May the caller post records and fetch the profile, return-table and filter documents?"""
        return not self.cfg.agents or common_name in self.cfg.agents

    def _loop(self) -> None:
        last_snap = self.clock()
        while not self._stop.wait(self.cfg.refresh_s):
            try:
                self.refresh()
                if self.cfg.snapshot_path and self.clock() - last_snap >= self.cfg.snapshot_every_s:
                    self.state.save(self.cfg.snapshot_path)
                    last_snap = self.clock()
            except Exception:
                log.exception("refresh failed")

    def serve(self, block: bool = True) -> ThreadingHTTPServer:
        self.httpd = _Server((self.cfg.host, self.cfg.port), _make_handler(self))
        if self.cfg.tls_cert:
            ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
            ctx.minimum_version = ssl.TLSVersion.TLSv1_2
            ctx.load_cert_chain(self.cfg.tls_cert, self.cfg.tls_key)
            if self.cfg.tls_ca:
                ctx.load_verify_locations(self.cfg.tls_ca)
                ctx.verify_mode = ssl.CERT_REQUIRED
            # No handshake inside accept(): that would run on the one accepting thread, where a
            # silent client stalls everybody. Each connection shakes hands in its own thread.
            self.httpd.socket = ctx.wrap_socket(self.httpd.socket, server_side=True, do_handshake_on_connect=False)
        self.refresh()
        threading.Thread(target=self._loop, daemon=True, name="fhr3-refresh").start()
        if block:
            try:
                self.httpd.serve_forever()
            finally:
                self.stop()
        else:
            threading.Thread(target=self.httpd.serve_forever, daemon=True).start()
        return self.httpd

    def stop(self) -> None:
        self._stop.set()
        if self.httpd is not None:
            self.httpd.shutdown()
            self.httpd.server_close()                         # let go of the port (harmless if repeated)
        if self.cfg.snapshot_path:
            self.state.save(self.cfg.snapshot_path)


class _Server(ThreadingHTTPServer):
    daemon_threads = True

    def handle_error(self, request, client_address):          # a failed handshake or a dropped client
        import sys
        log.debug("connection error: %s", sys.exc_info()[0].__name__)


def _common_name(handler) -> str | None:
    getpeercert = getattr(handler.connection, "getpeercert", None)
    cert = getpeercert() if getpeercert else None
    for rdn in (cert or {}).get("subject", ()):
        for k, v in rdn:
            if k == "commonName":
                return v
    return None


def _make_handler(svc: AnalyzerService):
    class Handler(BaseHTTPRequestHandler):
        server_version = "fhr3-analyzer"
        timeout = IO_TIMEOUT_S                                # per read or write on a connection

        def setup(self):
            if isinstance(self.request, ssl.SSLSocket):
                self.request.settimeout(HANDSHAKE_TIMEOUT_S)
                self.request.do_handshake()                   # here, in the connection's own thread
            super().setup()

        def log_message(self, fmt, *args):                    # no bodies or IDs in logs
            log.debug("%s %s", self.command, urlparse(self.path).path)

        def _send(self, code: int, body: bytes = b"", ctype: str = "application/json", etag: str | None = None):
            self.send_response(code)
            if body:
                self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            if etag:
                self.send_header("ETag", etag)
            self.end_headers()
            if body:
                self.wfile.write(body)

        def do_GET(self):
            u = urlparse(self.path)
            q = {k: v[0] for k, v in parse_qs(u.query).items()}
            name = q.get("deployment", "")
            if u.path == "/healthz":
                return self._send(200, b'{"ok":true}')
            if u.path in ("/v1/profiles", "/v1/return-table", "/v1/seen-filter"):
                if not svc.is_agent(_common_name(self)):
                    return self._send(403, b'{"error":"not an agent of this analyzer"}')
                got = svc.document(u.path.rsplit("/", 1)[1], name)
                if got is None:
                    return self._send(404, b'{"error":"unknown deployment"}')
                etag, body = got
                if self.headers.get("If-None-Match") == etag:
                    return self._send(304, etag=etag)
                return self._send(200, body, etag=etag)
            if u.path == "/v1/report":
                if name not in svc.state.deployments():
                    return self._send(404, b'{"error":"unknown deployment"}')
                allowed = svc.tenants_for(_common_name(self))
                tenant = q.get("tenant")
                if allowed is None or ("*" not in allowed and tenant not in allowed):
                    return self._send(403, b'{"error":"not allowed to read this tenant"}')
                try:
                    limit = int(q.get("limit", 100))
                except ValueError:
                    return self._send(400, b'{"error":"bad limit"}')
                with svc.state.lock:
                    rep = report(svc.state.get(name), svc.cfg.analyzer, svc.clock(), tenant, limit)
                if q.get("format") == "md":
                    return self._send(200, render_markdown(rep).encode(), "text/markdown")
                return self._send(200, json.dumps(rep).encode())
            return self._send(404)

        def do_POST(self):
            if urlparse(self.path).path != "/v1/records":
                return self._send(404)
            if not svc.is_agent(_common_name(self)):
                return self._send(403, b'{"error":"not an agent of this analyzer"}')
            try:
                n = int(self.headers.get("Content-Length", "0"))
            except ValueError:
                self.close_connection = True                  # the body's length is unknown: do not read on
                return self._send(400, b'{"error":"bad Content-Length"}')
            if n <= 0 or n > MAX_BODY:
                self.close_connection = True
                return self._send(413)
            try:
                accepted = svc.state.ingest(gain_batch_decoder.decode(self.rfile.read(n)), svc.clock())
            except (msgspec.DecodeError, msgspec.ValidationError, ValueError):
                return self._send(400, b'{"error":"bad batch"}')   # nothing of it was counted
            except KeyError:
                return self._send(404, b'{"error":"unknown deployment"}')
            return self._send(200, json.dumps({"accepted": accepted}).encode())

    return Handler
