"""Configuration of the router filter, loaded from a JSON file.

Unknown keys and out-of-range values are errors rather than warnings: a misspelt
``trusted_tokens`` or route would otherwise silently change who may send signals.
"""

from __future__ import annotations

import json
import urllib.parse
from collections.abc import Mapping
from dataclasses import dataclass, field, fields
from typing import Any

from fhr3 import signals
from fhr3.adapter.fields import ENGINES
from fhr3.adapter.sessions import DEFAULT_MAX_OPEN_PER_TENANT, DEFAULT_MAX_SESSIONS

DYNAMO_AFFINITY_KEYS = ("session", "route", "none")
NODE_KEYS = ("route", "session")
TEXT_SESSION_IDS = ("continuation", "beginning")
APP_LABELS = ("opening", "header", "off")

DEFAULT_GENERATION_ROUTES: tuple[str, ...] = (
    "/v1/completions",
    "/v1/chat/completions",
    "/generate",
)

_HEADER_FIELDS = ("session_header", "tenant_header", "app_header", "user_header", "done_header", "token_header",
                  "dynamo_session_header", "dynamo_final_header")
_COUNT_FIELDS = (
    "max_body_bytes",
    "max_response_bytes",
    "max_sessions",
    "max_open_sessions_per_tenant",
    "close_attempts",
    "metrics_max_apps",
)
_DURATION_FIELDS = (
    "profile_refresh_s",
    "connect_timeout_s",
    "upstream_keepalive_s",
    "analyzer_timeout_s",
    "session_call_timeout_s",
    "sweep_interval_s",
)


@dataclass(frozen=True)
class AdapterConfig:
    """Everything the router filter needs to know about its deployment."""

    engine: str                               # "vllm" or "sglang": how signals are written
    upstream_url: str                         # the model server to forward to
    listen_host: str = "0.0.0.0"
    listen_port: int = 8080

    analyzer_url: str | None = None           # FHR analyzer; without it there are no profiles
    deployment: str | None = None             # whose profiles to ask the analyzer for
    profile_refresh_s: float = 30.0
    # The analyzer asks for a client certificate. All three are paths; without them the
    # system's CAs and no client certificate are used.
    analyzer_ca: str | None = None
    analyzer_cert: str | None = None
    analyzer_key: str | None = None
    default_expires_s: float | None = None    # hold time when no profile supplies one

    session_header: str = "x-session-id"      # session identity when the body has none
    # When neither the body nor that header names a session, work out from the request which
    # conversation it continues (fhr3.adapter.derive). Applications then need no change at all.
    derive_sessions: bool = True
    # vLLM publishes no event when a request uses KV straight from GPU memory, so FHR's collector
    # counts computed, reloaded and recomputed tokens and no reused ones. With this on, the adapter
    # asks vLLM to report each request's whole chain (vllm_xargs.kv_cache_report_mode "full").
    # Off by default: it adds to every request a field the engine must accept. Try it on one
    # replica first.
    report_reuse: bool = False
    # The analyzer marks an application one-off when its conversations do not come back (its settings
    # min_first_turns and one_off_below). With this on, that mark is given only to a conversation's first
    # prompt: a prompt that already contains an earlier answer, or whose session has sent a request before,
    # shows that this conversation did continue, and is treated like any other. With it off, every prompt
    # of a one-off application is marked, whatever its turn.
    # Turn it off for an application that puts example answers into every prompt: such a prompt looks
    # like a later turn. What an application says itself ("done", or its own signal) is obeyed either way.
    one_off_first_turn_only: bool = True
    # A label for the application, written into the signal for the engine's cache policy, which learns per
    # application how often KV blocks are needed again (fhr3.policy.vllm_reuse_policy). "opening": a keyed hash
    # of the tenant, the model, the gateway's name for the application if it sends one, and the first
    # app_label_bytes bytes of the prompt text; requests that open alike get the same label in every copy of
    # the adapter, and no application has to be registered. "header": only the gateway's name, hashed; no
    # label without one. "off": none. The label carries no text.
    app_label: str = "opening"
    app_label_bytes: int = 64
    derive_max_sessions: int = 200_000        # conversations remembered for it
    derive_idle_s: float = 7200.0             # one nobody continued for this long is forgotten
    # A header the adapter adds for the router behind it: a key that is the same for requests
    # that can reuse each other's work (fhr3.adapter.route). Set the router to session affinity
    # on it. Empty: no header.
    route_header: str = "x-fhr-route"
    # The route key passes over a beginning that opens more than this share of the deployment's requests
    # (fhr3.affinity): an application's instructions open a large share and would send the whole application
    # to one server. 5% suits four servers. With route_pods set, the share follows the number of servers
    # instead: a fifth of one server's fair share (0.2 / route_pods; 5% with 4, 1.25% with 16).
    route_max_share: float = 0.05
    route_pods: int = 0
    # How a text prompt (the completions API) is given its conversation. "continuation" (the default):
    # a prompt continues an earlier one only if it begins with the whole of it, which the adapter remembers
    # per copy; any other prompt starts a conversation with a random ID. That has two faults: a
    # code-completion conversation splits whenever the developer moves within the file, and two copies of
    # the adapter count more conversations than one does. "beginning": the ID is a
    # keyed hash of the first block of text past what many conversations share, as for chat requests. It needs
    # no memory of conversations, so every copy gives the same ID, and prompts that share that beginning are
    # one conversation whether or not one contains the other. On SGLang that changes which sessions are open
    # (one per beginning in use, not one per request), so it is a setting, with "continuation" as default.
    text_session_ids: str = "continuation"
    # What the adapter learns by itself about when conversations come back (fhr3.adapter.returns). With
    # learn_returns it writes, per application and kind of request, how long to hold a conversation's history
    # (in place of default_expires_s; the client's word and the analyzer's profile still win) and, where at
    # least four in five such requests were followed by another, when to expect the next one. Off by default:
    # it changes what is held, and has to be measured on a deployment's own traffic first.
    learn_returns: bool = False
    # With learn_returns: also mark an application's first requests one-off when fewer than learn_one_off_below
    # of at least learn_one_off_min of them were followed by another (the analyzer's rule, learned here).
    # Leave it off for traffic whose requests share text beyond their instructions: in API traffic
    # conversations may never return while much of the prompt is still reusable between requests.
    learn_one_off: bool = False
    learn_one_off_below: float = 0.10
    learn_one_off_min: int = 100
    # engine "sglang" only, with learn_returns. SGLang can evict the KV blocks of lower-priority requests first
    # (started with --radix-eviction-policy priority; a block used by several requests takes the highest of their
    # priorities). With this on, the adapter writes a request's priority from what it has learned: ten times the
    # share of such requests that were followed by another of their conversation, 0 to 10. Nothing is written
    # while nothing is known, and a trusted client's own priority is left alone. Leave it off unless SGLang runs
    # with that eviction order; do not combine it with SGLang's --abort-on-priority-when-disabled.
    sglang_priority: bool = False
    # A record of the traffic for replaying router and cache settings (fhr3.adapter.capture; read by
    # `fhr3 router-advice`): one line per generation request with its times, sizes and keyed hashes of its text
    # in blocks. No text. Empty: no record. The file stops growing at capture_max_bytes.
    capture_path: str = ""
    capture_max_bytes: int = 1 << 30
    # The key for the hashes behind derived session IDs and route keys. Empty: a key made from
    # the deployment's name and upstream address, so that several copies of the adapter give the
    # same conversation the same ID and the same route key without being told to. Such a key is
    # not a secret: someone who knows those two values and already has a text can work out the
    # ID and route key it would get. Set a value (from a Secret, the same in every copy) to rule
    # that out.
    hash_key: str = field(default="", repr=False)
    tenant_header: str = "x-fhr-tenant"       # set by the operator's gateway
    app_header: str = "x-fhr-app"             # set by the operator's gateway
    # The end user, if the gateway knows: a derived session ID then tells two users apart who open
    # a conversation with the same words. The request body's own "user" field does the same.
    user_header: str = "x-fhr-user"
    done_header: str = "x-fhr-done"           # "true": the session will not return
    token_header: str = "x-fhr-client-token"  # marks a client allowed to send signals
    # engine "dynamo" only. Dynamo keeps a session on the workers that served it (prefill and decode each)
    # when its frontend runs with --router-session-affinity-ttl-secs and the request names its session in
    # this header. Applications rarely send it; the adapter writes the session it was given or worked out.
    # A request marked one-off gets no session header, so it takes no place in Dynamo's table of sessions.
    dynamo_session_header: str = "x-dynamo-session-id"
    dynamo_final_header: str = "x-dynamo-session-final"   # "true" when the session said it had ended
    # What the adapter names as the session to Dynamo. "route" (the default): FHR's route key, the request's
    # first beginning that is not too common in the deployment (adapter/route.py). The turns of one
    # conversation share it, and so do requests of different conversations that open with the same long text:
    # the questions put to one document, the edits to one file. Dynamo then keeps all of them on the workers
    # that hold that text's KV. With "route" no request is marked final (a key belongs to more than one
    # conversation), and a session the application names itself is not passed on in this header.
    # "session": the conversation, as given or worked out.
    dynamo_affinity_key: str = "route"
    # engine "dynamo" only. Dynamo 1.4 sends a named request to its session's worker whatever that worker is
    # doing. Several requests with one name that arrive together then wait in a row on one worker while others
    # have room, and the tail of the time to first token rises. So a request goes on without its name when the
    # requests the adapter has already sent under that name, and that have not produced a first token yet,
    # carry more than this many prompt tokens. Dynamo's own router then places it by KV blocks held and by
    # load, and the next request that finds the way clear is named again (fhr3.adapter.backlog). 0: every
    # request is named. Where Dynamo has soft session affinity (later versions), use that and set this to 0.
    # A request that yields may be computed on a worker that does not hold its KV blocks, so the tail gets
    # shorter at the price of a part of the key's saving. Set the weights of Dynamo's own router first
    # (--router-prefill-load-scale; see fhr3.adapter.backlog).
    dynamo_yield_waiting_tokens: int = 4096
    # FHR 3.2: several nodes, each with a router of its own (for example one Dynamo frontend a node) and one store of KV
    # blocks that the node's servers share. The adapter then picks the NODE for a request and that node's router picks the
    # server (fhr3.adapter.nodes). A list of {"name": ..., "url": ..., "weight": its number of servers, 1 if left out}; with
    # it, upstream_url may be left out. Every
    # request of one key goes to the same node. With engine "dynamo" set dynamo_affinity_key to "none" as well: inside a
    # node every worker can load the KV blocks, so no request needs to be bound to a worker.
    upstreams: tuple = ()
    node_key: str = "route"                   # what picks the node: FHR's route key ("route"), or the conversation ("session")
    # A request whose node has this many more requests in work than the least busy node goes to the next node (where it
    # finds no KV blocks). 0: never.
    node_spill_in_work: int = 0
    node_retry_down_s: float = 10.0           # a node that could not be reached is left out this long
    trusted_tokens: tuple[str, ...] = field(default=(), repr=False)

    generation_routes: tuple[str, ...] = DEFAULT_GENERATION_ROUTES
    max_body_bytes: int = 32 * 1024 * 1024    # larger request bodies pass through unread
    max_response_bytes: int = 1024 * 1024     # larger responses are not read for finish_reason
    # Metrics are published per application (fhr3.adapter.telemetry). This many application names
    # get series of their own; later ones are counted together, so a monitoring system is not
    # flooded by a client that invents names.
    metrics_max_apps: int = 100
    max_sessions: int = DEFAULT_MAX_SESSIONS
    max_open_sessions_per_tenant: int = DEFAULT_MAX_OPEN_PER_TENANT

    connect_timeout_s: float = 5.0            # to the upstream
    # How long an idle connection to the upstream is kept for reuse. It must be shorter than the
    # engine's own keep-alive (vLLM and SGLang close an idle connection after 5 seconds), or the
    # adapter reuses connections the engine is closing.
    upstream_keepalive_s: float = 3.0
    # In front of several servers behind one address (a Kubernetes Service balances connections,
    # not requests), a kept connection sends every request on it to the same server. With this on,
    # each request gets a connection of its own, so the address spreads the requests.
    upstream_new_connection_per_request: bool = False
    read_timeout_s: float | None = None       # between bytes from the upstream; None: no limit
    analyzer_timeout_s: float = 5.0           # one profile fetch
    session_call_timeout_s: float = 5.0       # one SGLang open or close call
    sweep_interval_s: float = 1.0             # SGLang: how often expired sessions are closed
    close_attempts: int = 3                   # SGLang: tries per close before giving up

    explicit_open: bool = False               # SGLang: call /open_session before a first request
    open_session_args: Mapping[str, Any] = field(default_factory=dict)  # extra fields for it
    # SGLang: headers for the adapter's own session calls, which carry no client credentials
    # (an engine started with an API key needs "Authorization" here).
    session_call_headers: Mapping[str, str] = field(default_factory=dict, repr=False)

    def __post_init__(self) -> None:
        _require(self.engine in ENGINES, f"engine must be one of {ENGINES}")
        _require(_is_http_url(self.upstream_url), "upstream_url must be an http(s) URL")
        _require(_is_name(self.listen_host), "listen_host must be a non-empty string")
        _require(
            _is_int(self.listen_port) and 0 <= self.listen_port <= 65535,
            "listen_port must be 0..65535",
        )
        self._check_profiles()
        self._check_trust_and_routes()
        self._check_limits()
        self._check_session_calls()

    def _check_profiles(self) -> None:
        if self.analyzer_url is not None:
            _require(_is_http_url(self.analyzer_url), "analyzer_url must be an http(s) URL")
            _require(_is_name(self.deployment), "deployment is required with analyzer_url")
        for name in ("analyzer_ca", "analyzer_cert", "analyzer_key"):
            value = getattr(self, name)
            _require(value is None or _is_name(value), f"{name} must be a file path")
        _require((self.analyzer_cert is None) == (self.analyzer_key is None),
                 "analyzer_cert and analyzer_key go together")
        hold = self.default_expires_s
        _require(
            hold is None or (_is_number(hold) and 0 <= hold <= signals.MAX_EXPIRES_S),
            f"default_expires_s must be 0..{signals.MAX_EXPIRES_S:g} seconds",
        )

    def _check_trust_and_routes(self) -> None:
        for name in _HEADER_FIELDS:
            _require(_is_name(getattr(self, name)), f"{name} must be a header name")
        _require(self.route_header == "" or _is_name(self.route_header), "route_header must be a header name or empty")
        _require(self.dynamo_affinity_key in DYNAMO_AFFINITY_KEYS, f"dynamo_affinity_key must be one of {DYNAMO_AFFINITY_KEYS}")
        _require(isinstance(self.upstreams, tuple) and all(
            isinstance(u, dict) and set(u) - {"weight"} == {"name", "url"} and isinstance(u["name"], str) and u["name"]
            and _is_http_url(u["url"]) and isinstance(u.get("weight", 1), (int, float)) and not isinstance(u.get("weight", 1), bool)
            and u.get("weight", 1) > 0
            for u in self.upstreams), 'upstreams must be a list of {"name": ..., "url": an http(s) URL, "weight": optional, above 0}')
        _require(len({u["name"] for u in self.upstreams}) == len(self.upstreams), "upstreams must name each node once")
        _require(self.node_key in NODE_KEYS, f"node_key must be one of {NODE_KEYS}")
        _require(_is_int(self.node_spill_in_work) and self.node_spill_in_work >= 0, "node_spill_in_work must be 0 (off) or a positive number")
        _require(isinstance(self.node_retry_down_s, (int, float)) and not isinstance(self.node_retry_down_s, bool)
                 and self.node_retry_down_s >= 0, "node_retry_down_s must be a number of seconds, 0 or more")
        _require(not (self.upstreams and self.explicit_open),
                 "upstreams cannot be combined with explicit_open (session calls go to one server)")
        _require(_is_int(self.dynamo_yield_waiting_tokens) and self.dynamo_yield_waiting_tokens >= 0,
                 "dynamo_yield_waiting_tokens must be 0 (off) or a positive number of tokens")
        _require(_is_number(self.route_max_share) and 0 < self.route_max_share <= 1, "route_max_share must be above 0 and at most 1")
        _require(_is_int(self.route_pods) and self.route_pods >= 0, "route_pods must be 0 (not stated) or the number of servers")
        _require(self.text_session_ids in TEXT_SESSION_IDS, f"text_session_ids must be one of {TEXT_SESSION_IDS}")
        _require(isinstance(self.learn_returns, bool) and isinstance(self.learn_one_off, bool), "learn_returns and learn_one_off must be true or false")
        _require(not self.learn_one_off or self.learn_returns, "learn_one_off needs learn_returns")
        _require(isinstance(self.sglang_priority, bool), "sglang_priority must be true or false")
        _require(isinstance(self.capture_path, str), "capture_path must be a file path or empty")
        _require(_is_int(self.capture_max_bytes) and self.capture_max_bytes >= 1, "capture_max_bytes must be a positive integer")
        _require(not self.sglang_priority or (self.learn_returns and self.engine == "sglang"),
                 "sglang_priority needs engine sglang and learn_returns")
        _require(_is_number(self.learn_one_off_below) and 0 <= self.learn_one_off_below <= 1, "learn_one_off_below must be 0..1")
        _require(_is_int(self.learn_one_off_min) and self.learn_one_off_min >= 1, "learn_one_off_min must be a positive integer")
        _require(
            all(_is_name(token) for token in self.trusted_tokens),
            "trusted_tokens must be non-empty strings",
        )
        _require(
            all(_is_name(route) and route.startswith("/") for route in self.generation_routes),
            "generation_routes must be paths starting with '/'",
        )

    def _check_limits(self) -> None:
        for name in _COUNT_FIELDS:
            value = getattr(self, name)
            _require(_is_int(value) and value >= 1, f"{name} must be a positive integer")
        for name in _DURATION_FIELDS:
            value = getattr(self, name)
            _require(_is_number(value) and value > 0, f"{name} must be a positive number")
        read = self.read_timeout_s
        _require(
            read is None or (_is_number(read) and read > 0),
            "read_timeout_s must be a positive number or null",
        )

    def _check_session_calls(self) -> None:
        _require(isinstance(self.explicit_open, bool), "explicit_open must be true or false")
        _require(isinstance(self.report_reuse, bool), "report_reuse must be true or false")
        _require(isinstance(self.one_off_first_turn_only, bool), "one_off_first_turn_only must be true or false")
        _require(self.app_label in APP_LABELS, f"app_label must be one of {APP_LABELS}")
        _require(_is_int(self.app_label_bytes) and 1 <= self.app_label_bytes <= 4096, "app_label_bytes must be 1..4096")
        _require(isinstance(self.open_session_args, Mapping), "open_session_args must be an object")
        headers = self.session_call_headers
        _require(
            isinstance(headers, Mapping) and all(isinstance(v, str) for v in headers.values()),
            "session_call_headers must map header names to strings",
        )

    @classmethod
    def from_dict(cls, raw: Any) -> AdapterConfig:
        """Build a config from decoded JSON. Raises ValueError for anything it cannot use."""
        _require(isinstance(raw, dict), "configuration must be a JSON object")
        unknown = sorted(set(raw) - {f.name for f in fields(cls)})
        _require(not unknown, f"unknown configuration keys: {', '.join(unknown)}")
        values = dict(raw)
        if isinstance(values.get("upstreams"), list) and values["upstreams"] and "upstream_url" not in values:
            first = values["upstreams"][0]
            values["upstream_url"] = first.get("url") if isinstance(first, dict) else None      # the first node stands in
        missing = sorted({"engine", "upstream_url"} - set(values))
        _require(not missing, f"missing configuration keys: {', '.join(missing)}")
        for name in ("trusted_tokens", "generation_routes", "upstreams"):
            if name in values:
                _require(isinstance(values[name], list), f"{name} must be a list")
                values[name] = tuple(values[name])
        return cls(**values)


def load_config(path: str) -> AdapterConfig:
    """Read a JSON configuration file. Raises OSError or ValueError."""
    with open(path, encoding="utf-8") as handle:
        return AdapterConfig.from_dict(json.load(handle))


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def _is_name(value: Any) -> bool:
    return isinstance(value, str) and bool(value.strip())


def _is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and value == value


def _is_http_url(value: Any) -> bool:
    if not isinstance(value, str):
        return False
    parts = urllib.parse.urlsplit(value)
    return parts.scheme in ("http", "https") and bool(parts.netloc)
