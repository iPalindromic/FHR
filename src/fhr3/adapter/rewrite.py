"""What the router filter does to one generation request.

``RequestRewriter.rewrite`` takes the request body and what the proxy read from the headers
and returns the body to forward. It is synchronous and does no I/O: profile lookups and the
session table are in memory, so the filter adds no waiting to a request.

The steps, in order: decide whether the client may send signals itself; find the session;
count the turn and look up the application's defaults; write the signal in the engine's
own terms. Only ``session_id``, ``kv_transfer_params``, ``kv_hints`` and ``priority`` are
looked at; prompt fields are carried through unread.

Anything that goes wrong here must not cost the client its request, so the caller treats an
exception as "forward the original bytes" (``proxy.Adapter``).
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable
from dataclasses import dataclass, replace
from typing import Any

from fhr3 import signals
from fhr3.adapter.capture import block_marks
from fhr3.adapter.config import AdapterConfig
from fhr3.adapter.derive import SessionDeriver, chat_turn
from fhr3.adapter.route import RouteKeyer, request_text
from fhr3.adapter.fields import (
    ENGINE_HINT_KEYS,
    KV_PARAMS_KEY,
    OFFLOAD_CAP_KEY,
    PRIORITY_KEY,
    SESSION_KEY,
    valid_session_id,
)
from fhr3.adapter.profiles import ProfileCache
from fhr3.adapter.returns import NOTHING, ReturnLearner, kind_of
from fhr3.affinity import share_for_pods
from fhr3.adapter.sessions import SessionTable
from fhr3.signals import Signal

_NO_SIGNAL = Signal()


@dataclass(frozen=True)
class RequestMeta:
    """What the proxy read from a request's headers."""

    trusted: bool = False            # presented a token from the operator's allow list
    session: str | None = None
    tenant: str | None = None
    app: str | None = None
    user: str | None = None          # the end user, from the gateway's header
    done: bool = False               # the done header said the session will not return


@dataclass(frozen=True)
class Rewrite:
    """The filter's decision for one request."""

    body: bytes | None = None        # None: forward the bytes the client sent
    session_id: str | None = None    # the session the request was counted under
    derived: bool = False            # the session was worked out from the request, not named in it
    turn: int = 0                    # the session's turn this request was counted as; 0 without a session
    route_key: str | None = None     # for the router behind the adapter: same key, same server
    annotated: bool = False          # a signal was written
    stripped: bool = False           # fields an untrusted client may not send were removed
    holds_session: bool = False      # SGLang: the request names its session to the engine
    opens_session: bool = False      # SGLang: and the engine did not have it open
    close_after: bool = False        # SGLang: close the session once the response is out
    done: bool = False               # the request said its session had ended
    one_off: bool = False            # the request was marked one-off (Dynamo: it gets no session header)
    learn_class: tuple | None = None  # with learn_returns: the class the request is counted under when it ends
    marks: tuple | None = None       # with capture_path: keyed hashes of the request's text in blocks
    app: str | None = None           # with capture_path: the application label
    streamed: bool = False           # the request asked for its answer as a stream


UNCHANGED = Rewrite()


class RequestRewriter:
    """Applies the filter's steps to request bodies for one deployment."""

    def __init__(
        self,
        config: AdapterConfig,
        table: SessionTable,
        profiles: ProfileCache,
        clock: Callable[[], float],
    ) -> None:
        self._config = config
        self._table = table
        self._profiles = profiles
        self._clock = clock
        # Every copy of the adapter in front of one router has to give the same text the same
        # route key and the same conversation the same session ID. With a key each made for
        # itself, a conversation is sent to as many servers as there are copies, and known to
        # the cache policy under as many IDs. An operator who runs two copies and configures
        # nothing must not get that, so the key defaults to one made from what the copies
        # share: their deployment and upstream.
        key = hashlib.blake2b(config.hash_key.encode(), digest_size=16).digest() if config.hash_key else _shared_key(config)
        self.deriver = (SessionDeriver(config.derive_max_sessions, config.derive_idle_s, clock, key, config.text_session_ids)
                        if config.derive_sessions else None)
        # The route key is worked out when a router is to be given it in a header, when Dynamo is to be
        # given it as the session (dynamo_affinity_key "route"), or when the adapter itself picks the node
        # by it (upstreams with node_key "route"). The last case needs the key although none is named to a
        # router: without it each request is placed by its derived session, and where a later turn's text
        # is not the earlier turn plus the server's answer (a replayed trace) each turn is its own session.
        by_route = config.engine == "dynamo" and config.dynamo_affinity_key == "route"
        by_node = bool(config.upstreams) and config.node_key == "route"
        share = share_for_pods(config.route_pods) if config.route_pods else config.route_max_share
        self.router = RouteKeyer(key, share) if config.route_header or by_route or by_node else None
        self._label_key = key
        # What the adapter learns itself about when conversations come back (fhr3.adapter.returns).
        self.learner = (ReturnLearner(clock, one_off=config.learn_one_off, one_off_below=config.learn_one_off_below,
                                      one_off_min=config.learn_one_off_min) if config.learn_returns else None)

    def rewrite(self, raw: bytes, meta: RequestMeta) -> Rewrite:
        """Return what to forward for a generation request with body ``raw``."""
        parsed = _parse_object(raw)
        if parsed is None:
            return UNCHANGED
        body, duplicate_keys = parsed
        dynamo = self._config.engine == "dynamo"
        if dynamo:
            # Dynamo's frontend answers a request that carries a field it does not know with an
            # error, and passes nothing of the kind on to its workers. Nothing is written into
            # the body and nothing is taken out of it: it goes on byte for byte, and what the
            # adapter has to say goes in headers (Adapter._request_headers).
            client, changed, stripped = None, False, False
        elif meta.trusted:
            client, changed = _keep_trusted_signal(body)
            stripped = False
        else:
            # A body that repeats a key is re-serialised, which leaves one value per key:
            # the engine's parser then cannot pick another duplicate than the one checked.
            client, changed = None, duplicate_keys
            stripped = _strip_untrusted(body)
        session_id = _session_identity(body, meta, client)
        derived = False
        if session_id is None and self.deriver is not None:
            # Nothing names the session: an application that was not written for FHR. Which
            # conversation the request continues can be read off the request itself.
            session_id = self.deriver.identify(body, meta.tenant, meta.app, _end_user(body, meta))
            derived = session_id is not None
        if session_id is None:
            plan = Rewrite(stripped=stripped)
        else:
            # A derived session's turn is read from the request too: this copy of the adapter may
            # have seen only some of the conversation's requests.
            turn = chat_turn(body) if derived else 0
            annotate = self._annotate_dynamo if dynamo else self._annotate
            plan = replace(annotate(body, session_id, meta, client or _NO_SIGNAL, stripped, turn), derived=derived)
        if self.router is not None:
            key, own = self.router.key(body, meta.tenant)
            record = self._table.get(plan.session_id) if plan.session_id else None
            if record is not None and own:
                record.route_key = key
            elif record is not None and record.route_key:
                # Too short to say where it belongs, as a session's "done" mark is: it goes
                # to the server its session's requests went to, or the mark reaches a server
                # that has never heard of the session.
                key = record.route_key
            elif key is not None and not own and plan.session_id:
                # Too short, and no longer request of its session has been seen: keyed by the
                # session. Keyed by its own text, each turn of a conversation shorter than one
                # block would get a key of its own and could be sent to another server.
                key = self.router.session_key(plan.session_id, meta.tenant, body.get("model"))
            plan = replace(plan, route_key=key)
        if body.get("stream") is True:
            plan = replace(plan, streamed=True)
        if self._config.capture_path:
            plan = replace(plan, marks=tuple(block_marks(request_text(body), self._label_key)), app=self._app_label(body, meta))
        if not dynamo and (plan.annotated or stripped or changed):
            return replace(plan, body=_dump(body))
        return plan

    def _annotate_dynamo(
        self,
        body: dict[str, Any],
        session_id: str,
        meta: RequestMeta,
        client: Signal,
        stripped: bool,
        turn: int = 0,
    ) -> Rewrite:
        """Count the request under its session. Nothing is written into the body for Dynamo."""
        label = self._app_label(body, meta) if self.learner is not None else None
        signal, _template_tokens, cls, _learned = self._decide(session_id, meta, client, turn, answered=chat_turn(body) >= 2, label=label, body=body)
        if signal.done:
            self._table.mark_done(session_id)
        return Rewrite(session_id=session_id, annotated=True, turn=signal.turn or 0, done=signal.done is True,
                       one_off=bool(signal.ephemeral), learn_class=cls)

    def _annotate(
        self,
        body: dict[str, Any],
        session_id: str,
        meta: RequestMeta,
        client: Signal,
        stripped: bool,
        turn: int = 0,
    ) -> Rewrite:
        """Count the request under its session and write the signal for the engine."""
        signal, template_tokens, cls, learned = self._decide(session_id, meta, client, turn, answered=chat_turn(body) >= 2,
                                                             label=self._app_label(body, meta), body=body)
        if signal.done:
            self._table.mark_done(session_id)
        if self._config.engine == "sglang":
            if self._config.sglang_priority and learned.share is not None:
                # SGLang's "priority" eviction order keeps the KV blocks of higher-priority requests longer.
                body.setdefault(PRIORITY_KEY, round(10 * learned.share))
            return Rewrite(
                session_id=session_id,
                annotated=True,
                stripped=stripped,
                holds_session=not signal.ephemeral,
                opens_session=self._write_sglang(body, session_id, signal),
                close_after=signal.done is True,
                turn=signal.turn or 0,
                done=signal.done is True,
                learn_class=cls,
            )
        annotated = _write_vllm(body, signal, template_tokens, self._config.report_reuse)
        return Rewrite(session_id=session_id, annotated=annotated, stripped=stripped, turn=signal.turn or 0, done=signal.done is True,
                       learn_class=cls)

    def _app_label(self, body: dict[str, Any], meta: RequestMeta) -> str | None:
        """A short label for the application a request comes from; None if there is nothing to go by.

        The engine's cache policy learns per application how often KV blocks are needed again. An
        application is known by how its prompts begin: its instructions. The label is a keyed hash,
        the same in every copy of the adapter, and carries no text.
        """
        mode = self._config.app_label
        if mode == "off":
            return None
        opening = b""
        if mode == "opening":
            opening = request_text(body).encode("utf-8", "surrogatepass")[: self._config.app_label_bytes]
        if not opening and not meta.app:
            return None
        h = hashlib.blake2b(key=self._label_key, digest_size=6)
        for part in ((meta.tenant or "").encode(), str(body.get("model")).encode(), (meta.app or "").encode(), opening):
            h.update(len(part).to_bytes(4, "big"))
            h.update(part)
        return "a" + h.hexdigest()

    def _decide(self, session_id: str, meta: RequestMeta, client: Signal, known_turn: int = 0,
                answered: bool = False, label: str | None = None, body: dict[str, Any] | None = None) -> tuple:
        """Count the turn and merge the client's signal, the headers, the profile and what the adapter learned.

        What a trusted client states wins; the analyzer's profile fills what it left unsaid, and
        what the adapter learned itself about returns (``learn_returns``) fills what both left.
        ``known_turn`` is the turn read from the request itself, 0 if it could not be.
        ``answered`` says the request carries an earlier answer of the model.
        Returns the signal, the application's template length (0 if unknown), the class the
        request is to be counted under when it ends (None without ``learn_returns``), and what
        was learned about that class.
        """
        tenant = meta.tenant or client.tenant
        last_finish = getattr(self._table.get(session_id), "finish_reason", None)
        counted = self._table.record_request(session_id, tenant, meta.app)
        turn = client.turn or known_turn or counted
        defaults = self._profiles.lookup(meta.app, turn, self._clock())
        learned, cls = NOTHING, None
        if self.learner is not None:
            cls = (meta.app or label or "", kind_of(body or {}, turn, answered, last_finish))
            self.learner.arrived(session_id)
            learned = self.learner.lookup(cls)
        # Only the session itself pays for a wrong "done", so any client may say it.
        done = True if meta.done else client.done
        # The profile's one-off mark is a finding about the application: most of its conversations
        # end after one prompt. A prompt that carries an earlier answer, or whose session has been
        # seen before, belongs to one that did not. Marked one-off all the same, its history would
        # be kept nowhere and computed again at every turn. So the mark is for a first prompt,
        # unless the operator has chosen otherwise.
        later_turn = answered or turn >= 2
        marked = (defaults.one_off or learned.one_off) and not (self._config.one_off_first_turn_only and later_turn)
        ephemeral = client.ephemeral or (marked and not client.holds)
        expires_s, expected_s = client.expires_s, client.expected_return_s
        held = not ephemeral and done is not True
        if expires_s is None and held:
            expires_s = defaults.expires_s
            if expires_s is None:
                expires_s = learned.expires_s
            if expires_s is None:
                expires_s = self._config.default_expires_s
        if expected_s is None and held and learned.expected_return_s is not None:
            # Four in five requests like this one were followed by another: say when, so that the
            # engine holds the conversation's KV blocks until then (an agent between two tool calls).
            expected_s = learned.expected_return_s
            if expires_s is not None:
                expires_s = max(expires_s, expected_s)
        signal = Signal(
            session=session_id,
            turn=turn,
            tenant=tenant,
            done=done,
            ephemeral=ephemeral,
            expected_return_s=expected_s,
            expires_s=expires_s,
            keep_tokens=client.keep_tokens,
            app=client.app or label,
        )
        return signal, defaults.template_tokens, cls, learned

    def _write_sglang(self, body: dict[str, Any], session_id: str, signal: Signal) -> bool:
        """Express the signal as SGLang's session reference. True if this opens the session.

        SGLang evicts what open sessions reference last, so a live session names itself on
        the request and a one-off request names nothing. Expiry and ``done`` become
        ``/close_session`` calls, which the proxy makes from the session table once the
        response is over.
        """
        _drop_kv_params(body, (signals.SIGNAL_KEY,))  # the vLLM carrier means nothing here
        if signal.ephemeral:
            body.pop(SESSION_KEY, None)
            return False
        body[SESSION_KEY] = session_id
        return self._table.hold(session_id, signal.expires_s)


def _shared_key(config: AdapterConfig) -> bytes:
    """The hash key of an adapter that was given none: the same in every copy of it."""
    shared = "\0".join(("fhr3-adapter", config.engine, config.deployment or "", config.upstream_url))
    return hashlib.blake2b(shared.encode(), digest_size=16).digest()


def _write_vllm(body: dict[str, Any], signal: Signal, template_tokens: int, report_reuse: bool = False) -> bool:
    """Attach the signal for vLLM's offload tier. False if the body cannot carry one.

    ``session_id`` alone does not reach the offload tier, hence the copy in
    the signal. For a one-off request the offload is capped at the shared template, so the
    template is kept for the next request and the private tail is never copied.
    """
    params = body.get(KV_PARAMS_KEY)
    if params is not None and not isinstance(params, dict):
        return False  # not a shape vLLM accepts; leave the engine to reject it
    params = signals.attach(params, signal)
    if signal.ephemeral and template_tokens > 0:
        params.setdefault(OFFLOAD_CAP_KEY, template_tokens)  # a trusted client's own cap wins
    body[KV_PARAMS_KEY] = params
    body[SESSION_KEY] = signal.session
    if report_reuse:
        # Ask vLLM to publish the request's whole chain, the reused chunks too, so that the
        # collector can count reuse from GPU memory. A client's own choice is left alone.
        xargs = body.get(XARGS_KEY)
        if xargs is None:
            body[XARGS_KEY] = {REPORT_MODE_KEY: "full"}
        elif isinstance(xargs, dict):
            xargs.setdefault(REPORT_MODE_KEY, "full")
    return True


def _parse_object(raw: bytes) -> tuple[dict[str, Any], bool] | None:
    """Decode a JSON object and say whether any object in it repeats a key.

    None for anything else: such a body is not a generation request the filter understands.
    """
    duplicate_keys = False

    def build(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        nonlocal duplicate_keys
        built = dict(pairs)
        duplicate_keys = duplicate_keys or len(built) != len(pairs)
        return built

    try:
        body = json.loads(raw, object_pairs_hook=build)
    except (ValueError, RecursionError):
        return None
    return (body, duplicate_keys) if isinstance(body, dict) else None


def _dump(body: dict[str, Any]) -> bytes:
    try:
        return json.dumps(body, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    except UnicodeEncodeError:  # a lone surrogate can only travel as a \u escape
        return json.dumps(body, separators=(",", ":")).encode("ascii")


def _strip_untrusted(body: dict[str, Any]) -> bool:
    """Remove what only the operator's allow list may send. True if anything was removed.

    A client that could mark its own sessions live, or set engine eviction hints, could
    crowd out everyone else's cache.
    """
    removed = _drop_kv_params(body, (signals.SIGNAL_KEY, OFFLOAD_CAP_KEY))
    for key in ENGINE_HINT_KEYS:
        if key in body:
            del body[key]
            removed = True
    return removed


def _keep_trusted_signal(body: dict[str, Any]) -> tuple[Signal | None, bool]:
    """Read a trusted client's signal and write it back validated and capped.

    Returns the signal, and whether writing it back changed the body.
    """
    params = body.get(KV_PARAMS_KEY)
    signal = signals.parse(params)
    if signal is None:
        return None, False
    changed = signal.to_dict() != params[signals.SIGNAL_KEY]
    body[KV_PARAMS_KEY] = signals.attach(params, signal)
    return signal, changed


def _drop_kv_params(body: dict[str, Any], keys: tuple[str, ...]) -> bool:
    """Remove ``keys`` from ``kv_transfer_params``, and the field itself if that empties it."""
    params = body.get(KV_PARAMS_KEY)
    if not isinstance(params, dict) or not any(key in params for key in keys):
        return False
    kept = {key: value for key, value in params.items() if key not in keys}
    if kept:
        body[KV_PARAMS_KEY] = kept
    else:
        del body[KV_PARAMS_KEY]
    return True


XARGS_KEY = "vllm_xargs"                      # vLLM's field for engine-specific request options
REPORT_MODE_KEY = "kv_cache_report_mode"


def _end_user(body: dict[str, Any], meta: RequestMeta) -> str | None:
    """Who the end user is, if the gateway's header or the request's own ``user`` field says."""
    for value in (meta.user, body.get("user")):
        if isinstance(value, str) and 0 < len(value) <= 256:
            return value
    return None


def _session_identity(body: dict[str, Any], meta: RequestMeta, client: Signal | None) -> str | None:
    """The body's ``session_id``, else the session header, else a trusted signal's session."""
    candidates = (body.get(SESSION_KEY), meta.session, client.session if client else None)
    return next((value for value in candidates if valid_session_id(value)), None)
