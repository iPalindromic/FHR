"""What the adapter publishes about its own work, per application, for monitoring systems.

The servers' own metrics say how many prompt tokens were served from memory, for the server as
a whole. They cannot say for which application, because a server does not know applications,
and they say nothing about what FHR did. The adapter knows both: it sees the application's name
on every request (the gateway's header), it knows what it did with the request, and the
server's answer passes back through it with the server's own count of prompt tokens and of
those served from memory (``usage`` in an OpenAI-style response).

So, per application, the adapter counts:

* the generation requests it handled, by how their conversation was known: named by the
  application, worked out by FHR, or not at all;
* the requests it gave a routing key, and the requests that said their conversation had ended;
* the prompt tokens the server reported, and those it reported as served from memory. Their
  ratio over time is the application's reuse, and the moment FHR starts acting is the moment
  the first two counters start to rise;
* the time until the first byte of the server's answer, as a histogram.

These are published at ``/fhr/metrics`` in the Prometheus text format (fhr3.metrics).

A response counts toward the token figures only if the server reported them. A streamed answer
carries ``usage`` only when the application asked for it (``stream_options.include_usage``),
so ``fhr_adapter_usage_reports_total`` says how many answers did and did not: the token figures
describe the answers that did. A server reports the tokens served from memory only if it is
started to (vLLM: ``--enable-prompt-tokens-details``; SGLang: ``--enable-cache-report``), and
vLLM then leaves the field out of an answer that reused nothing. So an answer without the
field adds nothing to the cached count, and ``fhr_adapter_cache_reported`` is 1 once any
answer has carried it: while it is 0, the cached count says nothing.

The application label is bounded: at most ``max_apps`` different names get a series of their
own, later ones are counted under ``other``, and a request with no application header under
``unknown``. Tenants are not a label: there can be very many.
"""

from __future__ import annotations

import json
import time

from fhr3.metrics import Registry

OTHER, UNKNOWN = "other", "unknown"
TAIL_BYTES = 16384          # of a streamed answer, what is kept to find its last ``usage``


class Telemetry:
    def __init__(self, engine: str, deployment: str | None, max_apps: int = 100, version: str = "") -> None:
        self.registry = r = Registry()
        self._apps: set[str] = set()
        self._max_apps = max_apps
        info = r.gauge("fhr_adapter_info", "Constant 1; the labels describe this copy of the adapter.", ("engine", "deployment", "version"))
        info.set(1, (engine, deployment or "", version))
        r.gauge("fhr_adapter_start_time_seconds", "When this copy of the adapter started, as a Unix time.").set(time.time())
        self.generation = r.counter(
            "fhr_adapter_generation_requests_total",
            "Generation requests the adapter handled, by application and by how the conversation was known: "
            "named (the application or gateway sent an ID), derived (FHR worked it out from the request), none.",
            ("app", "session"))
        self.routed = r.counter("fhr_adapter_routed_requests_total",
                                "Generation requests the adapter gave a routing key, so that the router keeps them with the text they can reuse.", ("app",))
        self.ended = r.counter("fhr_adapter_ended_sessions_total",
                               "Requests that said their conversation had ended, which lets the server free its saved text.", ("app",))
        self.responses = r.counter("fhr_adapter_responses_total", "Answers relayed for generation requests, by application and status class (2xx, 4xx, 5xx).",
                                   ("app", "code"))
        self.usage = r.counter(
            "fhr_adapter_usage_reports_total",
            "Answers to generation requests by whether they carried the server's token counts: reported, or none.", ("app", "usage"))
        self.cache_reported = r.gauge("fhr_adapter_cache_reported",
                                      "1 once the server has reported prompt tokens served from memory in any answer; while 0, the cached count is not meaningful.")
        self.cache_reported.set(0)
        self.prompt = r.counter("fhr_adapter_prompt_tokens_total", "Prompt tokens the server reported in its answers.", ("app",))
        self.cached = r.counter("fhr_adapter_cached_prompt_tokens_total", "Of those prompt tokens, the ones the server reported as served from memory instead of processed.", ("app",))
        self.completion = r.counter("fhr_adapter_completion_tokens_total", "Tokens the server generated, for answers that reported usage.", ("app",))
        self.first_byte = r.histogram("fhr_adapter_first_byte_seconds",
                                      "Time from forwarding a generation request to the first byte of the server's answer. For a streamed answer this is close to the time to first token.",
                                      ("app",))

        # The adapter's running totals (Adapter.snapshot), under the names a scraper sees.
        self.totals = {
            "requests": r.counter("fhr_adapter_requests_total", "All requests the adapter forwarded, generation or not."),
            "annotated": r.counter("fhr_adapter_annotated_requests_total", "Requests forwarded with FHR's signal for the server written into them."),
            "passthrough": r.counter("fhr_adapter_passthrough_requests_total", "Requests forwarded with the body exactly as received."),
            "stripped": r.counter("fhr_adapter_stripped_requests_total", "Requests from which fields a client may not send were removed."),
            "filter_errors": r.counter("fhr_adapter_filter_errors_total", "Requests the adapter failed to examine and forwarded unchanged."),
            "upstream_retries": r.counter("fhr_adapter_upstream_retries_total", "Requests sent again because the server dropped an idle connection."),
            "closes_sent": r.counter("fhr_adapter_session_closes_total", "SGLang sessions the adapter closed."),
            "close_errors": r.counter("fhr_adapter_session_close_errors_total", "SGLang session closes that failed."),
            "dynamo_named": r.counter("fhr_adapter_dynamo_named_requests_total",
                                      "In front of NVIDIA Dynamo: requests sent with their name (FHR's routing key or the conversation) as Dynamo's session."),
            "dynamo_yielded": r.counter("fhr_adapter_dynamo_yielded_requests_total",
                                        "In front of NVIDIA Dynamo: requests sent without their name because requests of the same name were still waiting "
                                        "for a first token, so that Dynamo's router placed them by load."),
            "sessions_tracked": r.gauge("fhr_adapter_sessions_tracked", "Conversations the adapter currently keeps a record of."),
            "profile_age_s": r.gauge("fhr_adapter_profile_age_seconds", "Age of the application profiles in use, fetched from FHR's analyzer."),
        }

    def app(self, name: str | None) -> str:
        """The label value for an application name, bounded in number."""
        if not name:
            return UNKNOWN
        if name in self._apps:
            return name
        if len(self._apps) < self._max_apps:
            self._apps.add(name)
            return name
        return OTHER

    def request(self, app: str, session: str, routed: bool, ended: bool) -> None:
        self.generation.inc((app, session))
        if routed:
            self.routed.inc((app,))
        if ended:
            self.ended.inc((app,))

    def answered(self, app: str, status: int, first_byte_s: float | None, usage: tuple | None) -> None:
        self.responses.inc((app, f"{status // 100}xx"))
        if first_byte_s is not None:
            self.first_byte.observe(first_byte_s, (app,))
        if usage is None:
            self.usage.inc((app, "none"))
            return
        prompt, cached, completion = usage
        self.usage.inc((app, "reported"))
        self.prompt.inc((app,), prompt)
        self.completion.inc((app,), completion)
        if cached is not None:
            self.cache_reported.set(1)
            self.cached.inc((app,), cached)


class UsageTap:
    """Reads the server's ``usage`` out of an answer as it passes, without holding the answer.

    A JSON answer is copied while it stays under ``limit`` bytes. Of a streamed answer (server-
    sent events) only the last ``TAIL_BYTES`` are kept: ``usage`` is in the last event but one.
    """

    def __init__(self, content_type: str, limit: int, wanted: bool) -> None:
        self._mode = None
        if wanted and content_type == "application/json":
            self._mode = "json"
        elif wanted and content_type == "text/event-stream":
            self._mode = "sse"
        self._limit = limit
        self._buf = bytearray()

    def feed(self, chunk: bytes) -> None:
        if self._mode is None:
            return
        self._buf += chunk
        if self._mode == "sse":
            if len(self._buf) > 2 * TAIL_BYTES:
                del self._buf[:-TAIL_BYTES]
        elif len(self._buf) > self._limit:
            self._mode = None
            self._buf.clear()

    def finish_reason(self) -> str | None:
        """How a streamed answer ended (the last ``finish_reason`` in its events); None for anything else.

        The request path keeps the tail of a stream for ``usage`` already. How the answer ended says what
        comes next: an answer that ends by calling a tool is followed by the tool's result within seconds.
        """
        if self._mode != "sse" or not self._buf:
            return None
        for line in reversed(bytes(self._buf).split(b"\n")):
            line = line.strip()
            if line.startswith(b"data:") and b'"finish_reason"' in line:
                try:
                    document = json.loads(line[5:].strip())
                except (ValueError, RecursionError):
                    continue
                for choice in (document.get("choices") or ()) if isinstance(document, dict) else ():
                    reason = choice.get("finish_reason") if isinstance(choice, dict) else None
                    if isinstance(reason, str) and 0 < len(reason) <= 64:
                        return reason
        return None

    def usage(self) -> tuple | None:
        """(prompt tokens, tokens served from memory or None if not reported, generated tokens), or None."""
        if self._mode is None or not self._buf:
            return None
        if self._mode == "json":
            return _usage_of(bytes(self._buf))
        for line in reversed(bytes(self._buf).split(b"\n")):
            line = line.strip()
            if line.startswith(b"data:") and b'"usage"' in line:
                found = _usage_of(line[5:].strip())
                if found is not None:
                    return found
        return None


def _usage_of(raw: bytes) -> tuple | None:
    try:
        document = json.loads(raw)
    except (ValueError, RecursionError):
        return None
    usage = document.get("usage") if isinstance(document, dict) else None
    if not isinstance(usage, dict) or not isinstance(usage.get("prompt_tokens"), int):
        return None
    details = usage.get("prompt_tokens_details")
    cached = details.get("cached_tokens") if isinstance(details, dict) else None
    completion = usage.get("completion_tokens")
    return usage["prompt_tokens"], cached if isinstance(cached, int) else None, completion if isinstance(completion, int) else 0
