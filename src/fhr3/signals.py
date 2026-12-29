"""Session lifecycle signals: one vocabulary for both engines.

A signal says something about the session a request belongs to, from something that knows:

``session``            opaque session identity
``turn``               requests so far in the session, counting this one
``tenant``             tenant the session belongs to (set by the trusted adapter)
``done``               True: the session will not return. False: it is known to be live
``ephemeral``          one-off request; nothing after the shared template is worth keeping
``expected_return_s``  seconds until the session is expected back
``expires_s``          seconds after which to stop holding the session's history
``keep_tokens``        how much context survives a client-side compaction
``app``                a short label for the application the request comes from (set by the adapter:
                       the gateway's name for it, or a hash of how its prompts begin). The engines'
                       policies learn per application; the label carries no text

On vLLM a signal travels in the request's ``kv_transfer_params`` under the key ``"fhr"``; vLLM
passes that dictionary to the offload tier unchanged. On SGLang the adapter turns the same
signal into ``session_id`` and calls to ``/open_session`` and ``/close_session``.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

SIGNAL_KEY = "fhr"
SIGNAL_VERSION = 1
MAX_EXPIRES_S = 3600.0          # holds are capped at one hour
MAX_SESSION_LEN = 256
MAX_APP_LEN = 64


@dataclass(frozen=True)
class Signal:
    session: str | None = None
    turn: int | None = None
    tenant: str | None = None
    done: bool | None = None
    ephemeral: bool = False
    expected_return_s: float | None = None
    expires_s: float | None = None
    keep_tokens: int | None = None
    app: str | None = None

    @property
    def holds(self) -> bool:
        """True if the signal asks for the session's history to be held for a stated time."""
        return self.done is not True and not self.ephemeral and (
            self.expected_return_s is not None or self.expires_s is not None
        )

    def to_dict(self) -> dict[str, Any]:
        d = {k: v for k, v in asdict(self).items() if v is not None and v is not False}
        if self.done is False:
            d["done"] = False
        d["v"] = SIGNAL_VERSION
        return d


def _num(v: Any, lo: float, hi: float) -> float | None:
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        return None
    if v != v or v < lo:            # NaN or below range
        return None
    return float(min(v, hi))


def _int(v: Any, lo: int) -> int | None:
    if isinstance(v, bool) or not isinstance(v, int) or v < lo:
        return None
    return v


def from_dict(d: Any) -> Signal | None:
    """Build a Signal from untrusted input. Bad fields are dropped, never raised on."""
    if not isinstance(d, dict):
        return None
    session = d.get("session")
    if not isinstance(session, str) or not session or len(session) > MAX_SESSION_LEN:
        session = None
    tenant = d.get("tenant")
    if not isinstance(tenant, str) or not tenant:
        tenant = None
    done = d.get("done")
    if not isinstance(done, bool):
        done = None
    app = d.get("app")
    if not isinstance(app, str) or not app or len(app) > MAX_APP_LEN:
        app = None
    return Signal(
        session=session,
        turn=_int(d.get("turn"), 1),
        tenant=tenant,
        done=done,
        ephemeral=d.get("ephemeral") is True,
        expected_return_s=_num(d.get("expected_return_s"), 0.0, MAX_EXPIRES_S),
        expires_s=_num(d.get("expires_s"), 0.0, MAX_EXPIRES_S),
        keep_tokens=_int(d.get("keep_tokens"), 0),
        app=app,
    )


def parse(kv_transfer_params: Any) -> Signal | None:
    """Read the signal from a request's ``kv_transfer_params``; None if there is none."""
    if not isinstance(kv_transfer_params, dict):
        return None
    return from_dict(kv_transfer_params.get(SIGNAL_KEY))


def attach(kv_transfer_params: dict | None, signal: Signal) -> dict:
    """Return a copy of ``kv_transfer_params`` carrying ``signal`` under the FHR key."""
    out = dict(kv_transfer_params or {})
    out[SIGNAL_KEY] = signal.to_dict()
    return out


def strip(kv_transfer_params: Any) -> Any:
    """Remove a client-supplied signal (the adapter does this for untrusted clients)."""
    if isinstance(kv_transfer_params, dict) and SIGNAL_KEY in kv_transfer_params:
        out = dict(kv_transfer_params)
        del out[SIGNAL_KEY]
        return out
    return kv_transfer_params
