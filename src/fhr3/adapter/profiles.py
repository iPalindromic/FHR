"""Application profiles: the defaults the analyzer learned from telemetry.

When a client says nothing about its session, the router filter falls back on what the fleet
has observed for that application: how long its sessions usually take to return at each turn
count, and whether it is one-off.

``ProfileCache`` pulls the profile document in the background and answers lookups from
memory, so a slow or absent analyzer never delays a request. A document that the analyzer
has not renewed by its ``expires_at`` stops supplying defaults: stale guesses about return
times are worse than none.

Document schema (``GET {analyzer_url}/v1/profiles?deployment=NAME``, with an ``ETag``)::

    {"deployment": "llama-prod", "generated_at": 1732650000.0, "expires_at": 1732650600.0,
     "default": {"one_off": false, "template_tokens": 0, "expires_s": {"1": 580, "8": 300}},
     "apps": {"hr-assistant": {"one_off": false, "template_tokens": 3968,
                               "expires_s": {"1": 600, "4": 420}}}}

``expires_s`` maps a turn count ("1" to "8"; "8" means 8 or more) to a hold time in seconds.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import Any

import ssl

import aiohttp

from fhr3 import signals
from fhr3.adapter.fields import is_token_count

log = logging.getLogger(__name__)

MAX_TURN_CLASS = 8                        # turn classes are 1 to "8 or more"
MAX_DOCUMENT_BYTES = 16 * 1024 * 1024     # refuse to buffer more than this from the analyzer


@dataclass(frozen=True)
class ProfileDefaults:
    """What a profile says about one request. The zero value means "nothing known"."""

    expires_s: float | None = None
    one_off: bool = False
    template_tokens: int = 0


NO_DEFAULTS = ProfileDefaults()


@dataclass(frozen=True)
class AppProfile:
    """One application's entry in the document, validated."""

    one_off: bool = False
    template_tokens: int = 0
    expires_s: Mapping[int, float] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, raw: Any) -> AppProfile:
        """Build from untrusted input; anything malformed is dropped rather than raised on."""
        if not isinstance(raw, dict):
            return cls()
        tokens = raw.get("template_tokens")
        return cls(
            one_off=raw.get("one_off") is True,
            template_tokens=tokens if is_token_count(tokens) else 0,
            expires_s=_hold_times(raw.get("expires_s")),
        )

    def hold_time(self, turn: int) -> float | None:
        """The entry for ``turn``, else the nearest lower turn's; None if there is none."""
        for candidate in range(min(turn, MAX_TURN_CLASS), 0, -1):
            if candidate in self.expires_s:
                return self.expires_s[candidate]
        return None


@dataclass(frozen=True)
class ProfileDocument:
    """One response of the analyzer's profile endpoint, validated."""

    generated_at: float
    expires_at: float
    default: AppProfile
    apps: Mapping[str, AppProfile]

    @classmethod
    def from_dict(cls, raw: Any, deployment: str | None = None) -> ProfileDocument:
        """Validate a decoded document. Raises ValueError if it cannot be used at all."""
        if not isinstance(raw, dict):
            raise ValueError("profile document is not a JSON object")
        if deployment is not None and raw.get("deployment") not in (None, deployment):
            raise ValueError("profile document is for another deployment")
        apps = raw.get("apps")
        return cls(
            generated_at=_timestamp(raw, "generated_at"),
            expires_at=_timestamp(raw, "expires_at"),
            default=AppProfile.from_dict(raw.get("default")),
            apps={
                name: AppProfile.from_dict(profile)
                for name, profile in (apps.items() if isinstance(apps, dict) else ())
            },
        )

    def defaults(self, app: str | None, turn: int) -> ProfileDefaults:
        """The application's profile, falling back to the default profile where it is silent."""
        profile = self.apps.get(app, self.default) if app is not None else self.default
        expires_s = profile.hold_time(turn)
        if expires_s is None:
            expires_s = self.default.hold_time(turn)
        return ProfileDefaults(expires_s, profile.one_off, profile.template_tokens)


class ProfileCache:
    """The current profile document of one deployment, refreshed in the background."""

    def __init__(
        self,
        analyzer_url: str | None,
        deployment: str | None,
        *,
        refresh_s: float = 30.0,
        timeout_s: float = 5.0,
        clock: Callable[[], float] = time.time,
        ca: str | None = None,
        cert: str | None = None,
        key: str | None = None,
    ) -> None:
        self._url = None if analyzer_url is None else analyzer_url.rstrip("/") + "/v1/profiles"
        # The analyzer authenticates callers by client certificate (mutual TLS).
        self._ssl: ssl.SSLContext | None = None
        if analyzer_url is not None and analyzer_url.startswith("https://") and (ca or cert):
            self._ssl = ssl.create_default_context(cafile=ca)
            if cert and key:
                self._ssl.load_cert_chain(cert, key)
        self._deployment = deployment
        self._refresh_s = refresh_s
        self._timeout = aiohttp.ClientTimeout(total=timeout_s)
        self._clock = clock
        self._document: ProfileDocument | None = None
        self._etag: str | None = None
        self._http: aiohttp.ClientSession | None = None
        self._task: asyncio.Task[None] | None = None

    def lookup(self, app: str | None, turn: int, now: float) -> ProfileDefaults:
        """Defaults for a request of ``app`` at ``turn``. In memory; never waits."""
        document = self._document
        if document is None or now >= document.expires_at:
            return NO_DEFAULTS
        return document.defaults(app, turn)

    def age_s(self, now: float) -> float | None:
        """Seconds since the analyzer generated the current document; None without one."""
        return None if self._document is None else max(now - self._document.generated_at, 0.0)

    def start(self) -> None:
        """Begin refreshing in the background. Does nothing without an analyzer."""
        if self._url is not None and self._task is None:
            self._task = asyncio.create_task(self._refresh_forever())

    async def close(self) -> None:
        """Stop refreshing and release the connection to the analyzer."""
        if self._task is not None:
            self._task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self._task
            self._task = None
        if self._http is not None:
            await self._http.close()
            self._http = None

    async def refresh(self) -> bool:
        """Fetch the document once. False if it failed; the current document is then kept."""
        if self._url is None:
            return False
        try:
            await self._fetch(self._url)
        except Exception as exc:  # whatever the analyzer sends, refreshing must go on
            log.warning(
                "profile refresh failed (%s); keeping the current profiles until they expire",
                type(exc).__name__,
            )
            return False
        return True

    async def _refresh_forever(self) -> None:
        while True:
            await self.refresh()
            await asyncio.sleep(self._refresh_s)

    async def _fetch(self, url: str) -> None:
        if self._http is None:
            self._http = aiohttp.ClientSession(timeout=self._timeout)
        params = {} if self._deployment is None else {"deployment": self._deployment}
        async with self._http.get(url, params=params, headers=self._validators(), ssl=self._ssl) as response:
            if response.status == 304:
                return
            if response.status != 200:
                raise ValueError(f"analyzer answered {response.status}")
            raw = await _read_capped(response, MAX_DOCUMENT_BYTES)
            etag = response.headers.get("ETag")
        self._document = ProfileDocument.from_dict(json.loads(raw), self._deployment)
        self._etag = etag

    def _validators(self) -> dict[str, str]:
        """Ask "has it changed?" only while the copy held will outlive the next refresh.

        A 304 cannot extend ``expires_at``, so near expiry the document is fetched in full
        even if the analyzer's ETag has not moved.
        """
        document = self._document
        if self._etag is None or document is None:
            return {}
        if document.expires_at <= self._clock() + self._refresh_s:
            return {}
        return {"If-None-Match": self._etag}


def _timestamp(raw: dict[str, Any], key: str) -> float:
    value = raw.get(key)
    if isinstance(value, bool) or not isinstance(value, (int, float)) or value != value:
        raise ValueError(f"profile document has no usable {key}")
    return float(value)


def _hold_times(raw: Any) -> dict[int, float]:
    """Parse ``expires_s``: turn counts 1..8 to seconds, capped at one hour."""
    holds: dict[int, float] = {}
    for key, value in raw.items() if isinstance(raw, dict) else ():
        turn = int(key) if isinstance(key, str) and key.isdecimal() else 0
        usable = isinstance(value, (int, float)) and not isinstance(value, bool) and value >= 0
        if 1 <= turn <= MAX_TURN_CLASS and usable:
            holds[turn] = float(min(value, signals.MAX_EXPIRES_S))
    return holds


async def _read_capped(response: aiohttp.ClientResponse, limit: int) -> bytes:
    """Read the body, refusing one larger than ``limit`` instead of buffering it."""
    body = bytearray()
    async for chunk in response.content.iter_any():
        body += chunk
        if len(body) > limit:
            raise ValueError("profile document is too large")
    return bytes(body)
