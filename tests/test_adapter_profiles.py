"""Application profiles: lookups, expiry, and refreshing from a fake analyzer."""

from __future__ import annotations

import asyncio
import copy
import logging

import pytest
from aiohttp import web
from aiohttp.test_utils import TestServer

from fhr3 import signals
from fhr3.adapter.profiles import NO_DEFAULTS, ProfileCache, ProfileDefaults, ProfileDocument

DOCUMENT = {
    "deployment": "llama-prod",
    "generated_at": 1000.0,
    "expires_at": 1600.0,
    "default": {
        "one_off": False,
        "template_tokens": 0,
        "expires_s": {"1": 580, "2": 530, "8": 300},
    },
    "apps": {
        "hr-assistant": {
            "one_off": False,
            "template_tokens": 3968,
            "expires_s": {"1": 600, "4": 420},
        },
        "ticket-triage": {"one_off": True, "template_tokens": 1536, "expires_s": {}},
        "late-starter": {"one_off": False, "template_tokens": 64, "expires_s": {"3": 90}},
    },
}


class Clock:
    def __init__(self, now: float = 1010.0) -> None:
        self.now = now

    def __call__(self) -> float:
        return self.now


class FakeAnalyzer:
    """Serves ``DOCUMENT`` the way the analyzer's profile endpoint is specified to."""

    def __init__(self) -> None:
        self.document = copy.deepcopy(DOCUMENT)
        self.version = 1
        self.status = 200
        self.raw: bytes | None = None       # send this instead of the document
        self.queries: list[dict[str, str]] = []
        self.validators: list[str | None] = []
        self.server: TestServer | None = None
        self.url = ""

    def publish(self, **changes) -> None:
        self.document.update(changes)
        self.version += 1

    async def profiles(self, request: web.Request) -> web.Response:
        self.queries.append(dict(request.query))
        self.validators.append(request.headers.get("If-None-Match"))
        etag = f'"v{self.version}"'
        if self.status != 200:
            return web.Response(status=self.status)
        if request.headers.get("If-None-Match") == etag:
            return web.Response(status=304, headers={"ETag": etag})
        if self.raw is not None:
            return web.Response(body=self.raw, content_type="application/json")
        return web.json_response(self.document, headers={"ETag": etag})


@pytest.fixture
async def analyzer():
    fake = FakeAnalyzer()
    app = web.Application()
    app.router.add_get("/v1/profiles", fake.profiles)
    fake.server = TestServer(app)
    await fake.server.start_server()
    fake.url = str(fake.server.make_url(""))
    yield fake
    await fake.server.close()


@pytest.fixture
def clock() -> Clock:
    return Clock()


@pytest.fixture
async def cache(analyzer, clock):
    profiles = ProfileCache(analyzer.url, "llama-prod", refresh_s=30.0, clock=clock)
    yield profiles
    await profiles.close()


# -- the document ----------------------------------------------------------------------


def test_exact_turn_then_nearest_lower_turn():
    document = ProfileDocument.from_dict(DOCUMENT)
    assert document.defaults("hr-assistant", 1) == ProfileDefaults(600.0, False, 3968)
    assert document.defaults("hr-assistant", 3).expires_s == 600.0
    assert document.defaults("hr-assistant", 4).expires_s == 420.0
    assert document.defaults("hr-assistant", 7).expires_s == 420.0


def test_turn_eight_stands_for_eight_or_more():
    document = ProfileDocument.from_dict(DOCUMENT)
    assert document.defaults(None, 7).expires_s == 530.0
    assert document.defaults(None, 8).expires_s == 300.0
    assert document.defaults(None, 40).expires_s == 300.0
    assert document.defaults("hr-assistant", 40).expires_s == 420.0


def test_default_profile_fills_what_the_application_leaves_out():
    document = ProfileDocument.from_dict(DOCUMENT)
    # No entry at or below turn 2 for this application: the default profile's turn 2.
    assert document.defaults("late-starter", 2) == ProfileDefaults(530.0, False, 64)
    assert document.defaults("late-starter", 3).expires_s == 90.0
    assert document.defaults("unknown-app", 1) == ProfileDefaults(580.0, False, 0)
    assert document.defaults(None, 2) == ProfileDefaults(530.0, False, 0)


def test_nothing_when_neither_profile_has_an_entry():
    document = ProfileDocument.from_dict({**DOCUMENT, "default": {"expires_s": {"3": 100}}})
    assert document.defaults("late-starter", 2).expires_s is None
    assert document.defaults(None, 0).expires_s is None


def test_one_off_flag_and_template_length_come_from_the_application():
    document = ProfileDocument.from_dict(DOCUMENT)
    defaults = document.defaults("ticket-triage", 1)
    assert (defaults.one_off, defaults.template_tokens) == (True, 1536)


def test_hold_times_are_capped_at_one_hour():
    document = ProfileDocument.from_dict(
        {**DOCUMENT, "default": {"expires_s": {"1": 10 * signals.MAX_EXPIRES_S}}}
    )
    assert document.defaults(None, 1).expires_s == signals.MAX_EXPIRES_S


def test_malformed_entries_are_dropped_not_fatal():
    document = ProfileDocument.from_dict(
        {
            "generated_at": 1,
            "expires_at": 2,
            "default": "nonsense",
            "apps": {
                "a": {
                    "one_off": "yes",
                    "template_tokens": -4,
                    "expires_s": {"0": 1, "9": 1, "x": 1, "2": -1, "3": "long", "4": True, "5": 50},
                },
                "b": None,
            },
        }
    )
    assert document.defaults("a", 8) == ProfileDefaults(50.0, False, 0)
    assert document.defaults("a", 4).expires_s is None
    assert document.defaults("b", 1) == NO_DEFAULTS


@pytest.mark.parametrize(
    "raw",
    [
        [],
        {"generated_at": 1},
        {"generated_at": 1, "expires_at": "soon"},
        {"generated_at": True, "expires_at": 2},
        {"generated_at": 1, "expires_at": 2, "deployment": "another"},
    ],
)
def test_unusable_documents_are_refused(raw):
    with pytest.raises(ValueError):
        ProfileDocument.from_dict(raw, deployment="llama-prod")


# -- the cache -------------------------------------------------------------------------


async def test_no_defaults_before_the_first_fetch_or_without_an_analyzer(cache):
    assert cache.lookup("hr-assistant", 1, now=1010.0) == NO_DEFAULTS
    assert cache.age_s(1010.0) is None

    detached = ProfileCache(None, None)
    assert await detached.refresh() is False
    detached.start()  # nothing to refresh from: no task, nothing to close
    assert detached.lookup("hr-assistant", 1, now=1010.0) == NO_DEFAULTS
    await detached.close()


async def test_refresh_fetches_the_deployments_profiles(cache, analyzer):
    assert await cache.refresh() is True
    assert analyzer.queries == [{"deployment": "llama-prod"}]
    assert cache.lookup("hr-assistant", 4, now=1010.0) == ProfileDefaults(420.0, False, 3968)
    assert cache.age_s(1010.0) == 10.0


async def test_expired_document_yields_no_defaults(cache):
    await cache.refresh()
    assert cache.lookup("hr-assistant", 1, now=1599.0).expires_s == 600.0
    assert cache.lookup("hr-assistant", 1, now=1600.0) == NO_DEFAULTS
    assert cache.lookup("ticket-triage", 1, now=1601.0) == NO_DEFAULTS


async def test_unchanged_document_is_revalidated_with_its_etag(cache, analyzer):
    await cache.refresh()
    assert await cache.refresh() is True
    assert analyzer.validators == [None, '"v1"']
    assert cache.lookup(None, 1, now=1010.0).expires_s == 580.0

    analyzer.publish(default={"expires_s": {"1": 111}})
    await cache.refresh()
    assert cache.lookup(None, 1, now=1010.0).expires_s == 111.0


async def test_document_about_to_expire_is_fetched_in_full(cache, analyzer, clock):
    """A 304 cannot move ``expires_at``, so near expiry the validator is left out."""
    await cache.refresh()
    clock.now = 1580.0  # expires at 1600, next refresh at 1610
    analyzer.document["expires_at"] = 2200.0  # renewed, but the analyzer kept its ETag
    await cache.refresh()
    assert analyzer.validators == [None, None]
    assert cache.lookup(None, 1, now=1700.0).expires_s == 580.0


@pytest.mark.parametrize("failure", ["status", "garbage", "wrong-shape", "unreachable"])
async def test_failed_refresh_keeps_the_document_until_it_expires(cache, analyzer, failure, caplog):
    await cache.refresh()
    analyzer.version += 1
    if failure == "status":
        analyzer.status = 503
    elif failure == "garbage":
        analyzer.raw = b"{not json"
    elif failure == "wrong-shape":
        analyzer.raw = b'{"apps": {}}'
    else:
        await analyzer.server.close()

    with caplog.at_level(logging.WARNING, logger="fhr3.adapter.profiles"):
        assert await cache.refresh() is False

    assert "profile refresh failed" in caplog.text
    assert cache.lookup("hr-assistant", 1, now=1599.0).expires_s == 600.0
    assert cache.lookup("hr-assistant", 1, now=1600.0) == NO_DEFAULTS


async def test_background_task_keeps_refreshing(analyzer):
    cache = ProfileCache(analyzer.url, "llama-prod", refresh_s=0.01, clock=Clock())
    cache.start()

    async def until_the_new_document_is_in_use() -> None:
        while cache.lookup(None, 1, now=1010.0).expires_s != 111.0:
            if len(analyzer.queries) == 2:
                analyzer.publish(default={"expires_s": {"1": 111}})
            await asyncio.sleep(0.01)

    try:
        await asyncio.wait_for(until_the_new_document_is_in_use(), 5)
    finally:
        await cache.close()
    await asyncio.sleep(0.05)   # a request already on the wire may still land
    seen = len(analyzer.queries)
    await asyncio.sleep(0.05)
    assert len(analyzer.queries) == seen  # closing stopped the refreshes
