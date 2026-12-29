"""Session lifecycle signals (``fhr3.signals``).

Everything parsed here comes from a request body, so it is untrusted: bad fields are dropped
and nothing raises.
"""

from __future__ import annotations

import dataclasses
import math

import pytest

from fhr3 import signals
from fhr3.signals import MAX_EXPIRES_S, MAX_SESSION_LEN, SIGNAL_KEY, Signal, attach, from_dict, parse, strip

NAN = float("nan")
INF = float("inf")


# -- from_dict: the container ------------------------------------------------------------------

@pytest.mark.parametrize("not_a_dict", [None, "session", 7, 1.5, True, ["session", "s"], ("a",), b"fhr", {"a"}])
def test_from_dict_returns_none_for_anything_but_a_dict(not_a_dict):
    assert from_dict(not_a_dict) is None


def test_from_dict_reads_every_field_of_the_vocabulary():
    sig = from_dict({
        "session": "chat-42", "turn": 3, "tenant": "t-04", "done": False, "ephemeral": True,
        "expected_return_s": 12, "expires_s": 600.5, "keep_tokens": 2048,
    })
    assert sig == Signal(session="chat-42", turn=3, tenant="t-04", done=False, ephemeral=True,
                         expected_return_s=12.0, expires_s=600.5, keep_tokens=2048)


def test_an_empty_dict_is_a_signal_that_says_nothing():
    assert from_dict({}) == Signal()


def test_unknown_keys_are_ignored():
    assert from_dict({"session": "s", "priority": 9, "v": 99, "kv_hints": {"pin": True}}) == Signal(session="s")


# -- from_dict: one bad field never spoils the others ------------------------------------------

@pytest.mark.parametrize("bad", [None, 5, 5.0, True, ["s"], {"id": "s"}, b"bytes", ""])
def test_session_must_be_a_non_empty_string(bad):
    sig = from_dict({"session": bad, "turn": 2})
    assert sig.session is None
    assert sig.turn == 2                       # the rest of the signal survives


def test_session_at_the_length_limit_is_kept_and_one_longer_is_dropped():
    assert MAX_SESSION_LEN == 256
    assert from_dict({"session": "s" * 256}).session == "s" * 256
    assert from_dict({"session": "s" * 257}).session is None
    assert from_dict({"session": "s" * 1_000_000}).session is None


@pytest.mark.parametrize("bad", [None, True, False, 0, -1, 2.0, 1.5, "3", [3], NAN, INF])
def test_turn_must_be_a_positive_integer(bad):
    assert from_dict({"turn": bad, "session": "s"}) == Signal(session="s")


def test_turn_counts_the_current_request_so_one_is_the_first_valid_turn():
    assert from_dict({"turn": 1}).turn == 1


@pytest.mark.parametrize("bad", [None, "", 4, True, ["t"], {"t": 1}])
def test_tenant_must_be_a_non_empty_string(bad):
    assert from_dict({"tenant": bad}).tenant is None


@pytest.mark.parametrize("bad", [None, 1, 0, "true", "false", "yes", [], [True], 1.0])
def test_done_is_only_read_from_a_real_boolean(bad):
    assert from_dict({"done": bad}).done is None


def test_done_false_means_known_live_and_is_not_confused_with_absent():
    assert from_dict({"done": False}).done is False
    assert from_dict({"done": True}).done is True
    assert from_dict({}).done is None


@pytest.mark.parametrize("bad", [None, 1, "true", "yes", [True], 1.0, False])
def test_ephemeral_is_true_only_for_the_boolean_true(bad):
    assert from_dict({"ephemeral": bad}).ephemeral is False


def test_ephemeral_true_is_read():
    assert from_dict({"ephemeral": True}).ephemeral is True


@pytest.mark.parametrize("field", ["expected_return_s", "expires_s"])
@pytest.mark.parametrize("bad", [None, True, False, "600", [600], {"s": 600}, NAN, -1, -0.001, -INF, b"600"])
def test_durations_drop_bad_types_nan_negatives_and_booleans(field, bad):
    sig = from_dict({field: bad, "session": "s"})
    assert getattr(sig, field) is None
    assert sig.session == "s"


@pytest.mark.parametrize("field", ["expected_return_s", "expires_s"])
@pytest.mark.parametrize("given, expected", [(0, 0.0), (0.0, 0.0), (1, 1.0), (59.5, 59.5), (3600, 3600.0)])
def test_durations_accept_non_negative_numbers_as_floats(field, given, expected):
    value = getattr(from_dict({field: given}), field)
    assert value == expected
    assert isinstance(value, float)


@pytest.mark.parametrize("field", ["expected_return_s", "expires_s"])
@pytest.mark.parametrize("too_long", [3600.001, 3601, 86_400, 1e308, INF, 10 ** 400])
def test_durations_are_capped_at_one_hour(field, too_long):
    # Holds are bounded by expires_s, capped at one hour.
    assert MAX_EXPIRES_S == 3600.0
    value = getattr(from_dict({field: too_long}), field)
    assert value == 3600.0
    assert math.isfinite(value)


@pytest.mark.parametrize("bad", [None, True, False, -1, 1.0, 2048.5, "2048", [1], NAN])
def test_keep_tokens_must_be_a_non_negative_integer(bad):
    assert from_dict({"keep_tokens": bad}).keep_tokens is None


def test_keep_tokens_zero_is_meaningful_and_kept():
    assert from_dict({"keep_tokens": 0}).keep_tokens == 0
    assert from_dict({"keep_tokens": 4096}).keep_tokens == 4096


@pytest.mark.parametrize("junk", [
    {"session": object(), "turn": object(), "tenant": object(), "done": object(), "ephemeral": object(),
     "expected_return_s": object(), "expires_s": object(), "keep_tokens": object()},
    {"session": ["a"], "turn": {"n": 1}, "tenant": 1.5, "done": "no", "ephemeral": [],
     "expected_return_s": "soon", "expires_s": [1, 2], "keep_tokens": "all"},
    {"session": NAN, "turn": NAN, "tenant": NAN, "done": NAN, "ephemeral": NAN,
     "expected_return_s": NAN, "expires_s": NAN, "keep_tokens": NAN},
    {1: 2, None: 3, ("a", "b"): 4},
    {"session": "s" * 10_000, "turn": -(10 ** 30), "expires_s": -(10 ** 400), "keep_tokens": -5},
])
def test_junk_is_dropped_field_by_field_and_never_raises(junk):
    assert from_dict(junk) == Signal()


# -- holds -------------------------------------------------------------------------------------

@pytest.mark.parametrize("sig, expected", [
    (Signal(), False),
    (Signal(session="s", turn=2), False),
    (Signal(expires_s=600.0), True),
    (Signal(expected_return_s=30.0), True),
    (Signal(expected_return_s=30.0, expires_s=600.0), True),
    (Signal(done=False), False),                                  # live, but no stated time
    (Signal(done=False, expires_s=600.0), True),
    (Signal(done=True, expires_s=600.0), False),                  # done releases at once
    (Signal(done=True, expected_return_s=30.0), False),
    (Signal(ephemeral=True, expires_s=600.0), False),             # one-off: nothing worth keeping
    (Signal(ephemeral=True, expected_return_s=5.0), False),
    (Signal(keep_tokens=100), False),
])
def test_holds_only_when_live_not_one_off_and_a_time_is_stated(sig, expected):
    assert sig.holds is expected


def test_a_parsed_hold_is_never_longer_than_one_hour():
    sig = parse({"fhr": {"session": "s", "expires_s": 10 ** 9, "expected_return_s": 10 ** 9}})
    assert sig.holds
    assert sig.expires_s == sig.expected_return_s == 3600.0


# -- to_dict / attach / parse ------------------------------------------------------------------

def test_to_dict_leaves_out_what_is_unset_and_carries_the_version():
    assert Signal().to_dict() == {"v": signals.SIGNAL_VERSION}
    assert Signal(session="s", turn=1).to_dict() == {"session": "s", "turn": 1, "v": signals.SIGNAL_VERSION}


def test_to_dict_keeps_done_false_because_it_means_known_live():
    assert Signal(done=False).to_dict()["done"] is False
    assert Signal(done=True).to_dict()["done"] is True
    assert "done" not in Signal().to_dict()


def test_to_dict_keeps_zero_values_that_carry_meaning():
    d = Signal(expected_return_s=0.0, expires_s=0.0, keep_tokens=0).to_dict()
    assert d["expected_return_s"] == 0.0 and d["expires_s"] == 0.0 and d["keep_tokens"] == 0


ROUND_TRIP = [
    Signal(),
    Signal(session="chat-1"),
    Signal(session="chat-1", turn=1, tenant="t-a"),
    Signal(session="chat-1", turn=7, done=True),
    Signal(session="chat-1", turn=7, done=False, expected_return_s=45.0, expires_s=600.0),
    Signal(ephemeral=True),
    Signal(session="x" * MAX_SESSION_LEN, turn=10 ** 6, keep_tokens=0),
    Signal(session="s", expected_return_s=0.0, expires_s=3600.0, keep_tokens=8192),
    Signal(session="s", turn=2, tenant="t-b", done=False, ephemeral=True, expected_return_s=1.5,
           expires_s=2.5, keep_tokens=3),
]


@pytest.mark.parametrize("sig", ROUND_TRIP, ids=[str(i) for i in range(len(ROUND_TRIP))])
def test_attach_then_parse_gives_the_signal_back(sig):
    assert parse(attach(None, sig)) == sig
    assert parse(attach({"other": 1}, sig)) == sig


def test_attach_puts_the_signal_under_the_fhr_key_and_keeps_other_params():
    assert SIGNAL_KEY == "fhr"
    params = {"do_remote_decode": True, "transfer_host": "h"}
    out = attach(params, Signal(session="s", done=True))
    assert out == {"do_remote_decode": True, "transfer_host": "h",
                   "fhr": {"session": "s", "done": True, "v": signals.SIGNAL_VERSION}}


def test_attach_returns_a_copy_and_does_not_change_its_input():
    params = {"a": 1}
    out = attach(params, Signal(session="s"))
    assert params == {"a": 1}
    assert out is not params


def test_attach_replaces_a_signal_that_was_already_there():
    out = attach({"fhr": {"session": "old", "done": True}}, Signal(session="new"))
    assert parse(out) == Signal(session="new")


@pytest.mark.parametrize("params", [None, "fhr", 3, ["fhr"], {}, {"other": {"session": "s"}}])
def test_parse_returns_none_when_there_is_no_signal(params):
    assert parse(params) is None


@pytest.mark.parametrize("not_a_signal", [None, "done", 1, True, ["done"]])
def test_parse_returns_none_when_the_fhr_value_is_not_a_dict(not_a_signal):
    assert parse({"fhr": not_a_signal}) is None


def test_parse_applies_the_same_validation_as_from_dict():
    sig = parse({"fhr": {"session": "s" * 300, "turn": True, "expires_s": NAN, "done": "yes", "keep_tokens": 5}})
    assert sig == Signal(keep_tokens=5)


def test_a_signal_built_in_code_with_a_long_hold_is_capped_when_it_is_read_back():
    assert parse(attach(None, Signal(session="s", expires_s=7200.0))).expires_s == 3600.0


# -- strip -------------------------------------------------------------------------------------

def test_strip_removes_a_client_supplied_signal_and_keeps_the_rest():
    params = {"fhr": {"done": False, "expires_s": 3600}, "transfer_host": "h"}
    out = strip(params)
    assert out == {"transfer_host": "h"}
    assert parse(out) is None


def test_strip_does_not_change_its_input():
    params = {"fhr": {"done": True}, "x": 1}
    strip(params)
    assert params == {"fhr": {"done": True}, "x": 1}


def test_strip_removes_the_key_whatever_its_value_is():
    for value in (None, "junk", 0, [], {"session": "s"}):
        assert strip({"fhr": value, "x": 1}) == {"x": 1}


def test_strip_leaves_params_without_a_signal_alone():
    params = {"x": 1}
    assert strip(params) is params


@pytest.mark.parametrize("not_a_dict", [None, "fhr", 0, ["fhr"]])
def test_strip_passes_non_dicts_through(not_a_dict):
    assert strip(not_a_dict) == not_a_dict


def test_strip_then_attach_replaces_what_an_untrusted_client_sent():
    client = {"fhr": {"session": "theirs", "done": False, "expires_s": 3600}, "x": 1}
    out = attach(strip(client), Signal(session="ours", turn=2))
    assert parse(out) == Signal(session="ours", turn=2)
    assert out["x"] == 1


# -- the dataclass -----------------------------------------------------------------------------

def test_signal_is_immutable():
    with pytest.raises(dataclasses.FrozenInstanceError):
        Signal(session="s").done = True


def test_signal_defaults_say_nothing():
    sig = Signal()
    assert (sig.session, sig.turn, sig.tenant, sig.done, sig.expected_return_s, sig.expires_s, sig.keep_tokens) == (None,) * 7
    assert sig.ephemeral is False
    assert not sig.holds
