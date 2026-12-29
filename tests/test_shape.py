"""Reuse lost to prompt shape (``fhr3.collector.shape``).

A prompt that starts with a per-request value hashes differently from its first chunk on, so
prefix hashes never see that the rest repeats. The analyzer here works on token IDs instead.
"""

from __future__ import annotations

import random

import pytest

from fhr3.collector.shape import ShapeAnalyzer, piece_fingerprints
from fhr3.records import ShapeDelta

KEY = b"K" * 32


def tokens(seed: int, n: int) -> list[int]:
    rng = random.Random(seed)
    return [rng.randrange(1000, 60000) for _ in range(n)]


TEMPLATE = tokens(2024, 480)                       # the text every session of the application sends


def header(session: int, n: int = 20) -> list[int]:
    """A per-request value at the start of the prompt: different for every session."""
    return tokens(900_000 + session, n)


def send(sa: ShapeAnalyzer, session: str, prompt: list, tenant: str = "t-a", root: bytes | None = None,
         chunk: int = 16, close: bool = True) -> None:
    """Feed a first turn chunk by chunk, as the collector does, and end the turn."""
    for i in range(0, len(prompt), chunk):
        sa.feed(session, tenant, root, prompt[i:i + chunk])
    if close:
        sa.close(session)


def no_root(tenant, raw):
    return None


def take_one(sa: ShapeAnalyzer) -> ShapeDelta:
    (delta,) = sa.take(no_root)
    return delta


# -- detection ---------------------------------------------------------------------------------

def test_a_shared_template_behind_a_per_request_header_is_detected_once_k_sessions_sent_it():
    k, header_len = 4, 20
    sa = ShapeAnalyzer(k_sessions=k)
    template_starts = {start for _fp, start, _n in piece_fingerprints(TEMPLATE, KEY)}
    for s in range(1, 8):
        send(sa, f"s{s}", header(s, header_len) + TEMPLATE)
        delta = take_one(sa)
        assert (delta.tenant, delta.root, delta.requests) == ("t-a", None, 1)
        assert delta.computed_tokens == header_len + len(TEMPLATE)
        if s < k:
            # Fewer than k sessions have sent the template: nothing is said about it.
            assert (delta.repeated_tokens, delta.offset_sum, delta.offset_n) == (0, 0, 0), s
        else:
            # Most of the template is counted as repeated but computed ...
            assert len(TEMPLATE) // 2 <= delta.repeated_tokens <= len(TEMPLATE), s
            # ... and the offset of the first repeated piece points past the varying header,
            # at a piece boundary of the template itself.
            assert delta.offset_n == 1
            assert delta.offset_sum >= header_len
            assert delta.offset_sum - header_len in template_starts
            assert delta.offset_sum < header_len + len(TEMPLATE) // 2


def test_boundaries_follow_the_content_so_headers_of_any_length_are_seen_through():
    k = 3
    sa = ShapeAnalyzer(k_sessions=k)
    lengths = [5, 9, 14, 23, 31, 47, 64, 100]
    repeated = []
    for s, n in enumerate(lengths, start=1):
        send(sa, f"s{s}", header(s, n) + TEMPLATE)
        delta = take_one(sa)
        assert delta.computed_tokens == n + len(TEMPLATE)
        if s >= k:
            assert delta.offset_n == 1 and delta.offset_sum >= n
            repeated.append(delta.repeated_tokens)
        else:
            assert delta.repeated_tokens == 0
    assert all(r >= len(TEMPLATE) // 2 for r in repeated)


def test_a_template_at_the_very_start_is_also_counted_if_it_was_computed():
    # No header at all, but the chunks were computed (the cache had lost them, say).
    sa = ShapeAnalyzer(k_sessions=2)
    send(sa, "s1", TEMPLATE)
    send(sa, "s2", TEMPLATE)
    delta = take_one(sa)
    assert delta.requests == 2
    assert delta.offset_n == 1 and delta.offset_sum == 0            # the second session, from token 0
    assert delta.repeated_tokens >= len(TEMPLATE) - 128             # all but an unfinished last piece


def test_prompts_that_differ_everywhere_produce_nothing():
    sa = ShapeAnalyzer(k_sessions=2)
    for s in range(1, 13):
        send(sa, f"s{s}", tokens(5000 + s, 500))
    delta = take_one(sa)
    assert delta.requests == 12
    assert delta.computed_tokens == 12 * 500
    assert (delta.repeated_tokens, delta.offset_sum, delta.offset_n) == (0, 0, 0)
    assert sa.top_pieces("t-a", KEY) == []


def test_identical_prompts_from_fewer_than_k_sessions_produce_nothing():
    sa = ShapeAnalyzer(k_sessions=5)
    for s in range(1, 5):
        send(sa, f"s{s}", header(s) + TEMPLATE)
    delta = take_one(sa)
    assert delta.requests == 4
    assert delta.repeated_tokens == 0 and delta.offset_n == 0
    assert sa.top_pieces("t-a", KEY) == []


def test_one_session_repeating_itself_is_not_k_sessions():
    sa = ShapeAnalyzer(k_sessions=2)
    for attempt in range(6):
        send(sa, "the-only-session", header(attempt) + TEMPLATE)
    delta = take_one(sa)
    assert delta.repeated_tokens == 0 and delta.offset_n == 0


def test_k_sessions_is_never_less_than_two():
    sa = ShapeAnalyzer(k_sessions=1)
    send(sa, "s1", header(1) + TEMPLATE)
    assert take_one(sa).repeated_tokens == 0
    send(sa, "s2", header(2) + TEMPLATE)
    assert take_one(sa).repeated_tokens > 0


def test_only_the_repeating_part_is_counted_not_the_rest_of_the_prompt():
    sa = ShapeAnalyzer(k_sessions=2)
    for s in range(1, 6):
        send(sa, f"s{s}", header(s, 40) + TEMPLATE + tokens(7000 + s, 300))    # header, template, own question
    delta = take_one(sa)
    assert delta.computed_tokens == 5 * (40 + len(TEMPLATE) + 300)
    assert 4 * (len(TEMPLATE) // 2) <= delta.repeated_tokens <= 4 * len(TEMPLATE)


# -- what is reported --------------------------------------------------------------------------

def test_only_finished_first_turns_are_reported():
    sa = ShapeAnalyzer(k_sessions=2)
    send(sa, "s1", header(1) + TEMPLATE, close=False)
    assert sa.take(no_root) == []
    sa.close("s1")
    assert take_one(sa).requests == 1
    assert sa.take(no_root) == []                                   # deltas: reported once
    sa.close("s1")                                                  # closing again, or a session never fed,
    sa.close("never-fed")                                           # changes nothing
    assert sa.take(no_root) == []


def test_take_groups_by_tenant_and_exportable_root():
    sa = ShapeAnalyzer(k_sessions=2)
    send(sa, "a1", header(1) + TEMPLATE, tenant="t-a", root=b"raw-root-1")
    send(sa, "a2", header(2) + TEMPLATE, tenant="t-a", root=b"raw-root-1")
    send(sa, "a3", tokens(31, 100), tenant="t-a", root=b"raw-root-2")       # not shared widely enough to name
    send(sa, "a4", tokens(32, 100), tenant="t-a", root=b"raw-root-3")       # neither
    send(sa, "b1", tokens(33, 100), tenant="t-b", root=b"raw-root-9")
    asked = []

    def root_id(tenant, raw):
        asked.append((tenant, raw))
        return b"ID-OF-ROOT-1" if raw == b"raw-root-1" else None

    got = {(d.tenant, d.root): d for d in sa.take(root_id)}
    assert set(got) == {("t-a", b"ID-OF-ROOT-1"), ("t-a", None), ("t-b", None)}
    assert got[("t-a", b"ID-OF-ROOT-1")].requests == 2
    assert got[("t-a", None)].requests == 2                         # two unnamed roots pooled
    assert got[("t-a", None)].computed_tokens == 200
    assert got[("t-b", None)].requests == 1
    assert set(asked) == {("t-a", b"raw-root-1"), ("t-a", b"raw-root-2"), ("t-a", b"raw-root-3"), ("t-b", b"raw-root-9")}
    # Raw roots never appear in what is exported.
    assert all(d.root in (None, b"ID-OF-ROOT-1") for d in got.values())


def test_tokens_arrive_in_chunks_of_any_size_with_the_same_result():
    results = []
    for chunk in (1, 7, 16, 64, 10_000):
        sa = ShapeAnalyzer(k_sessions=3)
        for s in range(1, 7):
            send(sa, f"s{s}", header(s) + TEMPLATE, chunk=chunk)
        results.append(take_one(sa))
    assert all(r == results[0] for r in results)
    assert results[0].repeated_tokens > 0


# -- matching the team's own template ----------------------------------------------------------

def test_piece_fingerprints_cut_a_template_into_consecutive_pieces():
    pieces = piece_fingerprints(TEMPLATE, KEY)
    assert len(pieces) >= 4
    position = 0
    for fp, start, n in pieces:
        assert start == position                                    # consecutive, from token 0
        assert 16 <= n <= 128                                       # the default piece size limits
        assert len(fp) == 24 and int(fp, 16) >= 0
        position += n
    assert len(TEMPLATE) - 128 < position <= len(TEMPLATE)          # all but an unfinished last piece
    assert len({fp for fp, _, _ in pieces}) == len(pieces)


def test_piece_fingerprints_are_deterministic_and_keyed():
    assert piece_fingerprints(TEMPLATE, KEY) == piece_fingerprints(list(TEMPLATE), KEY)
    mine = [fp for fp, _, _ in piece_fingerprints(TEMPLATE, KEY)]
    theirs = [fp for fp, _, _ in piece_fingerprints(TEMPLATE, b"another tenant's key" * 2)]
    assert len(mine) == len(theirs)
    assert not set(mine) & set(theirs)                              # useless without the tenant's key


def test_piece_fingerprints_of_the_teams_template_match_the_analyzers_top_pieces():
    k, n_sessions = 3, 8
    sa = ShapeAnalyzer(k_sessions=k)
    for s in range(1, n_sessions + 1):
        send(sa, f"s{s}", header(s, 10 + 3 * s) + TEMPLATE)
    top = sa.top_pieces("t-a", KEY)
    assert top                                                       # (keyed fingerprint, tokens, times computed)
    mine = {fp: (start, n) for fp, start, n in piece_fingerprints(TEMPLATE, KEY)}

    found = [(fp, n, count) for fp, n, count in top if fp in mine]
    assert len(found) >= 0.8 * len(top)                             # the team finds them in its own template
    for fp, n, count in found:
        start, length = mine[fp]
        assert n == length
        assert count == n_sessions - k + 1                          # computed by every session from the k-th on
    # Together the pieces found cover most of the template.
    assert sum(n for _fp, n, _count in found) >= len(TEMPLATE) // 2
    # Ordered by the tokens they cost: size times how often they were computed.
    cost = [n * count for _fp, n, count in top]
    assert cost == sorted(cost, reverse=True)


def test_top_pieces_are_per_tenant_keyed_and_limited():
    sa = ShapeAnalyzer(k_sessions=2)
    for s in range(1, 5):
        send(sa, f"a{s}", header(s) + TEMPLATE, tenant="t-a")
    assert sa.top_pieces("t-b", KEY) == []
    assert sa.top_pieces("nobody", KEY) == []
    full = sa.top_pieces("t-a", KEY, n=1000)
    assert len(sa.top_pieces("t-a", KEY, n=3)) == 3
    assert sa.top_pieces("t-a", KEY, n=3) == full[:3]
    other_key = sa.top_pieces("t-a", b"Z" * 32, n=1000)
    assert not {fp for fp, _, _ in full} & {fp for fp, _, _ in other_key}
    assert [(n, c) for _, n, c in full] == [(n, c) for _, n, c in other_key]


def test_custom_piece_sizes_are_honoured_and_passed_through_to_piece_fingerprints():
    opts = dict(avg_piece=16, min_piece=8, max_piece=48, window=4)
    pieces = piece_fingerprints(TEMPLATE, KEY, **opts)
    assert all(8 <= n <= 48 for _fp, _start, n in pieces)
    assert len(pieces) > len(piece_fingerprints(TEMPLATE, KEY))     # smaller pieces, more of them
    sa = ShapeAnalyzer(k_sessions=2, **opts)
    for s in range(1, 5):
        send(sa, f"s{s}", header(s) + TEMPLATE)
    top = {fp for fp, _n, _c in sa.top_pieces("t-a", KEY, n=1000)}
    assert len(top & {fp for fp, _s, _n in pieces}) >= 0.8 * len(top)


@pytest.mark.parametrize("avg", [0b11, 24, 33, 100])
def test_avg_piece_must_be_a_power_of_two(avg):
    with pytest.raises(ValueError):
        ShapeAnalyzer(avg_piece=avg)


# -- robustness --------------------------------------------------------------------------------

def test_non_integer_tokens_are_skipped():
    clean, noisy = ShapeAnalyzer(k_sessions=3), ShapeAnalyzer(k_sessions=3)
    junk = [None, "<image>", 3.5, [1, 2], ("pad", 0), b"\x00", {"mm": 1}]
    for s in range(1, 7):
        prompt = header(s) + TEMPLATE
        send(clean, f"s{s}", prompt)
        rng = random.Random(s)
        mixed = []
        for t in prompt:                                             # placeholders anywhere in the stream
            if rng.random() < 0.1:
                mixed.append(rng.choice(junk))
            mixed.append(t)
        mixed += junk
        assert len(mixed) > len(prompt)
        send(noisy, f"s{s}", mixed)
    a, b = take_one(clean), take_one(noisy)
    assert b == a                                                    # as if they were not there
    assert b.computed_tokens == 6 * (20 + len(TEMPLATE))
    assert b.repeated_tokens > 0
    assert noisy.top_pieces("t-a", KEY) == clean.top_pieces("t-a", KEY)


def test_a_stream_of_nothing_but_placeholders_counts_no_tokens():
    sa = ShapeAnalyzer(k_sessions=2)
    send(sa, "s1", [None, "x", 1.5] * 50)
    delta = take_one(sa)
    assert (delta.requests, delta.computed_tokens, delta.repeated_tokens) == (1, 0, 0)


def test_open_streams_are_bounded_and_the_oldest_is_finished_early():
    sa = ShapeAnalyzer(k_sessions=2, max_streams=2)
    send(sa, "s1", tokens(1, 100), close=False)
    send(sa, "s2", tokens(2, 100), close=False)
    assert sa.take(no_root) == []
    send(sa, "s3", tokens(3, 100), close=False)                      # a third open stream: s1 is finished
    delta = take_one(sa)
    assert (delta.requests, delta.computed_tokens) == (1, 100)
    sa.close("s1")                                                   # already accounted: not counted twice
    assert sa.take(no_root) == []
    sa.close("s2")
    sa.close("s3")
    assert take_one(sa).requests == 2


def test_the_piece_table_is_bounded_and_forgets_the_oldest_pieces():
    def repeated_with(**opts) -> int:
        sa = ShapeAnalyzer(k_sessions=2, **opts)
        for s in range(1, 6):
            send(sa, f"s{s}", header(s) + TEMPLATE)
        return take_one(sa).repeated_tokens

    assert repeated_with() > 0
    # With room for four pieces, every piece of the template is gone before the next session sends it.
    assert repeated_with(max_pieces=4) == 0


# -- tenants are counted apart -----------------------------------------------------------------

def test_sessions_of_other_tenants_do_not_count_toward_k():
    sa = ShapeAnalyzer(k_sessions=3)
    send(sa, "a1", header(1) + TEMPLATE, tenant="t-a")
    send(sa, "a2", header(2) + TEMPLATE, tenant="t-a")
    send(sa, "b1", header(3) + TEMPLATE, tenant="t-b")               # tenant B's first session with this text
    got = {d.tenant: d for d in sa.take(no_root)}
    # Neither tenant has k sessions of its own, so neither learns anything.
    assert got["t-a"].repeated_tokens == 0
    assert got["t-b"].repeated_tokens == 0
    assert sa.top_pieces("t-b", KEY) == []
