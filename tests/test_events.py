"""KV cache event decoding for both engines (``fhr3.events``).

Payloads are built the way the engines publish them: msgpack of a positional batch
``[ts, events, rank]`` whose events are maps tagged ``"type"``.
"""

from __future__ import annotations

import msgspec
import pytest

from fhr3 import events
from fhr3.events import END_SEQ, TIER_GPU, TIER_HOST, TIER_STORAGE, Batch, Cleared, Removed, Stored, decode_seq, decoder
from fhr3.events import sglang as sglang_events
from fhr3.events import vllm as vllm_events
from fhr3.events.vllm import extract_salt
from fhr3.ids import canonical_hash

_enc = msgspec.msgpack.Encoder()


def batch(ts, evs, *rank) -> bytes:
    """Encode ``[ts, events]`` or ``[ts, events, rank]`` as the engines do."""
    return _enc.encode([ts, evs, *rank])


def vllm_stored(hashes, parent=None, **extra) -> dict:
    """A vLLM ``BlockStored`` with the fields upstream always sends, plus overrides."""
    ev = {"type": "BlockStored", "block_hashes": hashes, "parent_block_hash": parent,
          "token_ids": list(range(16 * len(hashes))), "block_size": 16, "lora_id": None}
    ev.update(extra)
    return ev


def sgl_stored(hashes, parent=None, **extra) -> dict:
    ev = {"type": "BlockStored", "block_hashes": hashes, "parent_block_hash": parent,
          "token_ids": list(range(16 * len(hashes))), "block_size": 16}
    ev.update(extra)
    return ev


def one(engine: str, ev: dict, with_tokens: bool = False):
    """Decode a batch holding one event and return that event."""
    out = decoder(engine, with_tokens)(batch(1.0, [ev], 0))
    assert len(out.events) == 1
    return out.events[0]


# -- common ------------------------------------------------------------------------------------

def test_tier_names():
    assert (TIER_GPU, TIER_HOST, TIER_STORAGE) == ("gpu", "host", "storage")


def test_decoder_rejects_an_unknown_engine():
    with pytest.raises(ValueError):
        decoder("tgi")


def test_sequence_numbers_are_eight_bytes_big_endian():
    assert decode_seq((0).to_bytes(8, "big")) == 0
    assert decode_seq((258).to_bytes(8, "big")) == 258
    assert decode_seq(b"\x00\x00\x00\x00\x00\x00\x01\x00") == 256
    assert decode_seq((2 ** 63 + 5).to_bytes(8, "big")) == 2 ** 63 + 5


def test_end_of_replay_marker_is_minus_one_in_eight_bytes():
    assert END_SEQ == b"\xff" * 8


@pytest.mark.parametrize("engine", ["vllm", "sglang"])
def test_a_batch_carries_its_timestamp_rank_and_events_in_order(engine):
    payload = batch(1732650000.25, [
        {"type": "BlockStored", "block_hashes": [1, 2], "parent_block_hash": None, "block_size": 16},
        {"type": "BlockRemoved", "block_hashes": [1]},
        {"type": "AllBlocksCleared"},
    ], 3)
    out = decoder(engine)(payload)
    assert isinstance(out, Batch)
    assert out.ts == 1732650000.25
    assert out.rank == 3
    assert [type(e) for e in out.events] == [Stored, Removed, Cleared]


@pytest.mark.parametrize("engine", ["vllm", "sglang"])
@pytest.mark.parametrize("rank", [(), (None,), (0,)])
def test_rank_is_zero_when_the_engine_sends_none(engine, rank):
    assert decoder(engine)(batch(5.0, [], *rank)).rank == 0


@pytest.mark.parametrize("engine", ["vllm", "sglang"])
def test_an_empty_batch_decodes_to_no_events(engine):
    out = decoder(engine)(batch(5.0, [], 1))
    assert out.events == [] and out.rank == 1 and out.ts == 5.0


@pytest.mark.parametrize("engine", ["vllm", "sglang"])
def test_an_integer_timestamp_is_accepted(engine):
    assert decoder(engine)(batch(7, [], 0)).ts == 7.0


@pytest.mark.parametrize("engine", ["vllm", "sglang"])
def test_all_blocks_cleared_decodes_to_cleared(engine):
    assert isinstance(one(engine, {"type": "AllBlocksCleared"}), Cleared)


@pytest.mark.parametrize("engine", ["vllm", "sglang"])
def test_unknown_map_fields_are_ignored_on_every_event_type(engine):
    payload = batch(1.0, [
        {"type": "BlockStored", "block_hashes": [1], "parent_block_hash": None, "block_size": 16,
         "lora_id": 7, "future_field": {"nested": [1, 2, 3]}, "another": "x"},
        {"type": "BlockRemoved", "block_hashes": [1], "reason": "evicted", "future_field": 1},
        {"type": "AllBlocksCleared", "future_field": [1]},
    ], 0)
    stored, removed, cleared = decoder(engine)(payload).events
    assert stored.hashes == [1] and stored.tier == TIER_GPU
    assert removed.hashes == [1] and removed.tier == TIER_GPU
    assert isinstance(cleared, Cleared)


@pytest.mark.parametrize("engine", ["vllm", "sglang"])
def test_field_order_inside_an_event_map_does_not_matter(engine):
    ev = {"medium": "GPU", "block_size": 16, "parent_block_hash": 5, "block_hashes": [6, 7], "type": "BlockStored"}
    got = one(engine, ev)
    assert got.hashes == [6, 7] and got.parent == 5


@pytest.mark.parametrize("engine", ["vllm", "sglang"])
@pytest.mark.parametrize("with_tokens", [False, True])
def test_token_ids_are_present_only_when_asked_for(engine, with_tokens):
    ev = {"type": "BlockStored", "block_hashes": [1, 2], "parent_block_hash": None,
          "token_ids": [101, 102, 103, 104], "block_size": 2}
    got = one(engine, ev, with_tokens=with_tokens)
    assert got.tokens == ([101, 102, 103, 104] if with_tokens else None)
    assert got.hashes == [1, 2]


@pytest.mark.parametrize("mod", [vllm_events, sglang_events])
def test_the_default_decoder_does_not_even_declare_token_ids(mod):
    # The module docstring's promise: undeclared fields are skipped, so prompt token IDs are
    # never turned into Python objects unless with_tokens=True.
    assert "token_ids" not in mod.BlockStored.__struct_fields__
    assert "token_ids" in mod.BlockStoredWithTokens.__struct_fields__


@pytest.mark.parametrize("engine", ["vllm", "sglang"])
def test_with_tokens_tolerates_an_event_that_has_no_token_ids(engine):
    got = one(engine, {"type": "BlockStored", "block_hashes": [1], "parent_block_hash": None}, with_tokens=True)
    assert got.tokens is None


@pytest.mark.parametrize("engine", ["vllm", "sglang"])
def test_with_tokens_still_decodes_removals_and_clears(engine):
    payload = batch(1.0, [{"type": "BlockRemoved", "block_hashes": [9]}, {"type": "AllBlocksCleared"}], 0)
    removed, cleared = decoder(engine, with_tokens=True)(payload).events
    assert removed == Removed([9], TIER_GPU, 0)
    assert isinstance(cleared, Cleared)


@pytest.mark.parametrize("engine", ["vllm", "sglang"])
def test_session_id_and_lora_name_are_carried(engine):
    got = one(engine, {"type": "BlockStored", "block_hashes": [1], "parent_block_hash": None,
                       "session_id": "chat-9", "lora_name": "sql-adapter"})
    assert got.session == "chat-9"
    assert got.lora == "sql-adapter"


@pytest.mark.parametrize("engine", ["vllm", "sglang"])
def test_session_and_lora_default_to_none(engine):
    got = one(engine, {"type": "BlockStored", "block_hashes": [1], "parent_block_hash": None})
    assert got.session is None and got.lora is None


# -- vLLM --------------------------------------------------------------------------------------

@pytest.mark.parametrize("medium, tier", [
    (None, TIER_GPU),            # older vLLM publishes no medium: those events are from the GPU pool
    ("GPU", TIER_GPU),
    ("CPU", TIER_HOST),
    ("STORAGE", TIER_STORAGE),
])
def test_vllm_tier_of_every_medium(medium, tier):
    assert vllm_events.tier_of(medium) == tier
    stored = one("vllm", vllm_stored([1], medium=medium))
    removed = one("vllm", {"type": "BlockRemoved", "block_hashes": [1], "medium": medium})
    assert stored.tier == tier
    assert removed.tier == tier


def test_vllm_event_without_a_medium_key_is_a_gpu_event():
    ev = vllm_stored([1])
    assert "medium" not in ev
    assert one("vllm", ev).tier == TIER_GPU
    assert one("vllm", {"type": "BlockRemoved", "block_hashes": [1]}).tier == TIER_GPU


def test_vllm_hashes_are_kept_as_published_integers_or_bytes():
    as_int = one("vllm", vllm_stored([2 ** 64 - 1, 5], parent=2 ** 63))
    assert as_int.hashes == [2 ** 64 - 1, 5] and as_int.parent == 2 ** 63
    full = bytes(range(32))
    as_bytes = one("vllm", vllm_stored([full], parent=b"\x01" * 32))
    assert as_bytes.hashes == [full] and as_bytes.parent == b"\x01" * 32


def test_vllm_integer_and_bytes_forms_of_one_hash_canonicalise_alike():
    # vLLM's integer form is the low 64 bits of the hash.
    full = bytes(range(32))
    low64 = int.from_bytes(full, "big") & (2 ** 64 - 1)
    assert canonical_hash(low64) == canonical_hash(full) == full[-8:]


def test_vllm_salt_is_read_from_the_first_blocks_extra_keys():
    got = one("vllm", vllm_stored([1, 2, 3], extra_keys=[["tenant-salt"], None, None]))
    assert got.salt == "tenant-salt"
    assert got.salt_known is True


def test_vllm_salt_follows_the_lora_name_when_there_is_one():
    got = one("vllm", vllm_stored([1, 2], lora_name="sql-adapter",
                                  extra_keys=[["sql-adapter", "tenant-salt"], ["sql-adapter"]]))
    assert got.salt == "tenant-salt"
    assert got.lora == "sql-adapter"
    assert got.salt_known is True


def test_vllm_lora_name_alone_is_not_mistaken_for_a_salt():
    got = one("vllm", vllm_stored([1, 2], lora_name="sql-adapter", extra_keys=[["sql-adapter"], ["sql-adapter"]]))
    assert got.salt is None
    assert got.salt_known is True              # authoritative: this chain has no salt


def test_vllm_salt_equal_to_the_lora_name_is_still_found_after_it():
    got = one("vllm", vllm_stored([1], lora_name="shared", extra_keys=[["shared", "shared"]]))
    assert got.salt == "shared"


def test_vllm_salt_is_found_between_multimodal_pairs_and_embedding_digests():
    keys = [["sql-adapter", ["image-0", 3], ["image-1", 40], "tenant-salt", b"\x00" * 32]]
    got = one("vllm", vllm_stored([1], lora_name="sql-adapter", extra_keys=keys))
    assert got.salt == "tenant-salt"
    without_lora = one("vllm", vllm_stored([1], extra_keys=[[["image-0", 3], "tenant-salt", b"\x00" * 32]]))
    assert without_lora.salt == "tenant-salt"


@pytest.mark.parametrize("extra_keys", [None, [], [None], [None, None], [[]], [[["image-0", 3]]], [[b"digest"]]])
def test_vllm_first_block_without_a_salt_is_authoritatively_unsalted(extra_keys):
    got = one("vllm", vllm_stored([1, 2], extra_keys=extra_keys))
    assert got.salt is None
    assert got.salt_known is True


def test_vllm_first_block_with_no_extra_keys_field_at_all_is_unsalted():
    ev = vllm_stored([1])
    assert "extra_keys" not in ev
    got = one("vllm", ev)
    assert got.salt is None and got.salt_known is True


def test_vllm_only_the_first_block_of_a_chain_carries_a_salt():
    # A later event of the same chain has a parent. Its extra keys hold no salt, and whatever
    # string is there (a LoRA name, say) must not be taken for one.
    got = one("vllm", vllm_stored([4, 5], parent=3, lora_name="sql-adapter",
                                  extra_keys=[["sql-adapter"], ["sql-adapter"]]))
    assert got.salt is None
    assert got.salt_known is False
    stray = one("vllm", vllm_stored([4], parent=3, extra_keys=[["looks-like-a-salt"]]))
    assert stray.salt is None and stray.salt_known is False


def test_vllm_salt_comes_from_the_first_block_only_not_from_later_blocks_of_the_event():
    got = one("vllm", vllm_stored([1, 2], extra_keys=[None, ["not-the-salt"]]))
    assert got.salt is None


@pytest.mark.parametrize("extra, lora, expected", [
    (None, None, None),
    ([], None, None),
    (["salt"], None, "salt"),
    (("salt",), None, "salt"),
    (["lora", "salt"], "lora", "salt"),
    (["lora"], "lora", None),
    ([["img", 0], "salt"], None, "salt"),
    ([b"digest"], None, None),
    (["lora", ["img", 0], "salt", b"digest"], "lora", "salt"),
])
def test_extract_salt(extra, lora, expected):
    assert extract_salt(extra, lora) == expected


def test_vllm_group_index_is_carried_and_defaults_to_zero():
    assert one("vllm", vllm_stored([1], group_idx=2)).group == 2
    assert one("vllm", vllm_stored([1])).group == 0
    assert one("vllm", vllm_stored([1], group_idx=None)).group == 0
    assert one("vllm", {"type": "BlockRemoved", "block_hashes": [1], "group_idx": 3}).group == 3
    assert one("vllm", {"type": "BlockRemoved", "block_hashes": [1]}).group == 0


def test_vllm_block_removed_fields():
    got = one("vllm", {"type": "BlockRemoved", "block_hashes": [7, b"\x02" * 32], "medium": "CPU"})
    assert got == Removed([7, b"\x02" * 32], TIER_HOST, 0)


def test_vllm_rank_is_the_data_parallel_rank():
    assert decoder("vllm")(batch(1.0, [], 5)).rank == 5


def test_vllm_full_upstream_event_decodes():
    ev = {"type": "BlockStored", "block_hashes": [11, 12], "parent_block_hash": None,
          "token_ids": list(range(32)), "block_size": 16, "lora_id": None, "medium": "GPU",
          "lora_name": None, "extra_keys": [["tenant-salt"], None], "group_idx": 0, "session_id": "chat-1"}
    got = one("vllm", ev)
    assert got == Stored(hashes=[11, 12], parent=None, tier=TIER_GPU, session="chat-1", salt="tenant-salt",
                         salt_known=True, lora=None, group=0, tokens=None)


# -- SGLang ------------------------------------------------------------------------------------

@pytest.mark.parametrize("medium, tier", [
    (None, TIER_GPU),
    ("GPU", TIER_GPU),
    ("CPU_PINNED", TIER_HOST),
    ("DISK", TIER_STORAGE),
    ("EXTERNAL", TIER_STORAGE),
])
def test_sglang_tier_of_every_medium(medium, tier):
    assert sglang_events.tier_of(medium) == tier
    stored = one("sglang", sgl_stored([1], medium=medium))
    removed = one("sglang", {"type": "BlockRemoved", "block_hashes": [1], "medium": medium})
    assert stored.tier == tier
    assert removed.tier == tier


def test_sglang_event_without_a_medium_key_is_a_gpu_event():
    assert one("sglang", sgl_stored([1])).tier == TIER_GPU
    assert one("sglang", {"type": "BlockRemoved", "block_hashes": [1]}).tier == TIER_GPU


def test_sglang_salt_is_on_every_event_first_block_or_not():
    first = one("sglang", sgl_stored([1, 2], cache_salt="tenant-salt"))
    later = one("sglang", sgl_stored([3], parent=2, cache_salt="tenant-salt"))
    assert first.salt == later.salt == "tenant-salt"
    assert first.salt_known is True and later.salt_known is True


def test_sglang_event_without_a_salt_is_authoritatively_unsalted():
    for ev in (sgl_stored([1]), sgl_stored([3], parent=2), sgl_stored([3], parent=2, cache_salt=None)):
        got = one("sglang", ev)
        assert got.salt is None
        assert got.salt_known is True


def test_sglang_hashes_are_signed_64_bit_integers():
    lo, hi = -(2 ** 63), 2 ** 63 - 1
    got = one("sglang", sgl_stored([-1, lo, hi, 0], parent=-42, cache_salt="s"))
    assert got.hashes == [-1, lo, hi, 0]
    assert got.parent == -42
    removed = one("sglang", {"type": "BlockRemoved", "block_hashes": [-7, lo], "medium": "GPU"})
    assert removed.hashes == [-7, lo]


def test_sglang_signed_hashes_canonicalise_to_eight_big_endian_bytes():
    assert canonical_hash(-1) == b"\xff" * 8
    assert canonical_hash(-(2 ** 63)) == b"\x80" + b"\x00" * 7
    assert canonical_hash(-2) == canonical_hash(2 ** 64 - 2)      # the same 64 bits, read unsigned
    assert len({canonical_hash(h) for h in (-3, -2, -1, 0, 1, 2, 3)}) == 7


def test_sglang_rank_is_the_attention_dp_rank():
    assert decoder("sglang")(batch(1.0, [], 4)).rank == 4


def test_sglang_block_removed_fields():
    got = one("sglang", {"type": "BlockRemoved", "block_hashes": [-7, 8], "medium": "CPU_PINNED"})
    assert got == Removed([-7, 8], TIER_HOST, 0)


def test_sglang_has_one_cache_group():
    assert one("sglang", sgl_stored([1])).group == 0


def test_sglang_full_upstream_event_decodes():
    ev = {"type": "BlockStored", "block_hashes": [-11, 12], "parent_block_hash": -10,
          "token_ids": list(range(32)), "block_size": 16, "medium": "GPU", "lora_name": None,
          "cache_salt": "tenant-salt", "session_id": "chat-1"}
    got = one("sglang", ev)
    assert got == Stored(hashes=[-11, 12], parent=-10, tier=TIER_GPU, session="chat-1", salt="tenant-salt",
                         salt_known=True, lora=None, group=0, tokens=None)


def test_sglang_ignores_vllm_only_fields():
    got = one("sglang", sgl_stored([1], cache_salt="s", extra_keys=[["other"]], group_idx=3, lora_id=1))
    assert got.salt == "s" and got.group == 0


# -- both: one model -----------------------------------------------------------------------------

def test_both_engines_decode_to_the_same_neutral_model():
    v = one("vllm", vllm_stored([1, 2], extra_keys=[["salt"], None], medium="GPU", session_id="c"))
    s = one("sglang", sgl_stored([1, 2], cache_salt="salt", medium="GPU", session_id="c"))
    assert v == s


def test_the_events_module_exposes_what_the_collector_uses():
    assert {"Stored", "Removed", "Cleared", "Batch", "decoder", "decode_seq", "END_SEQ"} <= set(dir(events))
