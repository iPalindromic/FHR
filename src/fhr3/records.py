"""What a collector sends to the analyzer. No text, no token IDs, no raw hashes, no session IDs.

Template chunks (shared by at least ``k`` sessions on the reporting replica) are reported by
prefix ID. Everything about private chunks is reported as aggregates per application and turn
count. An application is named by the deepest chunk at the start of its
sessions' prompts that at least ``k`` sessions share.
"""

from __future__ import annotations

import msgspec

from .buckets import NB


class TemplateDelta(msgspec.Struct, array_like=True, omit_defaults=True, gc=False):
    id: bytes                       # 16-byte prefix ID
    tenant: str
    depth: int
    parent: bytes | None = None
    root: bytes | None = None       # prefix ID of the chain's first chunk
    sessions: int = 0               # distinct sessions seen on this replica (cumulative, capped)
    uses: int = 0                   # since the last batch
    losses: int = 0                 # recomputed after this replica had lost it
    reloads: int = 0                # loaded back from host or storage


class AppDelta(msgspec.Struct, array_like=True, omit_defaults=True, gc=False):
    tenant: str
    root: bytes | None              # the application's chunk; None = sessions with no chunk shared by k sessions
    turn: int                       # turn class, 1..8
    turn_ends: int = 0
    at_risk: list[int] = []         # NB counts: sessions that reached the idle-age bucket
    returned: list[int] = []        # NB counts: sessions that returned in the bucket
    tok_first: int = 0              # private tokens computed for the first time
    tok_reused: int = 0             # private tokens reported reused from the GPU
    tok_reloaded: int = 0           # private tokens loaded back from host or storage
    tok_recomputed: int = 0         # private tokens computed again after being lost
    tok_unstored: int = 0           # of tok_recomputed: never written to host memory or storage by the engine


class ShapeDelta(msgspec.Struct, array_like=True, omit_defaults=True, gc=False):
    tenant: str
    root: bytes | None
    requests: int = 0               # first turns examined
    repeated_tokens: int = 0        # tokens in pieces shared by k sessions that were computed
    computed_tokens: int = 0        # all tokens computed in those requests
    offset_sum: int = 0             # sum of token offsets of the first repeated piece
    offset_n: int = 0


class PieceDelta(msgspec.Struct, array_like=True, omit_defaults=True, gc=False):
    """A piece of prompt text that k sessions of one tenant sent and that was computed anyway."""

    tenant: str
    fp: bytes                       # 12 bytes: fingerprint keyed with the tenant's key
    tokens: int = 0                 # length of the piece
    computed: int = 0               # times it was computed since the last batch


class TierSample(msgspec.Struct, array_like=True, omit_defaults=True, gc=False):
    start_ts: float
    end_ts: float
    gpu_computed_chunks: int = 0
    host_stored_chunks: int = 0
    storage_stored_chunks: int = 0
    events_dropped: int = 0         # event batches lost (not recovered by replay, or undecodable)
    restarts: int = 0               # times the engine's event sequence started over


class RecordBatch(msgspec.Struct, omit_defaults=True, gc=False):
    deployment: str
    replica: str
    engine: str
    templates: list[TemplateDelta] = []
    apps: list[AppDelta] = []
    shape: list[ShapeDelta] = []
    tier: TierSample | None = None
    key_versions: dict[str, int] = {}
    # Optional: Bloom-filter bit positions (packed uint32) of chunks this replica computed, for
    # the storage tier's write-on-second-computation policy. A filter, not a list of IDs.
    seen: bytes = b""
    seen_m: int = 0
    seen_k: int = 0
    pieces: list[PieceDelta] = []
    # Counters of the engine-side cache policy since the last batch (vLLM return-aware policy).
    policy: dict[str, int] = {}


encoder = msgspec.msgpack.Encoder()
batch_decoder = msgspec.msgpack.Decoder(RecordBatch)


def zeros() -> list[int]:
    return [0] * NB
