"""Reuse lost to prompt shape.

A prompt that begins with a per-request value (a date, a user name) can never be reused, however
often the rest repeats: every chunk after the varying value hashes differently. Prefix hashes
cannot see that. Token IDs can, and the collector has them inside the pod.

For the chunks a first turn had to compute, the analyzer here cuts the token stream into
content-defined pieces (boundaries depend on the tokens, not on their position), fingerprints
each piece, and counts in how many sessions of the same tenant each fingerprint appears. Tokens
that sit in pieces shared by at least ``k`` of the tenant's sessions, yet were computed, are
reuse that the prompt's shape threw away. Only counts leave the pod, plus fingerprints of the
most repeated pieces, keyed with the tenant's key, so a team can find them in its own templates
with the prefix ID tool. Sessions of other tenants never count: a tenant cannot learn from its
report that text it sent also appears in somebody else's prompts.
"""

from __future__ import annotations

import hashlib
import hmac
from collections import OrderedDict
from dataclasses import dataclass, field

from ..records import PieceDelta, ShapeDelta

_MASK64 = (1 << 64) - 1
_MULT = 0x9E3779B97F4A7C15          # golden-ratio multiplier for the rolling hash


@dataclass
class _Stream:
    """Rolling state for one session's first turn."""

    tenant: str
    root: bytes | None
    window: list = field(default_factory=list)
    piece: list = field(default_factory=list)
    offset: int = 0                   # tokens consumed so far
    computed: int = 0
    repeated: int = 0
    first_repeat: int | None = None


@dataclass
class _Agg:
    requests: int = 0
    repeated: int = 0
    computed: int = 0
    offset_sum: int = 0
    offset_n: int = 0


class ShapeAnalyzer:
    def __init__(self, k_sessions: int = 20, avg_piece: int = 32, min_piece: int = 16, max_piece: int = 128,
                 window: int = 8, max_pieces: int = 1_000_000, max_streams: int = 50_000, max_top: int = 5_000):
        if avg_piece & (avg_piece - 1):
            raise ValueError("avg_piece must be a power of two")
        self.k = max(2, k_sessions)
        self.mask = avg_piece - 1
        self.min_piece, self.max_piece, self.window = min_piece, max_piece, window
        # (tenant, fingerprint) -> sessions, or k once reached
        self._pieces: OrderedDict[tuple, set | int] = OrderedDict()
        self._streams: OrderedDict[str, _Stream] = OrderedDict()
        self._agg: dict[tuple, _Agg] = {}
        self._top: dict[str, dict[bytes, list]] = {}                    # tenant -> fp -> [tokens, count, not yet sent]
        self._max_pieces, self._max_streams, self._max_top = max_pieces, max_streams, max_top

    def feed(self, session: str, tenant: str, root: bytes | None, tokens: list) -> None:
        """Tokens of one chunk the session's first turn computed, in prompt order."""
        st = self._streams.get(session)
        if st is None:
            st = self._streams[session] = _Stream(tenant, root)
            if len(self._streams) > self._max_streams:
                old, dropped = self._streams.popitem(last=False)
                self._finish(old, dropped)
        for t in tokens:
            if not isinstance(t, int):
                continue                                   # multimodal placeholders and the like
            st.piece.append(t); st.window.append(t); st.offset += 1; st.computed += 1
            if len(st.window) > self.window:
                st.window.pop(0)
            n = len(st.piece)
            if n >= self.max_piece or (n >= self.min_piece and self._boundary(st.window)):
                self._emit(session, st)

    def _boundary(self, window: list) -> bool:
        h = 0
        for t in window:
            h = ((h ^ t) * _MULT) & _MASK64
        return (h >> 20) & self.mask == 0

    def _emit(self, session: str, st: _Stream) -> None:
        fp = hashlib.blake2b(b",".join(str(t).encode() for t in st.piece), digest_size=12).digest()
        n = len(st.piece)
        pk = (st.tenant, fp)                               # per tenant: k of the tenant's own sessions
        seen = self._pieces.get(pk)
        if seen is None:
            self._pieces[pk] = {session}
            if len(self._pieces) > self._max_pieces:
                self._pieces.popitem(last=False)
        else:
            self._pieces.move_to_end(pk)
            if isinstance(seen, set):
                seen.add(session)
                if len(seen) >= self.k:
                    self._pieces[pk] = self.k
            if not isinstance(self._pieces[pk], set):      # shared by k sessions, and computed here
                st.repeated += n
                if st.first_repeat is None:
                    st.first_repeat = st.offset - n
                top = self._top.setdefault(st.tenant, {})
                rec = top.setdefault(fp, [n, 0, 0])
                rec[1] += 1; rec[2] += 1
                if len(top) > self._max_top:               # keep the half that costs the most
                    keep = sorted(top.items(), key=lambda kv: kv[1][0] * kv[1][1], reverse=True)[:self._max_top // 2]
                    self._top[st.tenant] = dict(keep)
        st.piece = []

    def _finish(self, session: str, st: _Stream) -> None:
        a = self._agg.setdefault((st.tenant, st.root), _Agg())
        a.requests += 1
        a.repeated += st.repeated
        a.computed += st.computed
        if st.first_repeat is not None:
            a.offset_sum += st.first_repeat
            a.offset_n += 1

    def close(self, session: str, root: bytes | None = None) -> None:
        """The session's first turn ended. ``root`` is the chunk its application is found from,
        when that is known better now than when the first tokens arrived."""
        st = self._streams.pop(session, None)
        if st is not None:
            if root is not None:
                st.root = root
            self._finish(session, st)

    def take(self, root_id) -> list[ShapeDelta]:
        """Deltas since the last call. ``root_id(tenant, raw_root)`` gives the exportable root ID."""
        merged: dict[tuple, _Agg] = {}
        for (tenant, root), a in self._agg.items():
            m = merged.setdefault((tenant, root_id(tenant, root)), _Agg())
            m.requests += a.requests; m.repeated += a.repeated; m.computed += a.computed
            m.offset_sum += a.offset_sum; m.offset_n += a.offset_n
        self._agg = {}
        return [ShapeDelta(tenant=t, root=r, requests=a.requests, repeated_tokens=a.repeated,
                           computed_tokens=a.computed, offset_sum=a.offset_sum, offset_n=a.offset_n)
                for (t, r), a in merged.items() if a.requests]

    def top_pieces(self, tenant: str, key: bytes, n: int = 20) -> list[tuple[str, int, int]]:
        """The tenant's most repeated pieces as (keyed fingerprint, tokens, times computed)."""
        top = sorted(self._top.get(tenant, {}).items(), key=lambda kv: kv[1][0] * kv[1][1], reverse=True)[:n]
        return [(keyed_fingerprint(key, fp), rec[0], rec[1]) for fp, rec in top]

    def take_pieces(self, key_fn, n: int = 20) -> list[PieceDelta]:
        """Per tenant, the pieces that cost the most since the last call, by keyed fingerprint.

        ``key_fn(tenant)`` returns the tenant's key, or None if it has none (nothing is sent).
        """
        out = []
        for tenant, top in self._top.items():
            fresh = [(fp, rec) for fp, rec in top.items() if rec[2]]
            if not fresh:
                continue
            key = key_fn(tenant)
            fresh.sort(key=lambda kv: kv[1][0] * kv[1][2], reverse=True)
            for fp, rec in fresh[:n]:
                if key is not None:
                    out.append(PieceDelta(tenant, bytes.fromhex(keyed_fingerprint(key, fp)), rec[0], rec[2]))
            for _fp, rec in fresh:                         # the rest was not among the top: start again
                rec[2] = 0
        return out


def keyed_fingerprint(key: bytes, fp: bytes) -> str:
    """What leaves the pod for a piece: 24 hex digits that only the tenant's key can reproduce."""
    return hmac.new(key, fp, hashlib.sha256).hexdigest()[:24]


def piece_fingerprints(tokens: list, key: bytes, **kw) -> list[tuple[str, int, int]]:
    """For the prefix ID tool: (keyed fingerprint, start offset, length) of each piece of a template."""
    sa = ShapeAnalyzer(**kw)
    out, st = [], _Stream("", None)
    for t in tokens:
        st.piece.append(t); st.window.append(t); st.offset += 1
        if len(st.window) > sa.window:
            st.window.pop(0)
        n = len(st.piece)
        if n >= sa.max_piece or (n >= sa.min_piece and sa._boundary(st.window)):
            fp = hashlib.blake2b(b",".join(str(x).encode() for x in st.piece), digest_size=12).digest()
            out.append((keyed_fingerprint(key, fp), st.offset - n, n))
            st.piece = []
    return out
