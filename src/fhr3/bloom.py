"""A Bloom filter over 16-byte keyed IDs.

The IDs are HMAC outputs, so their bytes are already uniform: the two 64-bit halves serve as
the double-hashing pair and no further hashing is needed. A false positive makes the storage
tier write a chunk one computation early; there are no false negatives.
"""

from __future__ import annotations

import base64
import struct

DEFAULT_K = 7


class Bloom:
    __slots__ = ("m", "k", "bits")

    def __init__(self, m_bits: int, k: int = DEFAULT_K, bits: bytearray | None = None):
        if m_bits <= 0 or m_bits % 8:
            raise ValueError("m_bits must be a positive multiple of 8")
        self.m, self.k = m_bits, k
        self.bits = bits if bits is not None else bytearray(m_bits // 8)

    def positions(self, item: bytes) -> list[int]:
        h1 = int.from_bytes(item[:8], "big")
        h2 = int.from_bytes(item[8:16], "big") | 1
        return [(h1 + i * h2) % self.m for i in range(self.k)]

    def set_positions(self, positions) -> None:
        b = self.bits
        for p in positions:
            b[p >> 3] |= 1 << (p & 7)

    def add(self, item: bytes) -> None:
        self.set_positions(self.positions(item))

    def __contains__(self, item: bytes) -> bool:
        b = self.bits
        return all(b[p >> 3] & (1 << (p & 7)) for p in self.positions(item))

    def union(self, other: "Bloom") -> None:
        if (other.m, other.k) != (self.m, self.k):
            raise ValueError("filters of different shape cannot be merged")
        self.bits = bytearray((int.from_bytes(self.bits, "little") | int.from_bytes(other.bits, "little"))
                              .to_bytes(len(self.bits), "little"))

    def to_doc(self) -> dict:
        return {"m": self.m, "k": self.k, "bits": base64.b64encode(bytes(self.bits)).decode()}

    @classmethod
    def from_doc(cls, d: dict) -> "Bloom":
        return cls(int(d["m"]), int(d["k"]), bytearray(base64.b64decode(d["bits"])))


def pack_positions(positions) -> bytes:
    p = sorted(set(positions))
    return struct.pack(f"<{len(p)}I", *p)


def unpack_positions(blob: bytes) -> tuple:
    return struct.unpack(f"<{len(blob) // 4}I", blob) if blob else ()
