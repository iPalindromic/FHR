"""Idle-age buckets shared by the collector, the analyzer and the vLLM policy.

A session's idle age is the time since its last turn. Returns are counted in these buckets
(seconds): 0, 15, 30, 60, 120, 240, 480, 960, 1920 and beyond.
"""

from __future__ import annotations

EDGES = [0.0, 15.0, 30.0, 60.0, 120.0, 240.0, 480.0, 960.0, 1920.0, float("inf")]
NB = len(EDGES) - 1
# Width used for the open-ended last bucket when a time has to be put on it.
WIDTH = [EDGES[i + 1] - EDGES[i] if EDGES[i + 1] != float("inf") else 3840.0 for i in range(NB)]
MAX_TURN_CLASS = 8          # turn counts of 8 and above share one class


def bucket(age: float) -> int:
    for i in range(NB):
        if age < EDGES[i + 1]:
            return i
    return NB - 1


def turn_class(turns: int) -> int:
    return max(1, min(int(turns), MAX_TURN_CLASS))


def quantile(counts, q: float, interpolate: bool = False) -> float | None:
    """Quantile ``q`` of ``counts`` (a list of NB numbers), in seconds.

    By default the upper edge of the bucket that holds it: the safe reading for a hold time.
    With ``interpolate``, a position inside that bucket in proportion to its count: the better
    estimate for a report (a median just above 120 s reads 240 s at the edge).
    """
    total = sum(counts)
    if total <= 0:
        return None
    acc = 0.0
    for i, c in enumerate(counts):
        acc += c
        if acc >= q * total:
            hi = EDGES[i + 1] if EDGES[i + 1] != float("inf") else EDGES[i] * 2
            if not interpolate or c <= 0:
                return hi
            return EDGES[i] + (hi - EDGES[i]) * (q * total - (acc - c)) / c
    return EDGES[-2] * 2
