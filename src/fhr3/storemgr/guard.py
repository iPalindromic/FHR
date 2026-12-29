"""Fetch a chunk from the store, or let the GPU compute it again: decided while the pod runs.

A storage tier saves GPU work only if a chunk comes back from it sooner than the GPU computes it.
A shared store can take longer to find and read a chunk than the GPU takes to compute it, and
requests then queue behind the fetches. The configurator compares the two times once, when the
deployment is configured, from two figures an operator types in (``configurator/recommend.py``);
nothing looks again while the pods run, when the store is busier or the GPU idler.

``FetchGuard`` makes the same comparison on what the pod measures:

* ``fetched(chunks, ms)`` is told how long each finished fetch took, from the moment it was asked
  for to the moment the engine had it. That includes waiting behind other fetches, which is what a
  request waits for.
* The figure compared is the time per chunk over the last ``window`` fetches, all their
  milliseconds over all their chunks, so a fetch of 200 chunks counts 200 times as much as a fetch
  of one.
* While that figure is above ``gpu_ms_per_chunk`` the guard is *closed*: ``allows`` answers no, the
  tier says "not here", and the GPU computes the chunk.
* A closed guard would never learn that the store is fast again, so every ``probe_every_s`` seconds
  it lets one request through, all of that request's chunks, as a *probe*. A probe is judged on its
  own: if it was faster than the GPU the guard opens again and starts a new window from it.

With no ``gpu_ms_per_chunk`` the guard is off: it measures, and allows everything.

The guard judges the store as a whole, not each request. A fetch has a fixed part (a thread to
wake, a scheduler step to notice the result), so a store can be slower than the GPU for a request
with two chunks and faster for one with two hundred. The window weighs them by chunks, which is
where the time goes.
"""

from __future__ import annotations

import time
from collections import deque
from typing import Callable

_NOBODY = object()


class FetchGuard:
    """Says whether a fetch from the store is still worth making. Not thread-safe: one caller."""

    def __init__(self, gpu_ms_per_chunk: float | None = None, probe_every_s: float = 30.0,
                 window: int = 32, clock: Callable[[], float] = time.monotonic) -> None:
        self.gpu_ms_per_chunk = gpu_ms_per_chunk
        self.probe_every_s = probe_every_s
        self._clock = clock
        self._fetches: deque[tuple[int, float]] = deque(maxlen=max(1, int(window)))
        self._moving: float | None = None
        self._open = True
        self._probing: object = _NOBODY
        self._next_probe = 0.0
        self.stats = {"refused": 0, "probes": 0, "closed": 0, "reopened": 0}

    @property
    def enabled(self) -> bool:
        return self.gpu_ms_per_chunk is not None

    @property
    def open(self) -> bool:
        """True while fetches are allowed."""
        return self._open

    @property
    def fetch_ms_per_chunk(self) -> float | None:
        """Milliseconds per chunk over the fetches in the window, or None before the first."""
        return self._moving

    def allows(self, request: object = None) -> bool:
        """May this request's chunk be fetched? ``request`` is anything that names the request.

        While the guard is closed, the request that was let through as a probe keeps being
        allowed, so that the probe is a whole request and not one chunk of it.
        """
        if self._open:
            return True
        if request is not None and request == self._probing:
            return True
        now = self._clock()
        if now >= self._next_probe:
            self._probing, self._next_probe = request, now + self.probe_every_s
            self.stats["probes"] += 1
            return True
        self.stats["refused"] += 1
        return False

    def fetched(self, chunks: int, ms: float) -> None:
        """A fetch of ``chunks`` chunks finished ``ms`` milliseconds after it was asked for."""
        if chunks <= 0:
            return
        if not self._open:
            self._fetches.clear()                       # a probe is judged on its own
        self._fetches.append((chunks, ms))
        self._moving = sum(t for _n, t in self._fetches) / sum(n for n, _t in self._fetches)
        if self.gpu_ms_per_chunk is None:
            return
        slow = self._moving > self.gpu_ms_per_chunk
        if self._open and slow:
            self._open = False
            self._next_probe = self._clock() + self.probe_every_s
            self.stats["closed"] += 1
        elif not self._open and not slow:
            self._open = True
            self.stats["reopened"] += 1
        self._probing = _NOBODY
