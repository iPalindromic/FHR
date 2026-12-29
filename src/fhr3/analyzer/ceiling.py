"""The ceiling: what the best possible policy would reach with the same memory.

It is the offline optimum for one cache of ``capacity`` chunks: on a miss, evict the chunk whose
next use is farthest away, and do not admit a chunk whose own next use is farther still. It uses
the future, so no real policy reaches it. It tells an operator what kind of problem they have:

* ceiling close to the current share: nothing here will help;
* ceiling far above it at the same memory: lifecycle signals can help;
* ceiling that only rises with more memory: capacity is the answer.

**One pooled cache, or one per pod.** ``ceiling`` takes all requests as going to one cache. For a
group of pods that is too generous to bound anything: the pooled cache has every pod's memory
and sees every repeat, so in a group replay it equals "every repeat is a hit" at every memory
size. ``pod_bound`` is the optimum pod by pod: each pod with the requests it was sent and its
own room. The per-pod bound moves with the placement and with the room, which is what a router
setting and a retention policy are judged against.
"""

from __future__ import annotations

import heapq
from collections import defaultdict
from typing import Iterable, Iterator

from ..sim.trace import Request

INF = float("inf")


def shared_chunks(reqs: list[Request], k: int) -> set:
    """Chunks used by at least ``k`` distinct sessions (requests, where sessions are unknown)."""
    users: dict = defaultdict(set)
    for i, r in enumerate(reqs):
        who = r.session if r.session is not None else i
        for h in set(r.chain):
            u = users[h]
            if len(u) < k:
                u.add(who)
    return {h for h, u in users.items() if len(u) >= k}


def optimum(chains: list[list], capacity: int) -> Iterator[tuple[object, bool]]:
    """Every chunk of every chain in order, with whether the offline optimum serves it from cache.

    The optimum for one cache of ``capacity`` chunks: evict the chunk whose next use is farthest
    away, and do not admit one whose own next use is farther still. A chunk is served from cache
    only if all before it in its chain were. Because a chunk's ID stands for everything before it,
    a chunk is never needed later than the chunk before it, so the optimum never keeps a chunk
    whose beginning it gave up: the rule costs it nothing, and its count is the most any cache of
    that size can serve.
    """
    seq = [h for chain in chains for h in chain]
    nxt, last = [INF] * len(seq), {}
    for i in range(len(seq) - 1, -1, -1):
        nxt[i] = last.get(seq[i], INF)
        last[seq[i]] = i
    cache: dict = {}                       # chunk -> position of its next use
    heap: list = []                        # (-next use, chunk); entries go stale and are skipped
    pos = 0
    for chain in chains:
        ok = True
        for h in chain:
            in_cache = h in cache
            if not (in_cache and ok):
                ok = False                 # a chunk is served from cache only if all before it were
            yield h, ok
            nu = nxt[pos]
            if in_cache:
                cache[h] = nu
                heapq.heappush(heap, (-nu, h))
            elif nu != INF and capacity > 0:
                while len(cache) >= capacity:
                    while heap and cache.get(heap[0][1]) != -heap[0][0]:
                        heapq.heappop(heap)
                    if -heap[0][0] <= nu:
                        break              # the incoming chunk is the worst candidate: do not admit
                    _, victim = heapq.heappop(heap)
                    del cache[victim]
                if len(cache) < capacity:
                    cache[h] = nu
                    heapq.heappush(heap, (-nu, h))
            pos += 1


def ceiling(reqs: list[Request], capacity: int, k: int = 20) -> dict:
    """Offline optimum at ``capacity`` chunks for one pooled cache, split into template and private chunks."""
    total = sum(len(r.chain) for r in reqs)
    if total == 0 or capacity <= 0:
        return {"capacity_chunks": capacity, "share": 0.0, "template": 0.0, "private": 0.0, "every_repeat": 0.0}
    wide = shared_chunks(reqs, k)
    hits = hits_wide = repeats = 0
    seen: set = set()
    for h, hit in optimum([r.chain for r in reqs], capacity):
        repeats += h in seen
        seen.add(h)
        if hit:
            hits += 1
            hits_wide += h in wide
    return {
        "capacity_chunks": capacity,
        "share": hits / total,
        "template": hits_wide / total,
        "private": (hits - hits_wide) / total,
        "every_repeat": repeats / total,
    }


def ceilings(reqs: list[Request], capacity: int, k: int = 20, multiples=(1, 2, 4)) -> list[dict]:
    return [dict(ceiling(reqs, int(capacity * m), k), memory_multiple=m) for m in multiples]


def pod_bound(reqs: Iterable[Request], placement: Iterable[int], pods: int, room_chunks: int) -> dict:
    """The fewest chunks each pod could have computed, given the requests it was sent and its room.

    ``placement`` gives, per request, the index of the pod it was sent to (``SimResult.placement``,
    or the pod a capture names). ``room_chunks`` is one pod's room for KV chunks: GPU and host
    memory together. Each pod's requests are run through the offline optimum for one cache of that
    size, and the pods are summed.

    What it bounds. With this placement and this much memory a pod, no retention policy, no split
    of the room between GPU and host memory and no admission rule computes fewer prompt chunks:
    a chunk can be served only if the pod still holds it, the pod holds at most ``room_chunks``,
    and for one cache the optimum is exact. Requests that overlap in time do not get below it
    either, since a running request's chunks take room from the moment it is scheduled.

    What it does not bound.

    * Another placement. The requests each pod was sent are taken as given; a router, a routing
      key or more pods can go below this figure. Compare bounds of two placements to judge that.
    * A tier outside the pod. Shared storage can hand a pod chunks it never computed.
    * Reuse of text that is not an exact beginning of the prompt.
    * How close a real pod can come. A real pod loses room that this one cache does not: an
      answer being generated, a chunk held in GPU and host memory at once, GPU memory whose order
      no policy steers. A policy that knew the future would still compute more than this.

    Returns ``{"computed_chunks", "prompt_chunks", "hit_chunks", "new_chunks", "pods": [one such
    dict per pod, with "requests"]}``. ``new_chunks`` are the chunks a pod was never sent before:
    what it would compute with room without limit.
    """
    chains: list[list] = [[] for _ in range(pods)]
    for r, p in zip(reqs, placement):
        chains[p].append(r.chain)
    per = []
    for sent in chains:
        hits = 0
        seen: set = set()
        for h, hit in optimum(sent, room_chunks):
            hits += hit
            seen.add(h)
        total = sum(len(c) for c in sent)
        per.append({"requests": len(sent), "prompt_chunks": total, "hit_chunks": hits, "computed_chunks": total - hits,
                    "new_chunks": len(seen)})
    out = {k: sum(p[k] for p in per) for k in ("prompt_chunks", "hit_chunks", "computed_chunks", "new_chunks")}
    out["pods"] = per
    return out
