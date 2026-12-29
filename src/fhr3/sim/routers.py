"""Routers as named models: which pod a request is sent to.

Why this is part of the simulator. What a group of pods reuses depends first on where the router
sends each request, and a router has settings of its own. Two examples:

* the open-source vLLM router's prefix-aware rule, left on its default, can send a large part
  of a workload to one pod; its ``--prefix-min-match-length`` cures that, and the right value
  differs by workload;
* NVIDIA Dynamo's KV-aware rule, with its two weights as shipped (1 and 1), lets load outweigh
  what a worker holds.

Both rules are modelled here so that one replay judges a router setting together with the pods'
memory and the host-memory policy, on the real policy code. The simpler rules are here too:
round robin, random, prefix hash, session hash, cache-aware and hinted.

What a router sees of a pod is ``PodLoad``: the requests in flight, the prompt chunks still being
computed, and the chunks its running requests use. Those need requests that overlap in time, so
they are zero unless the trace carries durations or the configuration estimates them.

Not modelled: a router's own delays and health checks, the expiry of Dynamo's session affinity
(a session stays on its worker for the whole replay), Dynamo's busy thresholds, and queues inside
a pod.
"""

from __future__ import annotations

import hashlib
from collections import Counter

from ..affinity import RouteHints
from .trace import Request

PIECE_CHARS = 128               # the vLLM router matches prompts in pieces of 128 characters
AFFINITIES = ("none", "session", "hinted")


class PodLoad:
    """What a router can know of a pod's running requests. The pod models keep it up to date."""

    def __init__(self) -> None:
        self.inflight = 0                       # requests sent here that have not ended
        self.prefill_chunks = 0                 # their prompt chunks not yet computed
        self.in_use: Counter = Counter()        # chunks of running requests (kept only if a router asks)
        self.track_in_use = False

    def began(self, chain: list, uncached: int) -> None:
        self.inflight += 1
        self.prefill_chunks += uncached
        if self.track_in_use:
            self.in_use.update(chain)

    def prefilled(self, uncached: int) -> None:
        self.prefill_chunks -= uncached

    def ended(self, chain: list) -> None:
        self.inflight -= 1
        if self.track_in_use:
            in_use = self.in_use
            for b in chain:
                if in_use[b] <= 1:
                    del in_use[b]
                else:
                    in_use[b] -= 1

    def in_use_with(self, chain: list) -> int:
        """Chunks its running requests would use with this request added (shared ones once)."""
        in_use = self.in_use
        return len(in_use) + sum(1 for b in chain if b not in in_use)


def _bucket(mark: bytes, n: int) -> int:
    return int.from_bytes(hashlib.sha256(mark).digest()[:8], "big") % n


class Router:
    """Base: ``place`` returns the index of the pod for request number ``i``.

    ``forced`` is the pod a trace row names (replay as routed). The router does not choose then,
    but it still learns from the placement, as the real one learned from the real request.
    """

    track_in_use = False

    def __init__(self, cfg, rng) -> None:
        self.cfg, self.rng = cfg, rng

    def place(self, i: int, req: Request, pods: list, forced: int | None = None) -> int:
        idx = forced if forced is not None else self.choose(i, req, pods)
        self.placed(req, idx)
        return idx

    def choose(self, i: int, req: Request, pods: list) -> int:
        raise NotImplementedError

    def placed(self, req: Request, idx: int) -> None:
        return


class RoundRobin(Router):
    def choose(self, i, req, pods):
        return i % len(pods)


class Random(Router):
    def choose(self, i, req, pods):
        return self.rng.randrange(len(pods))


class PrefixHash(Router):
    """Affinity on the first chunks of the prompt.

    This keeps a conversation together, but it also sends every request that opens with the same
    instructions to one pod, and real instructions are far longer than a couple of chunks. Use
    "hinted", or a router's own rule ("prefixaware", "dynamo-kv").
    """

    def choose(self, i, req, pods):
        head = b"".join(req.chain[:self.cfg.affinity_chunks])
        return _bucket(head, len(pods)) if head else i % len(pods)


class SessionHash(PrefixHash):
    def choose(self, i, req, pods):
        if req.session is not None:
            return _bucket(req.session.encode(), len(pods))
        return super().choose(i, req, pods)


class Hinted(Router):
    """Affinity on the shortest beginning that does not carry too much of the traffic
    (``fhr3.affinity``): the document, the file, the first message. Requests that can reuse each
    other's work meet, and one application's instructions do not send it all to one pod."""

    def __init__(self, cfg, rng) -> None:
        super().__init__(cfg, rng)
        self.hints = RouteHints()

    def choose(self, i, req, pods):
        mark = self.hints.key(req.tenant, req.chain) if req.chain else None
        return _bucket(mark, len(pods)) if mark else i % len(pods)


class CacheAware(Router):
    """To the pod with the least to do: the chunks it would have to compute, plus what it is
    already computing. An idealised router that knows every pod's memory exactly."""

    def choose(self, i, req, pods):
        n = len(req.chain)
        best = min(range(len(pods)),
                   key=lambda k: ((n - pods[k].cached_prefix(req.chain)) + pods[k].recent_load(req.ts), pods[k].requests))
        pods[best].add_load(req.ts, n - pods[best].cached_prefix(req.chain))
        return best


class PrefixAware(Router):
    """The open-source vLLM router's prefix-aware rule, with its minimum match length.

    Reproduced from ``vllm_router/routers/routing_logic.py`` (``PrefixAwareRouter`` and its
    ``HashTrie``). The router keeps a trie of the prompts it has sent, in pieces of 128
    characters, with the pods each piece went to. A request
    goes to one of the pods that were sent its longest matching beginning, drawn at random. If that
    beginning is shorter than ``--prefix-min-match-length`` characters (``prefix_min_match_chars``
    here), it goes to a pod with the fewest requests in flight instead.

    The router matches text; a trace holds chunks of tokens. A request that carries ``pieces`` (one
    value per 128 characters of its text) is matched exactly as the router does it. Without them
    the same rule runs over the chunks, each taken as ``chars_per_token`` times the chunk's tokens
    long: the match is then counted in whole chunks, which is close but not the router's own count.

    The rule looks at what the router sent, never at what a pod still holds: its placement does
    not depend on the pods' memory or policy.
    """

    def __init__(self, cfg, rng) -> None:
        super().__init__(cfg, rng)
        self.root: dict = {"c": {}, "e": set()}
        self.min_match = cfg.prefix_min_match_chars
        self.chunk_chars = cfg.chars_per_token * cfg.tokens_per_chunk

    def _pieces(self, req: Request) -> tuple[list, float]:
        if req.pieces is not None:
            return req.pieces, PIECE_CHARS
        return req.chain, self.chunk_chars

    def choose(self, i, req, pods):
        pieces, width = self._pieces(req)
        node, length, chosen = self.root, 0.0, set(range(len(pods)))
        for piece in pieces:                                # HashTrie.longest_prefix_match
            node = node["c"].get(piece)
            if not node:
                break
            both = node["e"] & chosen
            if not both:
                break
            length += width
            chosen = both
        if length < self.min_match:                         # below the setting: fewest requests in flight
            low = min(p.inflight for p in pods)
            return self.rng.choice([k for k, p in enumerate(pods) if p.inflight == low])
        return self.rng.choice(sorted(chosen))

    def placed(self, req, idx):
        node = self.root                                    # HashTrie.insert
        node["e"].add(idx)
        for piece in self._pieces(req)[0]:
            node = node["c"].setdefault(piece, {"c": {}, "e": set()})
            node["e"].add(idx)


class DynamoKv(Router):
    """NVIDIA Dynamo's KV-aware rule, with its two weights and optional session affinity.

    Reproduced from Dynamo 1.4.2's source (``lib/kv-router/src/scheduling/selector.rs``,
    ``worker_logit``)::

        cost(worker) = prefill_load_scale * max(prompt chunks in prefill on the worker
                                                + the request's chunks
                                                - overlap_credit * the request's leading chunks the worker holds, 0)
                       + chunks in use by the requests running on the worker, with this request added

    The request goes to the worker with the lowest cost, ties at random. ``prefill_load_scale`` is
    Dynamo's ``--router-prefill-load-scale`` and ``overlap_credit`` its
    ``--router-kv-overlap-score-credit``; both are 1.0 as shipped. Chunks in use are counted once
    when running requests share them (``--router-assume-kv-reuse``, on as shipped).

    The two settings are not alike. With the credit at 1 the first term is the prompt work the
    request would cause on the worker, queue included, and the scale only weighs it against decode
    load. A credit above 1 counts a held chunk for more than a chunk of work: once the term reaches
    zero the worker's queue no longer shows in its cost, and requests that begin alike pile up on
    it. Dynamo's ``--router-kv-overlap-score-credit-decay`` (``overlap_credit_decay``, 0 as shipped)
    divides the credit by 1 + decay * (the worker's chunks in prefill beyond the least loaded
    worker's, in requests of this request's length).

    Session affinity (``router_affinity``): "session" keeps every request of a session on the
    worker its first request went to; "hinted" does the same for FHR's routing key, which is what
    FHR's adapter names as Dynamo's session. It is hard affinity, the only kind in 1.4.2.

    What a worker holds is what is in its GPU memory, which the router learns from the worker's
    KV events; here it knows at once. All three load terms need requests that overlap in time.

    Tiers behind GPU memory (``router_host_hit_weight``, ``router_disk_hit_weight``; Dynamo's
    ``--router-host-cache-hit-weight`` and ``--router-disk-cache-hit-weight``). Where the router is
    told what a worker holds in host memory and on disk, the request's chunks found there, following
    its leading chunks in GPU memory, are taken off the prefill term with those weights
    (``selector.rs`` of Dynamo 1.7.1; these credits do not decay). With vLLM workers that needs
    self-describing KV events, and for the file tier Dynamo 1.5.1 or later. At 0 and 0 the router
    sees GPU memory only.
    """

    track_in_use = True

    def __init__(self, cfg, rng) -> None:
        super().__init__(cfg, rng)
        self.scale, self.credit, self.affinity = cfg.prefill_load_scale, cfg.overlap_credit, cfg.router_affinity
        self.decay = getattr(cfg, "overlap_credit_decay", 0.0)
        self.host_w, self.disk_w = getattr(cfg, "router_host_hit_weight", 0.0), getattr(cfg, "router_disk_hit_weight", 0.0)
        self.hints = RouteHints() if self.affinity == "hinted" else None
        self.bound: dict = {}                               # session -> worker

    def _session(self, req: Request):
        if self.affinity == "session":
            return req.session
        if self.affinity == "hinted":
            return self.hints.key(req.tenant, req.chain) if req.chain else None
        return None

    def place(self, i, req, pods, forced=None):
        session = self._session(req)
        if forced is not None:
            idx = forced
        elif session is not None and session in self.bound:
            idx = self.bound[session]
        else:
            idx = self.choose(i, req, pods)
        if session is not None:
            self.bound.setdefault(session, idx)
        return idx

    def choose(self, i, req, pods):
        n = len(req.chain)
        best, cost = [], None
        least = min(p.prefill_chunks for p in pods) if self.decay > 0.0 else 0
        for k, p in enumerate(pods):
            credit = self.credit / (1.0 + self.decay * (p.prefill_chunks - least) / max(1, n)) if self.decay > 0.0 else self.credit
            g = p.gpu_prefix(req.chain)
            held = credit * g
            if self.host_w or self.disk_w:
                host, disk = p.lower_prefix(req.chain, g)
                held += self.host_w * host + self.disk_w * disk
            prefill = self.scale * max(p.prefill_chunks + n - held, 0.0)
            c = prefill + p.in_use_with(req.chain)
            if cost is None or c < cost - 1e-9:
                best, cost = [k], c
            elif abs(c - cost) <= 1e-9:
                best.append(k)
        return self.rng.choice(best)


ROUTERS: dict[str, type[Router]] = {
    "roundrobin": RoundRobin, "random": Random, "prefix": PrefixHash, "session": SessionHash,
    "cacheaware": CacheAware, "hinted": Hinted, "prefixaware": PrefixAware, "dynamo-kv": DynamoKv,
}


# The settings of a router's own rule that are worth trying, mildest first; the first of each is the router as shipped.
# Used by the replay matrix (fhr3 replay) and by fhr3 router-advice.
# Dynamo: (prefill load scale, overlap credit, credit decay). First the scale alone, which is how NVIDIA's own tuning
# notes raise it and which keeps the router aware of every worker's queue; then the credit raised as well, always with
# the decay on.
DYNAMO_WEIGHTS = ((1, 1, 0), (4, 1, 0), (8, 1, 0), (16, 1, 0), (32, 1, 0), (64, 1, 0), (8, 4, 1), (32, 4, 1), (32, 16, 1))
PREFIX_MIN_MATCH = (0, 512, 1024, 2048, 4096, 8192, 16384, 32768)       # --prefix-min-match-length, characters


def router_candidates(routing: str) -> list[tuple[str, dict]]:
    """(label, SimConfig fields) for each candidate setting of ``routing``; empty for a rule without settings."""
    if routing == "dynamo-kv":
        return [(f"prefill load scale {s}, overlap credit {c}" + (f", credit decay {d}" if d else ""),
                 {"prefill_load_scale": float(s), "overlap_credit": float(c), "overlap_credit_decay": float(d)}) for s, c, d in DYNAMO_WEIGHTS]
    if routing == "prefixaware":
        return [(f"minimum match {n:,} characters", {"prefix_min_match_chars": n}) for n in PREFIX_MIN_MATCH]
    return []


def router_names() -> tuple[str, ...]:
    return tuple(ROUTERS)


def make_router(cfg, rng) -> Router:
    return ROUTERS[cfg.routing](cfg, rng)
