"""Which node a request goes to (FHR 3.2): the adapter picks the node, the node's own router picks the server.

Why. Servers of one node can share one store of KV blocks on the node's disk, so that any of them loads what another
computed. A router then no longer has to send a request to the one server that holds its beginning: any server of that
NODE will do. No router knows this today (NVIDIA Dynamo 1.7.1 credits a block on disk to the worker that wrote it only,
and drops what vLLM can tell it about blocks a worker has not processed). So the choice is split in two:

* the adapter sends every request of a conversation to the same node;
* that node's own router (a Dynamo frontend for the node's workers) picks the server, free to take the least busy.

How a node is picked. Each node has a name. For a request with a key (the route key or the conversation), every node
is given a number from a hash of the key and the node's name, and the node with the highest number is taken
(rendezvous hashing). The choice needs no table: every copy of the adapter picks the same node for the same key, and
when a node is added or removed only the keys of that node move. A request without a key (a one-off) goes to the node
with the fewest requests in work through this adapter.

Nodes of different sizes. A node may be given a ``weight`` (its number of servers; 1 if left out). A node of weight 4
then gets four times the keys of a node of weight 1, and requests in work are compared per unit of weight. Without
weights a node with four GPUs and a node with one would each get the same share of the conversations.

Two exceptions, both counted:

* A node that could not be reached is left out for ``retry_down_s`` seconds; its keys go to the next node in their own
  order. The KV blocks are on the node that is down, so those requests are computed.
* With ``spill_in_work`` above 0, a request whose node has that many more requests in work than the least busy node
  goes to the next node in its order. Off by default: a hash of the key spreads the requests evenly over the
  nodes, and a spilled request finds no KV blocks where it lands.
"""
from __future__ import annotations

import hashlib
import math
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Iterable


@dataclass
class Node:
    name: str
    url: str
    weight: float = 1.0         # its share of the keys against the other nodes: its number of servers
    in_work: int = 0            # requests sent to it through this adapter and not finished
    sent: int = 0
    by_key: int = 0             # of them, placed by their key on this node as the key's first choice
    unreachable: int = 0        # times a connection to it failed
    down_until: float = field(default=0.0, repr=False)


class NodeChooser:
    def __init__(self, upstreams: Iterable[dict[str, str]], spill_in_work: int = 0, retry_down_s: float = 10.0,
                 clock: Callable[[], float] = time.monotonic) -> None:
        self.nodes = [Node(str(u["name"]), str(u["url"]).rstrip("/"), float(u.get("weight", 1.0))) for u in upstreams]
        if len({n.name for n in self.nodes}) != len(self.nodes) or not self.nodes:
            raise ValueError("upstreams must name each node once")
        self.spill_in_work, self.retry_down_s, self._clock = spill_in_work, retry_down_s, clock
        self.spilled = 0            # requests sent past their node because it was much busier than the least busy
        self.moved = 0              # requests sent past their node because it could not be reached
        self.keyless = 0            # requests without a key, placed by load

    def order(self, key: str) -> list[Node]:
        """The nodes for a key, first choice first: the same in every copy of the adapter."""
        def rank(node: Node) -> float:
            # Weighted rendezvous hashing: a number in (0, 1) from the key and the node's name, stretched by the weight.
            h = int.from_bytes(hashlib.blake2b(f"{key}\0{node.name}".encode(), digest_size=8).digest(), "big")
            return -math.log((h + 1) / (2 ** 64 + 1)) / node.weight
        return sorted(self.nodes, key=rank)

    def choose(self, key: str | None, skip: Iterable[Node] = ()) -> Node:
        """The node for one request. ``skip``: nodes this request has already failed to reach."""
        now, skipped = self._clock(), set(map(id, skip))
        up = [n for n in self.nodes if id(n) not in skipped and n.down_until <= now]
        if not up:                                       # nothing known to be reachable: try what is left, or anything
            up = [n for n in self.nodes if id(n) not in skipped] or list(self.nodes)
        if key is None:
            self.keyless += 1
            return min(up, key=lambda n: (n.in_work / n.weight, n.name))
        order = self.order(key)
        allowed = set(map(id, up))
        candidates = [n for n in order if id(n) in allowed]
        first = candidates[0]
        if first is not order[0]:
            self.moved += 1
        elif self.spill_in_work > 0 and len(candidates) > 1:
            least = min(n.in_work / n.weight for n in candidates)
            if first.in_work / first.weight - least >= self.spill_in_work:
                self.spilled += 1
                return candidates[1]
        if first is order[0]:
            first.by_key += 1
        return first

    def begin(self, node: Node) -> None:
        node.in_work += 1
        node.sent += 1

    def end(self, node: Node) -> None:
        node.in_work = max(0, node.in_work - 1)

    def failed(self, node: Node) -> None:
        """A connection to the node could not be made: leave it out for a while."""
        node.unreachable += 1
        node.down_until = self._clock() + self.retry_down_s

    def counters(self) -> dict[str, Any]:
        now = self._clock()
        return {"nodes": len(self.nodes), "node_spilled": self.spilled, "node_moved": self.moved, "node_keyless": self.keyless,
                "node_requests": {n.name: n.sent for n in self.nodes}, "node_in_work": {n.name: n.in_work for n in self.nodes},
                "node_by_key": {n.name: n.by_key for n in self.nodes}, "node_unreachable": {n.name: n.unreachable for n in self.nodes},
                "nodes_left_out": sorted(n.name for n in self.nodes if n.down_until > now)}
