"""The chunks a cache policy declined to copy to host memory, named for the collector.

vLLM publishes no event for a store that did not happen. A chunk FHR's policy refused would
therefore look, in the report of what is left to gain, like a chunk the engine never wrote below
the GPU ("never stored"), and the two have different remedies: one is FHR's own decision, the other
a vLLM setting. So the policy writes into its stats file (``FHR3_POLICY_STATS_PATH``)

    "refused": {"total": N, "hash_bytes": 8, "hashes": "<base64>"}

``total`` counts every chunk it has declined since the engine started and never decreases;
``hashes`` holds the block hashes of the most recent of them, oldest first, 8 bytes each. The
reader is ``fhr3.collector.service.Collector._take_refused``: it takes as many hashes from the
end as ``total`` grew by since it last looked.

The hash is the last 8 bytes of the block hash inside vLLM's offload key (the key is the block
hash followed by 4 bytes of group index: ``vllm.v1.kv_offload.base.make_offload_key``). Those 8
bytes are what vLLM publishes in its KV events as the block's integer hash, so the collector
can match them. Keys of any other shape (unit tests use short ones) are not counted. A deployment
described with ``hash_form`` "bytes" keeps whole hashes in the collector, which these 8 bytes do
not match: its refusals read as "never stored".

``KEEP`` bounds the file: 16,384 hashes are 175 kB of text, written every 30 seconds and read by
the collector at each flush. A pod that refuses more chunks than that between two writes (more
than 262,000 prompt tokens in 30 seconds, all refused) loses the oldest; those read as "never
stored".
"""

from __future__ import annotations

import base64
import threading
from collections import deque
from collections.abc import Iterable

KEEP = 16_384
HASH_BYTES = 8
_GROUP_BYTES = 4


class Refusals:
    def __init__(self, keep: int = KEEP) -> None:
        self.total = 0
        self._recent: deque = deque(maxlen=keep)
        self._lock = threading.Lock()       # the scheduler thread adds, the stats thread reads

    def add(self, keys: Iterable) -> None:
        with self._lock:
            for key in keys:
                if isinstance(key, (bytes, bytearray)) and len(key) >= HASH_BYTES + _GROUP_BYTES:
                    self._recent.append(bytes(key[-(HASH_BYTES + _GROUP_BYTES):-_GROUP_BYTES]))
                    self.total += 1

    def published(self) -> dict:
        with self._lock:
            return {"total": self.total, "hash_bytes": HASH_BYTES, "hashes": base64.b64encode(b"".join(self._recent)).decode("ascii")}
