"""Which server a request should go to, so that requests which can reuse each other's work meet.

A router that sends a request to the server that last saw the same opening text does the right
thing for traffic whose openings differ. Real applications do not look like that: every request
of an application opens with that application's instructions, often thousands of tokens of them.
Routing on the opening then sends each whole application to one server, and the servers' shares of
the work become very uneven.

The rule here is about load. A request is routed on its shortest beginning that does not carry
too much of the deployment's traffic:

* An application's instructions open a large share of all requests, so they are passed over.
* A document, a source file or the first message of a conversation opens few, so the requests
  that share it are sent to one server and meet.
* A document so popular that it opens more than the allowed share is passed over too: it will be
  on every server anyway, and what follows it spreads the load.

"Too much" is measured two ways, because a server's work is. Each request is one request to
generate for, so the requests that had each beginning are counted. And each request brings text
that nobody has sent before and that must be processed wherever it goes, so that text is
counted too, against each of the request's beginnings. A request's route key is the first of
its beginnings that is within the limit on both: no more requests than the allowed share, and
no more new text than that many average requests bring. Without the second count, an
application with few requests but much new text in each (reports to summarise, under
instructions of their own) is kept on one server by its instructions: that server then has
far more than its share of the text to process while the requests look even. Counts are
halved from time to time, so that a changed prompt is followed.

Three cases the rule allows for:

* **An application that starts late.** Judged against one long count of requests alone
  (20,000 to 40,000 on a steady fleet), an application that arrives late, at a small part of
  the fleet's rate, would keep one key for a long time: a whole application on one server. A
  beginning's share is therefore also judged over a short window
  (``RECENT_HALF_LIFE`` requests), and it is passed over when it is too large by either count.
* **Openings longer than every unit looked at.** The search goes as far as the last mark,
  which stands for the whole text. Stopped one position short of it, every request of an
  application with a shared opening of more than 131,000 characters would get the same key.
* **Requests that open with text of their own.** Only ``MAX_OPENINGS`` first units are
  remembered. Requests that begin with unique text (a timestamp first) would each take a place
  and push real applications out. A first unit therefore takes a place only when it is seen a
  second time.

The share itself can follow the number of servers: a key that carries 5% of the requests is a
fifth of one server's fair share with 4 servers and four fifths with 16. ``share_for_pods`` gives
the share that keeps it a fifth.

"Mark" is deliberately abstract, so the simulator and the adapter share this: the simulator
uses a request's chunk prefix IDs, the adapter keyed hashes of the request's text at fixed
character boundaries. In both, ``marks[d]`` identifies everything up to and including unit ``d``.
"""

from __future__ import annotations

from collections import OrderedDict
from collections.abc import Sequence

DEFAULT_MAX_SHARE = 0.05    # a beginning that opens more than this share of requests is not routed on
MIN_REQUESTS = 50           # nor is anything judged before it has been seen this often
TOP = 32                    # beginnings counted per depth of an opening (rarer ones cannot be over the share)
MAX_DEPTH = 512             # units looked at: 8,192 tokens of 16-token chunks, or 131,000 characters of 256
HALF_LIFE = 20_000          # requests after which old counts weigh half
RECENT_HALF_LIFE = 1_000    # the short window: requests after which the recent counts weigh half
POD_SHARE = 0.2             # share_for_pods: the most of one server's fair share a single key may carry
MAX_OPENINGS = 5000         # distinct first units remembered
MIN_HEAVY = 10              # a beginning is not judged by its new text before this many requests had it
SEEN_BITS = 1 << 24         # bits in each of the two tables of beginnings seen lately (2 MiB each)
SEEN_PER_AGE = 1_000_000    # beginnings a table takes before the older table is dropped


_RECENT_KEEP = 0.5 ** (1.0 / RECENT_HALF_LIFE)       # what one request leaves of the recent counts


class _Seen:
    """Which beginnings were seen lately, to tell how much of a request is new text.

    A Bloom filter in two ages: beginnings go into the newer table, both are asked, and when
    the newer has taken ``per_age`` beginnings the older is dropped. A wrong "seen" (4 in 1,000
    when a table is full) makes a request look a little less new than it is.
    """

    def __init__(self, bits: int = SEEN_BITS, per_age: int = SEEN_PER_AGE) -> None:
        self._mask = bits - 1                       # bits is a power of two
        self._per_age = per_age
        self._new, self._old, self._added = bytearray(bits >> 3), bytearray(bits >> 3), 0

    def _places(self, mark) -> tuple:
        if isinstance(mark, bytes) and len(mark) >= 16:         # a digest: its bits are as good as any
            a, b = int.from_bytes(mark[:8], "big"), int.from_bytes(mark[8:16], "big")
        else:
            a = (hash(mark) * 0x9E3779B97F4A7C15) & 0xFFFFFFFFFFFFFFFF
            a ^= a >> 29
            b = (a * 0xBF58476D1CE4E5B9) & 0xFFFFFFFFFFFFFFFF
        b |= 1
        return tuple((a + i * b) & self._mask for i in range(4))

    def known(self, marks: Sequence) -> int:
        """How many of a request's beginnings, from the first, were seen before; then notes them all."""
        lo, hi = 0, len(marks)
        while lo < hi:                              # a beginning that was seen means every shorter one was
            mid = (lo + hi + 1) // 2
            if self._has(marks[mid - 1]):
                lo = mid
            else:
                hi = mid - 1
        for mark in marks:
            self._add(mark)
        return lo

    def _has(self, mark) -> bool:
        places = self._places(mark)
        return (all(self._new[p >> 3] & (1 << (p & 7)) for p in places)
                or all(self._old[p >> 3] & (1 << (p & 7)) for p in places))

    def _add(self, mark) -> None:
        fresh = False
        for p in self._places(mark):
            if not self._new[p >> 3] & (1 << (p & 7)):
                self._new[p >> 3] |= 1 << (p & 7)
                fresh = True
        if fresh:
            self._added += 1
            if self._added >= self._per_age:
                self._old, self._new, self._added = self._new, bytearray(len(self._new)), 0


def share_for_pods(pods: int, pod_share: float = POD_SHARE) -> float:
    """The share of requests one beginning may open, so that it is ``pod_share`` of one server's fair share.

    With 4 servers this is 5%, the fixed value used when the number of servers is not stated.
    """
    return pod_share / max(1, pods)


class RouteHints:
    """Route keys for requests, learning which beginnings are too common to route on."""

    def __init__(self, max_share: float = DEFAULT_MAX_SHARE, max_openings: int = MAX_OPENINGS) -> None:
        self.max_share = max_share
        self._max = max_openings
        # (scope, first mark) -> per depth, {mark: [requests, units of new text, recent requests, when last counted]}.
        # Approximate: the TOP most frequent. "Recent" halves every RECENT_HALF_LIFE requests of the deployment.
        self._openings: OrderedDict = OrderedDict()
        self._passed: set = set()               # beginnings now passed over, so that one near the limit does not flicker
        self._seen = _Seen()
        self.total = 0.0                        # requests counted
        self.work = 0.0                         # units of new text they brought
        self.recent = 0.0                       # requests counted lately (the short window)
        self._n = 0                             # requests ever counted: the clock of the short window
        self._since_decay = 0

    def __len__(self) -> int:
        return len(self._openings)

    def depth(self, scope, marks: Sequence) -> int:
        """Index of the mark a request is routed on, counting the request as it goes.

        The request is counted along its beginnings for as long as they have been seen before,
        and one unit further: every request adds at most one beginning to what is remembered,
        so the memory this takes is bounded by the number of requests, and a long shared
        opening is known in full after as many requests as it has units. Each beginning is
        counted with the request and with the units of text the request is the first to bring.
        """
        marks = marks[:MAX_DEPTH + 1]
        seen_before = self._seen.known(marks)
        new = float(len(marks) - seen_before)               # units of this request nobody has sent before
        self.total += 1.0
        self.work += new
        self._n += 1
        self.recent = self.recent * _RECENT_KEEP + 1.0
        self._since_decay += 1
        if self._since_decay >= HALF_LIFE:
            self._decay()
        if seen_before == 0 and (scope, marks[0]) not in self._openings:
            # Nobody has opened with this unit before. It is routed on, and takes no place in the
            # table until a second request opens the same way: text of a request's own (a
            # timestamp first) would otherwise push the applications out.
            return 0
        levels = self._levels(scope, marks[0])
        limit = max(MIN_REQUESTS, self.max_share * self.total)
        lately = max(MIN_REQUESTS, self.max_share * self.recent)
        heavy = limit * self.work / self.total              # the new text that many average requests bring
        last = len(marks) - 1                               # the last mark stands for the whole text
        d, chosen = 0, None
        while True:
            if d == len(levels):
                levels.append({})
            known = marks[d] in levels[d]
            count, weight, recent = self._count(levels[d], marks[d], new, self._n)
            if chosen is None:
                mark = (scope, marks[d])
                if count > limit or recent > lately or (count >= MIN_HEAVY and weight > heavy):
                    self._passed.add(mark)
                elif mark in self._passed and count < 0.7 * limit and recent < 0.7 * lately and weight < 0.7 * heavy:
                    self._passed.discard(mark)
                if mark not in self._passed or d == last:
                    chosen = d
            if not known or d == last:
                break
            d += 1
        return chosen

    def key(self, scope, marks: Sequence):
        """The mark to route on; None for a request with no marks."""
        return marks[self.depth(scope, marks)] if marks else None

    def _levels(self, scope, first) -> list:
        key = (scope, first)
        levels = self._openings.get(key)
        if levels is None:
            levels = self._openings[key] = []
            while len(self._openings) > self._max:
                self._openings.popitem(last=False)
        else:
            self._openings.move_to_end(key)
        return levels

    @staticmethod
    def _count(level: dict, mark, new: float, n: int) -> tuple:
        """Count one request at this depth.

        Returns the mark's requests, new text and recent requests (zeros if it is not among the frequent).
        ``n`` is the number of requests the deployment has sent so far: the recent count is brought
        up to date from the request at which it was last touched.
        """
        entry = level.get(mark)
        if entry is not None:
            entry[0] += 1.0
            entry[1] += new
            entry[2] = entry[2] * _RECENT_KEEP ** (n - entry[3]) + 1.0
            entry[3] = n
            return entry[0], entry[1], entry[2]
        if len(level) < TOP:
            level[mark] = [1.0, new, 1.0, n]
            return 1.0, new, 1.0
        for k in list(level):                   # Misra-Gries: the frequent beginnings survive
            level[k][0] -= 1.0
            if level[k][0] <= 0.0:
                del level[k]
        return 0.0, 0.0, 0.0

    def _decay(self) -> None:
        self._since_decay = 0
        self.total /= 2.0
        self.work /= 2.0
        if len(self._passed) > 4 * self._max:
            self._passed.clear()                # relearned within a few requests
        for key in list(self._openings):
            levels = [{m: [c / 2.0, w / 2.0, r, at] for m, (c, w, r, at) in level.items() if c >= 1.0} for level in self._openings[key]]
            while levels and not levels[-1]:
                levels.pop()
            if levels:
                self._openings[key] = levels
            else:
                del self._openings[key]
