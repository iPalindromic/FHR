"""The return model: how likely a session is to come back, by class and idle age.

For class ``c`` and idle-age bucket ``b`` the model keeps how many sessions reached ``b`` still
idle and how many returned in it. The hazard is their ratio, shrunk toward the ratio pooled over
all classes while a class has little data.

A session's score is the best rate of hits it can still deliver per chunk-second held: the
largest value, over cut-off ages ``tau`` beyond its current idle age ``a``, of

    P(return between a and tau) / E[time held until return or tau]

Plain LRU is the special case of one class whose hazard only falls with age.
"""

from __future__ import annotations

from collections import defaultdict

from ..buckets import EDGES, NB, WIDTH, bucket

GRID = 4                                   # score table points per bucket


class ReturnModel:
    def __init__(self, prior_weight: float = 10.0):
        self.ar: dict = defaultdict(lambda: [0.0] * NB)     # class -> sessions that reached each bucket idle
        self.rt: dict = defaultdict(lambda: [0.0] * NB)     # class -> sessions that returned in each bucket
        self.m = prior_weight
        self._table: dict = {}
        self._prior: dict = {}                              # class -> (at risk, returned) that the loaded table added

    # -- learning --------------------------------------------------------------
    def advance(self, cls, frm: int, to: int) -> None:
        """A session of class ``cls`` stayed idle through buckets ``frm+1 .. to``."""
        if to <= frm:
            return
        a, p = self.ar[cls], self.ar[None]
        for b in range(frm + 1, to + 1):
            a[b] += 1.0
            p[b] += 1.0

    def returned(self, cls, b: int) -> None:
        self.rt[cls][b] += 1.0
        self.rt[None][b] += 1.0

    def load_priors(self, classes: dict, scale_to: float = 200.0) -> None:
        """Seed from the analyzer's return table, scaled so local evidence soon outweighs it.

        The table is the analyzer's running total, published again every half minute. It takes
        the place of the table loaded before; what this replica has learned itself is kept.
        Added on top of the last one at every load, the table would grow without bound
        (200, 400, 600 ... in the first bucket) and come to outweigh local evidence.
        """
        for cls, (ar, rt) in self._prior.items():           # take out what the last table put in
            a, r = self.ar[cls], self.rt[cls]
            for b in range(NB):
                a[b] = max(0.0, a[b] - ar[b]); r[b] = max(0.0, r[b] - rt[b])
        prior: dict = {}
        for name, c in classes.items():
            ar, rt = c.get("at_risk"), c.get("returned")
            if not (isinstance(ar, list) and isinstance(rt, list) and len(ar) == NB and len(rt) == NB):
                continue
            f = min(1.0, scale_to / ar[0]) if ar and ar[0] > 0 else 0.0
            try:
                cls = (int(name),)
            except (TypeError, ValueError):
                continue
            for key in (cls, None):
                pa, pr = prior.setdefault(key, ([0.0] * NB, [0.0] * NB))
                for b in range(NB):
                    pa[b] += ar[b] * f; pr[b] += rt[b] * f
        for cls, (ar, rt) in prior.items():
            a, r = self.ar[cls], self.rt[cls]
            for b in range(NB):
                a[b] += ar[b]; r[b] += rt[b]
        self._prior = prior
        self._table = {}

    # -- scoring ---------------------------------------------------------------
    def hazard(self, cls, b: int) -> float:
        pooled = (self.rt[None][b] + 0.5) / (self.ar[None][b] + 2.0)
        return min(0.999, (self.rt[cls][b] + self.m * pooled) / (self.ar[cls][b] + self.m))

    def index(self, cls, age: float) -> float:
        b0 = bucket(age)
        frac0 = 1.0 if EDGES[b0 + 1] == float("inf") else (EDGES[b0 + 1] - age) / WIDTH[b0]
        frac0 = max(0.05, min(1.0, frac0))
        surv, num, den, best = 1.0, 0.0, 0.0, 0.0
        for b in range(b0, NB):
            f = frac0 if b == b0 else 1.0
            hb = 1.0 - (1.0 - self.hazard(cls, b)) ** f
            num += surv * hb
            den += surv * WIDTH[b] * f * (1.0 - hb / 2.0)
            surv *= 1.0 - hb
            if den > 0:
                best = max(best, num / den)
        return best

    def invalidate(self) -> None:
        """Drop cached scores; call when enough has been learned since they were built."""
        self._table = {}

    def score(self, cls, age: float) -> float:
        """``index`` from a small table per class, so scoring a session costs one lookup."""
        t = self._table.get(cls)
        if t is None:
            t = self._table[cls] = [
                self.index(cls, EDGES[b] + WIDTH[b] * g / GRID) for b in range(NB) for g in range(GRID)
            ]
        b = bucket(age)
        g = min(GRID - 1, int((age - EDGES[b]) / WIDTH[b] * GRID)) if age >= EDGES[b] else 0
        return t[b * GRID + g]
