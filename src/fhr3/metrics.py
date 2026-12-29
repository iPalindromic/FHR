"""Metrics in the Prometheus text format, which is what monitoring systems scrape.

vLLM, SGLang, the NVIDIA GPU exporter and Kubernetes' own exporters all publish their counters
as a text page in this format, and Prometheus, the OpenTelemetry Collector, Amazon Managed
Service for Prometheus and the CloudWatch agent all read it. FHR's components publish theirs the
same way, so an operator sees FHR beside the servers and the GPUs with the tools already in use.

The format is small enough to write here: FHR adds no dependency for it.

* A counter only goes up (it restarts from zero when the process does) and its name ends in
  ``_total``. A gauge is a value that can go either way. A histogram counts observations in
  buckets (``_bucket{le="..."}``, cumulative) with ``_sum`` and ``_count``.
* Names use base units (seconds, bytes) and carry FHR's prefix, ``fhr_``.
* Label values are escaped; nothing else needs to be.

``Registry`` holds the families a component publishes; ``render`` writes the page.
"""

from __future__ import annotations

import math
import threading
from collections.abc import Iterable

CONTENT_TYPE = "text/plain; version=0.0.4; charset=utf-8"
# Seconds. The low end resolves a cached first token, the high end a queue behind a busy server.
LATENCY_BUCKETS = (0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 0.75, 1.0, 1.5, 2.5, 5.0, 10.0, 30.0, 60.0)


def _escape(value: str) -> str:
    return value.replace("\\", "\\\\").replace("\n", "\\n").replace('"', '\\"')


def _labels(labels: dict) -> str:
    if not labels:
        return ""
    return "{" + ",".join(f'{k}="{_escape(str(v))}"' for k, v in labels.items()) + "}"


def _number(value: float) -> str:
    if isinstance(value, float) and math.isinf(value):
        return "+Inf" if value > 0 else "-Inf"
    if isinstance(value, float) and value == int(value) and abs(value) < 1e15:
        return str(int(value))
    return repr(value) if isinstance(value, float) else str(value)


class Family:
    """One metric: its name, kind and help text, and a value for each set of label values."""

    def __init__(self, name: str, kind: str, help_text: str, label_names: tuple = ()) -> None:
        if kind not in ("counter", "gauge", "histogram"):
            raise ValueError("kind must be counter, gauge or histogram")
        if kind == "counter" and not name.endswith("_total"):
            raise ValueError("a counter's name ends in _total")
        self.name, self.kind, self.help, self.label_names = name, kind, help_text, tuple(label_names)
        self.values: dict[tuple, float] = {}

    def _key(self, labels: Iterable) -> tuple:
        key = tuple(str(v) for v in labels)
        if len(key) != len(self.label_names):
            raise ValueError(f"{self.name} takes {len(self.label_names)} label values")
        return key

    def inc(self, labels: Iterable = (), by: float = 1) -> None:
        key = self._key(labels)
        self.values[key] = self.values.get(key, 0) + by

    def set(self, value: float, labels: Iterable = ()) -> None:
        self.values[self._key(labels)] = value

    def lines(self) -> list[str]:
        out = [f"# HELP {self.name} {self.help}", f"# TYPE {self.name} {self.kind}"]
        for key in sorted(self.values):
            out.append(f"{self.name}{_labels(dict(zip(self.label_names, key)))} {_number(self.values[key])}")
        return out


class Histogram(Family):
    """Observations counted in buckets, per set of label values."""

    def __init__(self, name: str, help_text: str, label_names: tuple = (), buckets: tuple = LATENCY_BUCKETS) -> None:
        super().__init__(name, "histogram", help_text, label_names)
        self.buckets = tuple(sorted(buckets))
        self.series: dict[tuple, list] = {}          # label values -> [count per bucket..., count beyond, sum]

    def observe(self, value: float, labels: Iterable = ()) -> None:
        row = self.series.setdefault(self._key(labels), [0] * (len(self.buckets) + 1) + [0.0])
        for i, edge in enumerate(self.buckets):
            if value <= edge:
                row[i] += 1
                break
        else:
            row[len(self.buckets)] += 1
        row[-1] += value

    def lines(self) -> list[str]:
        out = [f"# HELP {self.name} {self.help}", f"# TYPE {self.name} histogram"]
        for key in sorted(self.series):
            row, base, running = self.series[key], dict(zip(self.label_names, key)), 0
            for i, edge in enumerate(self.buckets):
                running += row[i]
                out.append(f"{self.name}_bucket{_labels({**base, 'le': _number(float(edge)) if edge != int(edge) else str(int(edge))})} {running}")
            running += row[len(self.buckets)]
            out.append(f"{self.name}_bucket{_labels({**base, 'le': '+Inf'})} {running}")
            out.append(f"{self.name}_sum{_labels(base)} {_number(float(row[-1]))}")
            out.append(f"{self.name}_count{_labels(base)} {running}")
        return out


class Registry:
    """The families one component publishes."""

    def __init__(self) -> None:
        self._families: dict[str, Family] = {}
        self.lock = threading.Lock()

    def counter(self, name: str, help_text: str, label_names: tuple = ()) -> Family:
        return self._add(Family(name, "counter", help_text, label_names))

    def gauge(self, name: str, help_text: str, label_names: tuple = ()) -> Family:
        return self._add(Family(name, "gauge", help_text, label_names))

    def histogram(self, name: str, help_text: str, label_names: tuple = (), buckets: tuple = LATENCY_BUCKETS) -> Histogram:
        return self._add(Histogram(name, help_text, label_names, buckets))

    def _add(self, family):
        if family.name in self._families:
            raise ValueError(f"{family.name} is already registered")
        self._families[family.name] = family
        return family

    def render(self) -> str:
        with self.lock:
            lines = [line for name in sorted(self._families) for line in self._families[name].lines()]
        return "\n".join(lines) + "\n"
