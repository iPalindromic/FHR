"""The Prometheus text format FHR's components publish their counters in (fhr3.metrics)."""

from __future__ import annotations

import pytest

from fhr3.metrics import CONTENT_TYPE, Registry


def test_a_page_has_help_type_and_one_line_per_series_sorted():
    r = Registry()
    hits = r.counter("fhr_test_hits_total", "Hits, by application.", ("app",))
    hits.inc(("b",))
    hits.inc(("a",), 3)
    hits.inc(("b",))
    r.gauge("fhr_test_open", "Things open now.").set(2.5)
    assert r.render() == ('# HELP fhr_test_hits_total Hits, by application.\n# TYPE fhr_test_hits_total counter\n'
                          'fhr_test_hits_total{app="a"} 3\nfhr_test_hits_total{app="b"} 2\n'
                          '# HELP fhr_test_open Things open now.\n# TYPE fhr_test_open gauge\nfhr_test_open 2.5\n')
    assert CONTENT_TYPE == "text/plain; version=0.0.4; charset=utf-8"


def test_label_values_are_escaped_and_names_follow_the_conventions():
    r = Registry()
    r.counter("fhr_test_total", "x", ("app",)).inc(('quo"te\\ back\nline',))
    assert 'fhr_test_total{app="quo\\"te\\\\ back\\nline"} 1' in r.render()
    with pytest.raises(ValueError):
        r.counter("fhr_test_hits", "a counter's name ends in _total")
    with pytest.raises(ValueError):
        r.counter("fhr_test_total", "registered twice")
    with pytest.raises(ValueError):
        r.counter("fhr_other_total", "x", ("app",)).inc(("a", "b"))


def test_a_histogram_counts_cumulatively_with_a_sum_and_a_count():
    r = Registry()
    h = r.histogram("fhr_test_seconds", "A duration.", ("app",), buckets=(0.1, 0.5, 1))
    for value in (0.05, 0.1, 0.3, 0.9, 7.0):
        h.observe(value, ("a",))
    lines = [x for x in r.render().splitlines() if not x.startswith("#")]
    assert lines == ['fhr_test_seconds_bucket{app="a",le="0.1"} 2', 'fhr_test_seconds_bucket{app="a",le="0.5"} 3',
                     'fhr_test_seconds_bucket{app="a",le="1"} 4', 'fhr_test_seconds_bucket{app="a",le="+Inf"} 5',
                     'fhr_test_seconds_sum{app="a"} 8.35', 'fhr_test_seconds_count{app="a"} 5']
