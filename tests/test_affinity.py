"""Where an application's shared opening ends, and the route key that follows from it (fhr3.affinity)."""

from __future__ import annotations

import hashlib
import random

from fhr3.affinity import RouteHints, _Seen
from fhr3.configurator.recommend import Budget, recommend
from fhr3.ids import DeploymentSpec
from fhr3.sim.engine import SimConfig, simulate
from fhr3.sim.matrix import build_matrix, run_matrix
from fhr3.sim.trace import Request


def marks(*units: str) -> list:
    """Marks as the simulator and the adapter make them: mark d names the first d + 1 units."""
    out, h = [], hashlib.sha256()
    for u in units:
        h.update(u.encode() + b"|")
        out.append(h.copy().digest())
    return out


TEMPLATE = [f"instruction-{i}" for i in range(40)]


def test_an_applications_instructions_are_passed_over_and_its_documents_are_not():
    hints = RouteHints()
    rng = random.Random(3)
    for i in range(3000):
        if i % 3 == 0:                                                       # another application, a third of the traffic
            hints.key("t", marks("other-app", f"job-{i}"))
        else:
            doc = f"doc-{rng.randrange(60)}"
            hints.key("t", marks(*TEMPLATE, doc, f"{doc}-part-2", f"question-{i}"))
    a = marks(*TEMPLATE, "doc-7", "doc-7-part-2", "question-a")
    b = marks(*TEMPLATE, "doc-7", "doc-7-part-2", "question-b")
    c = marks(*TEMPLATE, "doc-8", "doc-8-part-2", "question-a")
    assert hints.depth("t", a) == len(TEMPLATE)                              # the first unit after the instructions
    assert hints.key("t", a) == hints.key("t", b) != hints.key("t", c)       # one document, one key
    assert hints.key("t", marks(*TEMPLATE[:10])) == marks(*TEMPLATE[:10])[-1]   # a short request: all of itself


def test_what_few_requests_share_is_routed_on_whole():
    """A source file a few developers work in carries little of the traffic: all of its requests
    meet, whoever sends them and however far they have typed."""
    hints = RouteHints()
    for i in range(2000):                                                    # the deployment's other traffic
        hints.key("t", marks(f"elsewhere-{i % 400}", f"x-{i}"))
    file_ = [f"line-{i}" for i in range(50)]
    keys = {hints.key("t", marks(*file_, *[f"dev-{dev}-typed-{j}" for j in range(turn)]))
            for dev in range(4) for turn in range(1, 12)}
    assert keys == {marks(*file_)[0]}


def test_a_document_that_opens_too_much_of_the_traffic_stops_deciding_the_server():
    """Then it is on every server anyway, and what follows it spreads the load."""
    hints = RouteHints()
    for i in range(3000):
        doc = "handbook" if i % 10 else f"other-{i}"                         # nine in ten requests are about one document
        hints.key("t", marks(*TEMPLATE, doc, f"question-{i}"))
    a = hints.key("t", marks(*TEMPLATE, "handbook", "question-a"))
    b = hints.key("t", marks(*TEMPLATE, "handbook", "question-b"))
    c1 = hints.key("t", marks(*TEMPLATE, "rare-doc", "question-a"))
    c2 = hints.key("t", marks(*TEMPLATE, "rare-doc", "question-b"))
    assert a != b and c1 == c2


def test_nothing_is_judged_before_it_has_been_seen_and_the_table_is_bounded():
    hints = RouteHints(max_openings=4)
    first = [hints.depth("t-1", marks("app", "shared", f"session-{i}")) for i in range(40)]
    assert set(first) == {0}                                                 # too few requests to call "app" common
    for i in range(200):
        hints.key("t-1", marks("app", "shared", f"session-{i}"))
    assert hints.depth("t-1", marks("app", "shared", "session-x")) == 2      # now it is, and so is what follows it
    assert hints.depth("t-2", marks("app", "shared", "session-x")) == 0      # another tenant is counted apart
    for app in range(10):
        hints.key("t-1", marks(f"app-{app}", "x"))
    assert len(hints) == 2                                                   # opened once: no place taken (see the test below)
    for app in range(10):
        hints.key("t-1", marks(f"app-{app}", "y"))
    assert len(hints) == 4 and hints.key("t-1", []) is None                  # opened twice: a place, and the table is bounded


def test_requests_that_open_with_text_of_their_own_do_not_push_the_applications_out():
    """Only a few thousand first units are remembered. Requests that begin with unique text (a timestamp
    first) would each take a place and push real applications out of the table, which would then have to
    be learned again. A first unit takes a place only when a second request opens with it."""
    hints = RouteHints(max_openings=8)
    for i in range(3000):
        hints.key("t", marks(*TEMPLATE, f"doc-{i % 60}", f"question-{i}"))
    learned = hints.depth("t", marks(*TEMPLATE, "doc-1", "question-x"))
    assert learned == len(TEMPLATE)
    for i in range(1000):
        assert hints.depth("t", marks(f"2026-12-07T10:00:{i}", "job", f"payload-{i}")) == 0     # routed on its own first unit
    assert len(hints) == 1
    assert hints.depth("t", marks(*TEMPLATE, "doc-1", "question-y")) == learned                  # nothing was forgotten


def test_an_application_that_starts_late_is_not_kept_on_one_server_for_long():
    """Judged against one long count of requests alone, an application that arrives after 30,000 other
    requests, at a tenth of the fleet's rate, would keep one key (its instructions) for a long time: a
    whole application on one server. The share of a beginning is therefore also judged over a short
    window."""
    hints = RouteHints()
    for i in range(30_000):
        hints.key("t", marks(f"elsewhere-{i % 400}", f"x-{i}"))
    on_one_key = 0
    for i in range(20_000):
        if i % 10:
            hints.key("t", marks(f"elsewhere-{i % 400}", f"y-{i}"))
        elif hints.depth("t", marks(*TEMPLATE, f"doc-{i % 70}", f"question-{i}")) == 0:
            on_one_key += 1
    assert 50 <= on_one_key < 150                                            # not before it has been seen, and not for long
    assert hints.depth("t", marks(*TEMPLATE, "doc-3", "question-z")) == len(TEMPLATE)


def test_an_opening_longer_than_every_unit_looked_at_still_gives_requests_keys_of_their_own():
    """The search goes as far as the last mark, which stands for the whole text. Stopped one position short of it,
    every request of an application with a shared opening of more than 131,000 characters (512 units) would get
    the same key."""
    from fhr3.affinity import MAX_DEPTH
    hints = RouteHints()
    opening = [f"unit-{i}" for i in range(MAX_DEPTH)]
    def request(i: int) -> list:
        m = marks(*opening)
        return m + [hashlib.sha256(f"whole text of request {i}".encode()).digest()]     # as RouteKeyer appends it
    for i in range(700):                                                     # a request adds one unit to what is known of an opening
        hints.key("t", request(i))
    assert hints.depth("t", request(1000)) == MAX_DEPTH
    assert hints.key("t", request(1001)) != hints.key("t", request(1002))


def test_the_share_a_beginning_may_open_can_follow_the_number_of_servers():
    """A key that carries 5% of the requests is a fifth of one server's fair share with 4 servers and four fifths
    with 16. Told the number of servers, the rule keeps it a fifth."""
    from fhr3.affinity import share_for_pods
    assert share_for_pods(4) == 0.05 and share_for_pods(16) == 0.0125 and share_for_pods(0) == 0.2
    few, many = RouteHints(share_for_pods(4)), RouteHints(share_for_pods(16))
    for i in range(6000):
        doc = f"doc-{i % 30}"                                                # each document opens 3.3% of the requests
        for hints in (few, many):
            hints.key("t", marks(*TEMPLATE, doc, f"question-{i}"))
    probe = marks(*TEMPLATE, "doc-7", "question-x")
    assert few.depth("t", probe) == len(TEMPLATE)                            # 4 servers: a document is routed on
    assert many.depth("t", probe) == len(TEMPLATE) + 1                       # 16 servers: it is too much for one; the question decides


def test_an_application_with_few_requests_but_much_new_text_is_not_kept_on_one_server():
    """Reports to summarise: 3% of the requests, each a long text nobody has sent before, under
    instructions of ordinary length. By the number of its requests the instructions are a fine
    thing to route on, and one server gets every report: it then has far more than its share
    of the text to process while the requests look even."""
    hints, rng = RouteHints(), random.Random(7)
    chat = ["chat-instructions-%d" % i for i in range(12)]
    report = ["report-instructions-%d" % i for i in range(6)]
    batch = ["batch-instructions-%d" % i for i in range(6)]
    depths = {"report": [], "batch": [], "chat": []}
    for n in range(6000):
        u = rng.random()
        if u < 0.03:                                    # a report: 60 units of new text
            depths["report"].append(hints.depth("t", marks(*report, *[f"report-{n}-{i}" for i in range(60)])))
        elif u < 0.06:                                  # a batch job: the same share of requests, one unit of new text each
            depths["batch"].append(hints.depth("t", marks(*batch, f"item-{n}")))
        else:                                           # conversations of the application that is most of the traffic
            c = rng.randrange(n // 3 + 1)
            depths["chat"].append(hints.depth("t", marks(*chat, f"conversation-{c}", *[f"turn-{c}-{i}" for i in range(rng.randrange(4))])))
    assert set(depths["report"][-100:]) == {len(report)}        # each report by its own text: spread
    assert set(depths["batch"][-100:]) == {0}                   # the batch jobs stay together on their instructions
    assert set(depths["chat"][-100:]) == {len(chat)}            # a conversation by its first message


def test_how_much_of_a_request_is_new_is_remembered_in_bounded_memory():
    seen = _Seen(bits=1 << 16, per_age=1000)
    doc = marks(*[f"doc-{i}" for i in range(50)])
    assert seen.known(doc) == 0 and seen.known(doc) == 50                   # all new, then all seen
    assert seen.known(doc[:20] + marks(*[f"other-{i}" for i in range(30)])) == 20
    assert seen.known([]) == 0
    for i in range(2100):                                                   # two ages later the document is forgotten
        seen.known(marks(f"filler-{i}"))
    assert seen.known(doc) == 0
    ints = _Seen(bits=1 << 16)                                              # the simulator's marks are not digests
    assert ints.known(list(range(100))) == 0 and ints.known(list(range(150))) == 100 and ints.known(list(range(150))) == 150


def test_a_beginning_near_the_limit_does_not_flicker():
    hints = RouteHints(max_share=0.5)
    depths = []
    for i in range(4000):                                                    # "a" opens about half of the requests
        depths.append(hints.depth("t", marks("a", f"s-{i}") if i % 2 else marks(f"b-{i % 7}", f"s-{i}")))
    mine = depths[2001::2]                                                   # the "a" requests of the second half
    assert sum(1 for x, y in zip(mine, mine[1:]) if x != y) <= 2


# ---- in the simulator and the recommendation ------------------------------------------------------------
def _trace() -> list:
    """Three applications with long instructions; each session opens a document, a file or a conversation."""
    rng, reqs, t = random.Random(11), [], 0.0
    apps = {"docs": 60, "code": 90, "chat": 30}                              # chunks of instructions
    for n in range(900):
        app = rng.choices(list(apps), weights=[2, 5, 3])[0]
        item = f"{app}-item-{min(int(rng.paretovariate(1.1)), 40)}" if app != "chat" else f"chat-{n}"
        units = [f"{app}-sys-{i}" for i in range(apps[app])] + [f"{item}-{j}" for j in range(20)]
        for turn in range(1, rng.randint(1, 4) + 1):
            t += rng.expovariate(2.0)
            units = units + [f"{app}-{n}-turn-{turn}-{j}" for j in range(3)]
            reqs.append(Request(ts=t, chain=marks(*units), tenant="t", session=f"s{n}", turn=turn))
    return sorted(reqs, key=lambda r: r.ts)


def test_hinted_routing_reuses_like_prefix_routing_without_sending_an_application_to_one_replica():
    reqs = _trace()
    rows = {}
    for routing in ("roundrobin", "prefix", "hinted"):
        cfg = SimConfig(gpu_chunks=3000, host_chunks=12000, tokens_per_chunk=16, replicas=4, routing=routing, name=routing)
        (rows[routing],) = run_matrix(reqs, [cfg])
    rr, prefix, hinted = rows["roundrobin"], rows["prefix"], rows["hinted"]
    assert prefix["busiest_request_share"] > 0.45                            # one application is half the traffic
    assert hinted["busiest_request_share"] < 0.36 and rr["busiest_request_share"] < 0.27
    assert hinted["cached_share"] > rr["cached_share"] + 0.05                # more reuse than spreading at random
    assert hinted["cached_share"] > prefix["cached_share"] - 0.05            # and nearly what prefix routing reuses
    assert simulate(reqs, SimConfig(gpu_chunks=3000, host_chunks=12000, replicas=1, routing="hinted")).requests == len(reqs)


def test_the_recommendation_refuses_routing_that_overloads_one_replica():
    reqs = _trace()
    spec = DeploymentSpec(name="group", model_id="m", block_size=16, bytes_per_token=1000, gpu_cache_tokens=3000 * 16,
                          host_bytes=12000 * 16 * 1000, replicas=4, routing="random")
    rows = run_matrix(reqs, build_matrix(spec, "fleet", True, False), spec)
    rec = recommend(spec, rows, Budget())
    assert rec.row["config"]["routing"] == "hinted"
    refused = dict(rec.rejected)
    assert any(name.startswith("routing prefix") and "of the work" in why for name, why in refused.items())
    # with no limit on load, prefix routing may be recommended
    assert recommend(spec, rows, Budget(max_load_factor=10.0)).row["config"]["routing"] in ("prefix", "hinted", "cacheaware")
