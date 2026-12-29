"""FHR 3.2: the adapter picks the node for a request; the node's own router picks the server (fhr3.adapter.nodes)."""

from __future__ import annotations

import collections

import pytest
from aiohttp import web
from aiohttp.test_utils import TestClient, TestServer, unused_port

from fhr3.adapter.config import AdapterConfig
from fhr3.adapter.nodes import NodeChooser
from fhr3.adapter.proxy import ADAPTER_KEY, create_app

CHAT = "/v1/chat/completions"
BODY = {"model": "m", "messages": [{"role": "user", "content": "hello"}]}


def nodes(names, **settings) -> NodeChooser:
    return NodeChooser([{"name": n, "url": f"http://{n}:8000/"} for n in names], **settings)


def test_a_key_always_goes_to_the_same_node_in_every_copy_of_the_adapter_and_keys_spread_over_the_nodes():
    one, other = nodes(["node-a", "node-b", "node-c", "node-d"]), nodes(["node-d", "node-c", "node-b", "node-a"])
    picked = collections.Counter()
    for k in range(4000):
        key = f"conversation-{k}"
        first = one.choose(key)
        assert one.choose(key) is first                              # again and again the same node
        assert other.choose(key).name == first.name                  # and in a copy that lists the nodes in another order
        picked[first.name] += 1
    assert sorted(picked) == ["node-a", "node-b", "node-c", "node-d"]
    assert min(picked.values()) > 0.2 * 4000 and max(picked.values()) < 0.3 * 4000       # an even share each, give or take
    assert one.nodes[0].url == "http://node-a:8000"                  # no trailing slash


def test_when_a_node_is_taken_away_only_its_keys_move():
    four, three = nodes(["a", "b", "c", "d"]), nodes(["a", "b", "c"])
    moved = 0
    for k in range(2000):
        before, after = four.choose(f"k{k}").name, three.choose(f"k{k}").name
        if before != "d":
            assert after == before
        moved += before != after
    assert 0.2 * 2000 < moved < 0.3 * 2000                           # about a quarter: the keys of node d


def test_a_request_without_a_key_goes_to_the_node_with_the_least_in_work():
    c = nodes(["a", "b"])
    a, b = c.nodes
    c.begin(a), c.begin(a), c.begin(b)
    assert c.choose(None) is b
    c.end(a), c.end(a)
    assert c.choose(None) is a and c.keyless == 2
    assert c.counters()["node_in_work"] == {"a": 0, "b": 1} and c.counters()["node_requests"] == {"a": 2, "b": 1}


def test_a_node_that_cannot_be_reached_is_left_out_for_a_while_and_its_keys_go_to_the_next_node():
    now = [0.0]
    c = nodes(["a", "b", "c"], retry_down_s=10.0, clock=lambda: now[0])
    key = next(f"k{i}" for i in range(100) if c.order(f"k{i}")[0].name == "a")
    second = c.order(key)[1]
    c.failed(c.nodes[0])
    assert c.choose(key) is second and c.moved == 1
    assert c.counters()["nodes_left_out"] == ["a"] and c.counters()["node_unreachable"]["a"] == 1
    now[0] = 10.5                                                    # the time is up: the key's own node is tried again
    assert c.choose(key).name == "a" and c.counters()["nodes_left_out"] == []
    assert c.choose(key, skip=[c.nodes[0]]) is second                # a request that has just failed there skips it itself


def test_spilling_is_off_by_default_and_when_on_sends_a_request_past_a_much_busier_node():
    plain, spilling = nodes(["a", "b"]), nodes(["a", "b"], spill_in_work=3)
    key = next(f"k{i}" for i in range(100) if plain.order(f"k{i}")[0].name == "a")
    for c in (plain, spilling):
        for _ in range(3):
            c.begin(c.nodes[0])                                      # node a has three requests in work, node b none
    assert plain.choose(key).name == "a" and plain.spilled == 0
    assert spilling.choose(key).name == "b" and spilling.spilled == 1
    spilling.end(spilling.nodes[0])
    assert spilling.choose(key).name == "a"                          # two more than the least busy: stays


def test_the_settings_take_a_list_of_nodes_and_say_what_is_wrong_with_a_bad_one():
    config = AdapterConfig.from_dict({"engine": "dynamo", "dynamo_affinity_key": "none",
                                      "upstreams": [{"name": "a", "url": "http://a:8000"}, {"name": "b", "url": "http://b:8000"}]})
    assert config.upstream_url == "http://a:8000" and len(config.upstreams) == 2 and config.node_key == "route"
    for bad, message in (({"upstreams": [{"name": "a", "url": "http://a"}, {"name": "a", "url": "http://b"}]}, "name each node once"),
                         ({"upstreams": [{"name": "a", "url": "ftp://a"}]}, "upstreams must be a list"),
                         ({"upstreams": [{"name": "a", "url": "http://a"}], "node_key": "worker"}, "node_key"),
                         ({"upstreams": [{"name": "a", "url": "http://a"}], "explicit_open": True}, "explicit_open"),
                         ({"upstreams": [{"name": "a", "url": "http://a"}], "node_spill_in_work": -1}, "node_spill_in_work")):
        with pytest.raises(ValueError, match=message):
            AdapterConfig.from_dict({"engine": "vllm", "upstream_url": "http://x", **bad})


class Frontend:
    """One node's router: records what reaches it."""

    def __init__(self, name: str) -> None:
        self.name, self.seen, self.url = name, [], ""

    async def handle(self, request: web.Request) -> web.Response:
        self.seen.append((request.headers.get("x-session-id"), request.headers.get("x-dynamo-session-id")))
        return web.json_response({"node": self.name, "choices": [{"finish_reason": "stop"}]})


@pytest.fixture
async def two_nodes():
    servers, fronts = [], []
    for name in ("node-a", "node-b"):
        front = Frontend(name)
        app = web.Application()
        app.router.add_route("*", "/{tail:.*}", front.handle)
        server = TestServer(app)
        await server.start_server()
        front.url = str(server.make_url("")).rstrip("/")
        servers.append(server)
        fronts.append(front)
    clients: list[TestClient] = []

    async def start(**settings):
        ups = settings.pop("upstreams", [{"name": f.name, "url": f.url} for f in fronts])
        config = AdapterConfig.from_dict({"engine": "dynamo", "dynamo_affinity_key": "none", "derive_sessions": False,
                                          "app_label": "off", "sweep_interval_s": 3600.0, "upstreams": ups, **settings})
        server = TestServer(create_app(config))
        await server.start_server()
        client = TestClient(server)
        await client.start_server()
        clients.append(client)
        return client, server.app[ADAPTER_KEY]

    yield start, fronts
    for client in clients:
        await client.close()
    for server in servers:
        await server.close()


async def test_every_request_of_a_conversation_reaches_the_same_node_and_no_worker_is_named_to_dynamo(two_nodes):
    start, fronts = two_nodes
    client, adapter = await start()
    where = {}
    for turn in range(3):
        for conv in range(12):
            async with client.post(CHAT, json=BODY, headers={"x-session-id": f"conv-{conv}"}) as response:
                assert response.status == 200
                node = (await response.json())["node"]
            assert where.setdefault(conv, node) == node              # the node of its first request, every time
    assert {n for n in where.values()} == {"node-a", "node-b"}       # twelve conversations use both nodes
    assert all(name is None for front in fronts for _, name in front.seen)       # dynamo_affinity_key "none": no session named
    snap = adapter.snapshot()
    assert snap["nodes"] == 2 and sum(snap["node_requests"].values()) == 36 and snap["node_moved"] == 0
    assert snap["node_in_work"] == {"node-a": 0, "node-b": 0}


async def test_a_node_that_is_down_is_passed_over_and_the_request_is_answered_by_the_next_node(two_nodes):
    start, fronts = two_nodes
    dead = f"http://127.0.0.1:{unused_port()}"
    client, adapter = await start(upstreams=[{"name": "node-gone", "url": dead}])
    async with client.post(CHAT, json=BODY, headers={"x-session-id": "c1"}) as response:
        assert response.status == 502                                # the only node cannot be reached
    assert adapter.snapshot()["node_unreachable"] == {"node-gone": 1}
    # Two nodes, one of them gone: every conversation is answered, by the node that is there.
    client, adapter = await start(upstreams=[{"name": "node-gone", "url": dead}, {"name": "node-b", "url": fronts[1].url}])
    for conv in range(8):
        async with client.post(CHAT, json=BODY, headers={"x-session-id": f"conv-{conv}"}) as response:
            assert response.status == 200 and (await response.json())["node"] == "node-b"
    snap = adapter.snapshot()
    assert snap["node_requests"]["node-b"] == 8 and snap["node_unreachable"]["node-gone"] >= 1
    assert snap["nodes_left_out"] == ["node-gone"]



def test_a_node_with_more_servers_is_given_more_of_the_keys_and_the_choice_is_still_the_same_everywhere():
    ups = [{"name": "big", "url": "http://big:8000", "weight": 4}] + [{"name": f"small-{i}", "url": f"http://s{i}:8000"} for i in range(4)]
    one, other = NodeChooser(ups), NodeChooser(list(reversed(ups)))
    picked = collections.Counter()
    for k in range(8000):
        first = one.choose(f"conversation-{k}")
        assert other.choose(f"conversation-{k}").name == first.name
        picked[first.name] += 1
    assert 0.45 * 8000 < picked["big"] < 0.55 * 8000                 # four of the eight servers: about half the keys
    assert all(0.09 * 8000 < picked[f"small-{i}"] < 0.16 * 8000 for i in range(4))
    two = NodeChooser([{"name": "big", "url": "http://big:8000", "weight": 4}, {"name": "small", "url": "http://small:8000"}])
    big, small = two.nodes
    for _ in range(3):
        two.begin(big)
    two.begin(small)
    assert two.choose(None) is big                                   # 3 in work on 4 servers is less busy than 1 on 1
    with pytest.raises(ValueError, match="upstreams must be a list"):
        AdapterConfig.from_dict({"engine": "vllm", "upstreams": [{"name": "a", "url": "http://a", "weight": 0}]})


async def test_applications_that_name_nothing_keep_a_conversation_on_one_node_by_the_route_key(two_nodes):
    """Applications that name nothing, in front of Dynamo: no key named to Dynamo's router, sessions derived, no
    route header. The requests carry no session ID and a later turn's text is not the earlier turn plus the answer the
    server gave (a replayed trace), so the derived session differs from turn to turn. The node must still be the same:
    it is picked by the route key, which is made from how the request's text begins past the application's opening."""
    start, fronts = two_nodes
    client, adapter = await start(derive_sessions=True, route_header="")
    opening = "You are a helpful assistant of the travel desk. "     # shorter than one block of the route key: the first block differs by case
    where, both = {}, set()
    for turn in range(3):
        for conv in range(16):
            text = opening + f"Case {conv:04d}-{conv * 7919 % 1000:03d}. " + " ".join(f"detail{conv}x{i}" for i in range(120 + 60 * turn))
            async with client.post("/v1/completions", json={"model": "m", "prompt": text}) as response:
                assert response.status == 200
                node = (await response.json())["node"]
            assert where.setdefault(conv, node) == node              # every turn where the first turn went
            both.add(node)
    assert both == {"node-a", "node-b"}
    snap = adapter.snapshot()
    assert snap["route_keys"] > 0 and snap["node_keyless"] == 0 and sum(snap["node_requests"].values()) == 48
    assert all(name is None for front in fronts for _, name in front.seen)       # and still no session named to Dynamo
