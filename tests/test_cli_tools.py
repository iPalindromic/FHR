"""The command line and the prefix ID tool."""

import base64
import importlib.util
import json
import os

import pytest

import fhr3
from fhr3.cli import main
from fhr3.sim.trace import Request, write_trace
from fhr3.tools.prefix_tool import block_hashes, sha256, sha256_cbor

VENDOR = os.path.join(os.path.dirname(fhr3.__file__), "_vendor", "vllm", "utils", "hashing.py")


def _upstream_hashing():
    spec = importlib.util.spec_from_file_location("upstream_hashing", VENDOR)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_hash_functions_match_vllm():
    up = _upstream_hashing()
    obj = (b"\x01" * 32, (1, 2, 3), (("cache_salt", "x"),))
    assert sha256(obj) == up.sha256(obj) and sha256_cbor(obj) == up.sha256_cbor(obj)


def test_block_chain_follows_vllm_rules():
    tokens = list(range(1000, 1000 + 64 * 3 + 10))
    plain = block_hashes(tokens, 64, "sha256_cbor")
    assert len(plain) == 3                                       # trailing tokens form no full block
    salted = block_hashes(tokens, 64, "sha256_cbor", cache_salt="A")
    assert all(x != y for x, y in zip(plain, salted))            # the salt changes the whole chain
    lora = block_hashes(tokens, 64, "sha256_cbor", lora=("adapter", "/models/adapter"))
    assert all(x != y for x, y in zip(plain, lora))


def test_keygen(capsys):
    assert main(["keygen"]) == 0
    assert len(base64.b64decode(capsys.readouterr().out.strip())) == 32


def test_replay_command_end_to_end(tmp_path, capsys):
    chunk = lambda *n: [x.encode().ljust(8, b".") for x in n]     # noqa: E731
    reqs = []
    for turn in range(3):
        for s in range(40):
            reqs.append(Request(turn * 100.0 + s, chunk("sys", *[f"s{s}t{j}" for j in range(turn + 1)], f"s{s}x{turn}")))
    trace, dep = tmp_path / "t.jsonl", tmp_path / "d.json"
    write_trace(str(trace), reqs)
    dep.write_text(json.dumps({"name": "demo", "model_id": "m", "block_size": 16, "bytes_per_token": 1000,
                               "gpu_cache_tokens": 8 * 16, "host_bytes": 40 * 16 * 1000}))
    assert main(["replay", str(trace), "--deployment", str(dep), "--scope", "replica", "--exact-done", "--json"]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["requests"] == 120 and out["matrix"][0]["name"] == "current"
    assert out["recommendation"]["action"] in {"stop", "keep", "configure", "storage", "signals"}
    assert out["ceiling"][0]["memory_multiple"] == 1
    # without --max-host-bytes the host tier stays at today's size
    assert any(why == "host tier above the memory budget" for _n, why in out["recommendation"]["rejected"])
    assert main(["replay", str(trace), "--deployment", str(dep), "--scope", "replica"]) == 0
    assert "Recommendation:" in capsys.readouterr().out


def test_ceiling_and_convert_commands(tmp_path, capsys):
    src, dst = tmp_path / "m.jsonl", tmp_path / "out.jsonl"
    src.write_text('{"timestamp": 0, "hash_ids": [0, 1]}\n{"timestamp": 9000, "hash_ids": [0, 1, 2]}\n')
    assert main(["convert-mooncake", str(src), str(dst)]) == 0
    assert "2 requests" in capsys.readouterr().out
    assert main(["ceiling", str(dst), "--capacity", "8"]) == 0
    assert json.loads(capsys.readouterr().out)[0]["capacity_chunks"] == 8
    with pytest.raises(SystemExit, match="name the pod"):
        main(["ceiling", str(dst), "--capacity", "8", "--per-pod"])
    # A trace that says which pod served each request: the bound for each pod with the requests it was sent.
    rows = [json.loads(line) for line in dst.read_text().splitlines()]
    routed = tmp_path / "routed.jsonl"
    routed.write_text("".join(json.dumps(dict(r, pod=pod)) + "\n" for r, pod in zip(rows + rows, ("a", "b", "b", "a"))))
    assert main(["ceiling", str(routed), "--capacity", "8", "--per-pod"]) == 0
    out = json.loads(capsys.readouterr().out)
    assert [p["pod"] for p in out["pods"]] == ["a", "b"] and out["requests"] == 4 and out["requests_without_a_pod"] == 0
    # pod a got the short request and then the long one that begins with it; pod b the other way round
    assert [p["hit_chunks"] for p in out["pods"]] == [2, 2] and out["computed_chunks"] == out["prompt_chunks"] - 4


def test_merge_captures_orders_by_time(tmp_path, capsys):
    from fhr3.sim.trace import read_trace

    a, b, out = tmp_path / "a.jsonl", tmp_path / "b.jsonl", tmp_path / "fleet.jsonl"
    write_trace(str(a), [Request(1.0, [b"a" * 8]), Request(5.0, [b"c" * 8])])
    write_trace(str(b), [Request(3.0, [b"b" * 8])])
    assert main(["merge-captures", str(a), str(b), "--out", str(out)]) == 0
    assert [r.ts for r in read_trace(str(out))] == [1.0, 3.0, 5.0]


def test_mean_ttft_from_histograms():
    from fhr3.configurator.verify import mean_ttft, parse_prometheus

    before = parse_prometheus("vllm:time_to_first_token_seconds_sum 10\nvllm:time_to_first_token_seconds_count 20\n")
    after = parse_prometheus("vllm:time_to_first_token_seconds_sum 40\nvllm:time_to_first_token_seconds_count 80\n")
    assert mean_ttft("vllm", before, after) == 0.5 and mean_ttft("vllm", after, after) is None


def _free_port() -> int:
    import socket
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def test_the_analyzer_process_stops_on_sigterm_and_saves_its_snapshot(tmp_path):
    # Kubernetes stops a pod with SIGTERM. The process must come down by itself (not be killed
    # after the grace period) and leave its snapshot behind.
    import signal
    import subprocess
    import sys
    import time
    import urllib.request

    port = _free_port()
    snapshot = tmp_path / "snapshot.json"
    config = tmp_path / "analyzer.json"
    config.write_text(json.dumps({
        "host": "127.0.0.1", "port": port, "snapshot_path": str(snapshot),
        "deployments": [{"name": "demo", "model_id": "m", "block_size": 16}]}))
    proc = subprocess.Popen([sys.executable, "-m", "fhr3.cli", "analyzer", "--config", str(config)],
                            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        deadline = time.monotonic() + 10.0
        while True:
            try:
                assert urllib.request.urlopen(f"http://127.0.0.1:{port}/healthz", timeout=1).status == 200
                break
            except OSError:
                assert proc.poll() is None and time.monotonic() < deadline, "the analyzer did not come up"
                time.sleep(0.05)
        proc.send_signal(signal.SIGTERM)
        assert proc.wait(timeout=10) == 0
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait()
    assert "demo" in json.loads(snapshot.read_text())


def _script(name):
    path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "scripts", name)
    spec = importlib.util.spec_from_file_location(name[:-3], path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_live_manifest_for_a_fleet_puts_its_replicas_under_one_deployment(tmp_path):
    """--fleet: several engines, one deployment name, so the analyzer adds the replicas up."""
    out = str(tmp_path)
    assert _script("make_phase0_live.py").main(
        ["--out", out, "--namespace", "ns-x", "--fleet", "rr:roundrobin:2", "--fleet", "px:affinity:3"]) == 0
    rr = json.load(open(os.path.join(out, "deployment-rr.json")))
    px = json.load(open(os.path.join(out, "deployment-px.json")))
    assert (rr["name"], rr["replicas"], rr["routing"]) == ("p0-rr", 2, "roundrobin")
    assert (px["name"], px["replicas"], px["routing"]) == ("p0-px", 3, "affinity")
    analyzer = json.load(open(os.path.join(out, "analyzer.json")))
    assert [d["name"] for d in analyzer["deployments"]] == ["p0-rr", "p0-px"]
    manifest = open(os.path.join(out, "phase0-live.yaml")).read()
    for pod in ("p0-rr-0", "p0-rr-1", "p0-px-0", "p0-px-1", "p0-px-2"):
        assert f"  name: {pod}\n" in manifest
    assert "  name: p0-rr-2\n" not in manifest
    # every replica's collector reads the fleet's one description, and names itself by its pod
    assert manifest.count("/etc/fhr3/deployment-rr.json") == 2 and manifest.count("/etc/fhr3/deployment-px.json") == 3
    assert "deployment-rr-0.json" not in manifest
    assert manifest.count("fieldPath: metadata.name") == 5
    assert manifest.count("--host=0.0.0.0") == 5                      # the driver in one pod reaches the others
    apply = open(os.path.join(out, "apply.sh")).read()
    assert "deployment-rr.json" in apply and "deployment-px.json" in apply and "deployment-rr-0.json" not in apply


def test_live_manifest_rejects_a_fleet_of_one(tmp_path):
    import pytest
    with pytest.raises(SystemExit):
        _script("make_phase0_live.py").main(["--out", str(tmp_path), "--fleet", "solo:roundrobin:1"])
    with pytest.raises(SystemExit):
        _script("make_phase0_live.py").main(["--out", str(tmp_path), "--fleet", "odd:random:2"])


def test_live_manifest_for_an_sglang_storage_worker(tmp_path):
    """:storage puts SGLang's file backend behind the host tier, with its own size limit, on the shared volume."""
    out = str(tmp_path)
    assert _script("make_phase0_live.py").main(
        ["--out", out, "--namespace", "ns-x", "--sglang-worker", "l3:write_through:storage",
         "--sglang-storage-chunks", "1000", "--kv-fsx", "fs-1,fs-1.example,mnt", "--kv-subpath", "sub"]) == 0
    dep = json.load(open(os.path.join(out, "deployment-l3.json")))
    assert dep["engine"] == "sglang" and dep["storage_bytes"] == 1000 * 16 * 57344
    manifest = open(os.path.join(out, "phase0-live.yaml")).read()
    assert "--hicache-storage-backend=file" in manifest
    assert '--hicache-storage-backend-extra-config={"file_storage_path":"/mnt/fhr3-kv/l3","max_size":917504000}' in manifest
    assert "--hicache-storage-key-scheme" not in manifest                 # not an option of v0.5.23
    assert "mountPath: /mnt/fhr3-kv, subPath: sub" in manifest
    assert "kind: PersistentVolumeClaim" in manifest and "claimName: fhr3-kv" in manifest
    import pytest
    with pytest.raises(SystemExit):                                       # storage sits behind a host tier
        _script("make_phase0_live.py").main(["--out", out, "--sglang-worker", "x::storage", "--kv-fsx", "a,b,c"])
    with pytest.raises(SystemExit):                                       # and needs the volume
        _script("make_phase0_live.py").main(["--out", out, "--sglang-worker", "x:write_through:storage"])


def test_live_manifest_for_a_data_parallel_worker(tmp_path):
    """--dp-worker: one vLLM server with several engine cores; the collector listens to every rank."""
    out = str(tmp_path)
    assert _script("make_phase0_live.py").main(["--out", out, "--dp-worker", "dp:2"]) == 0
    dep = json.load(open(os.path.join(out, "deployment-dp.json")))
    assert (dep["name"], dep["replicas"], dep["data_parallel"]) == ("p0-dp", 1, 2)
    manifest = open(os.path.join(out, "phase0-live.yaml")).read()
    assert "--data-parallel-size=2" in manifest and "nvidia.com/gpu: 2," in manifest
    assert '{ name: FHR3_RANKS, value: "2" }' in manifest
    # rank 1's event port is 5558, so the replay sockets must start well clear of it
    assert '"replay_endpoint": "tcp://127.0.0.1:5657"' in manifest and 'FHR3_REPLAY_PORT, value: "5657"' in manifest
    import pytest
    with pytest.raises(SystemExit):
        _script("make_phase0_live.py").main(["--out", out, "--dp-worker", "dp:1"])


def test_event_dropper_passes_batches_on_and_drops_them_while_told_to(tmp_path):
    """scripts/event_dropper.py: the staging tool that makes a hole in a real engine's event stream."""
    import socket
    import subprocess
    import sys
    import time

    import zmq

    def free_port():
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            return s.getsockname()[1]

    listen, collector = free_port(), free_port()
    drop, stats = tmp_path / "drop", tmp_path / "stats.json"
    script = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "scripts", "event_dropper.py")
    ctx = zmq.Context()
    sub = ctx.socket(zmq.SUB)                      # stands in for the collector, which binds
    sub.setsockopt_string(zmq.SUBSCRIBE, "")
    sub.bind(f"tcp://127.0.0.1:{collector}")
    proc = subprocess.Popen([sys.executable, script, "--listen-port", str(listen), "--collector-port", str(collector),
                             "--drop-file", str(drop), "--stats", str(stats)], stdout=subprocess.PIPE)
    pub = ctx.socket(zmq.PUB)                      # stands in for the engine, which connects
    pub.connect(f"tcp://127.0.0.1:{listen}")
    seq = 0

    def pump(seconds):
        """Publish a numbered batch every 10 ms; return the numbers that came out the other side."""
        nonlocal seq
        got, end = [], time.time() + seconds
        while time.time() < end:
            pub.send_multipart([b"", seq.to_bytes(8, "big"), b"payload"])
            seq += 1
            while sub.poll(10):
                got.append(int.from_bytes(sub.recv_multipart()[1], "big"))
        return got

    try:
        first = []
        for _ in range(50):                        # until both connections are up
            first = pump(0.1)
            if first:
                break
        assert first, "nothing passed through"
        before = pump(0.3)
        assert before == list(range(before[0], before[0] + len(before)))          # in order, none missing
        drop.write_text("not a time")              # an unreadable file drops nothing
        assert pump(0.2)
        drop.write_text(str(time.time() + 1.0))    # a one-second hole, from now
        pump(0.2)                                  # what was already on its way
        during, hole_from = pump(0.5), seq
        assert during == []
        pump(0.6)                                  # the hole ends by itself
        after = pump(0.3)
        assert after and after == list(range(after[0], after[0] + len(after))) and after[0] >= hole_from
    finally:
        proc.terminate()
        out, _ = proc.communicate(timeout=10)
        pub.close(0); sub.close(0); ctx.term()
    final = json.loads(out)
    assert final["dropped"] > 0 and final["forwarded"] > 0 and final["holes"] == 1
    assert json.load(open(stats))["dropped"] == final["dropped"]


def test_live_manifest_for_a_gap_worker(tmp_path):
    """--gap-worker: the dropper takes the engine's port and the collector moves behind it."""
    import io
    import tarfile
    out = str(tmp_path)
    assert _script("make_phase0_live.py").main(["--out", out, "--gap-worker", "gap"]) == 0
    manifest = open(os.path.join(out, "phase0-live.yaml")).read()
    assert "/opt/fhr3/scripts/event_dropper.py" in manifest and '"--drop-file", "/work/drop"' in manifest
    assert '{ name: FHR3_EVENTS_PORT, value: "5559" }' in manifest and 'FHR3_EVENTS_PORT, value: "5557"' not in manifest
    assert '"endpoint": "tcp://127.0.0.1:5557"' in manifest                 # the engine is not told anything new
    assert '{ name: FHR3_REPLAY_PORT, value: "5657" }' in manifest            # the replay socket is reached directly
    assert '"replay_endpoint": "tcp://127.0.0.1:5657", "buffer_steps": 600}' in manifest
    names = tarfile.open(fileobj=io.BytesIO(open(os.path.join(out, "fhr3-src.tgz"), "rb").read())).getnames()
    assert "scripts/event_dropper.py" in names and "scripts/live_driver.py" in names


def test_multi_application_trace_has_the_shapes_it_says(tmp_path):
    """scripts/make_app_trace.py: shared templates, one-off jobs, and a prompt with a varying first line."""
    gen, driver = _script("make_app_trace.py"), _script("live_driver.py")
    reqs = gen.build(600.0, seed=3, mark=frozenset({"agent"}))
    assert reqs == gen.build(600.0, seed=3, mark=frozenset({"agent"}))             # the seed decides everything
    assert [r["ts"] for r in reqs] == sorted(r["ts"] for r in reqs)
    by_app: dict = {}
    for r in reqs:
        by_app.setdefault(r["app"], {}).setdefault(r["session"], []).append(r)
        assert len(r["chain"]) == len(r["content"]) <= gen.MAX_CHUNKS
    assert set(by_app) == set(gen.APPS)

    # A later turn's prompt starts with the whole earlier prompt.
    for sessions in by_app.values():
        for turns in sessions.values():
            for earlier, later in zip(turns, turns[1:]):
                assert later["chain"][:len(earlier["chain"])] == earlier["chain"] and later["turn"] == earlier["turn"] + 1

    # support-chat: every session begins with the same 40 chunks, prefix IDs included.
    firsts = [turns[0] for turns in by_app["support-chat"].values()]
    assert len({tuple(r["chain"][:40]) for r in firsts}) == 1 and len({r["chain"][40] for r in firsts}) == len(firsts)
    # ticket-triage: one request per session.
    assert all(len(turns) == 1 for turns in by_app["ticket-triage"].values())
    # hr-assistant: the same 50 chunks of text in every session, under prefix IDs that are never the same twice.
    firsts = [turns[0] for turns in by_app["hr-assistant"].values()]
    assert len({tuple(r["content"][1:51]) for r in firsts}) == 1
    assert len({r["chain"][1] for r in firsts}) == len(firsts) and len({r["content"][0] for r in firsts}) == len(firsts)
    a, b = firsts[0], firsts[1]
    ta, tb = driver.request_tokens(a, 16), driver.request_tokens(b, 16)
    assert ta[16:51 * 16] == tb[16:51 * 16] and ta[:16] != tb[:16]                  # same policy tokens, another first line
    assert driver.request_tokens({"chain": a["chain"]}, 16) != ta                   # without content IDs the chain decides

    # Endings: only the applications named, and only on a session's real last turn.
    done = [r for r in reqs if r["signal"].get("done")]
    assert done and {r["app"] for r in done} == {"agent"}
    for r in done:
        assert r is by_app["agent"][r["session"]][-1]
    assert not any(r["signal"].get("done") for r in gen.build(600.0, seed=3, mark=frozenset()))

    # --fix-shape: the same traffic, with the HR prompt's varying line moved behind the policy.
    fixed = gen.build(600.0, seed=3, mark=frozenset({"agent"}), fix_shape=True)
    assert [(r["ts"], r["session"], len(r["chain"])) for r in fixed] == [(r["ts"], r["session"], len(r["chain"])) for r in reqs]
    for was, now in zip(reqs, fixed):
        if was["app"] == "hr-assistant":
            assert sorted(now["content"]) == sorted(was["content"]) and now["content"][:50] == was["content"][1:51]
        else:
            assert now == was
    hr_first = [r for r in fixed if r["app"] == "hr-assistant" and r["turn"] == 1]
    assert len({tuple(r["chain"][:50]) for r in hr_first}) == 1                    # now one shared prefix

    out = tmp_path / "apps.jsonl"
    assert gen.main(["--out", str(out), "--seconds", "120"]) == 0
    assert all(json.loads(line)["ts"] < 120 for line in open(out))
    import pytest
    with pytest.raises(SystemExit):
        gen.main(["--out", str(out), "--mark", "nobody"])


def test_the_simulator_reads_a_trace_with_content_and_app_fields(tmp_path):
    """The extra fields are for the driver; `fhr3 replay` must take the same file."""
    from fhr3.sim.trace import read_trace
    gen = _script("make_app_trace.py")
    out = tmp_path / "apps.jsonl"
    gen.main(["--out", str(out), "--seconds", "60", "--mark", "agent"])
    reqs = list(read_trace(str(out)))
    raw = [json.loads(line) for line in open(out)]
    assert len(reqs) == len(raw) and [r.session for r in reqs] == [d["session"] for d in raw]
    assert [c.hex() for c in reqs[0].chain] == raw[0]["chain"]


def test_live_manifest_registers_the_applications_of_a_trace(tmp_path):
    """--apps-trace: each application's template is registered under its name with the ID a collector reports."""
    import base64

    from fhr3.ids import DeploymentSpec
    from fhr3.tools.prefix_tool import prefix_ids

    gen, driver = _script("make_app_trace.py"), _script("live_driver.py")
    trace = tmp_path / "apps.jsonl"
    gen.main(["--out", str(trace), "--seconds", "300"])
    out = str(tmp_path / "run")
    assert _script("make_phase0_live.py").main(
        ["--out", out, "--worker", "lru:0", "--adapter-worker", "fhr:learned", "--apps-trace", str(trace), "--shape",
         "--tail-slack", "0", "--tenant", "t-1=salt-1", "--tenant", "t-2=salt-2"]) == 0
    analyzer = json.load(open(os.path.join(out, "analyzer.json")))
    keys = json.load(open(os.path.join(out, "keys.json")))
    assert set(analyzer["apps"]) == {"p0-lru", "p0-fhr"}
    apps = analyzer["apps"]["p0-fhr"]
    # hr-assistant begins with a line of its own every time: there is no shared template to name it by
    assert set(apps) == {"support-chat", "ticket-triage", "agent"}
    assert apps["support-chat"]["tenant"] == "t-1" and apps["agent"]["tenant"] == "t-2"
    # the root is the keyed ID of the template's last chunk, as fhr3 prefix-id computes it from the tokens
    first = next(r for r in map(json.loads, open(trace)) if r["app"] == "agent")
    depth = gen.APPS["agent"][2]
    spec = DeploymentSpec.from_dict(json.load(open(os.path.join(out, "deployment-fhr.json"))))
    key = base64.b64decode(keys["tenants"]["t-2"]["current"]["key"])
    want = prefix_ids(driver.request_tokens(first, 16)[:depth * 16], spec, key, "salt-2")[depth - 1].hex()
    assert apps["agent"]["root"] == want
    manifest = open(os.path.join(out, "phase0-live.yaml")).read()
    assert manifest.count('{ name: FHR3_SHAPE, value: "1" }') == 2 and '{ name: FHR3_TAIL_SLACK, value: "0" }' in manifest

    # with the prompt fixed, hr-assistant has a template and a name
    fixed = tmp_path / "fixed.jsonl"
    gen.main(["--out", str(fixed), "--seconds", "300", "--fix-shape"])
    out2 = str(tmp_path / "run2")
    _script("make_phase0_live.py").main(["--out", out2, "--worker", "lru:0", "--apps-trace", str(fixed),
                                         "--tenant", "t-1=salt-1", "--tenant", "t-2=salt-2"])
    assert "hr-assistant" in json.load(open(os.path.join(out2, "analyzer.json")))["apps"]["p0-lru"]


def test_live_manifest_for_an_sglang_worker_whose_adapter_learns_expiries(tmp_path):
    out = str(tmp_path)
    assert _script("make_phase0_live.py").main(
        ["--out", out, "--namespace", "ns-x", "--sglang-worker", "a:write_through:fhr",
         "--sglang-worker", "b:write_through:fhrlearned"]) == 0
    plain = json.load(open(os.path.join(out, "adapter-a.json")))
    learned = json.load(open(os.path.join(out, "adapter-b.json")))
    assert "analyzer_url" not in plain
    assert learned["analyzer_url"] == "http://fhr3-analyzer.ns-x.svc:8080" and learned["deployment"] == "p0-b"
    assert open(os.path.join(out, "phase0-live.yaml")).read().count("--enable-session-radix-cache") == 2


def test_live_manifest_sizes_shared_memory_for_the_cpu_tier(tmp_path):
    """vLLM keeps the CPU tier in /dev/shm, once per engine core. Two cores in a 4 GiB
    /dev/shm with a 3.7 GB tier each do not start."""
    out = str(tmp_path)
    assert _script("make_phase0_live.py").main(["--out", out, "--worker", "one:0", "--dp-worker", "two:2"]) == 0
    docs = open(os.path.join(out, "phase0-live.yaml")).read().split("\n---\n")
    one = next(d for d in docs if "name: p0-one\n" in d)
    two = next(d for d in docs if "name: p0-two\n" in d)
    assert "emptyDir: { medium: Memory, sizeLimit: 5Gi }" in one          # 3.42 GiB, rounded up, plus 1
    assert "emptyDir: { medium: Memory, sizeLimit: 8Gi }" in two          # twice 3.42 GiB, rounded up, plus 1
    out2 = str(tmp_path / "big")
    _script("make_phase0_live.py").main(["--out", out2, "--worker", "big:0", "--host-chunks", "16000"])
    assert "sizeLimit: 15Gi" in open(os.path.join(out2, "phase0-live.yaml")).read()


def test_live_manifest_for_sglang_replicas_sharing_one_store(tmp_path):
    """Workers that name a group are one fleet; with :storage they share a folder and split its limit."""
    out = str(tmp_path)
    assert _script("make_phase0_live.py").main(
        ["--out", out, "--sglang-worker", "s1:write_through:storage:shared", "--sglang-worker", "s2:write_through:storage:shared",
         "--sglang-worker", "n1:write_through::plain", "--sglang-worker", "n2:write_through::plain",
         "--sglang-storage-chunks", "32000", "--kv-fsx", "fs-1,fs-1.example,mnt", "--kv-subpath", "sub"]) == 0
    s1 = json.load(open(os.path.join(out, "deployment-s1.json")))
    n1 = json.load(open(os.path.join(out, "deployment-n1.json")))
    assert (s1["replicas"], s1["routing"], s1["storage_shared"], s1["storage_bytes"]) == (2, "roundrobin", True, 32000 * 16 * 57344)
    assert (n1["replicas"], n1["routing"], n1.get("storage_bytes", 0)) == (2, "roundrobin", 0)
    manifest = open(os.path.join(out, "phase0-live.yaml")).read()
    half = 32000 * 16 * 57344 // 2
    assert manifest.count(f'"file_storage_path":"/mnt/fhr3-kv/shared","max_size":{half}') == 2      # one folder, half each
    assert manifest.count("--host=0.0.0.0") == 4                                                    # a driver reaches both
    # a worker with no group is as before
    solo = str(tmp_path / "solo")
    _script("make_phase0_live.py").main(["--out", solo, "--sglang-worker", "x:write_through"])
    assert "--host=127.0.0.1" in open(os.path.join(solo, "phase0-live.yaml")).read()


def test_live_apps_run_against_a_server_and_say_what_each_application_knows(tmp_path):
    """scripts/live_apps.py end to end against a stand-in server that streams as vLLM does."""
    import threading
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

    seen, lock = [], threading.Lock()

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            with lock:
                seen.append((self.path, body))
            if self.path in ("/close_session", "/v1/completions"):
                payload = b"{}"
                self.send_response(200); self.send_header("Content-Length", str(len(payload))); self.end_headers()
                self.wfile.write(payload)
                return
            words = sum(len(m["content"].split()) for m in body["messages"])
            if not body.get("stream"):
                payload = json.dumps({"choices": [{"message": {"content": "ok"}, "finish_reason": "length"}]}).encode()
                self.send_response(200); self.send_header("Content-Length", str(len(payload))); self.end_headers()
                self.wfile.write(payload)
                return
            self.send_response(200); self.send_header("Content-Type", "text/event-stream"); self.end_headers()
            for chunk in ({"choices": [{"delta": {"role": "assistant"}}]},
                          {"choices": [{"delta": {"content": "An answer"}}]},
                          {"choices": [{"delta": {"content": " in two parts."}}]},
                          {"choices": [], "usage": {"prompt_tokens": words, "completion_tokens": 5,
                                                    "prompt_tokens_details": {"cached_tokens": words // 2}}}):
                self.wfile.write(b"data: " + json.dumps(chunk).encode() + b"\n\n")
            self.wfile.write(b"data: [DONE]\n\n")

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    apps = _script("live_apps.py")
    url = f"http://127.0.0.1:{server.server_address[1]}"
    try:
        out = tmp_path / "on.jsonl"
        code = apps.main(["--engine", "vllm", "--url", url, "--model", "m", "--fhr", "on", "--salt", "t-1=s1", "--salt", "t-2=s2",
                          "--seconds", "3.0", "--load", "40", "--pace", "0.005", "--out", str(out)])
        rows = [json.loads(line) for line in open(out)]
        assert code == 0 and rows and not any("error" in r for r in rows)
        real = [r for r in rows if not r.get("ping")]
        assert {r["app"] for r in real} == set(apps.APPS)
        assert all(r["ttft_s"] is not None and r["latency_s"] >= r["ttft_s"] and r["cached_tokens"] <= r["prompt_tokens"] for r in real)
        bodies = [b for path, b in seen if path == "/v1/chat/completions"]
        signal = lambda b: (b.get("kv_transfer_params") or {}).get("fhr")                      # noqa: E731
        first = lambda b: b["messages"][0]["content"]                                          # noqa: E731
        triage = [b for b in bodies if first(b) == apps.SYSTEM["ticket-triage"]]
        assert triage and all(signal(b)["ephemeral"] is True and b["cache_salt"] == "s1" for b in triage)
        hr = [b for b in bodies if "Contoso" in first(b)]
        assert hr and all(signal(b) is None and first(b).startswith("Today is ") and b["cache_salt"] == "s2" for b in hr)
        chat = [b for b in bodies if first(b) == apps.SYSTEM["support-chat"] and b.get("stream")]
        assert chat and all(signal(b)["done"] is False and signal(b)["expires_s"] == 900 for b in chat)
        agent = [b for b in bodies if first(b) == apps.SYSTEM["agent"]]
        assert agent and any(signal(b).get("expected_return_s") in apps.TOOLS.values() for b in agent)
        assert any(signal(b)["done"] is True for b in agent)                                   # its last call says so
        pings = [b for path, b in seen if path == "/v1/completions"]                           # the user closed the window
        assert pings and all(signal(b)["done"] is True and b["max_tokens"] == 1 and b["cache_salt"] == "s1" for b in pings)
        assert all(b["prompt"] == "." and "messages" not in b for b in pings)                  # one token: not the conversation
        assert all(b["kv_transfer_params"]["max_load_tokens"] == 0 and b["kv_transfer_params"]["max_offload_tokens"] == 0 for b in pings)
        assert not [b for b in bodies if not b.get("stream")]                                  # nothing but real turns on the chat path
        assert {signal(b)["session"] for b in pings} <= {signal(b)["session"] for b in chat}
        assert sum(1 for r in rows if r.get("ping")) == len(pings)
        # an answer goes back into the session's next request
        assert any(m["role"] == "assistant" and m["content"] == "An answer in two parts." for b in bodies for m in b["messages"])

        seen.clear()
        off = tmp_path / "off.jsonl"
        apps.main(["--engine", "vllm", "--url", url, "--model", "m", "--fhr", "off", "--seconds", "1.0", "--load", "30", "--out", str(off)])
        assert seen and all("kv_transfer_params" not in b and "session_id" not in b for _, b in seen)   # as they run today
        assert not any(json.loads(line).get("ping") for line in open(off))

        seen.clear()
        apps.main(["--engine", "sglang", "--url", url, "--model", "m", "--fhr", "on", "--seconds", "3.0", "--load", "40",
                   "--pace", "0.005", "--out", str(tmp_path / "sgl.jsonl")])
        assert all("kv_transfer_params" not in b for _, b in seen)
        assert any(b.get("session_id") for path, b in seen if path == "/v1/chat/completions")
        closed = [b["session_id"] for path, b in seen if path == "/close_session"]
        assert any(c.startswith("agent-") for c in closed) and any(c.startswith("support-chat-") for c in closed)
    finally:
        server.shutdown()


def test_live_enterprise_sends_seven_unchanged_applications_to_one_address(tmp_path):
    """scripts/live_enterprise.py end to end against a stand-in server. By default the applications
    send nothing FHR defines: no session ID, no word that a session is over."""
    import threading
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

    seen, lock = [], threading.Lock()

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            with lock:
                seen.append((self.path, body, {k.lower(): v for k, v in self.headers.items()}))
            chat = self.path == "/v1/chat/completions"
            text = "".join(m["content"] for m in body["messages"]) if chat else body["prompt"]
            words = len(text.split())
            self.send_response(200); self.send_header("Content-Type", "text/event-stream"); self.end_headers()
            piece = {"delta": {"content": "An answer."}} if chat else {"text": "    return order"}
            for chunk in ({"choices": [piece]},
                          {"choices": [], "usage": {"prompt_tokens": words, "completion_tokens": 3,
                                                    "prompt_tokens_details": {"cached_tokens": words // 2}}}):
                self.wfile.write(b"data: " + json.dumps(chunk).encode() + b"\n\n")
            self.wfile.write(b"data: [DONE]\n\n")

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    ent = _script("live_enterprise.py")
    url = f"http://127.0.0.1:{server.server_address[1]}"
    try:
        out = tmp_path / "plain.jsonl"
        code = ent.main(["--url", url, "--model", "m", "--seconds", "3.0", "--load", "25", "--pace", "0.003",
                         "--salt", "t-1=s1", "--salt", "t-2=s2", "--out", str(out)])
        rows = [json.loads(line) for line in open(out)]
        assert code == 0 and rows and not any("error" in r for r in rows) and not any(r.get("mark") for r in rows)
        assert {r["app"] for r in rows} == set(ent.APPS)
        assert all(r["ttft_s"] is not None and r["cached_tokens"] <= r["prompt_tokens"] for r in rows)
        # nothing FHR defines comes from the applications; the gateway's two tags and the tenant's salt do
        assert not any("x-session-id" in h or "x-fhr-done" in h for _, _, h in seen)
        assert not any("session_id" in b or "kv_transfer_params" in b for _, b, _ in seen)
        assert all(h["x-fhr-app"] in ent.APPS and h["x-fhr-tenant"] == ent.TENANT[h["x-fhr-app"]] for _, _, h in seen)
        assert all(b["cache_salt"] == {"t-1": "s1", "t-2": "s2"}[h["x-fhr-tenant"]] for _, b, h in seen)
        by_app = {}
        for path, b, h in seen:
            by_app.setdefault(h["x-fhr-app"], []).append((path, b))
        assert all(path == "/v1/completions" and b["prompt"].startswith("# services/") for path, b in by_app["code-assist"])
        assert all(path == "/v1/chat/completions" for app, reqs in by_app.items() if app != "code-assist" for path, _ in reqs)
        # each kind of application has the shape it is meant to have
        doc = by_app["doc-qa"][0][1]["messages"]
        assert doc[0]["role"] == "system" and "Document:" in doc[0]["content"] and len(doc[0]["content"]) > 8000
        rag = by_app["kb-rag"][0][1]["messages"][1]["content"]
        assert rag.count("Passage ") == 4 and "Question:" in rag
        assert any(len(b["messages"]) >= 4 and b["messages"][-1]["content"].startswith("Observation from ") for _, b in by_app["ops-agent"])
        assert all(len(b["messages"]) == 2 for _, b in by_app["ticket-triage"] + by_app["report-summary"])
        assert any(len(b["messages"]) > 3 for _, b in by_app["assistant-chat"])              # a conversation that went on
        assert any(m["role"] == "assistant" and m["content"] == "An answer." for _, b in by_app["assistant-chat"] for m in b["messages"])
        # a developer's requests in one file each extend the one before, unless the cursor jumped
        typed = [r for r in rows if r["app"] == "code-assist"]
        assert max(r["turn"] for r in typed) >= 3

        # adapted applications: a session ID on every request, and word of endings
        seen.clear()
        out = tmp_path / "adapted.jsonl"
        assert ent.main(["--url", url, "--model", "m", "--seconds", "3.0", "--load", "25", "--pace", "0.003",
                         "--cooperate", "ends", "--out", str(out)]) == 0
        rows = [json.loads(line) for line in open(out)]
        assert not any("error" in r for r in rows)
        assert all(h.get("x-session-id") for _, _, h in seen) and "cache_salt" not in seen[0][1]
        done = [(p, b, h) for p, b, h in seen if h.get("x-fhr-done") == "true"]
        assert {h["x-fhr-app"] for _, _, h in done} >= {"ticket-triage", "report-summary", "ops-agent"}
        marks = [(p, b) for p, b, h in done if b.get("max_tokens") == 1]
        assert marks and all(p == "/v1/completions" and b["prompt"] == "." for p, b in marks)   # the user closed the window
        assert sum(1 for r in rows if r.get("mark")) == len(marks)
        # --as-text: the same applications, every chat request sent as a text prompt in the model's chat
        # format, for routing that reads text prompts only (KV-aware routing)
        seen.clear()
        out = tmp_path / "text.jsonl"
        assert ent.main(["--url", url, "--model", "m", "--seconds", "3.0", "--load", "25", "--pace", "0.003", "--as-text", "--out", str(out)]) == 0
        rows = [json.loads(line) for line in open(out)]
        assert rows and not any("error" in r for r in rows) and {r["app"] for r in rows} == set(ent.APPS)
        assert all(path == "/v1/completions" and "messages" not in b for path, b, _ in seen)
        chats = [b["prompt"] for _, b, h in seen if h["x-fhr-app"] != "code-assist"]
        assert chats and all(c.startswith("<|im_start|>system\n") and c.endswith("<|im_end|>\n<|im_start|>assistant\n") for c in chats)
        assert any("<|im_end|>\n<|im_start|>assistant\n    return order<|im_end|>\n<|im_start|>user\n" in c for c in chats)   # the stand-in's answer went back in
        assert ent.chatml([{"role": "system", "content": "S"}, {"role": "user", "content": "U"}]) == \
            "<|im_start|>system\nS<|im_end|>\n<|im_start|>user\nU<|im_end|>\n<|im_start|>assistant\n"
        # the same seed plans the same sessions
        assert ent.arrivals(7, 600.0, 1.0, list(ent.RATES)) == ent.arrivals(7, 600.0, 1.0, list(ent.RATES))
        assert ent.document(3) == ent.document(3) and ent.document(3) != ent.document(4)
    finally:
        server.shutdown()


def test_group_manifest_can_cap_the_memory_of_its_namespace(tmp_path, capsys):
    """scripts/make_group_live.py --memory-cap-gib: the namespace gets a limit for containers that state none and a
    cap on all limits together, both before the first pod, and the containers are sized to fit under the cap."""
    import re
    group = _script("make_group_live.py")
    out = str(tmp_path / "capped")
    assert group.main(["--out", out, "--namespace", "ns9", "--entry", "adapter", "--router", "session", "--keep-answers",
                       "--policy", "fhr", "--memory-cap-gib", "156"]) == 0
    assert "the containers' limits add up to 152 GiB" in capsys.readouterr().out
    m = open(os.path.join(out, "group-live.yaml")).read()
    assert m.index("kind: LimitRange") < m.index("kind: ResourceQuota") < m.index("kind: Pod")       # in force before any pod
    # each object is a document of its own: a quota that runs into the pod after it is not created
    docs = [d for d in m.split("\n---\n") if d.strip().strip("-").strip()]
    assert all(len(re.findall(r"^kind: ", d, re.M)) == 1 for d in docs)
    assert [re.search(r"^kind: (\w+)", d, re.M).group(1) for d in docs][:3] == ["LimitRange", "ResourceQuota", "Pod"]
    assert "limits.memory: 156Gi" in m and "default: { memory: 2Gi }" in m and "max: { memory: 33Gi }" in m
    assert m.count("limits: { nvidia.com/gpu: 1, memory: 33Gi, ephemeral-storage: 40Gi }") == 4       # the four servers
    assert not re.search(r"memory: (8|16|42)Gi", m)                                                   # nothing keeps a generous limit
    # every container states a limit, or is the unpack step that the LimitRange gives one
    pods = [d for d in m.split("\n---\n") if "\nkind: Pod\n" in "\n" + d]
    assert len(pods) == 8 and all("limits:" in d.split("\n  containers:\n", 1)[1] for d in pods)
    # a group that cannot fit is refused when it is generated, not when the cluster refuses its pods
    with pytest.raises(SystemExit, match="add up to"):
        group.main(["--out", out, "--namespace", "ns9", "--servers", "5", "--memory-cap-gib", "156"])
    # without the option nothing changes
    plain = str(tmp_path / "plain")
    assert group.main(["--out", plain, "--namespace", "ns9"]) == 0
    p = open(os.path.join(plain, "group-live.yaml")).read()
    assert "LimitRange" not in p and "ResourceQuota" not in p and "memory: 42Gi" in p


def test_group_manifest_can_put_fhrs_cache_rule_under_a_router_that_routes_by_itself(tmp_path):
    """scripts/make_group_live.py --no-route-key: FHR used with a routing strategy, not in place of it. The router is on
    its own prefix-aware rule, FHR's adapter gives it no key and only names conversations, and FHR's cache rule is in the servers."""
    group = _script("make_group_live.py")
    out = str(tmp_path / "with")
    assert group.main(["--out", out, "--namespace", "ns7", "--entry", "adapter", "--router", "prefixaware", "--prefix-min-match", "4096",
                       "--keep-answers", "--policy", "fhr", "--no-route-key"]) == 0
    cfg = json.load(open(os.path.join(out, "adapter-group.json")))
    assert cfg["route_header"] == "" and cfg["upstream_url"] == "http://fhr3-router.ns7.svc:8000" and "derive_sessions" not in cfg
    m = open(os.path.join(out, "group-live.yaml")).read()
    assert "--routing-logic=prefixaware" in m and "--prefix-min-match-length=4096" in m and "--session-key" not in m
    assert m.count("ReturnAwarePolicy") == 4 and m.count('"offload_prompt_only": false') == 4 and "name: fhr3-adapter" in m
    from fhr3.adapter.config import AdapterConfig
    assert AdapterConfig(**cfg).route_header == ""                           # the adapter accepts it
    for bad in (["--router", "session", "--entry", "adapter", "--no-route-key"], ["--router", "prefixaware", "--no-route-key"]):
        with pytest.raises(SystemExit):
            group.main(["--out", out, "--namespace", "ns7", *bad])


def test_tier_speed_times_a_storage_tier_and_leaves_nothing_behind(tmp_path, capsys):
    """fhr3 tier-speed: what `fhr3 replay --storage-fetch-ms-per-chunk` is given."""
    from fhr3.tools import tier_speed
    root = tmp_path / "tier"
    root.mkdir()
    r = tier_speed.measure(str(root), chunk_bytes=4096, chunks=20)
    assert r["chunks_timed"] == 20 and r["cold"] is False and r["write_ms_per_chunk_synced"] > 0
    assert r["fetch_ms_per_chunk"] == pytest.approx(r["lookup_ms_when_present"] + r["read_ms_per_chunk"], abs=0.002)
    assert list(root.iterdir()) == []                                          # its own files are gone
    # a tier in use: its own chunk files are sampled, none is written, none is removed
    held = root / "model_r0" / "ab" / "cd_g0"
    held.mkdir(parents=True)
    for i in range(5):
        (held / f"{i}.bin").write_bytes(b"x" * 2048)
    r = tier_speed.measure(str(root), chunk_bytes=4096, chunks=3)
    assert r["chunks_timed"] == 3 and r["cold"] is True and "write_ms_per_chunk_synced" not in r
    assert r["sampled_file_bytes"] == 2048 and len(list(held.iterdir())) == 5
    assert tier_speed.main(["--root", str(root), "--chunk-bytes", "4096", "--chunks", "3", "--gpu-compute-ms-per-chunk", "1e9", "--json"]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["tier_faster_than_gpu"] is True and out["gpu_compute_ms_per_chunk"] == 1e9
    with pytest.raises(SystemExit):
        tier_speed.main(["--root", str(root / "absent"), "--chunk-bytes", "4096"])


def test_tier_speed_measures_a_directory_of_the_nodes_own_disk_and_what_the_index_changes(tmp_path, capsys):
    """A store on the node's own disk can be timed without GPU time. `tmp_path` is such a directory.
    The report must also give the figure for FHR's tier with its index on (no lookup on the file
    system), not hide a warm page cache, and say what a pod that starts waits for: the reading of
    the store's manifest."""
    from fhr3.storemgr import INDEX_DIR_NAME, StoreIndex
    from fhr3.tools import tier_speed
    root = tmp_path / "nvme" / "fhr3-kv"
    root.mkdir(parents=True)
    r = tier_speed.measure(str(root), chunk_bytes=65536, chunks=10)            # 256-token objects are only a larger size
    assert r["chunks_timed"] == 10 and r["read_ms_per_chunk"] > 0 and r["write_ms_per_chunk_synced"] > 0
    assert r["fetch_ms_per_chunk_indexed"] == r["read_ms_per_chunk"] <= r["fetch_ms_per_chunk"]
    assert r["page_cache_drop_asked"] is hasattr(os, "posix_fadvise")          # Linux: asked; macOS: cannot be
    assert ("page cache" in r["source"]) is not r["page_cache_drop_asked"]
    assert "index_entries" not in r and list(root.iterdir()) == []             # no manifest here, and nothing left
    index = StoreIndex(root / INDEX_DIR_NAME / "dep", writer="pod-0")
    index.add([i.to_bytes(36, "big") for i in range(300)])
    index.flush()
    r = tier_speed.measure(str(root), chunk_bytes=65536, chunks=4)
    assert (r["index_entries"], r["index_segments"]) == (300, 1) and r["index_load_ms"] > 0
    assert [p.name for p in root.iterdir()] == [INDEX_DIR_NAME]                # the manifest is read, never written
    assert len(list((root / INDEX_DIR_NAME / "dep").iterdir())) == 1
    assert tier_speed.main(["--root", str(root), "--chunk-bytes", "65536", "--chunks", "4", "--gpu-compute-ms-per-chunk", "1e9"]) == 0
    text = capsys.readouterr().out
    assert "with FHR's index on" in text and "names 300 chunks in 1 segments" in text
    assert "the tier is faster; with FHR's index on it is faster" in text
    assert tier_speed.main(["--root", str(root), "--chunk-bytes", "65536", "--chunks", "4", "--gpu-compute-ms-per-chunk", "1e-9", "--json"]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["tier_faster_than_gpu"] is False and out["tier_faster_than_gpu_indexed"] is False


def test_tier_speed_asks_the_kernel_to_forget_its_files_before_it_reads_them(tmp_path, monkeypatch):
    """A file just written is read back from memory, not from the disk, and a disk of the node's own
    would look as fast as memory. Where the kernel can be asked to drop the pages (Linux) it is asked,
    for every file, after the files are synced; where it cannot or refuses, the report says the
    reads may be warm."""
    from fhr3.tools import tier_speed
    root = tmp_path / "tier"
    root.mkdir()
    asked = []
    monkeypatch.setattr(os, "posix_fadvise", lambda fd, offset, length, advice: asked.append((os.fstat(fd).st_size, offset, length, advice)),
                        raising=False)
    monkeypatch.setattr(os, "POSIX_FADV_DONTNEED", 4, raising=False)
    r = tier_speed.measure(str(root), chunk_bytes=4096, chunks=6)
    assert asked == [(4096, 0, 0, 4)] * 6                                      # each file, whole, already written
    assert r["page_cache_drop_asked"] is True and r["source"] == "files written for this test" and r["cold"] is False

    def refuses(fd, offset, length, advice):
        raise OSError("not supported on this filesystem")

    monkeypatch.setattr(os, "posix_fadvise", refuses, raising=False)
    r = tier_speed.measure(str(root), chunk_bytes=4096, chunks=6)
    assert r["page_cache_drop_asked"] is False and "may come from the page cache" in r["source"]
    monkeypatch.delattr(os, "posix_fadvise")
    assert tier_speed.measure(str(root), chunk_bytes=4096, chunks=2)["page_cache_drop_asked"] is False
    assert list(root.iterdir()) == []


def test_gpu_compute_speed_is_the_slope_of_first_token_time_on_tokens_computed(tmp_path, capsys):
    """scripts/gpu_compute_speed.py: what `fhr3 replay --gpu-compute-ms-per-chunk` is given."""
    speed = _script("gpu_compute_speed.py")
    rows = [{"ttft_s": 0.100 + 0.00025 * computed, "prompt_tokens": 1000 + computed, "cached_tokens": 1000}
            for computed in (0, 100, 400, 1600, 3200)]
    rows += [{"error": "HTTP 500"}, {"ttft_s": None, "prompt_tokens": 10, "cached_tokens": 0}]     # not answered: left out
    slope, n = speed.slope_ms_per_token(rows)
    assert n == 5 and slope == pytest.approx(0.25)                              # the 100 ms of queueing is not in it
    f = tmp_path / "results.jsonl"
    f.write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    assert speed.main([str(f), "--tokens-per-chunk", "16", "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["gpu_compute_ms_per_chunk"] == pytest.approx(4.0)
    with pytest.raises(ValueError):
        speed.slope_ms_per_token(rows[:1])


def test_group_manifest_can_put_a_shared_store_behind_the_group_that_writes_on_second_computation(tmp_path):
    """scripts/make_group_live.py --store shared --store-write second --store-budget-gib: what FHR recommends when writing
    every block is more than the shared disk can take. The servers load FHR's SecondWriteTier around vLLM's file tier and
    read the filter of blocks the group has computed, which each collector keeps on a file; FHR's store manager keeps the
    store inside its budget."""
    group = _script("make_group_live.py")
    out = str(tmp_path / "store")
    base = ["--out", out, "--namespace", "ns8", "--entry", "adapter", "--router", "prefixaware", "--prefix-min-match", "4096", "--host-gib", "4",
            "--keep-answers", "--policy", "fhr", "--no-route-key", "--memory-cap-gib", "156"]
    store = ["--store", "shared", "--kv-fsx", "fs-1,fs-1.fsx.example,abc", "--kv-subpath", "group-test"]
    assert group.main(base + store + ["--store-write", "second", "--store-budget-gib", "100"]) == 0
    m = open(os.path.join(out, "group-live.yaml")).read()
    tier = ('"secondary_tiers": [{"type": "SecondWriteTier", "module_path": "fhr3.policy.vllm_second_write_tier", "inner": '
            '{"type": "fs", "root_dir": "/mnt/fhr3-kv/store", "enable_kv_events": true, "locality": "REMOTE"}}]')
    assert m.count(tier) == 4 and m.count("ReturnAwarePolicy") == 4 and m.count('"cpu_bytes_to_use": 4294836224') == 4
    # the server reads the filter where its collector writes it, and both read the same description of the group and the same key
    assert m.count("{ name: FHR3_SEEN_FILTER_PATH, value: /work/seen_filter.json }") == 8 and m.count("FHR3_SEEN_FILTER_BITS") == 4
    assert m.count("{ name: FHR3_DEPLOYMENT_FILE, value: /etc/fhr3/deployment-group.json }") == 8
    assert m.count("{ name: FHR3_KEYS_PATH, value: /var/run/secrets/fhr3/keys.json }") == 8
    assert "filter_key" in json.load(open(os.path.join(out, "keys.json")))
    d = json.load(open(os.path.join(out, "deployment-group.json")))
    assert (d["storage_bytes"], d["storage_shared"]) == (100 * 2 ** 30, True)
    # one store manager, on the folder the servers write, with the budget; and the volume it is on
    assert m.count("name: fhr3-store-manager\n") == 1 and m.count("subPath: group-test") == 5 and "kind: PersistentVolume\n" in m
    cfg = json.load(open(os.path.join(out, "store-group.json")))
    assert (cfg["root"], cfg["max_bytes"], cfg["backend"]) == ("/mnt/fhr3-kv/store", 100 * 2 ** 30, "fs")
    from fhr3.storemgr.config import StoreConfig
    assert StoreConfig(**cfg).max_bytes == 100 * 2 ** 30                      # the store manager accepts it
    assert "store-group.json" in open(os.path.join(out, "apply.sh")).read()
    # every block written, no manager: vLLM's own file tier, no filter and no key for one
    assert group.main(base + store) == 0
    m = open(os.path.join(out, "group-live.yaml")).read()
    assert "SecondWriteTier" not in m and "SEEN_FILTER" not in m and "fhr3-store-manager" not in m and m.count('"secondary_tiers": [{"type": "fs"') == 4
    assert "filter_key" not in json.load(open(os.path.join(out, "keys.json")))
    for bad in (["--store-write", "second"], ["--store-budget-gib", "10"], store + ["--host-gib", "0", "--policy", "lru"]):
        with pytest.raises(SystemExit):
            group.main(["--out", out, "--namespace", "ns8", *bad])


def test_group_manifest_puts_several_servers_behind_one_address(tmp_path):
    """scripts/make_group_live.py: the servers as shipped behind their Service, or FHR's settings with
    its adapter in front."""
    group = _script("make_group_live.py")
    plain = str(tmp_path / "plain")
    assert group.main(["--out", plain, "--namespace", "ns1"]) == 0
    m = open(os.path.join(plain, "group-live.yaml")).read()
    assert [f"name: g-{i}\n" in m for i in range(4)] == [True] * 4 and "name: g-4\n" not in m
    assert "--num-gpu-blocks-override" not in m and "--max-model-len=8192" in m and m.count("--host=0.0.0.0") == 4
    assert '"eviction_policy": "lru"' in m and "ReturnAwarePolicy" not in m and "offload_prompt_only" not in m
    assert "selector: { app: fhr3-group-engine }\n  ports: [{ port: 8000, targetPort: 8000 }]" in m     # the entry is the servers
    assert "name: fhr3-adapter" not in m and "name: driver\n" in m and "PersistentVolume" not in m
    d = json.load(open(os.path.join(plain, "deployment-group.json")))
    assert (d["replicas"], d["routing"], d["host_bytes"], d["gpu_cache_tokens"]) == (4, "random", 17179344896, 96000)
    assert d["host_bytes"] % (16 * 57344) == 0 and not os.path.exists(os.path.join(plain, "adapter-group.json"))
    from fhr3.ids import DeploymentSpec
    spec = DeploymentSpec.from_dict(d)                                         # the collector and analyzer accept it
    assert spec.replicas == 4 and spec.host_chunks == 17179344896 // (16 * 57344)

    fhr = str(tmp_path / "fhr")
    assert group.main(["--out", fhr, "--namespace", "ns2", "--entry", "adapter", "--policy", "fhr", "--keep-answers",
                       "--store", "shared", "--kv-fsx", "fs-1,fs-1.example,mnt", "--kv-subpath", "round-2",
                       "--gpu-cache-tokens", "90000"]) == 0
    m = open(os.path.join(fhr, "group-live.yaml")).read()
    line = next(x for x in m.splitlines() if "kv_connector_extra_config" in x)
    extra = json.loads("{" + line.split("{", 1)[1].rstrip("}") + "}")
    assert extra["eviction_policy"] == "ReturnAwarePolicy" and extra["offload_prompt_only"] is False
    assert extra["secondary_tiers"] == [{"type": "fs", "root_dir": "/mnt/fhr3-kv/store", "enable_kv_events": True, "locality": "REMOTE"}]
    assert m.count("subPath: round-2") == 4 and "volumeHandle: fs-1" in m
    assert "selector: { app: fhr3-adapter }\n  ports: [{ port: 8000, targetPort: 8080 }]" in m           # the entry is the adapter
    a = json.load(open(os.path.join(fhr, "adapter-group.json")))
    assert a["upstream_url"] == "http://fhr3-engines.ns2.svc:8000" and a["upstream_new_connection_per_request"] is True
    assert a["deployment"] == "group" and "default_expires_s" not in a
    from fhr3.adapter.config import AdapterConfig
    assert AdapterConfig.from_dict(a).derive_sessions is True                 # unchanged applications are the point
    import tarfile
    names = tarfile.open(os.path.join(fhr, "fhr3-src.tgz")).getnames()
    assert "scripts/live_enterprise.py" in names and "src/fhr3/adapter/derive.py" in names

    # with a router: the servers get names it can list, and the adapter stands in front of the router
    routed = str(tmp_path / "routed")
    assert group.main(["--out", routed, "--namespace", "ns3", "--entry", "adapter", "--router", "session", "--keep-answers"]) == 0
    m = open(os.path.join(routed, "group-live.yaml")).read()
    assert "--routing-logic=session" in m and "--session-key=x-fhr-route" in m and "image: lmcache/lmstack-router:latest" in m
    assert ("--static-backends=http://g-0.fhr3-pods.ns3.svc.cluster.local:8000,http://g-1.fhr3-pods.ns3.svc.cluster.local:8000,"
            "http://g-2.fhr3-pods.ns3.svc.cluster.local:8000,http://g-3.fhr3-pods.ns3.svc.cluster.local:8000") in m
    assert m.count("subdomain: fhr3-pods") == 4 and "clusterIP: None" in m
    a = json.load(open(os.path.join(routed, "adapter-group.json")))
    assert a["upstream_url"] == "http://fhr3-router.ns3.svc:8000" and a["upstream_new_connection_per_request"] is False
    plain_routed = str(tmp_path / "plain-routed")
    assert group.main(["--out", plain_routed, "--namespace", "ns4", "--router", "roundrobin"]) == 0
    m = open(os.path.join(plain_routed, "group-live.yaml")).read()
    assert "--routing-logic=roundrobin" in m and "selector: { app: fhr3-router }\n  ports: [{ port: 8000, targetPort: 8000 }]" in m
    import pytest
    with pytest.raises(SystemExit, match="adapter"):
        group.main(["--out", routed, "--namespace", "ns5", "--router", "session"])


FRESH_SERVER = """# HELP vllm:prompt_tokens_total Number of prefill tokens processed.
process_start_time_seconds 1.7959e+09
vllm:num_requests_running{engine="0",model_name="served"} 0.0
vllm:num_requests_waiting{engine="0",model_name="served"} 0.0
vllm:kv_cache_usage_perc{engine="0",model_name="served"} 0.0
vllm:prompt_tokens_total{engine="0",model_name="served"} 0.0
vllm:prompt_tokens_cached_total{engine="0",model_name="served"} 0.0
vllm:generation_tokens_total{engine="0",model_name="served"} 0.0
vllm:kv_offload_cpu_cache_usage_perc{engine="0",model_name="served"} 0.0
http_requests_total{handler="/health",method="GET",status="2xx"} 31.0
"""


def test_the_preflight_passes_fresh_servers_and_stops_a_run_on_anything_left_over(tmp_path):
    """scripts/group_preflight.py. A run is compared with another run, so it must not start on a
    server that holds saved text or has counted requests from before, or on an adapter that has
    learned anything."""
    import http.server
    import threading
    pre = _script("group_preflight.py")
    fresh = pre.check_server(FRESH_SERVER, now=1.7959e9 + 400)
    assert fresh["clean"] and fresh["not_zero"] == [] and fresh["process_age_s"] == 400.0
    assert fresh["process_started"] == "2026-11-28T21:06:40Z"
    # counters a fresh server has not created yet are zero, and its health checks do not count
    assert fresh["requests_answered"] == 0.0 and fresh["bytes_moved_between_gpu_and_host"] == 0.0
    used = FRESH_SERVER.replace('vllm:kv_cache_usage_perc{engine="0",model_name="served"} 0.0', 'vllm:kv_cache_usage_perc{engine="0",model_name="served"} 0.31')
    used += ('vllm:request_success_total{engine="0",finished_reason="stop",model_name="served"} 2.0\n'
             'vllm:request_success_total{engine="0",finished_reason="length",model_name="served"} 5.0\n'
             'vllm:kv_offload_total_bytes_total{engine="0",model_name="served",transfer_type="GPU_to_CPU"} 917504.0\n')
    left = pre.check_server(used, now=1.7959e9 + 400)
    assert not left["clean"] and left["requests_answered"] == 7.0
    assert left["not_zero"] == ["bytes_moved_between_gpu_and_host", "gpu_memory_for_saved_text_in_use", "requests_answered"]
    # a server whose host-memory cache is LMCache (SageMaker HyperPod's managed cache): empty passes, anything held does not
    labels = '{model_name="m",role="worker",served_model_name="m",worker_id="0"}'
    lm = (f"lmcache:local_cache_usage{labels} 0.0\nlmcache:num_stored_tokens_total{labels} 0.0\n"
          f"lmcache:num_lookup_requests_total{labels} 0.0\n")
    assert pre.check_server(FRESH_SERVER + lm, now=1.7959e9 + 400)["clean"]
    held = pre.check_server(FRESH_SERVER + lm.replace("usage" + labels + " 0.0", "usage" + labels + " 3.670016e+08")
                            .replace("stored_tokens_total" + labels + " 0.0", "stored_tokens_total" + labels + " 6400.0"), now=1.7959e9 + 400)
    assert not held["clean"] and held["not_zero"] == ["lmcache_bytes_in_host_memory", "lmcache_tokens_stored"]
    assert held["lmcache_bytes_in_host_memory"] == 367001600.0
    assert pre.check_adapter({"requests": 0, "sessions_tracked": 0, "sessions_derived": 0, "route_keys": 0, "profile_age_s": 3.0})["clean"]
    assert pre.check_adapter({"requests": 4, "sessions_tracked": 2, "route_keys": 4})["not_zero"] == ["requests", "route_keys", "sessions_tracked"]

    pages = {"/metrics": FRESH_SERVER, "/fhr/metrics": json.dumps({"requests": 0, "sessions_tracked": 0, "sessions_derived": 0, "route_keys": 0})}

    class Handler(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            body = pages[self.path].encode()
            self.send_response(200)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args):
            pass

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    url = f"http://127.0.0.1:{server.server_address[1]}"
    try:
        out = str(tmp_path / "preflight.json")
        assert pre.main(["--server", url, "--server", url + "/", "--adapter", url, "--out", out]) == 0
        record = json.load(open(out))
        assert record["clean"] and len(record["servers"]) == 2 and len(record["adapters"]) == 1
        pages["/metrics"] = used                                              # a server that has served before
        assert pre.main(["--server", url, "--adapter", url, "--out", out]) == 1
        assert json.load(open(out))["clean"] is False
        pages["/metrics"], pages["/fhr/metrics"] = FRESH_SERVER, json.dumps({"requests": 9, "sessions_tracked": 3})
        assert pre.main(["--server", url, "--adapter", url, "--out", out]) == 1      # an adapter that has
        assert pre.main(["--server", "http://127.0.0.1:1", "--wait-s", "0", "--out", out]) == 2      # nobody to ask: not a pass either
        calls = []

        def flaky(url, timeout=None):                                         # a name that resolves only at the third try
            calls.append(url)
            if len(calls) < 3:
                raise OSError("Name or service not known")
            return real(url, timeout=timeout)

        real, pages["/fhr/metrics"] = pre.urllib.request.urlopen, json.dumps({"requests": 0})
        real_sleep = pre.time.sleep
        pre.urllib.request.urlopen, pre.time.sleep = flaky, lambda s: None
        try:
            assert pre.main(["--server", url, "--out", out]) == 0 and len(calls) == 3
        finally:
            pre.urllib.request.urlopen, pre.time.sleep = real, real_sleep
    finally:
        server.shutdown()


def test_the_groups_start_script_checks_before_it_sends_anything(tmp_path):
    group = _script("make_group_live.py")
    out = str(tmp_path / "g")
    assert group.main(["--out", out, "--namespace", "ns9", "--entry", "adapter", "--adapters", "2", "--router", "session"]) == 0
    start = open(os.path.join(out, "start.sh")).read()
    assert start.startswith("#!/bin/sh") and "set -e" in start                 # a failed check ends the script
    ready, check, traffic = start.index("--for=condition=Ready"), start.index("python3 /opt/fhr3/scripts/group_preflight.py"), start.index("live_enterprise.py --url")
    assert ready < check < traffic
    assert [f"--server http://g-{i}.fhr3-pods.ns9.svc.cluster.local:8000" in start for i in range(4)] == [True] * 4
    assert "-l app=fhr3-adapter" in start and "--out /work/preflight.json" in start
    import tarfile
    assert "scripts/group_preflight.py" in tarfile.open(os.path.join(out, "fhr3-src.tgz")).getnames()
    m = open(os.path.join(out, "group-live.yaml")).read()
    assert m.count("labels: { app: fhr3-adapter }") == 2 and "name: fhr3-adapter-2\n" in m


def test_a_runs_summary_records_the_evidence_of_a_clean_start(tmp_path, capsys):
    summary = _script("group_summary.py")
    rows = [{"app": "doc-qa", "session": "s1", "turn": 1, "sent": 10.0, "prompt_tokens": 2000, "cached_tokens": 0, "completion_tokens": 20, "ttft_s": 0.5, "latency_s": 1.0},
            {"app": "doc-qa", "session": "s1", "turn": 2, "sent": 20.0, "prompt_tokens": 2100, "cached_tokens": 2016, "completion_tokens": 20, "ttft_s": 0.1, "latency_s": 0.6},
            {"app": "chat", "session": "s2", "turn": 1, "sent": 12.0, "prompt_tokens": 900, "cached_tokens": 0, "completion_tokens": 20, "ttft_s": 0.3, "latency_s": 0.9}]
    with open(tmp_path / "results.jsonl", "w") as f:
        f.writelines(json.dumps(r) + "\n" for r in rows)
    assert summary.main([str(tmp_path)]) == 0
    c = json.load(open(tmp_path / "summary.json"))["clean_start"]
    assert c["before_the_run"] is None and c["servers_counted_exactly_this_run"] is None
    assert c["first_request_of_each_application"] == {"doc-qa": {"reused_tokens": 0, "prompt_tokens": 2000}, "chat": {"reused_tokens": 0, "prompt_tokens": 900}}
    assert "before the run not checked" in capsys.readouterr().out
    json.dump({"checked": "2026-11-29T08:00:00Z", "clean": True, "servers": {"http://g-0": {"clean": True}}, "adapters": {}}, open(tmp_path / "preflight.json", "w"))
    rows[2]["cached_tokens"] = 880                                             # a first request that found something in memory
    with open(tmp_path / "results.jsonl", "w") as f:
        f.writelines(json.dumps(r) + "\n" for r in rows)
    assert summary.main([str(tmp_path)]) == 0
    c = json.load(open(tmp_path / "summary.json"))["clean_start"]
    assert c["before_the_run"]["clean"] is True and c["first_request_of_each_application"]["chat"]["reused_tokens"] == 880
    assert "verified clean (1 servers, 0 adapters" in capsys.readouterr().out


def test_the_group_generator_builds_the_baselines_an_operator_would_run(tmp_path):
    """FHR is compared with cache-aware routing, not with servers taken in turn: the router's prefix-aware
    rule with its tuning and in several copies, and its KV-aware rule with LMCache inside vLLM."""
    group = _script("make_group_live.py")
    tuned = str(tmp_path / "tuned")
    assert group.main(["--out", tuned, "--namespace", "nsp", "--router", "prefixaware", "--prefix-min-match", "4096", "--routers", "2"]) == 0
    m = open(os.path.join(tuned, "group-live.yaml")).read()
    assert m.count("--routing-logic=prefixaware") == 2 and m.count("--prefix-min-match-length=4096") == 2
    assert "  name: fhr3-router\n" in m and "  name: fhr3-router-2\n" in m and m.count("labels: { app: fhr3-router }") == 2
    assert m.index("kind: ServiceAccount\nmetadata: { name: fhr3-router") < m.index("serviceAccountName: fhr3-router")   # or the pod is refused
    assert "--service-discovery=static" in m and "LMCACHE_" not in m

    kv = str(tmp_path / "kv")
    assert group.main(["--out", kv, "--namespace", "nsk", "--router", "kvaware", "--cache", "lmcache", "--lmcache-connector", "dynamic",
                       "--served-name", "org/model", "--image", "lmcache/vllm-openai:v0.5.7.post1"]) == 0
    m = open(os.path.join(kv, "group-live.yaml")).read()
    assert "--routing-logic=kvaware" in m and "--lmcache-controller-port=9000" in m and "--lmcache-controller-reply-port=9001" in m
    assert "--service-discovery=k8s" in m and "--k8s-label-selector=app=fhr3-group-engine" in m and "kind: RoleBinding" in m
    assert m.count('"kv_connector": "LMCacheConnectorV1Dynamic"') == 4 and m.count("lmcache.integration.vllm.lmcache_connector_v1") == 4
    assert m.count('{ name: LMCACHE_CONTROLLER_PULL_URL, value: "fhr3-router.nsk.svc.cluster.local:9000" }') == 4
    assert m.count('{ name: LMCACHE_TRACK_USAGE, value: "false" }') == 4 and m.count("--served-model-name=org/model") == 4
    assert "OffloadingConnector" not in m and "--model org/model " in open(os.path.join(kv, "start.sh")).read()
    plain = str(tmp_path / "kv-default")
    assert group.main(["--out", plain, "--namespace", "nsd", "--router", "loadaware", "--cache", "lmcache"]) == 0
    m = open(os.path.join(plain, "group-live.yaml")).read()
    assert "--routing-logic=loadaware" in m and m.count('"kv_connector": "LMCacheConnectorV1", "kv_role": "kv_both"}') == 4


def test_the_routers_rules_as_the_offline_comparison_has_them():
    """scripts/sim_routing_rules.py writes the router's rules from its source. The prefix-aware rule keeps an
    application on one server unless a minimum match is set, and each copy of the router has a memory of its own."""
    sim = _script("sim_routing_rules.py")
    instructions = "Instructions every request of this application opens with. " * 60          # 3,600 characters

    def send(rule, n):
        text = instructions + f"conversation {n}: " + "a question of ordinary length. " * 3
        marks = [text[:i].__hash__() for i in range(256, len(text) + 256, 256)]
        s = rule.take(f"s{n}", {"messages": []}, text, marks)
        rule.inflight[s] -= 1
        return s

    default, tuned, two = sim.PrefixAware(), sim.PrefixAware(4096), sim.PrefixAware(copies=2)
    assert len({send(default, n) for n in range(200)}) == 1                 # the whole application on one server
    assert len({send(tuned, n) for n in range(200)}) == 4                   # a match of the instructions alone does not decide
    assert max(tuned.count) <= 60
    assert len({send(two, n) for n in range(200)}) == 2                     # one server for each copy of the router
    text = instructions + "conversation 7: " + "a question of ordinary length. " * 3 + "An answer, and the next question. " * 30
    marks = [text[:i].__hash__() for i in range(256, len(text) + 256, 256)]
    first = tuned.take("s7", {"messages": []}, text, marks)
    assert tuned.take("s7", {"messages": []}, text + " And one more.", marks + [hash(text + "x")]) == first      # a long enough match is followed
    assert sim.KvAware(False).choose({"messages": []}, text, marks) in range(4) and "reads text prompts only" in sim.KvAware(False).name
