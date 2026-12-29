"""Compare a live Phase 0 run with what fhr3 predicts and reports for it.

Inputs are the trace that ``live_driver.py`` sent, the driver's results, the collector's capture
and the files ``make_phase0_live.py`` wrote. Four questions are answered:

1. Identifiers (vLLM). Do the prefix IDs in the capture equal the ones computed here from the
   tokens that were sent, the tenant's salt and key, and the deployment's fingerprint? That
   checks the event decoder, the hash algorithm and seed, where the salt goes, and the tenant
   mapping. SGLang's block hashes are not reproduced here, so for SGLang the capture is
   compared with the requests by chain length only.
2. Capture. Does the capture hold the requests that were sent, with their whole chains?
3. Sessions. Does the collector's session rebuilding agree with the trace?
4. Prediction. Does the simulator, fed the sent trace and fed the capture, predict the share of
   prompt tokens the live engine served from cache?

    python3 scripts/phase0_check.py --trace conv.jsonl --results results.jsonl --capture capture.jsonl \\
        --deployment deployment-lru.json --keys keys.json --salt t-1=salt-of-t-1
"""

from __future__ import annotations

import argparse
import base64
import collections
import dataclasses
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, os.path.join(ROOT, "scripts"))

from fhr3.ids import DeploymentSpec  # noqa: E402
from fhr3.sim.engine import simulate  # noqa: E402
from fhr3.sim.matrix import base_config  # noqa: E402
from fhr3.sim.trace import infer_sessions, read_trace  # noqa: E402
from fhr3.tools.prefix_tool import prefix_ids  # noqa: E402
from live_driver import request_tokens  # noqa: E402


def share(result) -> float:
    return result.cached_tokens / result.prompt_tokens if result.prompt_tokens else 0.0


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--trace", required=True)
    p.add_argument("--results", required=True)
    p.add_argument("--capture", required=True, action="append",
                   help="the collector's capture; give one per replica for a fleet (they are merged by time)")
    p.add_argument("--scope", choices=["replica", "fleet"], default="replica",
                   help="fleet: the results are from --urls over all the deployment's replicas")
    p.add_argument("--deployment", required=True)
    p.add_argument("--keys", required=True)
    p.add_argument("--salt", action="append", default=[], metavar="TENANT=SALT")
    p.add_argument("--tokens-per-chunk", type=int, default=None)
    p.add_argument("--sim-policy", choices=["none", "identity", "full"], default="none",
                   help="the engine ran the return-aware cache policy: simulate it, with session "
                        "identity only or with the trace's lifecycle signals")
    p.add_argument("--sim-storage-write", choices=["all", "second"],
                   help="vLLM: what the storage tier writes, when it is not everything")
    p.add_argument("--sim-write-policy", choices=["write_through", "write_through_selective", "write_back"],
                   help="SGLang: the host tier's write policy, when it is not the default")
    p.add_argument("--sim-session-cache", action="store_true",
                   help="SGLang ran its session cache with the trace's end-of-session signals")
    p.add_argument("--json", help="also write the figures to this file")
    a = p.parse_args(argv)

    spec = DeploymentSpec.from_dict(json.load(open(a.deployment)))
    tpc = a.tokens_per_chunk or spec.tokens_per_chunk
    keys = json.load(open(a.keys))
    salts = dict(s.split("=", 1) for s in a.salt)
    out: dict = {"deployment": spec.name, "threshold": spec.admission_threshold,
                 "gpu_chunks": spec.gpu_chunks, "host_chunks": spec.host_chunks}

    # -- what was sent, and what the engine did with it -----------------------------------------
    results = [json.loads(line) for line in open(a.results) if line.strip()]
    ok = [r for r in results if "error" not in r]
    sent_idx = {r["i"] for r in ok}
    raw = [json.loads(line) for line in open(a.trace) if line.strip()]
    sent = [r for i, r in enumerate(raw) if i in sent_idx]
    live_prompt = sum(r["prompt_tokens"] for r in ok)
    live_cached = sum(r["cached_tokens"] for r in ok)
    lat = sorted(r["latency_s"] for r in ok)
    lag = sorted(r["lag_s"] for r in ok)
    out["live"] = {"requests": len(results), "errors": len(results) - len(ok), "prompt_tokens": live_prompt,
                   "cached_tokens": live_cached, "cached_share": live_cached / live_prompt if live_prompt else 0.0,
                   "latency_p50_s": lat[len(lat) // 2] if lat else None, "latency_p99_s": lat[int(len(lat) * .99)] if lat else None,
                   "start_lag_p99_s": lag[int(len(lag) * .99)] if lag else None}
    expected_tokens = sum(len(r["chain"]) for r in sent) * tpc
    out["live"]["prompt_tokens_match_trace"] = live_prompt == expected_tokens

    # -- 1. identifiers, 2. the capture against the requests ---------------------------------------
    capture = sorted((json.loads(line) for path in a.capture for line in open(path) if line.strip()),
                     key=lambda c: c["ts"])
    merged = a.capture[0]
    if len(a.capture) > 1:                               # one file for the simulator, in time order
        merged = (a.json or a.capture[0]) + ".merged-capture.jsonl"
        with open(merged, "w") as f:
            for c in capture:
                f.write(json.dumps(c) + "\n")
    sent_chunks = sum(len(r["chain"]) for r in sent)
    out["capture"] = {"lines": len(capture), "requests_sent": len(sent),
                      "chunks": sum(len(c["chain"]) for c in capture), "chunks_sent": sent_chunks}
    if spec.engine == "vllm":
        blocks: dict = {}
        expected_chains: list[tuple] = []
        for r in sent:
            tenant = r.get("tenant", "")
            key = base64.b64decode(keys["tenants"][tenant]["current"]["key"])
            ids = prefix_ids(request_tokens(r, tpc, blocks), spec, key, salts.get(tenant))
            expected_chains.append(tuple(i.hex() for i in ids))
        expected_ids = {i for c in expected_chains for i in c}
        captured_ids = {i for c in capture for i in c["chain"]}
        out["identifiers"] = {"expected": len(expected_ids), "captured": len(captured_ids),
                              "captured_not_expected": len(captured_ids - expected_ids),
                              "expected_not_captured": len(expected_ids - captured_ids),
                              "coverage": len(captured_ids & expected_ids) / len(expected_ids) if expected_ids else 0.0}
        by_chain = collections.Counter(expected_chains)
        cap_chains = collections.Counter(tuple(c["chain"]) for c in capture)
        exact = sum(min(n, cap_chains.get(c, 0)) for c, n in by_chain.items())
        whole = {(len(c), c[-1]) for c in expected_chains}
        any_prefix = {(i + 1, x) for c in expected_chains for i, x in enumerate(c)}
        out["capture"].update(
            sent_requests_found_whole=exact,
            lines_equal_to_a_sent_request=sum(1 for c in capture if (len(c["chain"]), c["chain"][-1]) in whole),
            lines_that_are_a_prefix_of_a_sent_request=sum(
                1 for c in capture if (len(c["chain"]), c["chain"][-1]) in any_prefix))
    else:
        # No local hashes to compare with: match lines to requests by the length of the chain.
        want = collections.Counter(len(r["chain"]) for r in sent)
        got = collections.Counter(len(c["chain"]) for c in capture)
        out["identifiers"] = None
        out["capture"]["sent_requests_found_whole"] = sum(min(n, got.get(k, 0)) for k, n in want.items())
    out["capture"]["sent_requests_found_whole_share"] = (
        out["capture"]["sent_requests_found_whole"] / len(sent) if sent else 0.0)

    # -- 3. sessions ------------------------------------------------------------------------------
    truth = list(read_trace(a.trace))
    truth = [r for i, r in enumerate(truth) if i in sent_idx]
    infer_sessions(truth, overwrite=True)
    t_turns = collections.Counter(r.session for r in truth)
    c_turns = collections.Counter(c["session"] for c in capture)

    def dist(turns: collections.Counter) -> dict:
        d = collections.Counter(min(n, 8) for n in turns.values())
        return {str(k): d[k] for k in sorted(d)}

    out["sessions"] = {"trace": len(t_turns), "capture": len(c_turns),
                       "turns_per_session_trace": dist(t_turns), "turns_per_session_capture": dist(c_turns),
                       "returns_trace": sum(n - 1 for n in t_turns.values()),
                       "returns_capture": sum(n - 1 for n in c_turns.values())}

    # -- 4. prediction ----------------------------------------------------------------------------
    cfg = base_config(spec, a.scope)
    cap_cfg = cfg
    if a.sim_policy != "none":
        cfg = dataclasses.replace(cfg, host_policy="return", signals=a.sim_policy)
        cap_cfg = dataclasses.replace(cfg, signals="identity")      # a capture holds sessions, not signals
    if a.sim_storage_write:
        cfg = cap_cfg = dataclasses.replace(cfg, storage_write=a.sim_storage_write)
    if a.sim_write_policy:
        cfg = cap_cfg = dataclasses.replace(cfg, write_policy=a.sim_write_policy,
                                            admission_threshold=2 if a.sim_write_policy.endswith("selective") else 0)
    if a.sim_session_cache:
        cfg = dataclasses.replace(cfg, session_cache=True, signals="full")
        cap_cfg = cfg                                     # SGLang's events carry the session ID
    sim_sent = simulate(truth, cfg)
    sim_cap = simulate(list(read_trace(merged)), cap_cfg)
    live = out["live"]["cached_share"]
    out["prediction"] = {
        "live": live,
        "simulator_on_sent_trace": share(sim_sent), "simulator_on_capture": share(sim_cap),
        "sent_minus_live_points": 100 * (share(sim_sent) - live),
        "capture_minus_live_points": 100 * (share(sim_cap) - live),
        "capture_prompt_tokens": sim_cap.prompt_tokens, "sent_prompt_tokens": sim_sent.prompt_tokens,
        "live_cached_tokens": live_cached, "sim_sent_cached_tokens": sim_sent.cached_tokens,
        "sim_capture_cached_tokens": sim_cap.cached_tokens,
    }

    lv, idn, cp, ss, pr = out["live"], out["identifiers"], out["capture"], out["sessions"], out["prediction"]
    policy = {"none": "", "identity": ", return-aware policy with session identity",
              "full": ", return-aware policy with lifecycle signals"}[a.sim_policy]
    fleet = f", {cfg.replicas} replicas ({cfg.routing})" if a.scope == "fleet" else ""
    storage = (f", storage {spec.storage_chunks:,} chunks{' shared' if cfg.storage_shared else ''}"
               if spec.storage_chunks else "")
    print(f"{spec.name}: store_threshold {spec.admission_threshold}, GPU {spec.gpu_chunks} chunks, "
          f"host {spec.host_chunks} chunks{storage}{fleet}{policy}")
    print(f"  live      {lv['requests']:,} requests, {lv['errors']} errors, {lv['prompt_tokens']:,} prompt tokens "
          f"(as the trace: {lv['prompt_tokens_match_trace']}), cached share {lv['cached_share']:.2%}, "
          f"latency p50 {lv['latency_p50_s']} s p99 {lv['latency_p99_s']} s, start lag p99 {lv['start_lag_p99_s']} s")
    if idn is not None:
        print(f"  ids       {idn['captured']:,} captured of {idn['expected']:,} expected ({idn['coverage']:.2%}); "
              f"{idn['captured_not_expected']} captured IDs were not expected")
        print(f"  capture   {cp['lines']:,} lines for {cp['requests_sent']:,} requests; {cp['sent_requests_found_whole']:,} "
              f"requests found whole ({cp['sent_requests_found_whole_share']:.2%}); "
              f"{cp['lines_equal_to_a_sent_request']:,} lines equal a sent request, "
              f"{cp['lines_that_are_a_prefix_of_a_sent_request']:,} are a prefix of one; "
              f"{cp['chunks']:,} chunks against {cp['chunks_sent']:,} sent")
    else:
        print(f"  capture   {cp['lines']:,} lines for {cp['requests_sent']:,} requests; {cp['sent_requests_found_whole']:,} "
              f"match a sent request by chain length ({cp['sent_requests_found_whole_share']:.2%}); "
              f"{cp['chunks']:,} chunks against {cp['chunks_sent']:,} sent (identifiers are not compared for SGLang)")
    print(f"  sessions  trace {ss['trace']:,} with {ss['returns_trace']:,} returns; capture {ss['capture']:,} with "
          f"{ss['returns_capture']:,} returns")
    print(f"            turns per session, trace:   {ss['turns_per_session_trace']}")
    print(f"            turns per session, capture: {ss['turns_per_session_capture']}")
    print(f"  cached    live {pr['live']:.2%} | simulator on the sent trace {pr['simulator_on_sent_trace']:.2%} "
          f"({pr['sent_minus_live_points']:+.2f} points) | simulator on the capture {pr['simulator_on_capture']:.2%} "
          f"({pr['capture_minus_live_points']:+.2f} points)")
    if a.json:
        with open(a.json, "w") as f:
            json.dump(out, f, indent=1)
    return 0


if __name__ == "__main__":
    sys.exit(main())
