"""fhr3 router-advice: the router setting that computes the fewest prompt tokens on a deployment's own traffic."""

import json
import random

import pytest

from fhr3.adapter.capture import CaptureWriter, block_marks
from fhr3.cli import PASSTHROUGH
from fhr3.tools import router_advice
from fhr3.tools.router_advice import advise, candidates, choose, read_capture

KEY = b"0123456789abcdef"


def _capture(path, *, applications=8, requests=600, seconds=300.0, opening_bytes=10_240, tail_bytes=2_560, seed=3):
    """Traffic of several applications: each request is its application's instructions and text of its own."""
    rng = random.Random(seed)
    openings = [("".join(rng.choice("abcdefghij ") for _ in range(opening_bytes))) for _ in range(applications)]
    writer = CaptureWriter(str(path), 1 << 30)
    for i in range(requests):
        text = openings[rng.randrange(applications)] + "".join(rng.choice("klmnopqrst ") for _ in range(tail_bytes))
        writer.write({"t": 1000.0 + seconds * i / requests, "ttft": 0.3, "dur": 2.0, "status": 200, "bytes": len(text),
                      "marks": block_marks(text, KEY), "app": None, "sid": f"s{i}", "key": None,
                      "p": len(text) // 4, "c": 0, "o": 20})
    writer.close()
    return path


def _row(tokens, share, limit=0.375):
    return {"computed_tokens": tokens, "busiest_pod_share": share, "over_load_limit": share > limit}


def test_the_tool_is_an_fhr3_command():
    assert PASSTHROUGH["router-advice"][0] == "fhr3.tools.router_advice"


def test_read_capture_takes_what_it_can_read_and_learns_the_units(tmp_path):
    path = _capture(tmp_path / "c.jsonl", requests=20)
    with open(path, "a", encoding="utf-8") as f:
        f.write("not json\n")
        f.write(json.dumps({"t": 1.0, "marks": []}) + "\n")                                   # nothing to place
        f.write(json.dumps({"t": 2.0, "marks": ["00" * 8], "status": 503}) + "\n")            # the server refused it
        f.write(json.dumps({"t": 0.5, "marks": ["11" * 8, "22" * 8]}) + "\n")                 # no token counts: still a request
    requests, about = read_capture(str(path))
    assert about["requests"] == len(requests) == 21 and about["skipped"] == 3
    assert requests[0].ts == 0.5 and [r.ts for r in requests] == sorted(r.ts for r in requests)
    assert about["bytes_per_token"] == pytest.approx(4.0) and about["tokens_per_block"] == pytest.approx(64.0)
    assert requests[1].ttft_s == 0.3 and requests[1].duration_s == 2.0 and requests[1].output_tokens == 20
    assert len(requests[1].chain) == (10_240 + 2_560) // 256


def test_a_capture_without_token_counts_falls_back_to_four_bytes_a_token(tmp_path):
    path = tmp_path / "c.jsonl"
    path.write_text("".join(json.dumps({"t": float(i), "marks": ["ab" * 8]}) + "\n" for i in range(3)))
    _requests, about = read_capture(str(path))
    assert about["tokens_reported"] is False and about["bytes_per_token"] == 4.0 and about["tokens_per_block"] == 64.0


def test_candidates_start_with_the_router_as_shipped():
    dynamo = candidates("dynamo", 4.0)
    assert dynamo[0][2] == {"prefill_load_scale": 1.0, "overlap_credit": 1.0, "overlap_credit_decay": 0.0} and "as shipped" in dynamo[0][0]
    # First the scale alone (credit 1), which leaves the router aware of every worker's queue; then the credit raised, with its decay.
    assert dynamo[2][1] == "--router-prefill-load-scale 8 --router-kv-overlap-score-credit 1"
    first_raised = next(i for i, c in enumerate(dynamo) if c[2]["overlap_credit"] > 1)
    assert all(c[2]["overlap_credit"] == 1.0 for c in dynamo[:first_raised]) and all(c[2]["overlap_credit_decay"] > 0 for c in dynamo[first_raised:])
    assert dynamo[-1][1] == "--router-prefill-load-scale 32 --router-kv-overlap-score-credit 16 --router-kv-overlap-score-credit-decay 1"
    prefix = candidates("vllm-prefix", 5.6)
    assert prefix[0][2] == {"prefix_min_match_chars": 0, "chars_per_token": 5.6} and prefix[1][1] == "--prefix-min-match-length 512"


def test_the_mildest_of_equally_good_settings_is_chosen():
    rows = [_row(1000, 0.26), _row(960, 0.26), _row(905, 0.27), _row(900, 0.28), _row(899, 0.30)]
    assert choose(rows) == (2, "fewer_tokens")          # 905 is within 1% of the best (899) and comes first


def test_a_setting_that_overloads_one_pod_is_not_chosen_however_much_it_reuses():
    rows = [_row(1000, 0.26), _row(900, 0.34), _row(800, 0.43)]
    assert choose(rows) == (1, "fewer_tokens")


def test_less_than_one_percent_is_not_worth_a_change():
    assert choose([_row(1000, 0.26), _row(995, 0.26), _row(1010, 0.25)]) == (0, "no_gain")


def test_a_router_that_overloads_one_pod_as_shipped_is_changed_even_without_fewer_tokens():
    rows = [_row(1000, 0.40), _row(1001, 0.29), _row(1010, 0.31)]
    assert choose(rows) == (1, "load")
    # ... and when the candidate within the limit also computes fewer tokens, that is the reason given
    assert choose([_row(1000, 0.40), _row(950, 0.29)]) == (1, "fewer_tokens")


def test_nothing_is_recommended_when_every_setting_overloads_one_pod():
    assert choose([_row(1000, 0.60), _row(900, 0.70)]) == (0, "all_over_limit")


def test_dynamo_weights_are_judged_on_the_capture(tmp_path):
    """Eight applications on four workers whose GPU memory holds three applications' instructions each.

    As shipped Dynamo's rule puts load first, so every worker meets every application and keeps evicting; with the
    weights raised an application's requests go to the worker that holds its instructions.
    """
    requests, about = read_capture(str(_capture(tmp_path / "c.jsonl")))
    out = advise(requests, router="dynamo", pods=4, gpu_tokens=8_000, host_tokens=0, tokens_per_block=about["tokens_per_block"],
                 bytes_per_token=about["bytes_per_token"], seeds=2)
    rows = out["rows"]
    assert [r["label"] for r in rows][0].endswith("(as shipped)") and len(rows) == len(router_advice.DYNAMO_WEIGHTS)
    assert rows[0]["against_shipped"] == 0.0 and out["tokens_per_chunk"] == 64
    assert all(r["prompt_tokens"] == rows[0]["prompt_tokens"] for r in rows)        # the same traffic every time
    assert min(r["computed_tokens"] for r in rows[1:]) < 0.9 * rows[0]["computed_tokens"]
    assert out["recommended"] != 0 and out["reason"] == "fewer_tokens"
    assert not rows[out["recommended"]]["over_load_limit"]
    # The recommendation never raises the overlap credit: this replay counts tokens, and a credit above 1 costs waiting.
    assert not rows[out["recommended"]]["credit_above_1"]
    alt = out["alternative_with_credit_above_1"]
    assert alt is None or (rows[alt]["credit_above_1"] and rows[alt]["computed_tokens"] <= 0.99 * rows[out["recommended"]]["computed_tokens"])
    fam = out["long_beginning"]                       # the instructions here are 10,240 bytes: 2,560 tokens, a long shared beginning
    assert fam["tokens"] == 2048 and 0.10 < fam["share"] < 0.20 and fam["requests"] > 50      # eight applications: about an eighth each


def test_the_command_prints_a_recommendation_and_json(tmp_path, capsys):
    path = str(_capture(tmp_path / "c.jsonl", requests=300))
    assert router_advice.main([path, "--router", "dynamo", "--pods", "4", "--gpu-tokens", "8000", "--seeds", "1"]) == 0
    text = capsys.readouterr().out
    assert "300 requests over 5 minutes" in text and "as shipped" in text and "Recommendation:" in text
    assert "--router-prefill-load-scale" in text and "The most common beginning of 2,048 tokens or more covers" in text
    assert router_advice.main([path, "--router", "vllm-prefix", "--pods", "4", "--gpu-tokens", "8000", "--host-tokens", "8000",
                               "--policy", "arc", "--seeds", "1", "--json"]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["capture"]["requests"] == 300 and len(out["rows"]) == len(router_advice.PREFIX_MIN_MATCH)
    assert out["rows"][out["recommended"]]["flags"].startswith("--prefix-min-match-length")


def test_the_command_refuses_a_capture_with_nothing_in_it(tmp_path, capsys):
    path = tmp_path / "c.jsonl"
    path.write_text("garbage\n")
    assert router_advice.main([str(path), "--router", "dynamo", "--pods", "4", "--gpu-tokens", "8000"]) == 1
    assert "nothing to replay" in capsys.readouterr().err


def test_a_heavy_family_of_long_requests_is_named_and_the_credit_is_advised_against(tmp_path, capsys):
    """Where one beginning of 2,048 tokens or more carries more of the prompt tokens than a worker's even share, a raised
    overlap credit sends that family of requests to one worker. The tool says so before it happens."""
    rng = random.Random(9)
    heavy = "".join(rng.choice("abcdefghij ") for _ in range(12_000))            # 3,000 tokens that 40% of the traffic begins with
    writer = CaptureWriter(str(tmp_path / "c.jsonl"), 1 << 30)
    for i in range(400):
        start = heavy if i % 5 < 2 else "".join(rng.choice("uvwxyz ") for _ in range(12_000))
        text = start + "".join(rng.choice("klmnopqrst ") for _ in range(8_000))
        writer.write({"t": 1000.0 + 0.5 * i, "ttft": 0.4, "dur": 3.0, "status": 200, "bytes": len(text), "marks": block_marks(text, KEY),
                      "app": None, "sid": f"s{i}", "key": None, "p": len(text) // 4, "c": 0, "o": 30})
    writer.close()
    requests, about = read_capture(str(tmp_path / "c.jsonl"))
    out = advise(requests, router="dynamo", pods=4, gpu_tokens=40_000, host_tokens=0, tokens_per_block=about["tokens_per_block"],
                 bytes_per_token=about["bytes_per_token"], seeds=1)
    assert 0.38 < out["long_beginning"]["share"] < 0.42 and out["long_beginning"]["requests"] == 160
    assert not out["rows"][out["recommended"]]["credit_above_1"]
    assert router_advice.main([str(tmp_path / "c.jsonl"), "--router", "dynamo", "--pods", "4", "--gpu-tokens", "40000", "--seeds", "1"]) == 0
    assert "do not raise Dynamo's overlap credit above 1 on this traffic" in capsys.readouterr().out
    # The vLLM router has no such setting: nothing is said about it there.
    assert advise(requests, router="vllm-prefix", pods=4, gpu_tokens=40_000, host_tokens=0, tokens_per_block=about["tokens_per_block"],
                  bytes_per_token=about["bytes_per_token"], seeds=1)["long_beginning"] is None
