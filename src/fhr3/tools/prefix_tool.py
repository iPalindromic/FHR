"""Prefix ID tool: lets an application team find which of its own prompts a
prefix ID in the FHR report refers to. Runs on the team's machine; the text
never leaves it.

It reproduces vLLM's block hashes (``vllm/v1/core/kv_cache_utils.py``):

* ``NONE_HASH = hash_fn(seed)``, seed ``"vllm-none-hash"`` unless
  ``PYTHONHASHSEED`` was set on the server;
* ``block_hash = hash_fn((parent_hash or NONE_HASH, tuple(block_token_ids), extra_keys))``;
* ``extra_keys`` is ``None`` or a tuple of tagged keys in this order:
  ``("lora", lora_name, lora_path)`` on every block, then
  ``("cache_salt", salt)`` on the first block only;
* only full blocks of ``hash_block_size`` tokens are hashed.

Not supported: multimodal inputs, prompt embeddings, lookahead hashing
(speculative decoding drafters), ``xxhash`` algorithms (their seed is random
per process), and SGLang, whose page hashes come from a native hasher.

With ``--pieces`` it prints the content fingerprints of a template instead, to
match against the "prompts that cannot be reused as written" section of the
report. Those do not depend on the engine.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import pickle
import sys
from typing import Any, Callable, Sequence

import cbor2

from ..collector.shape import piece_fingerprints
from ..ids import DeploymentSpec, KeyRing, canonical_hash, prefix_id


def sha256(input: Any) -> bytes:
    return hashlib.sha256(pickle.dumps(input, protocol=pickle.HIGHEST_PROTOCOL)).digest()


def sha256_cbor(input: Any) -> bytes:
    return hashlib.sha256(cbor2.dumps(input, canonical=True)).digest()


HASH_FNS: dict[str, Callable[[Any], bytes]] = {"sha256": sha256, "sha256_cbor": sha256_cbor}


def block_hashes(
    token_ids: Sequence[int],
    block_size: int,
    hash_algo: str = "sha256",
    seed: str = "vllm-none-hash",
    cache_salt: str | None = None,
    lora: tuple[str, str] | None = None,
) -> list[bytes]:
    if hash_algo not in HASH_FNS:
        raise ValueError(f"unsupported hash algorithm {hash_algo!r}; use sha256 or sha256_cbor")
    fn = HASH_FNS[hash_algo]
    none_hash = fn(seed)
    out: list[bytes] = []
    parent = None
    for start in range(0, len(token_ids) - block_size + 1, block_size):
        keys: list[tuple] = []
        if lora is not None:
            keys.append(("lora", lora[0], lora[1]))
        if start == 0 and cache_salt:
            keys.append(("cache_salt", cache_salt))
        extra = tuple(keys) if keys else None
        h = fn((parent or none_hash, tuple(token_ids[start:start + block_size]), extra))
        out.append(h)
        parent = h
    return out


def prefix_ids(
    token_ids: Sequence[int],
    spec: DeploymentSpec,
    tenant_key: bytes,
    cache_salt: str | None,
    lora: tuple[str, str] | None = None,
    hash_form: str = "int64",
) -> list[bytes]:
    fp = spec.fingerprint()
    return [
        prefix_id(tenant_key, fp, canonical_hash(h, hash_form))
        for h in block_hashes(token_ids, spec.tokens_per_chunk, spec.hash_algo,
                              spec.hash_seed, cache_salt, lora)
    ]


def tokenize_on_server(server: str, model: str, messages: list[dict], tools: list | None = None) -> list[int]:
    """Ask the deployment's own vLLM server to render and tokenize the chat
    (``POST /tokenize``), so the tokens match what a chat request produces.
    Point this at a staging replica, not production traffic."""
    import urllib.request

    body = {"model": model, "messages": messages, "add_generation_prompt": True}
    if tools:
        body["tools"] = tools
    req = urllib.request.Request(server.rstrip("/") + "/tokenize", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"}, method="POST")
    with urllib.request.urlopen(req, timeout=30) as r:
        return list(json.load(r)["tokens"])


def render_chat(tokenizer_path: str, messages: list[dict], tools: list | None = None) -> list[int]:
    """Apply the chat template locally with Hugging Face ``transformers``.

    vLLM's server can differ (special-token handling, template overrides), so
    prefer ``tokenize_on_server`` and use this only when no server is reachable."""
    try:
        from transformers import AutoTokenizer
    except ImportError as e:  # pragma: no cover
        raise SystemExit("install fhr3[tokenizer] to render chat templates") from e
    tok = AutoTokenizer.from_pretrained(tokenizer_path)
    return list(tok.apply_chat_template(messages, tools=tools, add_generation_prompt=True,
                                        tokenize=True))


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="fhr3 prefix-id", description=__doc__.split("\n\n")[0])
    p.add_argument("--deployment", required=True, help="deployment JSON (same file the collector uses)")
    p.add_argument("--keys", required=True, help="tenant keys JSON")
    p.add_argument("--tenant", required=True)
    p.add_argument("--salt-file", help="file holding the tenant's cache salt")
    p.add_argument("--lora-name")
    p.add_argument("--lora-path")
    p.add_argument("--hash-form", default="int64", choices=["bytes", "int64"])
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--token-ids", help="JSON list of token IDs, exactly as the server receives them")
    src.add_argument("--messages", help="JSON chat messages; needs --tokenizer")
    p.add_argument("--tokenizer", help="path or ID of the deployment's tokenizer revision")
    p.add_argument("--server", help="vLLM server URL; tokenizes --messages with its /tokenize route")
    p.add_argument("--find", nargs="*", default=[], help="prefix IDs (hex) from the report to look for")
    p.add_argument("--pieces", action="store_true", help="print content fingerprints for the prompt-shape report")
    a = p.parse_args(argv)

    with open(a.deployment) as f:
        spec = DeploymentSpec.from_dict(json.load(f))
    ring = KeyRing.load(a.keys)
    k = ring.current(a.tenant)
    if k is None:
        p.error(f"no key for tenant {a.tenant}")
    salt = open(a.salt_file).read().strip() if a.salt_file else None
    lora = (a.lora_name, a.lora_path) if a.lora_name else None
    if a.token_ids:
        with open(a.token_ids) as f:
            tokens = json.load(f)
    else:
        if not (a.tokenizer or a.server):
            p.error("--messages needs --server or --tokenizer")
        with open(a.messages) as f:
            doc = json.load(f)
        msgs = doc["messages"] if isinstance(doc, dict) else doc
        tools = doc.get("tools") if isinstance(doc, dict) else None
        if a.server:
            tokens = tokenize_on_server(a.server, spec.model_id, msgs, tools)
        else:
            tokens = render_chat(a.tokenizer, msgs, tools)
    wanted = {x.lower() for x in a.find}
    if a.pieces:
        for fp, start, n in piece_fingerprints(tokens, k.key):
            mark = "  <- found" if fp in wanted else ""
            print(f"tokens {start:>6}-{start + n:<6}  {fp}{mark}")
        return 0
    ids = prefix_ids(tokens, spec, k.key, salt, lora, a.hash_form)
    for depth, pid in enumerate(ids):
        mark = "  <- found" if pid.hex() in wanted else ""
        print(f"{depth:4d}  tokens {depth * spec.tokens_per_chunk:>6}-{(depth + 1) * spec.tokens_per_chunk:<6}  {pid.hex()}{mark}")
    if len(tokens) % spec.tokens_per_chunk:
        print(f"      ({len(tokens) % spec.tokens_per_chunk} trailing tokens form no full block)", file=sys.stderr)
    return 0
