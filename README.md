<h1 align="center">FHR · Fleet-Hinted Reuse</h1>

<p align="center">
  <b>A control plane for the KV (prefix) cache of vLLM and SGLang fleets.</b><br/>
  Measure how much of your prompt traffic repeats, give the model servers the room and the routing to reuse it,<br/>
  and tell them which conversations are coming back.
</p>

<p align="center">
  <img alt="Python 3.10+" src="https://img.shields.io/badge/python-3.10%2B-blue">
  <img alt="License: Apache 2.0" src="https://img.shields.io/badge/license-Apache%202.0-green">
  <img alt="Status: pre-release" src="https://img.shields.io/badge/status-pre--release-orange">
  <img alt="Engines: vLLM, SGLang" src="https://img.shields.io/badge/engines-vLLM%20%C2%B7%20SGLang-8A2BE2">
  <img alt="Routers: vLLM router, NVIDIA Dynamo" src="https://img.shields.io/badge/routers-vLLM%20router%20%C2%B7%20NVIDIA%20Dynamo-76B900">
</p>

---

## Why FHR

A model server keeps the result of processing a prompt as **KV blocks**. When a later prompt begins with the same
text (a system prompt, a tool list, the earlier turns of a conversation), the server can take the KV blocks it
already has instead of computing them again on the GPU.

Whether that reuse actually happens depends on things a team rarely sees:

- **Room.** KV blocks live in GPU memory first. Without room behind it (host memory, a disk, a shared store) they are
  evicted before the conversation comes back.
- **Routing.** A request reuses nothing if it lands on a pod that never saw its beginning.
- **Retention.** A cache that does not know which sessions are finished keeps the wrong blocks.

vLLM, SGLang and the routers in front of them already have settings for all three. FHR does not replace them.
It **measures** a deployment's own traffic, **replays** it to find the settings that fit, **manages** the storage those
settings need, and **passes hints** about sessions to the engines.

## How it fits together

```mermaid
flowchart LR
    apps["Applications<br/>(unchanged)"] --> adapter["FHR adapter<br/>optional reverse proxy"]
    adapter --> router["Router<br/>vLLM router · NVIDIA Dynamo · gateway"]

    subgraph pod["Model pod"]
        direction TB
        engine["vLLM or SGLang<br/>optional: FHR cache policy<br/>and storage tier (vLLM)"]
        collector["FHR collector<br/>sidecar"]
        engine -- "KV cache events<br/>(loopback)" --> collector
    end

    router --> engine
    collector -- "hashed telemetry" --> analyzer["FHR analyzer<br/>one per cluster"]
    engine <--> store[("KV store<br/>disk or bucket")]
    storemgr["FHR store manager"] -- "keeps it in budget" --> store
    analyzer --> tools["fhr3 replay · room · router-advice<br/>offline"]
    tools -- "engine and router settings" --> operator(["Operator"])
```

FHR works three levers, in the order the measurements say they matter:

| # | Lever | What FHR does |
|---|-------|---------------|
| 1 | **Configure** what the engines and routers already have | Replays the deployment's own traffic through a model of the cache tiers and the router, and prints the admission, tier-size and routing settings to run. |
| 2 | **Add a storage tier** behind host memory | Sizes it from the traffic, times the disk before recommending it, answers look-ups from an in-memory index, and deletes by size, age, tenant and configuration so the store stays within its budget. |
| 3 | **Pass session lifecycle signals** to the engine | Tells the engine which sessions are live, finished, one-off or expected back, so it keeps the right KV blocks. Works without changing applications. |

## Components

| Component | Module | Runs where | What it does |
|---|---|---|---|
| **Collector** | [`fhr3.collector`](src/fhr3/collector) | Sidecar in each model pod | Reads the engine's KV cache events on loopback, classifies stored chunks, rebuilds sessions, forwards hashed identifiers and aggregates. |
| **Analyzer** | [`fhr3.analyzer`](src/fhr3/analyzer) | One service per cluster (HTTPS, client certificates) | Builds application profiles and reports, computes the ceiling (what the best possible policy would reach), replays captured traffic. |
| **Replay simulator** | [`fhr3.sim`](src/fhr3/sim) | Offline | Replays hashed request traces through a model of each engine's cache tiers behind a model of the router. Runs vLLM's own LRU and ARC policy code. |
| **Configurator** | [`fhr3.configurator`](src/fhr3/configurator) | Offline | Turns replay results into a recommendation and ready-to-paste engine and router settings; verifies a canary against the prediction. |
| **Room adviser** | [`fhr3.tools.room`](src/fhr3/tools/room.py) | Offline | `fhr3 room`: how much host memory and disk tier the traffic needs, and the settings that give it. |
| **Router advice** | [`fhr3.tools.router_advice`](src/fhr3/tools/router_advice.py) | Offline | `fhr3 router-advice`: which router setting computes the fewest prompt tokens on the deployment's own traffic (NVIDIA Dynamo's weights, the vLLM router's minimum match). |
| **Tier timer** | [`fhr3.tools.tier_speed`](src/fhr3/tools/tier_speed.py) | On a node | `fhr3 tier-speed`: how fast a storage path gives a chunk back, compared with computing it again. |
| **Signal adapter** | [`fhr3.adapter`](src/fhr3/adapter) | A reverse proxy in front of the router or engine, or a client library | Works out which requests belong to one conversation, writes session signals and a route key onto requests. |
| **Cache policies for vLLM** | [`fhr3.policy`](src/fhr3/policy) | Inside vLLM (`cache_policy_module_path`) | Order host memory by how likely a KV block is to be needed again, or by session state. |
| **Storage tier for vLLM** | [`fhr3.policy.vllm_second_write_tier`](src/fhr3/policy/vllm_second_write_tier.py) | Inside vLLM (out-of-tree secondary tier) | Wraps one of vLLM's own tiers: decides what to write, looks up from an index, and lets the GPU compute when fetching would be slower. |
| **Store manager** | [`fhr3.storemgr`](src/fhr3/storemgr) | A job or sidecar beside the KV store | Keeps a directory or bucket of KV files inside its size budget, time-to-live, tenant and configuration rules. |
| **Prefix ID tool** | [`fhr3.tools.prefix_tool`](src/fhr3/tools/prefix_tool.py) | An application team's machine | Lets a team find which of its own prompts a prefix ID in a report refers to. The text never leaves the machine. |

## Privacy by design

FHR is built to run in fleets that serve other people's prompts.

- **No prompt or completion text is stored or logged**, anywhere. The adapter hashes request text in memory and keeps
  keyed hashes only.
- **Token IDs, salts, raw block hashes and session IDs stay in the pod.** The collector forwards hashed identifiers
  for shared (template) chunks and aggregates for everything else.
- **The analyzer holds no keys and no raw hashes**, so it cannot test a guessed prompt against what it stores.
- **The store manager sees object names and timestamps only.** It never reads a KV file.

## Quick start

```bash
git clone https://github.com/iPalindromic/FHR.git
cd FHR
python -m venv .venv && source .venv/bin/activate
pip install -e ".[adapter,test]"

pytest -q          # the test suite; needs no GPU and no cluster
fhr3 --help
```

### Try it offline in two minutes

No recorded traffic is needed. A script in this repository makes a synthetic trace of several applications that
share one deployment (a support chat, a ticket triage job, an HR assistant, an agent). Ask FHR what that traffic
needs:

```bash
# Ten minutes of synthetic traffic, as hashed requests
python scripts/make_app_trace.py --out /tmp/trace.jsonl --seconds 600

# Every configuration replayed, the ceiling, a recommendation and the settings for it
fhr3 replay --deployment deploy/examples/deployment.json --scope fleet /tmp/trace.jsonl

# How much room for KV blocks this traffic needs, and the vLLM settings that give it
fhr3 room --deployment deploy/examples/deployment.json /tmp/trace.jsonl
```

The example deployment has plenty of memory for ten minutes of this traffic. To see what room is worth, lower
`gpu_cache_tokens` and `host_bytes` in a copy of the deployment file and run the two commands again.

Two more commands that need nothing but a directory:

```bash
# How fast does this path give a chunk back? (run it where the model pods mount their tier)
fhr3 tier-speed --root /tmp/kv-store --chunk-bytes 917504

# What would the store manager delete? (--dry-run deletes nothing)
echo '{"backend": "fs", "root": "/tmp/kv-store", "max_bytes": 1000000000, "ttl_s": 3600}' > /tmp/store.json
fhr3 store-manager --config /tmp/store.json --dry-run --once
```

## The workflow on a real fleet

1. **Measure.** Add the collector as a sidecar to each model pod and run the analyzer
   ([`deploy/k8s`](deploy/k8s)). `fhr3 report` shows, per application, how much of the traffic repeats and how much
   of that the pods reuse today.
2. **Replay.** Capture the traffic as hashed traces, then run `fhr3 replay`, `fhr3 room` and `fhr3 router-advice`.
   They print a recommendation and the exact engine and router arguments.
3. **Apply.** Paste the settings into your deployment. Where the recommendation includes a storage tier, time the
   path first with `fhr3 tier-speed` and run the store manager beside it.
4. **Verify.** `fhr3 verify` compares a canary's live cached share with the replay's prediction; `fhr3 compare` puts
   two replicas side by side over the same window.
5. **Hint (optional).** Put the adapter in front of the router so the engines learn which sessions are live,
   finished or one-off. Applications do not change.

## Command reference

| Where | Command | Purpose |
|---|---|---|
| In the pod | `fhr3 collector` | The event collector sidecar (configured by `FHR3_*` environment variables). |
| In the cluster | `fhr3 analyzer` | The analyzer service. |
| | `fhr3 adapter` | The signal adapter (reverse proxy). |
| | `fhr3 store-manager` | Keep a KV store inside its size, age and tenant rules. |
| Offline | `fhr3 replay` | Ceiling, replay matrix, recommendation and settings for a captured trace. |
| | `fhr3 room` | Room for KV blocks the traffic needs (host memory, disk tier) and the settings for it. |
| | `fhr3 router-advice` | The router setting that computes the fewest prompt tokens on recorded traffic. |
| | `fhr3 tier-speed` | Time a storage path before recommending it. |
| | `fhr3 ceiling` | The offline optimum for a trace at a cache size. |
| | `fhr3 verify` · `fhr3 compare` | Check a canary against the prediction; compare two replicas live. |
| | `fhr3 report` | Fetch a report from the analyzer. |
| | `fhr3 merge-captures` · `fhr3 convert-mooncake` | Build a fleet trace from replica captures; convert a Mooncake trace. |
| For teams | `fhr3 prefix-id` | Map prefix IDs in a report back to your own prompts, locally. |
| Setup | `fhr3 keygen` · `fhr3 salt-digest` | Keys and salt digests for the hashed telemetry. |

Every command has `--help`.

## Deploying

[`deploy/`](deploy) holds what a deployment starts from. Every value to fill in is marked `REPLACE-WITH-...`.

| Path | Contents |
|---|---|
| [`deploy/Dockerfile`](deploy/Dockerfile) | Service image: collector, analyzer, store manager, adapter. |
| [`deploy/Dockerfile.vllm`](deploy/Dockerfile.vllm) | A vLLM image with FHR's code installed, for the cache policies and the storage tier that run inside vLLM. |
| [`deploy/k8s/`](deploy/k8s) | Kubernetes manifests: vLLM and SGLang worker pods with the collector sidecar, analyzer, adapter, store manager, observability. |
| [`deploy/examples/`](deploy/examples) | Example configuration files for the deployment description, the adapter (also behind NVIDIA Dynamo), the analyzer, the store and the keys. |

FHR publishes its own counters in the Prometheus text format ([`fhr3.metrics`](src/fhr3/metrics.py)), so any
monitoring stack that scrapes Prometheus endpoints can chart them.

## Works with

| | |
|---|---|
| **Engines** | vLLM (KV cache events, CPU offload tier, `fs` and `obj` storage tiers, custom cache policies) and SGLang (KV cache events, session calls). The live-test scripts default to the vLLM v0.34.0 and SGLang v0.5.23 images. |
| **Routers** | The open-source vLLM router (prefix-aware rule), NVIDIA Dynamo (KV-aware routing, session affinity), or any gateway that can route on a header. |
| **Platforms** | Kubernetes. Two example manifests name AWS services (the keys come through the Secrets Store CSI driver from AWS Secrets Manager; metrics go to the Amazon SageMaker HyperPod observability add-on). Each says what to use instead elsewhere. |

What FHR is **not**: it is not a model server and not a router, and it does not change your applications. It sits
beside the ones you run.

## Repository layout

```
src/fhr3/          the package
  adapter/         signal adapter: proxy, session derivation, route key, client library
  analyzer/        cluster service: profiles, reports, ceiling
  collector/       in-pod sidecar: events, classification, lineage
  configurator/    replay results -> settings, canary verification
  events/          vLLM and SGLang KV cache events in one engine-neutral model
  policy/          cache policies and storage tier that run inside vLLM
  sim/             replay simulator: engine tiers, policies, routers
  storemgr/        store manager, lookup index, fetch-or-compute guard
  tools/           fhr3 room, router-advice, tier-speed, prefix-id
  _vendor/         a few vLLM files, used only when vLLM is not installed (see NOTICE)
tests/             the test suite; it makes its own inputs and ships no recorded data
scripts/           helpers for trying FHR on a live cluster: manifest generators, traffic drivers, checks
deploy/            Dockerfiles, Kubernetes manifests, example configurations
```

## Development

```bash
pip install -e ".[adapter,s3,test]"
pytest -q
```

The tests run on a laptop: no GPU, no cluster, no model download. One test module is skipped unless vLLM with its
tiering code is installed.

Optional extras: `adapter` (the reverse proxy, needs `aiohttp`), `s3` (object-store backend of the store manager),
`tokenizer` (the prefix ID tool with a Hugging Face tokenizer), `test`.

## Status

Version `3.2.0.dev0`: a pre-release under active development. Interfaces, configuration fields and report formats
may still change. The simulator's model of SGLang's cache tiers is a first version and has not been validated
against a live server; its model of vLLM's tiers runs vLLM's own policy code.

Before relying on a recommendation, check it on one pod: `fhr3 verify` exists for that.

## License

[Apache License 2.0](LICENSE). The files under `src/fhr3/_vendor/vllm` come from the
[vLLM project](https://github.com/vllm-project/vllm), also under the Apache License 2.0; see [NOTICE](NOTICE).
