"""Write everything a live Phase 0 run on a Kubernetes cluster needs, into one directory.

A live run puts the real collector beside a real engine, replays a trace through it with
``live_driver.py``, and compares what the engine did with what ``fhr3 replay`` predicts from the
collector's capture (``phase0_check.py``). This script writes:

* ``keys.json``            a throwaway tenant key file (test keys, generated here)
* ``deployment-*.json``    one deployment description per worker
* ``analyzer.json``        analyzer configuration (plain HTTP inside the namespace: a test)
* ``fhr3-src.tgz``         this package's source, mounted from a ConfigMap
* ``phase0-live.yaml``     an analyzer pod and one pod per worker: engine, collector, driver
* ``apply.sh``             the kubectl commands, in order

No image is built: every container uses the engine's own image with this source on PYTHONPATH.
``deploy/Dockerfile`` is therefore not exercised by a live run.

    python3 scripts/make_phase0_live.py --out /tmp/p0 --namespace fhr3-phase0 \\
        --worker lru:0 --worker t2:2
"""

from __future__ import annotations

import argparse
import base64
import io
import json
import os
import secrets
import subprocess
import sys
import tarfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))

from fhr3.ids import DeploymentSpec, KeyRing  # noqa: E402
from fhr3.tools.prefix_tool import prefix_ids  # noqa: E402


def app_roots(trace: str, deployments: list[dict], keys: dict, salts: dict[str, str], block: int) -> dict:
    """The analyzer's ``apps`` setting for a trace that names applications (``make_app_trace.py``).

    An application is known to the analyzer by the prefix ID of the last chunk its sessions share:
    what ``fhr3 prefix-id`` prints for the team's template. Here it is computed from the trace: the
    chunks every first turn of the application has in common. An application whose first turns
    share nothing (a varying first line) cannot be named, which is the point of that test.
    """
    sys.path.insert(0, os.path.join(ROOT, "scripts"))
    from live_driver import request_tokens

    firsts: dict[str, list[dict]] = {}
    with open(trace) as f:
        for line in f:
            r = json.loads(line)
            if r.get("app") and r.get("turn") == 1 and len(firsts.setdefault(r["app"], [])) < 50:
                firsts[r["app"]].append(r)
    out: dict = {}
    for d in deployments:
        if d["engine"] != "vllm":
            continue                                   # SGLang's page hashes are not computed outside the engine
        spec = DeploymentSpec.from_dict(d)
        named = {}
        for app, rs in sorted(firsts.items()):
            depth = 0
            while len(rs) > 1 and all(len(r["chain"]) > depth and r["chain"][depth] == rs[0]["chain"][depth] for r in rs):
                depth += 1
            if depth == 0:
                continue
            tenant = rs[0]["tenant"]
            key = base64.b64decode(keys["tenants"][tenant]["current"]["key"])
            ids = prefix_ids(request_tokens(rs[0], block)[:depth * block], spec, key, salts.get(tenant))
            named[app] = {"tenant": tenant, "root": ids[depth - 1].hex()}
        out[d["name"]] = named
    return out


def keys_file(tenants: dict[str, str], filter_key: bool = False) -> dict:
    """Tenant name -> the cache salt its requests carry. Keys are random: this is a test."""
    b64 = lambda n: base64.b64encode(secrets.token_bytes(n)).decode()      # noqa: E731
    data = {"tenants": {t: {"current": {"version": 1, "key": b64(32)}} for t in tenants},
            "salt_map_key": b64(32), "salt_map": {}, "unsalted_tenant": None}
    if filter_key:
        data["filter_key"] = b64(32)                    # for the fleet's "computed before" filter
    digest = KeyRing(data).salt_digest
    data["salt_map"] = {digest(salt): tenant for tenant, salt in tenants.items()}
    return data


def make_pki(out: str, namespace: str) -> None:
    """A throwaway CA, the analyzer's server certificate, and client certificates for the collectors
    and adapters ("fhr3-agent") and for a report reader ("platform"). Test certificates, two days."""
    d = os.path.join(out, "pki")
    os.makedirs(d, exist_ok=True)

    def run(*args: str) -> None:
        subprocess.run(["openssl", *args], cwd=d, check=True, capture_output=True)

    with open(os.path.join(d, "ca.cnf"), "w") as f:
        f.write("[req]\ndistinguished_name = dn\nx509_extensions = v3_ca\nprompt = no\n[dn]\nCN = fhr3-test-ca\n"
                "[v3_ca]\nbasicConstraints = critical,CA:TRUE\nkeyUsage = critical,keyCertSign,cRLSign\n"
                "subjectKeyIdentifier = hash\n")
    with open(os.path.join(d, "server.ext"), "w") as f:
        f.write(f"basicConstraints = CA:FALSE\nsubjectAltName = DNS:fhr3-analyzer.{namespace}.svc,DNS:fhr3-analyzer,"
                "DNS:localhost,IP:127.0.0.1\n")
    with open(os.path.join(d, "client.ext"), "w") as f:
        f.write("basicConstraints = CA:FALSE\nextendedKeyUsage = clientAuth\n")
    run("ecparam", "-name", "prime256v1", "-genkey", "-noout", "-out", "ca.key")
    run("req", "-x509", "-new", "-sha256", "-key", "ca.key", "-out", "ca.crt", "-days", "2", "-config", "ca.cnf")
    for name, cn, ext in (("server", "fhr3-analyzer", "server.ext"), ("agent", "fhr3-agent", "client.ext"),
                          ("reader", "platform", "client.ext")):
        run("ecparam", "-name", "prime256v1", "-genkey", "-noout", "-out", f"{name}.key")
        run("req", "-new", "-sha256", "-key", f"{name}.key", "-out", f"{name}.csr", "-subj", f"/CN={cn}")
        run("x509", "-req", "-sha256", "-in", f"{name}.csr", "-CA", "ca.crt", "-CAkey", "ca.key", "-CAcreateserial",
            "-out", f"{name}.crt", "-days", "2", "-extfile", ext)


def source_tarball() -> bytes:
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tar:
        def keep(info: tarfile.TarInfo):
            return None if "__pycache__" in info.name or info.name.endswith(".pyc") else info
        tar.add(os.path.join(ROOT, "src", "fhr3"), arcname="src/fhr3", filter=keep)
        for script in ("live_driver.py", "live_apps.py", "live_enterprise.py", "live_trace.py", "event_dropper.py", "group_preflight.py"):
            tar.add(os.path.join(ROOT, "scripts", script), arcname=f"scripts/{script}")
    return buf.getvalue()


UNPACK = """\
  initContainers:
    - name: unpack
      image: {image}
      command: ["sh", "-c", "mkdir -p /opt/fhr3 && tar -xzf /src/fhr3-src.tgz -C /opt/fhr3 && ls /opt/fhr3/src/fhr3 >/dev/null"]
      volumeMounts:
        - {{ name: src, mountPath: /src }}
        - {{ name: opt, mountPath: /opt/fhr3 }}
"""

ANALYZER = """\
apiVersion: v1
kind: Pod
metadata:
  name: fhr3-analyzer
  namespace: {ns}
  labels: {{ app: fhr3-analyzer }}
spec:
  restartPolicy: Never
  nodeSelector: {{ node.kubernetes.io/instance-type: {node} }}
  tolerations: [{{ key: nvidia.com/gpu, operator: Exists, effect: NoSchedule }}]
{unpack}  containers:
    - name: analyzer
      image: {image}
      command: ["python3", "-m", "fhr3.cli", "analyzer", "--config", "/etc/fhr3/analyzer.json"]
      env:
        - {{ name: PYTHONPATH, value: /opt/fhr3/src }}
      ports: [{{ containerPort: 8080 }}]
      resources: {{ requests: {{ cpu: "1", memory: 1Gi }}, limits: {{ memory: 4Gi }} }}
      volumeMounts:
        - {{ name: opt, mountPath: /opt/fhr3 }}
        - {{ name: cfg, mountPath: /etc/fhr3 }}
  volumes:
    - {{ name: src, configMap: {{ name: fhr3-src }} }}
    - {{ name: cfg, configMap: {{ name: fhr3-config }} }}
    - {{ name: opt, emptyDir: {{}} }}
---
apiVersion: v1
kind: Service
metadata: {{ name: fhr3-analyzer, namespace: {ns} }}
spec:
  selector: {{ app: fhr3-analyzer }}
  ports: [{{ port: 8080, targetPort: 8080 }}]
"""

VLLM_WORKER = """\
---
apiVersion: v1
kind: Pod
metadata:
  name: p0-{name}
  namespace: {ns}
  labels: {{ app: fhr3-phase0-worker }}
spec:
  restartPolicy: Never
  nodeSelector: {{ node.kubernetes.io/instance-type: {node} }}
  tolerations: [{{ key: nvidia.com/gpu, operator: Exists, effect: NoSchedule }}]
{unpack}  containers:
    - name: vllm
      image: {engine_image}
      command: ["vllm", "serve", "{model}"]
      args:
        - --served-model-name=served
        - --host={host}
        - --port=8000
        - --block-size={block}
        - --num-gpu-blocks-override={gpu_blocks}
        - --gpu-memory-utilization=0.9
        - --max-model-len=4096
        - --prefix-caching-hash-algo=sha256_cbor
        - --enable-prompt-tokens-details
        # No "*" in the endpoint: vLLM's PUB socket connects to the collector, which binds.
        - >-
          --kv-events-config={{"enable_kv_cache_events": true, "publisher": "zmq",
          "endpoint": "tcp://127.0.0.1:5557", "replay_endpoint": "tcp://127.0.0.1:5657"}}
        - >-
          --kv-transfer-config={{"kv_connector": "OffloadingConnector", "kv_role": "kv_both",
          "kv_connector_extra_config": {{"cpu_bytes_to_use": {host_bytes}, "store_threshold": {threshold},
          "self_describing_kv_events": true, {policy}}}}}
{vllm_env}      resources:
        limits: {{ nvidia.com/gpu: 1, memory: 48Gi, ephemeral-storage: 40Gi }}
        requests: {{ cpu: "6", memory: 24Gi }}
      volumeMounts:
        - {{ name: shm, mountPath: /dev/shm }}
{vllm_mounts}    - name: collector
      image: {image}
      command: ["python3", "-m", "fhr3.cli", "collector"]
      env:
        - {{ name: PYTHONPATH, value: /opt/fhr3/src }}
        - {{ name: FHR3_DEPLOYMENT_FILE, value: /etc/fhr3/deployment-{name}.json }}
        - {{ name: FHR3_ANALYZER_URL, value: "http://fhr3-analyzer.{ns}.svc:8080" }}
        - {{ name: FHR3_REPLICA, valueFrom: {{ fieldRef: {{ fieldPath: metadata.name }} }} }}
        - {{ name: FHR3_EVENTS_PORT, value: "5557" }}
        - {{ name: FHR3_REPLAY_PORT, value: "5657" }}
        - {{ name: FHR3_HASH_FORM, value: "int64" }}
        - {{ name: FHR3_K_SESSIONS, value: "20" }}
        - {{ name: FHR3_KEYS_PATH, value: /var/run/secrets/fhr3/keys.json }}
        - {{ name: FHR3_CAPTURE_PATH, value: /work/capture.jsonl }}
        # A staging check only: the raw events, so the collector can be re-run offline.
        - {{ name: FHR3_EVENT_DUMP_PATH, value: /work/events.jsonl }}
        # 1 when the trace's last chunk is a partial block (the Mooncake traces); else 0.
        - {{ name: FHR3_TAIL_SLACK, value: "{tail_slack}" }}
{collector_env}      resources: {{ requests: {{ cpu: "1", memory: 1Gi }}, limits: {{ memory: 4Gi }} }}
      volumeMounts:
        - {{ name: opt, mountPath: /opt/fhr3 }}
        - {{ name: cfg, mountPath: /etc/fhr3 }}
        - {{ name: keys, mountPath: /var/run/secrets/fhr3, readOnly: true }}
        - {{ name: work, mountPath: /work }}
    - name: driver                      # idle; the trace replay is started in it with kubectl exec
      image: {image}
      command: ["sleep", "infinity"]
      resources: {{ requests: {{ cpu: "1", memory: 1Gi }}, limits: {{ memory: 4Gi }} }}
      volumeMounts:
        - {{ name: opt, mountPath: /opt/fhr3 }}
        - {{ name: work, mountPath: /work }}
{adapter}  volumes:
    - {{ name: src, configMap: {{ name: fhr3-src }} }}
    - {{ name: cfg, configMap: {{ name: fhr3-config }} }}
    - {{ name: keys, secret: {{ secretName: fhr3-keys }} }}
    - {{ name: opt, emptyDir: {{}} }}
    - {{ name: work, emptyDir: {{}} }}
    - {{ name: shm, emptyDir: {{ medium: Memory, sizeLimit: {shm_gi}Gi }} }}
{volumes}"""


SGLANG_WORKER = """\
---
apiVersion: v1
kind: Pod
metadata:
  name: p0-{name}
  namespace: {ns}
  labels: {{ app: fhr3-phase0-worker }}
spec:
  restartPolicy: Never
  nodeSelector: {{ node.kubernetes.io/instance-type: {node} }}
  tolerations: [{{ key: nvidia.com/gpu, operator: Exists, effect: NoSchedule }}]
{unpack}  containers:
    - name: sglang
      image: {sglang_image}
      command: ["python3", "-m", "sglang.launch_server"]
      args:
        - --model-path={model}
        - --served-model-name=served
        - --host={host}
        - --port=8000
        - --page-size={block}
        - --context-length=4096
        - --max-total-tokens={gpu_tokens}
        - --enable-cache-report
        - --enable-metrics                 # /metrics, which `fhr3 compare` and `fhr3 verify` read
{extra_args}        # No "*" in the endpoint: the PUB socket connects to the collector, which binds.
        - >-
          --kv-events-config={{"publisher": "zmq", "endpoint": "tcp://127.0.0.1:5557",
          "replay_endpoint": "tcp://127.0.0.1:5657"}}
      resources:
        limits: {{ nvidia.com/gpu: 1, memory: 48Gi, ephemeral-storage: 40Gi }}
        requests: {{ cpu: "6", memory: 24Gi }}
      volumeMounts:
        - {{ name: shm, mountPath: /dev/shm }}
{sglang_mounts}    - name: collector
      image: {image}
      command: ["python3", "-m", "fhr3.cli", "collector"]
      env:
        - {{ name: PYTHONPATH, value: /opt/fhr3/src }}
        - {{ name: FHR3_DEPLOYMENT_FILE, value: /etc/fhr3/deployment-{name}.json }}
        - {{ name: FHR3_ANALYZER_URL, value: "http://fhr3-analyzer.{ns}.svc:8080" }}
        - {{ name: FHR3_REPLICA, valueFrom: {{ fieldRef: {{ fieldPath: metadata.name }} }} }}
        - {{ name: FHR3_EVENTS_PORT, value: "5557" }}
        - {{ name: FHR3_REPLAY_PORT, value: "5657" }}
        - {{ name: FHR3_HASH_FORM, value: "int64" }}
        - {{ name: FHR3_K_SESSIONS, value: "20" }}
        - {{ name: FHR3_KEYS_PATH, value: /var/run/secrets/fhr3/keys.json }}
        - {{ name: FHR3_CAPTURE_PATH, value: /work/capture.jsonl }}
        - {{ name: FHR3_EVENT_DUMP_PATH, value: /work/events.jsonl }}
        - {{ name: FHR3_TAIL_SLACK, value: "{tail_slack}" }}
      resources: {{ requests: {{ cpu: "1", memory: 1Gi }}, limits: {{ memory: 4Gi }} }}
      volumeMounts:
        - {{ name: opt, mountPath: /opt/fhr3 }}
        - {{ name: cfg, mountPath: /etc/fhr3 }}
        - {{ name: keys, mountPath: /var/run/secrets/fhr3, readOnly: true }}
        - {{ name: work, mountPath: /work }}
    - name: driver
      image: {image}
      command: ["sleep", "infinity"]
      resources: {{ requests: {{ cpu: "1", memory: 1Gi }}, limits: {{ memory: 4Gi }} }}
      volumeMounts:
        - {{ name: opt, mountPath: /opt/fhr3 }}
        - {{ name: work, mountPath: /work }}
{adapter}  volumes:
    - {{ name: src, configMap: {{ name: fhr3-src }} }}
    - {{ name: cfg, configMap: {{ name: fhr3-config }} }}
    - {{ name: keys, secret: {{ secretName: fhr3-keys }} }}
    - {{ name: opt, emptyDir: {{}} }}
    - {{ name: work, emptyDir: {{}} }}
    - {{ name: shm, emptyDir: {{ medium: Memory, sizeLimit: 4Gi }} }}
{volumes}"""

# A staging tool between the engine's event publisher and the collector, to lose events on purpose.
DROPPER = """\
    - name: dropper
      image: {image}
      command: ["python3", "/opt/fhr3/scripts/event_dropper.py", "--listen-port", "5557", "--collector-port", "5559",
                "--drop-file", "/work/drop", "--stats", "/work/dropper.json"]
      resources: {{ requests: {{ cpu: "500m", memory: 256Mi }}, limits: {{ memory: 1Gi }} }}
      volumeMounts:
        - {{ name: opt, mountPath: /opt/fhr3 }}
        - {{ name: work, mountPath: /work }}
"""

# FHR's signal adapter in front of the engine (lever 3 on SGLang): it writes the session ID onto
# requests and calls /close_session when the application says a session has ended.
ADAPTER = """\
    - name: adapter
      image: {image}
      command: ["python3", "-m", "fhr3.cli", "adapter", "--config", "/etc/fhr3/adapter-{name}.json"]
      env:
        - {{ name: PYTHONPATH, value: /opt/fhr3/src }}
      resources: {{ requests: {{ cpu: "1", memory: 1Gi }}, limits: {{ memory: 4Gi }} }}
      volumeMounts:
        - {{ name: opt, mountPath: /opt/fhr3 }}
        - {{ name: cfg, mountPath: /etc/fhr3 }}
"""


# A shared filesystem for the storage tier, mounted in the engine pods and the store manager.
KV_VOLUME = """\
---
apiVersion: v1
kind: PersistentVolume
metadata: {{ name: fhr3-kv-{ns} }}
spec:
  capacity: {{ storage: 1200Gi }}
  accessModes: [ReadWriteMany]
  persistentVolumeReclaimPolicy: Retain          # deleting the claim never deletes the filesystem
  storageClassName: ""
  claimRef: {{ namespace: {ns}, name: fhr3-kv }}
  csi:
    driver: fsx.csi.aws.com
    volumeHandle: {handle}
    volumeAttributes: {{ dnsname: {dns}, mountname: {mountname} }}
---
apiVersion: v1
kind: PersistentVolumeClaim
metadata: {{ name: fhr3-kv, namespace: {ns} }}
spec:
  accessModes: [ReadWriteMany]
  storageClassName: ""
  volumeName: fhr3-kv-{ns}
  resources: {{ requests: {{ storage: 1200Gi }} }}
"""

# FHR's store manager beside a store, from FHR's own image.
STORE_MANAGER = """\
---
apiVersion: v1
kind: Pod
metadata:
  name: store-manager-{group}
  namespace: {ns}
spec:
  restartPolicy: Never
  nodeSelector: {{ node.kubernetes.io/instance-type: {node} }}
  tolerations: [{{ key: nvidia.com/gpu, operator: Exists, effect: NoSchedule }}]
  containers:
    - name: store-manager
      image: {fhr3_image}
      args: ["store-manager", "--config", "/etc/fhr3/store-{group}.json", "--interval", "30"]
      resources: {{ requests: {{ cpu: "1", memory: 1Gi }}, limits: {{ memory: 4Gi }} }}
      securityContext: {{ runAsUser: 0 }}       # the engine writes the store as root in this test
      volumeMounts:
        - {{ name: cfg, mountPath: /etc/fhr3 }}
        - {{ name: kv, mountPath: /mnt/fhr3-kv, subPath: {subpath} }}
  volumes:
    - {{ name: cfg, configMap: {{ name: fhr3-config }} }}
    - {{ name: kv, persistentVolumeClaim: {{ claimName: fhr3-kv }} }}
"""


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--out", required=True)
    p.add_argument("--namespace", default="fhr3-phase0")
    p.add_argument("--worker", action="append", default=[], metavar="NAME:THRESHOLD",
                   help="a vLLM worker and its store_threshold (0 = store everything); repeat")
    p.add_argument("--fleet", action="append", default=[], metavar="NAME:ROUTING:REPLICAS",
                   help="one deployment of several plain vLLM replicas (pods p0-NAME-0, p0-NAME-1, ...) that "
                        "report to the analyzer under one name. ROUTING is what the driver will do: roundrobin "
                        "or affinity (live_driver.py --routing prefix); repeat")
    p.add_argument("--gap-worker", action="append", default=[], metavar="NAME",
                   help="a plain vLLM worker with scripts/event_dropper.py between the engine and the collector: "
                        "writing a time into /work/drop in the pod loses events until that time, which tests the "
                        "collector's recovery from the engine's replay socket; repeat")
    p.add_argument("--gap-buffer-steps", type=int, default=600,
                   help="event batches a --gap-worker's engine keeps for replay")
    p.add_argument("--dp-worker", action="append", default=[], metavar="NAME:RANKS",
                   help="one vLLM pod with --data-parallel-size RANKS (one GPU per rank): several engine cores "
                        "behind one server, each publishing its own events; the collector listens to all; repeat")
    p.add_argument("--policy-worker", action="append", default=[], metavar="NAME",
                   help="a vLLM worker with the return-aware cache policy plug-in (lever 3); repeat")
    p.add_argument("--keep-answers", action="append", default=[], metavar="NAME",
                   help="a --worker or --policy-worker whose host tier also keeps the answers the model generates "
                        "(vLLM's offload_prompt_only turned off; by default vLLM writes only the prompt there); repeat")
    p.add_argument("--adapter-worker", action="append", default=[], metavar="NAME:MODE",
                   help="a vLLM worker with the cache policy and FHR's signal adapter in front. MODE: 'done' "
                        "(the application marks a conversation's end), 'learned' (no end marks: the adapter "
                        "sets each hold from the analyzer's profiles), or a number of seconds (a fixed hold); repeat")
    p.add_argument("--second-write-worker", action="append", default=[], metavar="NAME",
                   help="a vLLM worker whose file storage tier writes a chunk only on its second computation "
                        "(FHR's SecondWriteTier with the collector's filter); repeat")
    p.add_argument("--vllm-fhr-image", help="the vLLM image with FHR installed (deploy/Dockerfile.vllm). Without "
                                            "it the engine image is used with this source on PYTHONPATH")
    p.add_argument("--storage-worker", action="append", default=[], metavar="NAME[:GROUP]",
                   help="a vLLM worker with a file storage tier behind its host tier (lever 2). Workers "
                        "that name the same GROUP share one store and are replayed as one fleet; repeat")
    p.add_argument("--store-manager", action="append", default=[], metavar="GROUP:MAX_CHUNKS",
                   help="run FHR's store manager on a group's store (or a --second-write-worker's, by its name) "
                        "with this size budget; repeat")
    p.add_argument("--fhr3-image", help="FHR's own image, for the store manager")
    p.add_argument("--kv-fsx", metavar="HANDLE,DNSNAME,MOUNTNAME", help="the FSx filesystem the stores live on")
    p.add_argument("--kv-subpath", default="fhr3-test", help="folder on that filesystem; nothing outside it is touched")
    p.add_argument("--sglang-worker", action="append", default=[],
                   metavar="NAME[:WRITE_POLICY[:fhr|fhrlearned|storage[:GROUP]]]",
                   help="an SGLang worker. NAME alone: its GPU prefix cache only. With a write policy "
                        "(write_through, write_through_selective, write_back): a host tier of --host-chunks. "
                        "With :fhr as well: the session cache, and FHR's signal adapter in front (:fhrlearned: "
                        "the adapter also takes each session's expiry from the analyzer's profiles). With :storage "
                        "instead: SGLang's file storage backend behind the host tier, in a folder of --kv-fsx "
                        "limited to --sglang-storage-chunks. Workers that name the same GROUP are replicas of "
                        "one fleet behind round-robin routing; with :storage they share one folder, each limited "
                        "to an equal part of --sglang-storage-chunks; repeat")
    p.add_argument("--sglang-storage-chunks", type=int, default=16000,
                   help="size limit of an SGLang :storage worker's file backend, in chunks")
    p.add_argument("--sglang-image", default="lmsysorg/sglang:v0.5.23-runtime")
    p.add_argument("--image", default="vllm/vllm-openai:v0.34.0")
    p.add_argument("--node", default="REPLACE-WITH-INSTANCE-TYPE",
                   help="instance type the pods are placed on (the node label node.kubernetes.io/instance-type): name yours")
    p.add_argument("--model", default="Qwen/Qwen2.5-7B-Instruct")
    p.add_argument("--bytes-per-token", type=int, default=57344, help="KV bytes per token of the model")
    p.add_argument("--block", type=int, default=16)
    p.add_argument("--gpu-blocks", type=int, default=600)
    p.add_argument("--host-chunks", type=int, default=4000)
    p.add_argument("--tenant", action="append", default=[], metavar="TENANT=SALT")
    p.add_argument("--engine-host", default="127.0.0.1",
                   help="address plain --worker engines listen on; 0.0.0.0 lets a driver in one pod reach "
                        "several of them (a fleet behind a router)")
    p.add_argument("--tls", action="store_true",
                   help="run the analyzer with mutual TLS, as the design requires: a throwaway CA is made, "
                        "collectors and adapters present a client certificate, and only they may post records")
    p.add_argument("--apps-trace", metavar="PATH",
                   help="a trace that names applications (make_app_trace.py): register each application's "
                        "template with the analyzer under its name, so that profiles are served by name")
    p.add_argument("--shape", action="store_true", help="turn on the collectors' prompt-shape analysis")
    p.add_argument("--tail-slack", type=int, default=1,
                   help="chunks of a session's tail a returning turn may replace: 1 for a trace whose "
                        "last chunk is a partial block (the Mooncake traces), 0 for real prompts")
    a = p.parse_args(argv)

    os.makedirs(a.out, exist_ok=True)
    tenants = dict(t.split("=", 1) for t in (a.tenant or ["t-1=salt-of-t-1"]))
    host_bytes = a.host_chunks * a.block * a.bytes_per_token

    def write(name: str, data, binary: bool = False) -> None:
        with open(os.path.join(a.out, name), "wb" if binary else "w") as f:
            f.write(data if binary or isinstance(data, str) else json.dumps(data, indent=1))

    keys = keys_file(tenants, filter_key=bool(a.second_write_worker))
    write("keys.json", keys)
    deployments = []
    adapters = [(w.split(":")[0], w.split(":")[1]) for w in a.adapter_worker]
    for w in a.worker + [f"{n}:0" for n in a.gap_worker + a.policy_worker] + [f"{n}:0" for n, _ in adapters]:
        name, threshold = w.split(":")
        d = {"name": f"p0-{name}", "model_id": a.model, "engine": "vllm", "block_size": a.block,
             "hash_algo": "sha256_cbor", "bytes_per_token": a.bytes_per_token,
             "gpu_cache_tokens": a.gpu_blocks * a.block, "host_bytes": host_bytes,
             "admission_threshold": int(threshold), "replicas": 1}
        deployments.append(d)
        write(f"deployment-{name}.json", d)
    fleets = []
    for w in a.fleet:
        name, routing, n = w.split(":")
        if routing not in ("roundrobin", "affinity") or int(n) < 2:
            raise SystemExit(f"--fleet {w}: ROUTING is roundrobin or affinity, REPLICAS at least 2")
        fleets.append((name, int(n)))
        d = {"name": f"p0-{name}", "model_id": a.model, "engine": "vllm", "block_size": a.block,
             "hash_algo": "sha256_cbor", "bytes_per_token": a.bytes_per_token,
             "gpu_cache_tokens": a.gpu_blocks * a.block, "host_bytes": host_bytes,
             "admission_threshold": 0, "replicas": int(n), "routing": routing}
        deployments.append(d)
        write(f"deployment-{name}.json", d)
    dps = []
    for w in a.dp_worker:
        name, n = w.split(":")
        if int(n) < 2:
            raise SystemExit(f"--dp-worker {w}: RANKS at least 2")
        dps.append((name, int(n)))
        # One replica of several engine cores; each core has its own tiers of these sizes.
        d = {"name": f"p0-{name}", "model_id": a.model, "engine": "vllm", "block_size": a.block,
             "hash_algo": "sha256_cbor", "bytes_per_token": a.bytes_per_token,
             "gpu_cache_tokens": a.gpu_blocks * a.block, "host_bytes": host_bytes,
             "admission_threshold": 0, "replicas": 1, "data_parallel": int(n)}
        deployments.append(d)
        write(f"deployment-{name}.json", d)
    groups: dict[str, list[str]] = {}
    for w in a.storage_worker:
        name, group = (w.split(":") + [""])[:2]
        groups.setdefault(group or name, []).append(name)
    budgets = {g: int(n) for g, n in (m.split(":") for m in a.store_manager)}
    for group, members in groups.items():
        chunks = budgets.get(group, 64 * a.host_chunks * len(members))     # no budget: more than the trace can fill
        for name in members:
            d = {"name": f"p0-{name}", "model_id": a.model, "engine": "vllm", "block_size": a.block,
                 "hash_algo": "sha256_cbor", "bytes_per_token": a.bytes_per_token,
                 "gpu_cache_tokens": a.gpu_blocks * a.block, "host_bytes": host_bytes,
                 "storage_bytes": chunks * a.block * a.bytes_per_token, "storage_shared": len(members) > 1,
                 "replicas": len(members), "routing": "roundrobin"}
            deployments.append(d)
            write(f"deployment-{name}.json", d)
    for group, chunks in budgets.items():
        write(f"store-{group}.json", {"backend": "fs", "root": f"/mnt/fhr3-kv/{group}",
                                      "max_bytes": chunks * a.block * a.bytes_per_token, "low_watermark": 0.9,
                                      "min_age_s": 60, "atime_reliable": False,
                                      # one part in 16 per run, and a small share of the volume's metadata capacity
                                      "scan_shards": 16, "max_ops_per_s": 300, "workers": 32})
    for name in a.second_write_worker:
        d = {"name": f"p0-{name}", "model_id": a.model, "engine": "vllm", "block_size": a.block,
             "hash_algo": "sha256_cbor", "bytes_per_token": a.bytes_per_token,
             "gpu_cache_tokens": a.gpu_blocks * a.block, "host_bytes": host_bytes,
             # with --store-manager NAME:MAX_CHUNKS the store has that budget; otherwise more than the trace fills
             "storage_bytes": budgets.get(name, 64 * a.host_chunks) * a.block * a.bytes_per_token, "replicas": 1}
        deployments.append(d)
        write(f"deployment-{name}.json", d)
    for name, mode in adapters:
        cfg = {"engine": "vllm", "upstream_url": "http://127.0.0.1:8000", "listen_host": "127.0.0.1", "listen_port": 8080}
        if mode == "learned":
            cfg.update(analyzer_url=f"http://fhr3-analyzer.{a.namespace}.svc:8080", deployment=f"p0-{name}",
                       profile_refresh_s=30)
        elif mode != "done":
            cfg["default_expires_s"] = float(mode)
        write(f"adapter-{name}.json", cfg)
    sglang, sglang_storage, sglang_group = [], set(), {}
    members: dict[str, int] = {}
    for w in a.sglang_worker:
        group = (w.split(":") + ["", "", ""])[3]
        if group:
            members[group] = members.get(group, 0) + 1
    for w in a.sglang_worker:
        name, policy, mode, group = (w.split(":") + ["", "", ""])[:4]
        if (policy not in ("", "write_through", "write_through_selective", "write_back")
                or mode not in ("", "fhr", "fhrlearned", "storage") or (mode == "storage" and not policy)):
            raise SystemExit(f"--sglang-worker {w}: see --help")
        fhr = mode in ("fhr", "fhrlearned")
        sglang.append((name, policy, fhr))
        d = {"name": f"p0-{name}", "model_id": a.model, "engine": "sglang", "block_size": a.block,
             "hash_algo": "sglang-native", "hash_seed": "", "bytes_per_token": a.bytes_per_token,
             "gpu_cache_tokens": a.gpu_blocks * a.block, "host_bytes": host_bytes if policy else 0,
             "admission_threshold": 2 if policy == "write_through_selective" else 0, "replicas": 1}
        if mode == "storage":
            d["storage_bytes"] = a.sglang_storage_chunks * a.block * a.bytes_per_token
            sglang_storage.add(name)
        if group:
            sglang_group[name] = group
            d.update(replicas=members[group], routing="roundrobin")
            if mode == "storage":
                d["storage_shared"] = members[group] > 1
        deployments.append(d)
        write(f"deployment-{name}.json", d)
        if fhr:
            cfg = {"engine": "sglang", "upstream_url": "http://127.0.0.1:8000", "listen_host": "127.0.0.1",
                   "listen_port": 8080}
            if mode == "fhrlearned":
                cfg.update(analyzer_url=f"http://fhr3-analyzer.{a.namespace}.svc:8080", deployment=f"p0-{name}",
                           profile_refresh_s=30)
            write(f"adapter-{name}.json", cfg)
    if not deployments:
        raise SystemExit("give at least one --worker, --fleet or --sglang-worker")
    analyzer = {"host": "0.0.0.0", "port": 8080, "refresh_s": 30, "analyzer": {"k_sessions": 20},
                "deployments": deployments}
    if a.apps_trace:
        analyzer["apps"] = app_roots(a.apps_trace, deployments, keys, tenants, a.block)
    if a.tls:
        make_pki(a.out, a.namespace)
        analyzer.update(tls_cert="/etc/fhr3/tls/server.crt", tls_key="/etc/fhr3/tls/server.key",
                        tls_ca="/etc/fhr3/tls/ca.crt", agents=["fhr3-agent"], readers={"platform": ["*"]})
    else:
        analyzer["insecure_reports"] = True
    write("analyzer.json", analyzer)
    src = source_tarball()
    if len(src) > 700_000:
        raise SystemExit(f"source tarball is {len(src)} bytes: too large for a ConfigMap")
    write("fhr3-src.tgz", src, binary=True)

    def shm_gi(ranks: int = 1) -> int:
        """/dev/shm for a vLLM pod: the CPU tier lives there, once per engine core, plus headroom."""
        return -(-host_bytes * ranks // 2 ** 30) + 1

    unpack = UNPACK.format(image=a.image)
    manifest = ANALYZER.format(ns=a.namespace, node=a.node, image=a.image, unpack=unpack)
    unknown = set(a.keep_answers) - {w.split(":")[0] for w in a.worker} - set(a.policy_worker)
    if unknown:
        raise SystemExit(f"--keep-answers: not a --worker or --policy-worker: {sorted(unknown)}")

    def answers(name: str) -> str:
        return ', "offload_prompt_only": false' if name in a.keep_answers else ""

    for w in a.worker:
        name, threshold = w.split(":")
        manifest += VLLM_WORKER.format(shm_gi=shm_gi(), ns=a.namespace, node=a.node, image=a.image, unpack=unpack, name=name,
                                       model=a.model, block=a.block, gpu_blocks=a.gpu_blocks,
                                       host_bytes=host_bytes, threshold=int(threshold), tail_slack=a.tail_slack,
                                       policy='"eviction_policy": "lru"' + answers(name), vllm_env="", vllm_mounts="",
                                       collector_env="", host=a.engine_host, volumes="", engine_image=a.image, adapter="")
    for name, n in fleets:
        for i in range(n):
            pod = VLLM_WORKER.format(shm_gi=shm_gi(), ns=a.namespace, node=a.node, image=a.image, unpack=unpack, name=f"{name}-{i}",
                                     model=a.model, block=a.block, gpu_blocks=a.gpu_blocks, host_bytes=host_bytes,
                                     threshold=0, tail_slack=a.tail_slack, policy='"eviction_policy": "lru"',
                                     vllm_env="", vllm_mounts="", collector_env="", host="0.0.0.0", volumes="",
                                     engine_image=a.image, adapter="")
            manifest += pod.replace(f"deployment-{name}-{i}.json", f"deployment-{name}.json")
    for name in a.gap_worker:
        pod = VLLM_WORKER.format(shm_gi=shm_gi(), ns=a.namespace, node=a.node, image=a.image, unpack=unpack, name=name,
                                 model=a.model, block=a.block, gpu_blocks=a.gpu_blocks, host_bytes=host_bytes,
                                 threshold=0, tail_slack=a.tail_slack, policy='"eviction_policy": "lru"',
                                 vllm_env="", vllm_mounts="", host="127.0.0.1", volumes="", engine_image=a.image,
                                 collector_env="", adapter=DROPPER.format(image=a.image))
        # The engine still connects to 5557, where the dropper now listens; the collector moves to 5559.
        moved = '        - { name: FHR3_EVENTS_PORT, value: "5559" }\n'
        # A short replay buffer (vLLM's default is 10,000 batches, close to an hour of this traffic), so
        # that a hole of a few minutes is also longer than the engine can replay: both outcomes get tested.
        replay = '"replay_endpoint": "tcp://127.0.0.1:5657"}'
        if pod.count('        - { name: FHR3_EVENTS_PORT, value: "5557" }\n') != 1 or pod.count(replay) != 1:
            raise SystemExit("the vLLM worker template changed; update --gap-worker")
        pod = pod.replace(replay, replay[:-1] + f', "buffer_steps": {a.gap_buffer_steps}}}')
        manifest += pod.replace('        - { name: FHR3_EVENTS_PORT, value: "5557" }\n', moved)
    for name, n in dps:
        pod = VLLM_WORKER.format(shm_gi=shm_gi(n), ns=a.namespace, node=a.node, image=a.image, unpack=unpack, name=name,
                                 model=a.model, block=a.block, gpu_blocks=a.gpu_blocks, host_bytes=host_bytes,
                                 threshold=0, tail_slack=a.tail_slack, policy='"eviction_policy": "lru"',
                                 vllm_env="", vllm_mounts="", host="127.0.0.1", volumes="", engine_image=a.image,
                                 adapter="", collector_env=f'        - {{ name: FHR3_RANKS, value: "{n}" }}\n')
        for old_text, new_text in (
                ("        - --port=8000\n", f"        - --port=8000\n        - --data-parallel-size={n}\n"),
                ("limits: { nvidia.com/gpu: 1, memory: 48Gi,", f"limits: {{ nvidia.com/gpu: {n}, memory: {32 * n + 16}Gi,"),
                ('requests: { cpu: "6", memory: 24Gi }', f'requests: {{ cpu: "{4 * n + 2}", memory: {20 * n}Gi }}')):
            if pod.count(old_text) != 1:
                raise SystemExit("the vLLM worker template changed; update --dp-worker")
            pod = pod.replace(old_text, new_text)
        manifest += pod
    for group, members in groups.items():
        # What `fhr3 replay` prints for a storage row: vLLM's own file tier behind its CPU tier.
        tier = ('"eviction_policy": "lru", "spec_name": "TieringOffloadingSpec", "secondary_tiers": '
                f'[{{"type": "fs", "root_dir": "/mnt/fhr3-kv/{group}", "enable_kv_events": true, '
                f'"locality": "{"REMOTE" if len(members) > 1 else "LOCAL"}"}}]')
        for name in members:
            manifest += VLLM_WORKER.format(shm_gi=shm_gi(), 
                ns=a.namespace, node=a.node, image=a.image, unpack=unpack, name=name, model=a.model, block=a.block,
                gpu_blocks=a.gpu_blocks, host_bytes=host_bytes, threshold=0, tail_slack=a.tail_slack,
                policy=tier, vllm_env="", collector_env="", host="0.0.0.0",
                vllm_mounts=f"        - {{ name: kv, mountPath: /mnt/fhr3-kv, subPath: {a.kv_subpath} }}\n",
                volumes="    - { name: kv, persistentVolumeClaim: { claimName: fhr3-kv } }\n",
                engine_image=a.image, adapter="")
    # With FHR's own vLLM image the plug-ins are installed; otherwise this source is put on the path.
    fhr_engine = a.vllm_fhr_image or a.image
    on_path = "" if a.vllm_fhr_image else "        - { name: PYTHONPATH, value: /opt/fhr3/src }\n"
    for name in a.second_write_worker:
        tier = ('"eviction_policy": "lru", "spec_name": "TieringOffloadingSpec", "secondary_tiers": '
                '[{"type": "SecondWriteTier", "module_path": "fhr3.policy.vllm_second_write_tier", "inner": '
                f'{{"type": "fs", "root_dir": "/mnt/fhr3-kv/{name}", "enable_kv_events": true, "locality": "LOCAL"}}}}]')
        manifest += VLLM_WORKER.format(shm_gi=shm_gi(), 
            ns=a.namespace, node=a.node, image=a.image, engine_image=fhr_engine, unpack=unpack, name=name,
            model=a.model, block=a.block, gpu_blocks=a.gpu_blocks, host_bytes=host_bytes, threshold=0,
            tail_slack=a.tail_slack, policy=tier, host="127.0.0.1", adapter="",
            vllm_env=("      env:\n" + on_path +
                      f"        - {{ name: FHR3_DEPLOYMENT_FILE, value: /etc/fhr3/deployment-{name}.json }}\n"
                      "        - { name: FHR3_KEYS_PATH, value: /var/run/secrets/fhr3/keys.json }\n"
                      "        - { name: FHR3_SEEN_FILTER_PATH, value: /work/seen_filter.json }\n"),
            vllm_mounts=("        - { name: opt, mountPath: /opt/fhr3 }\n"
                         "        - { name: work, mountPath: /work }\n"
                         "        - { name: cfg, mountPath: /etc/fhr3 }\n"
                         "        - { name: keys, mountPath: /var/run/secrets/fhr3, readOnly: true }\n"
                         f"        - {{ name: kv, mountPath: /mnt/fhr3-kv, subPath: {a.kv_subpath} }}\n"),
            collector_env=("        - { name: FHR3_SEEN_FILTER_BITS, value: \"8388608\" }\n"
                           "        - { name: FHR3_SEEN_FILTER_PATH, value: /work/seen_filter.json }\n"),
            volumes="    - { name: kv, persistentVolumeClaim: { claimName: fhr3-kv } }\n")
    for name, mode in adapters:
        manifest += VLLM_WORKER.format(shm_gi=shm_gi(), 
            ns=a.namespace, node=a.node, image=a.image, engine_image=fhr_engine, unpack=unpack, name=name,
            model=a.model, block=a.block, gpu_blocks=a.gpu_blocks, host_bytes=host_bytes, threshold=0,
            tail_slack=a.tail_slack, host="127.0.0.1", volumes="",
            policy='"eviction_policy": "ReturnAwarePolicy", "cache_policy_module_path": "fhr3.policy.vllm_return_policy"',
            vllm_env=("      env:\n" + on_path +
                      "        - { name: FHR3_POLICY_PRIORS_PATH, value: /work/return_table.json }\n"
                      "        - { name: FHR3_POLICY_STATS_PATH, value: /work/policy_stats.json }\n"),
            vllm_mounts=("        - { name: opt, mountPath: /opt/fhr3 }\n"
                         "        - { name: work, mountPath: /work }\n"),
            collector_env=("        - { name: FHR3_RETURN_TABLE_PATH, value: /work/return_table.json }\n"
                           "        - { name: FHR3_POLICY_STATS_PATH, value: /work/policy_stats.json }\n"),
            adapter=ADAPTER.format(image=a.image, name=name))
    if groups or a.second_write_worker or sglang_storage:
        if not a.kv_fsx:
            raise SystemExit("a storage worker needs --kv-fsx")
        handle, dns, mountname = a.kv_fsx.split(",")
        manifest += KV_VOLUME.format(ns=a.namespace, handle=handle, dns=dns, mountname=mountname)
    for group in budgets:
        if not a.fhr3_image:
            raise SystemExit("--store-manager needs --fhr3-image")
        manifest += STORE_MANAGER.format(ns=a.namespace, node=a.node, group=group, fhr3_image=a.fhr3_image,
                                         subpath=a.kv_subpath)
    for name in a.policy_worker:
        # The settings `fhr3 replay` prints for the return-aware row. The policy runs inside
        # vLLM, so the engine container needs this source; it shares /work with the collector
        # for the return table (in) and its counters (out).
        manifest += VLLM_WORKER.format(shm_gi=shm_gi(), 
            ns=a.namespace, node=a.node, image=a.image, unpack=unpack, name=name, model=a.model, block=a.block,
            gpu_blocks=a.gpu_blocks, host_bytes=host_bytes, threshold=0, tail_slack=a.tail_slack,
            policy=('"eviction_policy": "ReturnAwarePolicy", "cache_policy_module_path": "fhr3.policy.vllm_return_policy"'
                    + answers(name)),
            vllm_env=("      env:\n"
                      "        - { name: PYTHONPATH, value: /opt/fhr3/src }\n"
                      "        - { name: FHR3_POLICY_PRIORS_PATH, value: /work/return_table.json }\n"
                      "        - { name: FHR3_POLICY_STATS_PATH, value: /work/policy_stats.json }\n"),
            vllm_mounts=("        - { name: opt, mountPath: /opt/fhr3 }\n"
                         "        - { name: work, mountPath: /work }\n"),
            collector_env=("        - { name: FHR3_RETURN_TABLE_PATH, value: /work/return_table.json }\n"
                           "        - { name: FHR3_POLICY_STATS_PATH, value: /work/policy_stats.json }\n"),
            host="127.0.0.1", volumes="", engine_image=fhr_engine, adapter="")
    for name, policy, fhr in sglang:
        extra = ""
        if policy:                                    # a host tier as large as the vLLM workers' CPU tier
            extra += ("        - --enable-hierarchical-cache\n"
                      f"        - --hicache-ratio={a.host_chunks / a.gpu_blocks:.4f}\n"
                      f"        - --hicache-write-policy={policy}\n")
        if fhr:
            extra += "        - --enable-session-radix-cache\n"
        mounts = volumes = ""
        if name in sglang_storage:
            # What `fhr3 replay` prints for an SGLang storage row: the file backend, which limits itself.
            group = sglang_group.get(name)
            cap = a.sglang_storage_chunks * a.block * a.bytes_per_token // (members[group] if group else 1)
            extra += ("        - --hicache-storage-backend=file\n"
                      "        - >-\n"
                      f'          --hicache-storage-backend-extra-config={{"file_storage_path":"/mnt/fhr3-kv/{group or name}",'
                      f'"max_size":{cap}}}\n')
            mounts = f"        - {{ name: kv, mountPath: /mnt/fhr3-kv, subPath: {a.kv_subpath} }}\n"
            volumes = "    - { name: kv, persistentVolumeClaim: { claimName: fhr3-kv } }\n"
        manifest += SGLANG_WORKER.format(ns=a.namespace, node=a.node, image=a.image, sglang_image=a.sglang_image,
                                         unpack=unpack, name=name, model=a.model, block=a.block,
                                         gpu_tokens=a.gpu_blocks * a.block, tail_slack=a.tail_slack,
                                         extra_args=extra, sglang_mounts=mounts, volumes=volumes,
                                         host="0.0.0.0" if name in sglang_group else "127.0.0.1",
                                         adapter=ADAPTER.format(image=a.image, name=name) if fhr else "")
    if a.tls:
        # The analyzer serves TLS and asks for a client certificate; the collectors (and an adapter that
        # reads profiles) present the agents' one. The reader's certificate is mounted beside it so that
        # reports can be fetched from a worker pod.
        manifest = manifest.replace("http://fhr3-analyzer.", "https://fhr3-analyzer.")
        manifest = manifest.replace(
            "        - { name: cfg, mountPath: /etc/fhr3 }\n  volumes:\n    - { name: src, configMap: { name: fhr3-src } }\n"
            "    - { name: cfg, configMap: { name: fhr3-config } }\n    - { name: opt, emptyDir: {} }\n",
            "        - { name: cfg, mountPath: /etc/fhr3 }\n        - { name: tls, mountPath: /etc/fhr3/tls, readOnly: true }\n"
            "  volumes:\n    - { name: src, configMap: { name: fhr3-src } }\n"
            "    - { name: cfg, configMap: { name: fhr3-config } }\n    - { name: opt, emptyDir: {} }\n"
            "    - { name: tls, secret: { secretName: fhr3-analyzer-tls } }\n", 1)
        manifest = manifest.replace(
            "        - { name: FHR3_KEYS_PATH, value: /var/run/secrets/fhr3/keys.json }\n        - { name: FHR3_CAPTURE_PATH",
            "        - { name: FHR3_KEYS_PATH, value: /var/run/secrets/fhr3/keys.json }\n"
            "        - { name: FHR3_TLS_CA, value: /etc/fhr3/client-tls/ca.crt }\n"
            "        - { name: FHR3_TLS_CERT, value: /etc/fhr3/client-tls/agent.crt }\n"
            "        - { name: FHR3_TLS_KEY, value: /etc/fhr3/client-tls/agent.key }\n        - { name: FHR3_CAPTURE_PATH")
        manifest = manifest.replace(
            "        - { name: keys, mountPath: /var/run/secrets/fhr3, readOnly: true }\n        - { name: work, mountPath: /work }\n",
            "        - { name: keys, mountPath: /var/run/secrets/fhr3, readOnly: true }\n"
            "        - { name: client-tls, mountPath: /etc/fhr3/client-tls, readOnly: true }\n        - { name: work, mountPath: /work }\n")
        manifest = manifest.replace(
            "    - { name: keys, secret: { secretName: fhr3-keys } }\n",
            "    - { name: keys, secret: { secretName: fhr3-keys } }\n    - { name: client-tls, secret: { secretName: fhr3-client-tls } }\n")
    if a.shape:
        slack = f'        - {{ name: FHR3_TAIL_SLACK, value: "{a.tail_slack}" }}\n'
        if slack not in manifest:
            raise SystemExit("the worker templates changed; update --shape")
        manifest = manifest.replace(slack, slack + '        - { name: FHR3_SHAPE, value: "1" }\n')
    write("phase0-live.yaml", manifest)
    names = ([w.split(":")[0] for w in a.worker] + a.gap_worker + [n for n, _ in fleets] + [n for n, _ in dps]
             + a.policy_worker
             + [n for m in groups.values() for n in m]
             + a.second_write_worker + [n for n, _ in adapters] + [n for n, _, _ in sglang])
    configs = " ".join(f"--from-file={a.out}/deployment-{n}.json" for n in names)
    configs += "".join(f" --from-file={a.out}/adapter-{n}.json" for n, _, fhr in sglang if fhr)
    configs += "".join(f" --from-file={a.out}/adapter-{n}.json" for n, _ in adapters)
    configs += "".join(f" --from-file={a.out}/store-{g}.json" for g in budgets)
    pki = f"{a.out}/pki"
    tls_secrets = "" if not a.tls else (
        f"$K -n {a.namespace} create secret generic fhr3-analyzer-tls --from-file={pki}/server.crt "
        f"--from-file={pki}/server.key --from-file={pki}/ca.crt\n"
        f"$K -n {a.namespace} create secret generic fhr3-client-tls --from-file={pki}/ca.crt --from-file={pki}/agent.crt "
        f"--from-file={pki}/agent.key --from-file={pki}/reader.crt --from-file={pki}/reader.key\n")
    write("apply.sh", f"""\
#!/bin/sh
# Usage: KUBECTL="kubectl --context <context>" sh apply.sh
set -e
K="${{KUBECTL:-kubectl}}"
$K create namespace {a.namespace}
$K -n {a.namespace} create configmap fhr3-src --from-file={a.out}/fhr3-src.tgz
$K -n {a.namespace} create configmap fhr3-config --from-file={a.out}/analyzer.json {configs}
$K -n {a.namespace} create secret generic fhr3-keys --from-file={a.out}/keys.json
{tls_secrets}$K apply -f {a.out}/phase0-live.yaml
""")
    print(f"wrote {a.out}: {len(src)} bytes of source, {len(deployments)} worker(s), tenants {sorted(tenants)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
