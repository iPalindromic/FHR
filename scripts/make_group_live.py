"""Manifests for a group of vLLM servers behind one address, for the enterprise-mix test.

    python3 make_group_live.py --out DIR --namespace NS [options]

Unlike make_phase0_live.py, which starts servers side by side to compare them, this starts several
servers that share one stream of traffic, as a production deployment does:

* ``g-0`` .. ``g-N``     vLLM, each on its own GPU, each with FHR's collector beside it
* ``fhr3-engines``       a Service over those servers (it spreads connections evenly at random)
* ``fhr3-router``        with ``--router``: the open-source vLLM router (vllm-project/production-stack)
                         in front of the servers, taking requests in turn (``roundrobin``) or keeping
                         those with the same ``x-fhr-route`` header on one server (``session``)
* ``fhr3-entry``         the one address the applications use: the router or the servers' Service,
                         or FHR's adapter in front of that (``--entry adapter``)
* ``fhr3-analyzer``      FHR's analyzer
* ``driver``             an idle pod from which scripts/live_enterprise.py is started with kubectl exec

Two scripts are written beside the manifest. ``apply.sh`` creates the group. ``start.sh`` starts
the traffic, and only after scripts/group_preflight.py has found every server and every copy of
the adapter with nothing in memory and nothing counted; the record of that check stays in the
driver pod as ``/work/preflight.json`` and belongs with the run's results.

The servers are configured as shipped unless options say otherwise: ``--policy fhr`` loads FHR's
cache policy, ``--keep-answers`` writes generated answers to host memory, and ``--store shared``
puts one file store on the shared filesystem behind every server's host memory.

The GPU cache is left at the size vLLM gives it; ``--gpu-cache-tokens`` only tells FHR's collector
and simulator what that size is (read it from a server's log after a first start).
"""

from __future__ import annotations

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import make_phase0_live as base  # noqa: E402

ENGINE = """\
---
apiVersion: v1
kind: Pod
metadata:
  name: g-{i}
  namespace: {ns}
  labels: {{ app: fhr3-group-engine }}
spec:
  hostname: g-{i}                     # with the headless Service: g-{i}.fhr3-pods.{ns}.svc, for the router
  subdomain: fhr3-pods
  restartPolicy: {restart}
  nodeSelector: {{ node.kubernetes.io/instance-type: {node} }}
  tolerations: [{{ key: nvidia.com/gpu, operator: Exists, effect: NoSchedule }}]
{unpack}{clean_store}  containers:
    - name: vllm
      image: {image}
      command: ["vllm", "serve", "{model}"]
      args:
        - --served-model-name={served}
        - --host=0.0.0.0
        - --port=8000
        - --block-size={block}
{gpu_override}        - --gpu-memory-utilization=0.9
        - --max-model-len={max_model_len}
        - --prefix-caching-hash-algo=sha256_cbor
        - --enable-prompt-tokens-details
        - >-
          --kv-events-config={{"enable_kv_cache_events": true, "publisher": "zmq",
          "endpoint": "tcp://127.0.0.1:5557", "replay_endpoint": "tcp://127.0.0.1:5657"}}
{transfer}{engine_args}      env:
{lmcache_env}        - {{ name: PYTHONPATH, value: /opt/fhr3/src }}
        - {{ name: FHR3_POLICY_PRIORS_PATH, value: /work/return_table.json }}
        - {{ name: FHR3_POLICY_STATS_PATH, value: /work/policy_stats.json }}
        - {{ name: FHR3_TIER_STATS_PATH, value: /work/tier_stats.json }}
{lifecycle}      ports: [{{ containerPort: 8000, name: engine }}]
      readinessProbe:
        httpGet: {{ path: /health, port: 8000 }}
        periodSeconds: 5
        failureThreshold: 120
      resources:
        limits: {{ nvidia.com/gpu: 1, memory: {mem_limit}Gi, ephemeral-storage: 40Gi }}
        requests: {{ cpu: "6", memory: {mem_request}Gi }}
      volumeMounts:
        - {{ name: shm, mountPath: /dev/shm }}
        - {{ name: opt, mountPath: /opt/fhr3 }}
        - {{ name: work, mountPath: /work }}
{kv_mount}    - name: collector
      image: {image}
      command: ["python3", "-m", "fhr3.cli", "collector"]
      env:
        - {{ name: PYTHONPATH, value: /opt/fhr3/src }}
        - {{ name: FHR3_DEPLOYMENT_FILE, value: /etc/fhr3/deployment-group.json }}
        - {{ name: FHR3_ANALYZER_URL, value: "http://fhr3-analyzer.{ns}.svc:8080" }}
        - {{ name: FHR3_REPLICA, valueFrom: {{ fieldRef: {{ fieldPath: metadata.name }} }} }}
        - {{ name: FHR3_EVENTS_PORT, value: "5557" }}
        - {{ name: FHR3_REPLAY_PORT, value: "5657" }}
        - {{ name: FHR3_HASH_FORM, value: "int64" }}
        - {{ name: FHR3_K_SESSIONS, value: "20" }}
        - {{ name: FHR3_KEYS_PATH, value: /var/run/secrets/fhr3/keys.json }}
        - {{ name: FHR3_CAPTURE_PATH, value: /work/capture.jsonl }}
        - {{ name: FHR3_TAIL_SLACK, value: "0" }}
        - {{ name: FHR3_SHAPE, value: "1" }}
        - {{ name: FHR3_RETURN_TABLE_PATH, value: /work/return_table.json }}
        - {{ name: FHR3_POLICY_STATS_PATH, value: /work/policy_stats.json }}
        - {{ name: FHR3_TIER_STATS_PATH, value: /work/tier_stats.json }}
        - {{ name: FHR3_ENGINE_METRICS_URL, value: "http://127.0.0.1:8000/metrics" }}
        - {{ name: FHR3_METRICS_PORT, value: "9464" }}
{collector_env}      ports: [{{ containerPort: 9464, name: fhr-metrics }}]
      resources: {{ requests: {{ cpu: "1", memory: 2Gi }}, limits: {{ memory: 8Gi }} }}
      volumeMounts:
        - {{ name: opt, mountPath: /opt/fhr3 }}
        - {{ name: cfg, mountPath: /etc/fhr3 }}
        - {{ name: keys, mountPath: /var/run/secrets/fhr3, readOnly: true }}
        - {{ name: work, mountPath: /work }}
{store_sidecar}  volumes:
    - {{ name: src, configMap: {{ name: fhr3-src }} }}
    - {{ name: cfg, configMap: {{ name: fhr3-config }} }}
    - {{ name: keys, secret: {{ secretName: fhr3-keys }} }}
    - {{ name: opt, emptyDir: {{}} }}
    - {{ name: work, emptyDir: {{}} }}
    - {{ name: shm, emptyDir: {{ medium: Memory, sizeLimit: {shm_gi}Gi }} }}
{kv_volume}"""

# With --store local and a budget: FHR's store manager beside each server, on that server's own store.
STORE_SIDECAR = """\
    - name: store-manager
      image: {image}
      command: ["python3", "-m", "fhr3.cli", "store-manager", "--config", "/etc/fhr3/store-group.json", "--interval", "30"]
      env:
        - {{ name: PYTHONPATH, value: /opt/fhr3/src }}
      resources: {{ requests: {{ cpu: "1", memory: 1Gi }}, limits: {{ memory: 2Gi }} }}
      securityContext: {{ runAsUser: 0 }}       # the server writes the store as root in this test
      volumeMounts:
        - {{ name: opt, mountPath: /opt/fhr3 }}
        - {{ name: cfg, mountPath: /etc/fhr3 }}
        - {{ name: kv, mountPath: /mnt/fhr3-kv }}
"""

STORE_MANAGER = """\
---
apiVersion: v1
kind: Pod
metadata:
  name: fhr3-store-manager
  namespace: {ns}
  labels: {{ app: fhr3-store-manager }}
spec:
  restartPolicy: Never
  nodeSelector: {{ node.kubernetes.io/instance-type: {node} }}
  tolerations: [{{ key: nvidia.com/gpu, operator: Exists, effect: NoSchedule }}]
{unpack}  containers:
    - name: store-manager
      image: {image}
      command: ["python3", "-m", "fhr3.cli", "store-manager", "--config", "/etc/fhr3/store-group.json", "--interval", "30"]
      env:
        - {{ name: PYTHONPATH, value: /opt/fhr3/src }}
      resources: {{ requests: {{ cpu: "1", memory: 1Gi }}, limits: {{ memory: 2Gi }} }}
      securityContext: {{ runAsUser: 0 }}       # the servers write the store as root in this test
      volumeMounts:
        - {{ name: opt, mountPath: /opt/fhr3 }}
        - {{ name: cfg, mountPath: /etc/fhr3 }}
        - {{ name: kv, mountPath: /mnt/fhr3-kv, subPath: {subpath} }}
  volumes:
    - {{ name: src, configMap: {{ name: fhr3-src }} }}
    - {{ name: cfg, configMap: {{ name: fhr3-config }} }}
    - {{ name: opt, emptyDir: {{}} }}
    - {{ name: kv, persistentVolumeClaim: {{ claimName: fhr3-kv }} }}
"""

SERVICES = """\
---
apiVersion: v1
kind: Service
metadata: {{ name: fhr3-engines, namespace: {ns} }}
spec:
  selector: {{ app: fhr3-group-engine }}
  ports: [{{ port: 8000, targetPort: 8000 }}]
---
apiVersion: v1
kind: Service
metadata: {{ name: fhr3-pods, namespace: {ns} }}
spec:
  clusterIP: None
  selector: {{ app: fhr3-group-engine }}
  ports: [{{ port: 8000, targetPort: 8000 }}]
---
apiVersion: v1
kind: Service
metadata: {{ name: fhr3-entry, namespace: {ns} }}
spec:
  selector: {{ app: {entry_app} }}
  ports: [{{ port: 8000, targetPort: {entry_port} }}]
"""

ADAPTER = """\
---
apiVersion: v1
kind: Pod
metadata:
  name: {name}
  namespace: {ns}
  labels: {{ app: fhr3-adapter }}
spec:
  restartPolicy: Never
  nodeSelector: {{ node.kubernetes.io/instance-type: {node} }}
  tolerations: [{{ key: nvidia.com/gpu, operator: Exists, effect: NoSchedule }}]
{unpack}  containers:
    - name: adapter
      image: {image}
      command: ["python3", "-m", "fhr3.cli", "adapter", "--config", "/etc/fhr3/adapter-group.json"]
      env:
        - {{ name: PYTHONPATH, value: /opt/fhr3/src }}
      ports: [{{ containerPort: 8080, name: fhr-adapter }}]
      resources: {{ requests: {{ cpu: "2", memory: 2Gi }}, limits: {{ memory: 8Gi }} }}
      volumeMounts:
        - {{ name: opt, mountPath: /opt/fhr3 }}
        - {{ name: cfg, mountPath: /etc/fhr3 }}
  volumes:
    - {{ name: src, configMap: {{ name: fhr3-src }} }}
    - {{ name: cfg, configMap: {{ name: fhr3-config }} }}
    - {{ name: opt, emptyDir: {{}} }}
"""

ROUTER_POD = """\
---
apiVersion: v1
kind: Pod
metadata:
  name: {name}
  namespace: {ns}
  labels: {{ app: fhr3-router }}
spec:
  serviceAccountName: fhr3-router
  restartPolicy: Never
  nodeSelector: {{ node.kubernetes.io/instance-type: {node} }}
  tolerations: [{{ key: nvidia.com/gpu, operator: Exists, effect: NoSchedule }}]
  containers:
    - name: router
      image: {router_image}
      command: ["/opt/venv/bin/vllm-router"]
      args:
        - --host=0.0.0.0
        - --port=8000
{discovery}{logic}      ports: [{{ containerPort: 8000 }}, {{ containerPort: 9000 }}, {{ containerPort: 9001 }}]
      resources: {{ requests: {{ cpu: "2", memory: 2Gi }}, limits: {{ memory: 8Gi }} }}
"""

ROUTER_SERVICE = """\
---
apiVersion: v1
kind: Service
metadata: {{ name: fhr3-router, namespace: {ns} }}
spec:
  selector: {{ app: fhr3-router }}
  ports:
    - {{ name: http, port: 8000, targetPort: 8000 }}
    - {{ name: lmcache-pull, port: 9000, targetPort: 9000 }}
    - {{ name: lmcache-reply, port: 9001, targetPort: 9001 }}
"""

DRIVER = """\
---
apiVersion: v1
kind: Pod
metadata:
  name: driver
  namespace: {ns}
spec:
  restartPolicy: Never
  nodeSelector: {{ node.kubernetes.io/instance-type: {node} }}
  tolerations: [{{ key: nvidia.com/gpu, operator: Exists, effect: NoSchedule }}]
{unpack}  containers:
    - name: driver                      # idle; the applications are started in it with kubectl exec
      image: {image}
      command: ["sleep", "infinity"]
      env:
        - {{ name: PYTHONPATH, value: /opt/fhr3/src }}
      resources: {{ requests: {{ cpu: "2", memory: 4Gi }}, limits: {{ memory: 16Gi }} }}
      volumeMounts:
        - {{ name: opt, mountPath: /opt/fhr3 }}
        - {{ name: work, mountPath: /work }}
  volumes:
    - {{ name: src, configMap: {{ name: fhr3-src }} }}
    - {{ name: opt, emptyDir: {{}} }}
    - {{ name: work, emptyDir: {{}} }}
"""


# A cap on what the namespace's containers may hold between them, so that nothing started here can exhaust the
# node. A container over its own limit is killed by the kernel on its own; a pod that would take the limits over
# the cap is refused. It comes first in the manifest: it must be in force before the first pod is created.
CAP = """\
---
apiVersion: v1
kind: LimitRange
metadata: {{ name: memory-cap, namespace: {ns} }}
spec:
  limits:
    - type: Container
      default: {{ memory: 2Gi }}
      defaultRequest: {{ memory: 256Mi }}
      max: {{ memory: {max}Gi }}
---
apiVersion: v1
kind: ResourceQuota
metadata: {{ name: memory-cap, namespace: {ns} }}
spec:
  hard:
    limits.memory: {cap}Gi
"""


# The scrape jobs for FHR, as any Prometheus-compatible scraper takes them (Prometheus itself, the
# OpenTelemetry Collector's prometheus receiver, the CloudWatch agent). Targets are found by the
# names of container ports, so nothing has to be listed by hand:
#   fhr-adapter  -> FHR's adapter, /fhr/metrics   (per application: what FHR did, and the reuse the server reported)
#   fhr-metrics  -> FHR's collector beside each server, /metrics   (FHR's cache policy in that server)
#   engine       -> the server's own /metrics (vLLM or SGLang), for the same dashboard
SCRAPE_JOBS = """\
      - job_name: fhr-adapter
        metrics_path: /fhr/metrics
        params: {{ format: [prometheus] }}
        kubernetes_sd_configs: [{{ role: pod, namespaces: {{ names: [{ns}] }} }}]
        relabel_configs:
          - {{ source_labels: [__meta_kubernetes_pod_container_port_name], regex: fhr-adapter, action: keep }}
          - {{ source_labels: [__meta_kubernetes_namespace], target_label: namespace }}
          - {{ source_labels: [__meta_kubernetes_pod_name], target_label: pod }}
      - job_name: fhr-collector
        kubernetes_sd_configs: [{{ role: pod, namespaces: {{ names: [{ns}] }} }}]
        relabel_configs:
          - {{ source_labels: [__meta_kubernetes_pod_container_port_name], regex: fhr-metrics, action: keep }}
          - {{ source_labels: [__meta_kubernetes_namespace], target_label: namespace }}
          - {{ source_labels: [__meta_kubernetes_pod_name], target_label: pod }}
      - job_name: engine
        kubernetes_sd_configs: [{{ role: pod, namespaces: {{ names: [{ns}] }} }}]
        relabel_configs:
          - {{ source_labels: [__meta_kubernetes_pod_container_port_name], regex: engine, action: keep }}
          - {{ source_labels: [__meta_kubernetes_namespace], target_label: namespace }}
          - {{ source_labels: [__meta_kubernetes_pod_name], target_label: pod }}
"""

PROMETHEUS = """\
---
apiVersion: v1
kind: ServiceAccount
metadata: {{ name: fhr3-prometheus, namespace: {ns} }}
---
apiVersion: rbac.authorization.k8s.io/v1
kind: Role
metadata: {{ name: fhr3-prometheus, namespace: {ns} }}
rules: [{{ apiGroups: [""], resources: [pods], verbs: [get, list, watch] }}]
---
apiVersion: rbac.authorization.k8s.io/v1
kind: RoleBinding
metadata: {{ name: fhr3-prometheus, namespace: {ns} }}
roleRef: {{ apiGroup: rbac.authorization.k8s.io, kind: Role, name: fhr3-prometheus }}
subjects: [{{ kind: ServiceAccount, name: fhr3-prometheus, namespace: {ns} }}]
---
apiVersion: v1
kind: ConfigMap
metadata: {{ name: fhr3-prometheus, namespace: {ns} }}
data:
  prometheus.yml: |
    global: {{ scrape_interval: 15s }}
    scrape_configs:
{jobs}---
apiVersion: v1
kind: Pod
metadata:
  name: fhr3-prometheus
  namespace: {ns}
  labels: {{ app: fhr3-prometheus }}
spec:
  serviceAccountName: fhr3-prometheus
  restartPolicy: Never
  nodeSelector: {{ node.kubernetes.io/instance-type: {node} }}
  tolerations: [{{ key: nvidia.com/gpu, operator: Exists, effect: NoSchedule }}]
  containers:
    - name: prometheus                  # a stock Prometheus: what FHR's metrics have to work with
      image: {prometheus_image}
      args: ["--config.file=/etc/prometheus/prometheus.yml", "--storage.tsdb.path=/prometheus", "--web.listen-address=:9090"]
      ports: [{{ containerPort: 9090 }}]
      resources: {{ requests: {{ cpu: "500m", memory: 1Gi }}, limits: {{ memory: 4Gi }} }}
      volumeMounts:
        - {{ name: cfg, mountPath: /etc/prometheus }}
        - {{ name: data, mountPath: /prometheus }}
  volumes:
    - {{ name: cfg, configMap: {{ name: fhr3-prometheus }} }}
    - {{ name: data, emptyDir: {{}} }}
---
apiVersion: v1
kind: Service
metadata: {{ name: fhr3-prometheus, namespace: {ns} }}
spec:
  selector: {{ app: fhr3-prometheus }}
  ports: [{{ port: 9090, targetPort: 9090 }}]
"""


ROUTER_RBAC = """\
---
apiVersion: rbac.authorization.k8s.io/v1
kind: Role
metadata: {{ name: fhr3-router, namespace: {ns} }}
rules: [{{ apiGroups: [""], resources: [pods, services, endpoints], verbs: [get, list, watch] }}]
---
apiVersion: rbac.authorization.k8s.io/v1
kind: RoleBinding
metadata: {{ name: fhr3-router, namespace: {ns} }}
roleRef: {{ apiGroup: rbac.authorization.k8s.io, kind: Role, name: fhr3-router }}
subjects: [{{ kind: ServiceAccount, name: fhr3-router, namespace: {ns} }}]
"""


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--out", required=True)
    p.add_argument("--namespace", required=True)
    p.add_argument("--servers", type=int, default=4)
    p.add_argument("--entry", choices=["direct", "adapter"], default="direct",
                   help="direct: applications reach the router, or the servers' Service without one. adapter: FHR's "
                        "adapter stands in front of that")
    p.add_argument("--cache", choices=["native", "lmcache"], default="native",
                   help="native: vLLM's own offloading to host memory (what FHR's cache policy plugs into). lmcache: LMCache "
                        "inside vLLM with its controller in the router, which the router's kvaware and loadaware rules need")
    p.add_argument("--lmcache-connector", choices=["default", "dynamic"], default="default",
                   help="with --cache lmcache: vLLM's connector name for LMCache, or LMCache's own connector class")
    p.add_argument("--served-name", default="served",
                   help="the model name the servers answer to. The router's kvaware and loadaware rules load a tokenizer by "
                        "this name, so give them the model's real name")
    p.add_argument("--router", choices=["none", "roundrobin", "session", "prefixaware", "kvaware", "loadaware"], default="none",
                   help="put the open-source vLLM router in front of the servers. roundrobin: its default. session: "
                        "affinity on the header x-fhr-route, which FHR's adapter sets (needs --entry adapter). "
                        "prefixaware: the router's own prefix routing")
    p.add_argument("--router-image", default="lmcache/lmstack-router:latest")
    p.add_argument("--router-log-level", default="", help="the router's --log-level, for example debug, to see how it placed each request")
    p.add_argument("--routers", type=int, default=1, help="copies of the router behind its one address; each request reaches one at random")
    p.add_argument("--prefix-min-match", type=int, default=0,
                   help="with --router prefixaware: the router's --prefix-min-match-length, in characters. A request whose longest "
                        "match is shorter goes to the least busy server instead of the server that holds the match")
    p.add_argument("--host-gib", type=float, default=16.0, help="host memory for saved text per server; 0 for none")
    p.add_argument("--policy", choices=["lru", "arc", "fhr", "reuse"], default="lru",
                   help="what orders eviction from host memory: vLLM's own lru or arc; fhr, the retention policy of FHR 3.0.1 "
                        "(will the conversation return); reuse, the policy of FHR 3.1 (will the block be loaded again by any request)")
    p.add_argument("--keep-answers", action="store_true", help="also write generated answers to host memory")
    p.add_argument("--store", choices=["none", "shared", "local"], default="none",
                   help="shared: one file store on the shared filesystem behind every server's host memory. local: a file store "
                        "of each server's own on its node's disk (an emptyDir volume, gone with the pod), behind its host memory")
    p.add_argument("--store-host-dir", default="",
                   help="with --store local: keep each server's store in a directory of its own under this path on the node (a hostPath "
                        "volume) and not in an emptyDir, which lands on the node's default volume. For a node disk that pods do not get "
                        "by themselves, such as an instance-store NVMe. The directory is emptied before the engine starts")
    p.add_argument("--no-store-refusals", action="store_true",
                   help="with --policy reuse and a store: FHR 3.1's policy never refuses a store to host memory "
                        "(FHR3_POLICY_REFUSE_STORES=0). vLLM brings a KV block back from the store through host memory by the "
                        "same call as a store, so a refusal there makes the pod compute a block it holds on disk")
    p.add_argument("--store-index", action="store_true",
                   help="with a store: FHR's tier plug-in answers lookups from an index in memory instead of asking the file system")
    p.add_argument("--store-guard-ms", type=float, default=0.0,
                   help="with a store: FHR's tier plug-in stops fetching while a chunk comes back slower than this many "
                        "milliseconds (the time the GPU takes to compute one); 0: no guard")
    p.add_argument("--engine-arg", action="append", default=[], metavar="ARG",
                   help="a further argument for vllm serve, for example --engine-arg=--cache-aware-admission-window=16")
    p.add_argument("--engine-restarts", action="store_true",
                   help="restart a server's containers when they exit (restartPolicy Always), to test what a restarted "
                        "engine finds in its store; without it a server that exits stays down, so that a run cannot hide it")
    p.add_argument("--keep-stale-shm", action="store_true",
                   help="with --engine-restarts: do not remove the file an earlier engine left in /dev/shm (to show the fault)")
    p.add_argument("--adapter-set", action="append", default=[], metavar="KEY=VALUE",
                   help="with --entry adapter: a further setting of FHR's adapter, the value as JSON: learn_returns=true, "
                        "text_session_ids='\"beginning\"', capture_path='\"/work/capture.jsonl\"'")
    p.add_argument("--unsalted-tenant", default="", metavar="TENANT",
                   help="count requests that carry no cache salt for this tenant (one of --tenant, or t-1). Without it the "
                        "collector cannot charge such requests to anyone and the report has no rows for them; a replayed "
                        "production trace sends no salt")
    p.add_argument("--fleet-filter", action="store_true",
                   help="every collector keeps the group's filter of KV blocks computed before, so that the report can say "
                        "which tokens a server computed that another server of the group had computed (cause: routed elsewhere)")
    p.add_argument("--kv-fsx", metavar="HANDLE,DNSNAME,MOUNTNAME", help="the FSx filesystem the store lives on")
    p.add_argument("--kv-subpath", default="fhr3-group", help="folder on that filesystem; nothing outside it is touched")
    p.add_argument("--store-write", choices=["all", "second"], default="all",
                   help="with --store shared. all: every block that host memory stores is also written to the store (vLLM's own "
                        "file tier). second: a block is written only once the group has computed it before (FHR's SecondWriteTier "
                        "with the analyzer's filter), which FHR recommends when writing everything is more than the disk can take")
    p.add_argument("--store-budget-gib", type=float, default=0.0,
                   help="with --store shared: run FHR's store manager on the store and keep it under this many GiB; 0 for no manager")
    p.add_argument("--gpu-blocks", type=int, default=0, help="override vLLM's own GPU cache size; 0 leaves it alone")
    p.add_argument("--gpu-cache-tokens", type=int, default=96000,
                   help="the GPU cache size to tell FHR about when vLLM chooses it (see a server's log)")
    p.add_argument("--max-model-len", type=int, default=8192)
    p.add_argument("--image", default="vllm/vllm-openai:v0.34.0")
    p.add_argument("--node", default="REPLACE-WITH-INSTANCE-TYPE",
                   help="instance type the pods are placed on (the node label node.kubernetes.io/instance-type): name yours")
    p.add_argument("--model", default="Qwen/Qwen2.5-7B-Instruct")
    p.add_argument("--bytes-per-token", type=int, default=57344)
    p.add_argument("--block", type=int, default=16)
    p.add_argument("--tenant", action="append", default=[], metavar="TENANT=SALT")
    p.add_argument("--adapters", type=int, default=1,
                   help="with --entry adapter: copies of the adapter behind the one address. Each request reaches one "
                        "of them at random, as behind any load balancer")
    p.add_argument("--observe", action="store_true",
                   help="add a stock Prometheus that scrapes FHR's adapter, FHR's collectors and the servers, to check "
                        "FHR's metrics with the tool operators use")
    p.add_argument("--prometheus-image", default="prom/prometheus:v2.55.1")
    p.add_argument("--no-route-key", action="store_true",
                   help="FHR's adapter gives the router no routing key: for a router that decides the server by itself (prefix-aware "
                        "routing) with FHR's cache rule in the servers. The adapter still names each request's conversation for that rule")
    p.add_argument("--memory-cap-gib", type=int, default=0,
                   help="put a memory cap on the namespace: a LimitRange (a container that states no limit gets 2 GiB) and a "
                        "ResourceQuota (all limits together may not exceed this many GiB), and size the containers to fit "
                        "under it. For a node whose memory must not be exhausted whatever a container does; 0 for no cap")
    p.add_argument("--adapter-expires-s", type=float, default=None,
                   help="with --entry adapter: a fixed time limit for sessions; without it the adapter uses what the "
                        "analyzer has learned for each application")
    a = p.parse_args(argv)
    if a.store == "shared" and not a.kv_fsx:
        raise SystemExit("--store shared needs --kv-fsx")
    if a.store == "none" and (a.store_write != "all" or a.store_budget_gib):
        raise SystemExit("--store-write and --store-budget-gib are settings of a store: give --store")
    if a.store != "none" and a.host_gib <= 0:
        raise SystemExit("--store puts the store behind host memory: give --host-gib")
    if a.store == "local" and a.store_write == "second":
        raise SystemExit("--store-write second needs the group's filter, which is built for --store shared")
    if a.no_store_refusals and (a.policy != "reuse" or a.store == "none"):
        raise SystemExit("--no-store-refusals is a setting of FHR 3.1's policy with a store behind host memory: give --policy reuse and --store")
    if a.store_host_dir and a.store != "local":
        raise SystemExit("--store-host-dir is where a local store is kept: give --store local")
    if a.store == "none" and (a.store_index or a.store_guard_ms):
        raise SystemExit("--store-index and --store-guard-ms are settings of a store: give --store")
    if a.adapter_set and a.entry != "adapter":
        raise SystemExit("--adapter-set is a setting of FHR's adapter: give --entry adapter")
    if a.policy in ("fhr", "reuse") and a.host_gib <= 0:
        raise SystemExit("--policy fhr orders eviction from host memory: give --host-gib")
    if a.router == "session" and a.entry != "adapter":
        raise SystemExit("--router session routes on the header FHR's adapter sets: give --entry adapter")
    if a.router == "session" and a.no_route_key:
        raise SystemExit("--router session needs FHR's routing key: do not give --no-route-key")
    if a.no_route_key and a.entry != "adapter":
        raise SystemExit("--no-route-key is a setting of FHR's adapter: give --entry adapter")

    os.makedirs(a.out, exist_ok=True)
    tenants = dict(t.split("=", 1) for t in (a.tenant or ["t-1=salt-of-t-1", "t-2=salt-of-t-2"]))
    host_bytes = int(a.host_gib * 2 ** 30) // (a.block * a.bytes_per_token) * (a.block * a.bytes_per_token)

    def write(name: str, data, binary: bool = False) -> None:
        with open(os.path.join(a.out, name), "wb" if binary else "w") as f:
            f.write(data if binary or isinstance(data, str) else json.dumps(data, indent=1))

    second = a.store == "shared" and a.store_write == "second"
    keys = base.keys_file(tenants, filter_key=second or a.fleet_filter)       # the filter of blocks computed before is keyed
    if a.unsalted_tenant:
        if a.unsalted_tenant not in tenants:
            raise SystemExit(f"--unsalted-tenant {a.unsalted_tenant}: not one of the tenants ({', '.join(tenants)})")
        keys["unsalted_tenant"] = a.unsalted_tenant
    write("keys.json", keys)
    deployment = {"name": "group", "model_id": a.model, "engine": "vllm", "block_size": a.block, "hash_algo": "sha256_cbor",
                  "bytes_per_token": a.bytes_per_token,
                  "gpu_cache_tokens": a.gpu_blocks * a.block if a.gpu_blocks else a.gpu_cache_tokens,
                  "host_bytes": host_bytes, "admission_threshold": 0, "replicas": a.servers, "routing": "random"}
    store_bytes = int(a.store_budget_gib * 2 ** 30)
    if a.store == "shared":
        # without a budget: more than a run can fill
        deployment.update(storage_bytes=store_bytes or 64 * host_bytes * a.servers, storage_shared=True)
    write("deployment-group.json", deployment)
    write("analyzer.json", {"host": "0.0.0.0", "port": 8080, "refresh_s": 30, "analyzer": {"k_sessions": 20},
                            "deployments": [deployment], "insecure_reports": True})
    configs = ["analyzer.json", "deployment-group.json"]
    if store_bytes:
        # The store manager examines one part of the store in 16 per run and keeps to a small share of the volume's
        # metadata capacity, as on a network filesystem it must. A store on the node's own disk has no
        # such limit: there every part is examined each run.
        local = a.store == "local"
        write("store-group.json", {"backend": "fs", "root": "/mnt/fhr3-kv/store", "max_bytes": store_bytes, "low_watermark": 0.9,
                                   "min_age_s": 60, "atime_reliable": False, "scan_shards": 1 if local else 16,
                                   "max_ops_per_s": 5000 if local else 300, "workers": 8 if local else 32})
        configs.append("store-group.json")
    if a.entry == "adapter":
        behind = "fhr3-engines" if a.router == "none" else "fhr3-router"
        cfg = {"engine": "vllm", "upstream_url": f"http://{behind}.{a.namespace}.svc:8000", "listen_host": "0.0.0.0",
               "listen_port": 8080, "upstream_new_connection_per_request": a.router == "none"}
        if a.no_route_key:
            cfg["route_header"] = ""            # the router's own rule decides the server; FHR only informs the servers' cache
        if a.adapter_expires_s is not None:
            cfg["default_expires_s"] = a.adapter_expires_s
        else:
            cfg.update(analyzer_url=f"http://fhr3-analyzer.{a.namespace}.svc:8080", deployment="group", profile_refresh_s=30)
        for pair in a.adapter_set:
            key, _, value = pair.partition("=")
            try:
                cfg[key] = json.loads(value)
            except ValueError:
                raise SystemExit(f"--adapter-set {pair}: the value must be JSON (true, 4096, \"text\")")
        write("adapter-group.json", cfg)
        configs.append("adapter-group.json")
    src = base.source_tarball()
    if len(src) > 700_000:
        raise SystemExit(f"source tarball is {len(src)} bytes: too large for a ConfigMap")
    write("fhr3-src.tgz", src, binary=True)

    extra = []
    if a.host_gib > 0:
        extra.append(f'"cpu_bytes_to_use": {host_bytes}, "store_threshold": 0, "self_describing_kv_events": true')
        if a.policy == "fhr":
            extra.append('"eviction_policy": "ReturnAwarePolicy", "cache_policy_module_path": "fhr3.policy.vllm_return_policy"')
        elif a.policy == "reuse":
            extra.append('"eviction_policy": "ReuseAwarePolicy", "cache_policy_module_path": "fhr3.policy.vllm_reuse_policy"')
        else:
            extra.append(f'"eviction_policy": "{a.policy}"')
        if a.keep_answers:
            extra.append('"offload_prompt_only": false')
        if a.store != "none":
            locality = "REMOTE" if a.store == "shared" else "LOCAL"
            fs = f'{{"type": "fs", "root_dir": "/mnt/fhr3-kv/store", "enable_kv_events": true, "locality": "{locality}"}}'
            tier = fs
            if second or a.store_index or a.store_guard_ms:
                # FHR's tier plug-in around vLLM's file tier: it decides what is written, answers lookups from an index
                # in memory, and stops fetching while the store is slower than the GPU.
                more = "" if second else ', "write": "all"'
                if a.store_index:
                    more += ', "index": true'
                    if store_bytes:
                        # As `fhr3 room` and `fhr3 replay` print it: the index names a fifth more KV blocks than the store's
                        # budget holds, and drops the ones written longest ago, which the store manager deletes first.
                        more += f', "index_max_chunks": {max(1000, int(1.2 * store_bytes / (a.bytes_per_token * a.block)))}'
                if a.store_guard_ms:
                    more += f', "gpu_compute_ms_per_chunk": {a.store_guard_ms:g}'
                tier = f'{{"type": "SecondWriteTier", "module_path": "fhr3.policy.vllm_second_write_tier", "inner": {fs}{more}}}'
            extra.append(f'"spec_name": "TieringOffloadingSpec", "secondary_tiers": [{tier}]')
        transfer = ('        - >-\n          --kv-transfer-config={"kv_connector": "OffloadingConnector", "kv_role": "kv_both",\n'
                    '          "kv_connector_extra_config": {' + ", ".join(extra) + "}}\n")
    else:
        transfer = ""
    lmcache_env = ""
    if a.cache == "lmcache":
        # The stock image vllm/vllm-openai:v0.34.0 carries LMCache 0.5.7, and the two do not work together in-process:
        # vLLM's own connector name imports a module that LMCache no longer has, vLLM's bundled copy fails to import,
        # and LMCache's own class ("dynamic") stops the engine on the first request ("unsupported vLLM version").
        # Give --image an image whose vLLM and LMCache match, such as LMCache's own lmcache/vllm-openai.
        # The KV cache SageMaker HyperPod's inference operator configures (kvCacheSpec): LMCache inside vLLM, with
        # host memory as its first tier. Its controller, which KV-aware routing asks where a prompt is cached,
        # runs inside the router.
        if a.lmcache_connector == "dynamic":
            transfer = ('        - >-\n          --kv-transfer-config={"kv_connector": "LMCacheConnectorV1Dynamic", "kv_role": "kv_both",\n'
                        '          "kv_connector_module_path": "lmcache.integration.vllm.lmcache_connector_v1"}\n')
        else:
            transfer = '        - >-\n          --kv-transfer-config={"kv_connector": "LMCacheConnectorV1", "kv_role": "kv_both"}\n'
        pairs = [("LMCACHE_CHUNK_SIZE", "256"), ("LMCACHE_LOCAL_CPU", "True"), ("LMCACHE_MAX_LOCAL_CPU_SIZE", str(a.host_gib)),
                 ("LMCACHE_ENABLE_CONTROLLER", "True"), ("LMCACHE_CONTROLLER_PULL_URL", f"fhr3-router.{a.namespace}.svc.cluster.local:9000"),
                 ("LMCACHE_CONTROLLER_REPLY_URL", f"fhr3-router.{a.namespace}.svc.cluster.local:9001"), ("LMCACHE_LMCACHE_WORKER_PORTS", "8001"),
                 ("LMCACHE_TRACK_USAGE", "false")]          # LMCache reports usage to its makers by default: not from a test
        lmcache_env = ("        - { name: LMCACHE_LMCACHE_INSTANCE_ID, valueFrom: { fieldRef: { fieldPath: metadata.name } } }\n"
                       + "".join(f'        - {{ name: {k}, value: "{v}" }}\n' for k, v in pairs))
    if a.no_store_refusals:
        lmcache_env += '        - { name: FHR3_POLICY_REFUSE_STORES, value: "0" }\n'
    shared = a.store == "shared"
    kv_mount = f"        - {{ name: kv, mountPath: /mnt/fhr3-kv, subPath: {a.kv_subpath} }}\n" if shared else ""
    if a.store == "local":
        kv_mount = "        - { name: kv, mountPath: /mnt/fhr3-kv }\n"
    collector_env = ""
    if a.fleet_filter and not second:
        collector_env = '        - { name: FHR3_SEEN_FILTER_BITS, value: "16777216" }\n'
    if second or (a.store != "none" and a.store_index):
        # FHR's tier inside the server needs the deployment description for both: it says which chunks are comparable,
        # for the filter and for the index's manifest. Without that file the tier refuses to start ("SecondWriteTier
        # needs FHR3_DEPLOYMENT_FILE"), and the engine with it.
        lmcache_env += "        - { name: FHR3_DEPLOYMENT_FILE, value: /etc/fhr3/deployment-group.json }\n"
        kv_mount += "        - { name: cfg, mountPath: /etc/fhr3 }\n"
    if second:
        # The tier inside the server reads the filter that the collector beside it keeps on a file. The filter is the
        # analyzer's: what any server of the group has computed.
        lmcache_env += ("        - { name: FHR3_KEYS_PATH, value: /var/run/secrets/fhr3/keys.json }\n"
                        "        - { name: FHR3_SEEN_FILTER_PATH, value: /work/seen_filter.json }\n")
        kv_mount += "        - { name: keys, mountPath: /var/run/secrets/fhr3, readOnly: true }\n"
        collector_env = ('        - { name: FHR3_SEEN_FILTER_BITS, value: "16777216" }\n'
                         "        - { name: FHR3_SEEN_FILTER_PATH, value: /work/seen_filter.json }\n")
    unpack = base.UNPACK.format(image=a.image)
    capped = a.memory_cap_gib > 0
    # Memory limits. Without a cap they are generous and add up to more than a node has. Under a cap they are what
    # the containers need plus a margin: a server holds a few GiB itself and its host-memory tier in shared memory (the
    # rest of what it shows is disk cache of the weights, which the kernel gives back), the other containers under 1 GiB.
    engine_limit = int(a.host_gib) + (17 if capped else 26)

    def sized(text: str, was: str, now: str) -> str:
        if not capped:
            return text
        if was not in text:
            raise SystemExit(f"--memory-cap-gib: a container's resources are not where expected ({was})")
        return text.replace(was, now)

    manifest = ""
    if capped:
        # The analyzer's manifest, which follows, does not open with a document separator of its own.
        manifest += CAP.format(ns=a.namespace, cap=a.memory_cap_gib, max=engine_limit) + "---\n"
    manifest += sized(base.ANALYZER.format(ns=a.namespace, node=a.node, image=a.image, unpack=unpack),
                      "limits: { memory: 4Gi }", "limits: { memory: 2Gi }")
    if shared:
        handle, dns, mountname = a.kv_fsx.split(",")
        manifest += base.KV_VOLUME.format(ns=a.namespace, handle=handle, dns=dns, mountname=mountname)
    shm_gi = int(a.host_gib) + 2
    for i in range(a.servers):
        manifest += sized(ENGINE.format(
            i=i, ns=a.namespace, node=a.node, image=a.image, unpack=unpack, model=a.model, block=a.block,
            gpu_override=f"        - --num-gpu-blocks-override={a.gpu_blocks}\n" if a.gpu_blocks else "",
            max_model_len=a.max_model_len, transfer=transfer, shm_gi=shm_gi, served=a.served_name, lmcache_env=lmcache_env,
            mem_limit=engine_limit, mem_request=int(a.host_gib) + 14,
            kv_mount=kv_mount, collector_env=collector_env,
            restart="Always" if a.engine_restarts else "Never",
            # As deploy/k8s/vllm-worker.yaml: an engine that stops leaves its host-memory tier's file in the pod's /dev/shm.
            lifecycle=('      lifecycle:\n        postStart:\n          exec: { command: ["sh", "-c", "rm -f /dev/shm/vllm_offload_*.mmap"] }\n'
                       if a.engine_restarts and not a.keep_stale_shm else ""),
            engine_args="".join(f"        - {arg}\n" for arg in a.engine_arg),
            store_sidecar=STORE_SIDECAR.format(image=a.image) if a.store == "local" and store_bytes else "",
            # A store on a disk of the node that pods do not get by themselves: a directory of this server's own, emptied
            # before the engine starts, so that a run cannot begin with KV blocks an earlier run left there.
            clean_store=('    - name: clean-store\n'
                         f'      image: {a.image}\n'
                         '      command: ["sh", "-c", "rm -rf /mnt/fhr3-kv/store && mkdir -p /mnt/fhr3-kv/store && '
                         'echo store at start: $(ls -A /mnt/fhr3-kv/store | wc -l) files && df -h /mnt/fhr3-kv | tail -1"]\n'
                         '      volumeMounts:\n'
                         '        - { name: kv, mountPath: /mnt/fhr3-kv }\n' if a.store_host_dir else ""),
            kv_volume=("    - { name: kv, persistentVolumeClaim: { claimName: fhr3-kv } }\n" if shared else
                       f"    - {{ name: kv, hostPath: {{ path: {a.store_host_dir.rstrip('/')}/{a.namespace}-g-{i}, type: DirectoryOrCreate }} }}\n"
                       if a.store == "local" and a.store_host_dir else
                       # The node's disk. The limit is the budget and a half: past it the kubelet evicts the pod, which
                       # ends the run with a visible failure and cannot fill the node.
                       f"    - {{ name: kv, emptyDir: {{ sizeLimit: {max(8, int(a.store_budget_gib * 1.5) + 4)}Gi }} }}\n"
                       if a.store == "local" else "")),
            'resources: { requests: { cpu: "1", memory: 2Gi }, limits: { memory: 8Gi } }',          # the collector beside the server
            'resources: { requests: { cpu: "1", memory: 1Gi }, limits: { memory: 2Gi } }')
    if store_bytes and shared:
        manifest += STORE_MANAGER.format(ns=a.namespace, node=a.node, image=a.image, unpack=unpack, subpath=a.kv_subpath)
    entry_app = "fhr3-adapter" if a.entry == "adapter" else ("fhr3-group-engine" if a.router == "none" else "fhr3-router")
    manifest += SERVICES.format(ns=a.namespace, entry_app=entry_app, entry_port=8080 if a.entry == "adapter" else 8000)
    if a.router != "none":
        controller = "        - --lmcache-controller-port=9000\n        - --lmcache-controller-reply-port=9001\n        - --session-key=x-user-id\n"
        logic = {"roundrobin": "        - --routing-logic=roundrobin\n",
                 "prefixaware": "        - --routing-logic=prefixaware\n",
                 "kvaware": "        - --routing-logic=kvaware\n" + controller,
                 "loadaware": "        - --routing-logic=loadaware\n" + controller,
                 "session": "        - --routing-logic=session\n        - --session-key=x-fhr-route\n"}[a.router]
        if a.router == "prefixaware" and a.prefix_min_match:
            logic += f"        - --prefix-min-match-length={a.prefix_min_match}\n"
        if a.router_log_level:
            logic += f"        - --log-level={a.router_log_level}\n"
        if a.router in ("kvaware", "loadaware"):
            # LMCache names a server by its pod's address, so the router has to find the servers the same way.
            discovery = (f"        - --service-discovery=k8s\n        - --k8s-namespace={a.namespace}\n"
                         "        - --k8s-label-selector=app=fhr3-group-engine\n        - --k8s-port=8000\n")
        else:
            discovery = ("        - --service-discovery=static\n        - --static-backends="
                         + ",".join(f"http://g-{i}.fhr3-pods.{a.namespace}.svc.cluster.local:8000" for i in range(a.servers))
                         + "\n        - --static-models=" + ",".join([a.served_name] * a.servers) + "\n")
        # The router's account comes first: a pod that names an account which does not exist yet is refused.
        manifest += f"---\napiVersion: v1\nkind: ServiceAccount\nmetadata: {{ name: fhr3-router, namespace: {a.namespace} }}\n"
        for n in range(a.routers):                  # each copy of the router keeps what it knows in its own memory
            manifest += sized(ROUTER_POD.format(
                name="fhr3-router" if n == 0 else f"fhr3-router-{n + 1}", ns=a.namespace, node=a.node, router_image=a.router_image, logic=logic,
                discovery=discovery), "limits: { memory: 8Gi }", "limits: { memory: 4Gi }")
        manifest += ROUTER_SERVICE.format(ns=a.namespace)
        if a.router in ("kvaware", "loadaware"):
            manifest += ROUTER_RBAC.format(ns=a.namespace)
    if a.entry == "adapter":
        for n in range(a.adapters):                 # the entry Service spreads connections over the copies
            manifest += sized(ADAPTER.format(name="fhr3-adapter" if n == 0 else f"fhr3-adapter-{n + 1}", ns=a.namespace, node=a.node,
                                             image=a.image, unpack=unpack),
                              'requests: { cpu: "2", memory: 2Gi }, limits: { memory: 8Gi }', 'requests: { cpu: "2", memory: 1Gi }, limits: { memory: 2Gi }')
    manifest += sized(DRIVER.format(ns=a.namespace, node=a.node, image=a.image, unpack=unpack), "limits: { memory: 16Gi }", "limits: { memory: 4Gi }")
    if a.observe:
        manifest += PROMETHEUS.format(ns=a.namespace, node=a.node, prometheus_image=a.prometheus_image, jobs=SCRAPE_JOBS.format(ns=a.namespace))
    write("group-live.yaml", manifest)
    write("apply.sh", f"""#!/bin/sh
# Usage: KUBECTL="kubectl --context <context>" sh apply.sh
set -e
K="${{KUBECTL:-kubectl}}"
$K create namespace {a.namespace}
$K -n {a.namespace} create configmap fhr3-src --from-file={a.out}/fhr3-src.tgz
$K -n {a.namespace} create configmap fhr3-config {' '.join(f'--from-file={a.out}/{c}' for c in configs)}
$K -n {a.namespace} create secret generic fhr3-keys --from-file={a.out}/keys.json
$K apply -f {a.out}/group-live.yaml
""")
    servers = " ".join(f"--server http://g-{i}.fhr3-pods.{a.namespace}.svc.cluster.local:8000" for i in range(a.servers))
    write("start.sh", f"""#!/bin/sh
# Start the traffic of a run, and only on servers verified to be clean.
# Usage: KUBECTL="kubectl --context <context>" sh start.sh SECONDS LOAD [more live_enterprise.py options]
#
# 1. Waits until every pod of the group is ready.
# 2. Checks that every server and every copy of the adapter has nothing in memory and nothing
#    counted (scripts/group_preflight.py), and keeps the record as /work/preflight.json in the
#    driver pod. If the check fails, this script stops here: no traffic is sent.
# 3. Starts the applications (scripts/live_enterprise.py) in the driver pod.
set -e
K="${{KUBECTL:-kubectl}}"
SECONDS_TO_RUN=$1; LOAD=$2; shift 2
tries=0
until $K -n {a.namespace} wait --for=condition=Ready pod --all --timeout=45s > /dev/null 2>&1; do
  tries=$((tries + 1))
  [ $tries -lt 40 ] || {{ echo "the group did not become ready"; exit 1; }}
  sleep 5
done
ADAPTERS=$($K -n {a.namespace} get pods -l app=fhr3-adapter -o jsonpath='{{range .items[*]}}--adapter http://{{.status.podIP}}:8080 {{end}}')
$K -n {a.namespace} exec driver -c driver -- python3 /opt/fhr3/scripts/group_preflight.py {servers} $ADAPTERS --out /work/preflight.json
$K -n {a.namespace} exec driver -c driver -- sh -c "cd /work && (setsid nohup python3 /opt/fhr3/scripts/live_enterprise.py --url http://fhr3-entry.{a.namespace}.svc:8000 --model {a.served_name} --seconds $SECONDS_TO_RUN --load $LOAD --seed ${{SEED:-51}} --salt t-1=salt-of-t-1 --salt t-2=salt-of-t-2 $* --out /work/results.jsonl > /work/run.log 2>&1 &); sleep 1; echo traffic started"
""")
    if capped:
        # What the quota will count: for each pod, its containers' limits together, or its largest init container's if that is more.
        import re
        total = 0.0
        for pod in manifest.split("\n---\n"):
            if "\nkind: Pod\n" not in "\n" + pod:
                continue
            main, init = pod.split("\n  containers:\n", 1)[1], pod.split("\n  containers:\n", 1)[0]
            limits = [float(g) for g in re.findall(r"limits: \{[^}]*memory: (\d+)Gi", main)]
            total += max(sum(limits), 2.0 if "initContainers:" in init else 0.0)
        if total > a.memory_cap_gib:
            raise SystemExit(f"--memory-cap-gib {a.memory_cap_gib}: the containers' limits add up to {total:.0f} GiB; fewer copies or a larger cap")
        print(f"memory cap {a.memory_cap_gib} GiB on namespace {a.namespace}: the containers' limits add up to {total:.0f} GiB")
    print(f"wrote {a.out}: {a.servers} servers, entry {a.entry}, router {a.router}, host memory {a.host_gib} GiB, policy {a.policy}, "
          f"answers {'kept' if a.keep_answers else 'not kept'}, store {a.store}"
          + (f" ({'a block is written on its second computation' if second else 'every block is written'}"
             f"{f', kept under {a.store_budget_gib:g} GiB by the store manager' if store_bytes else ''})" if shared else ""))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
