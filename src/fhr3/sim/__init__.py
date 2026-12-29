"""Replay of hashed request traces through a model of each engine's cache tiers, behind a model of the router.

``engine``    the pod model (GPU memory, host memory, storage) and the replay loop
``policies``  the host-memory policies by name: vLLM's own LRU and ARC code, FHR's two policies, and the
              bound that knows the future
``routers``   the routers by name, among them the open-source vLLM router's prefix-aware rule and NVIDIA
              Dynamo's KV-aware rule with their settings
``judge``     one call for a candidate: a router and its settings, a policy, the pods' memory and number
``matrix``    the configurations the configurator replays today
``sglang``    a first model of SGLang's tiers (not validated)
``trace``     the trace format, with what a deployment did with each request where the capture says so

The vLLM model reproduces the store path of vLLM's CPU offload manager and runs the real policy code;
what a request offers to host memory is described in ``engine``'s docstring.

What a replay can show depends on what the capture holds. With each request's time to first token and
duration, requests overlap as they did and a router sees the load of every pod. Without them the load a
router sees is missing, and the busiest pod's share of the work is not to be relied on.

A replay is a prediction. The SGLang model has not been validated against a live SGLang, and the
estimate of prompt-processing time has not been checked against an engine. The configurator records
what is not validated, and ``fhr3 verify`` compares a prediction with a canary's counters.
"""
