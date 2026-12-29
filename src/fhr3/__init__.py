"""Fleet-Hinted Reuse (FHR v3).

A control plane for the prefix (KV) cache of a fleet of vLLM or SGLang servers, on their own or
as workers of NVIDIA Dynamo. It measures reuse with hashed telemetry, chooses the engines' and
the router's own settings by replaying captured traffic, manages a shared KV store, and carries
session lifecycle signals to the engines and to Dynamo's router.
"""

__version__ = "3.2.0.dev0"
