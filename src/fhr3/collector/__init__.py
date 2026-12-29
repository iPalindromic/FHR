"""The collector: a sidecar in each engine pod.

It reads the engine's KV cache events on the pod's loopback address, classifies every stored
chunk, rebuilds sessions, and forwards hashed identifiers for shared (template) chunks and
aggregates for everything else. Token IDs, salts, raw block hashes and session IDs stay here.
"""
