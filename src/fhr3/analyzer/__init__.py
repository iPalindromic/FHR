"""The analyzer: one service per cluster.

It keeps counters for template chunks and return statistics per application, builds application
profiles, computes the ceiling and replays captured traffic under alternative settings. It holds
no HMAC keys and no raw hashes, so it cannot test a guessed prompt against what it stores.
"""
