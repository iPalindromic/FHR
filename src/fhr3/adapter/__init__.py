"""The signal adapter: the only FHR component that touches requests.

It comes in two forms that write the same session lifecycle signals (``fhr3.signals``):

``fhr3.adapter.client``
    A library for applications and agent frameworks, which know the most about a session.
    Standard library only, so it can be vendored into any client.

``fhr3.adapter.proxy``
    A router filter for deployments whose clients cannot change. It is a reverse proxy in
    front of a vLLM or SGLang server (``python -m fhr3.adapter --config PATH``) and needs
    ``aiohttp``, which is why it is not imported here.

Neither form stores or logs prompt or completion text. The proxy hashes a request's text in
memory, to tell which conversation the request continues when nothing names it
(``fhr3.adapter.derive``) and to give the router behind it a route key (``fhr3.adapter.route``).
It keeps keyed hashes only.
"""

from fhr3.adapter.client import FhrSession, one_off

__all__ = ["FhrSession", "one_off"]
