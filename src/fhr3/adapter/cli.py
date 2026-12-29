"""Command line of the router filter: ``python -m fhr3.adapter --config PATH``."""

from __future__ import annotations

import argparse
import asyncio
import logging
import signal
import sys
from collections.abc import Sequence

from aiohttp import web

from fhr3.adapter.config import AdapterConfig, load_config
from fhr3.adapter.proxy import RUNNER_OPTIONS, create_app

log = logging.getLogger(__name__)

_STOP_SIGNALS = (signal.SIGINT, signal.SIGTERM)


def main(argv: Sequence[str] | None = None) -> int:
    """Run the filter until it is signalled to stop. Returns the process exit status."""
    args = _parser().parse_args(argv)
    try:
        config = load_config(args.config)
    except (OSError, ValueError) as exc:
        print(f"fhr3.adapter: cannot use {args.config}: {exc}", file=sys.stderr)
        return 2
    logging.basicConfig(
        level=args.log_level, format="%(asctime)s %(levelname)s %(name)s: %(message)s"
    )
    try:
        asyncio.run(serve(config))
    except OSError as exc:  # most often the listen address is taken
        print(f"fhr3.adapter: cannot serve: {exc}", file=sys.stderr)
        return 1
    return 0


async def serve(config: AdapterConfig) -> None:
    """Serve the filter on the configured address until SIGINT or SIGTERM."""
    stop = asyncio.Event()
    loop = asyncio.get_running_loop()
    for signum in _STOP_SIGNALS:
        loop.add_signal_handler(signum, stop.set)
    # No access log: the metrics endpoint counts requests, and a line per request is noise.
    runner = web.AppRunner(create_app(config), access_log=None, **RUNNER_OPTIONS)
    try:
        await runner.setup()
        await web.TCPSite(runner, config.listen_host, config.listen_port).start()
        log.info(
            "FHR signal adapter for %s listening on %s:%d",
            config.engine, config.listen_host, config.listen_port,
        )
        await stop.wait()
    finally:
        await runner.cleanup()
        for signum in _STOP_SIGNALS:
            loop.remove_signal_handler(signum)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m fhr3.adapter",
        description=(
            "FHR signal adapter: a reverse proxy in front of a vLLM or SGLang server that "
            "writes session lifecycle signals onto generation requests."
        ),
    )
    parser.add_argument("--config", required=True, metavar="PATH", help="JSON configuration file")
    parser.add_argument(
        "--log-level",
        default="INFO",
        choices=("DEBUG", "INFO", "WARNING", "ERROR"),
        help="logging threshold (default: INFO)",
    )
    return parser
