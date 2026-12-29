"""Command line for the store manager: ``python -m fhr3.storemgr --config store.json``.

Each run prints its report to standard output as one line of JSON, so a log pipeline can
turn runs into metrics; diagnostics go to standard error. Exit status of a single run: 0 for
a clean run, 1 if the run reported errors, 2 if the configuration is unusable, 143 if the
stop signal (SIGTERM) cut the run short. Under a Kubernetes Job a pod that ends with 143
counts as failed and the Job runs it again, which is what a run that was cut short needs;
it counts against the Job's backoffLimit. A single run that is interrupted from the keyboard
ends as a Python program does on an interrupt (KeyboardInterrupt).

With ``--interval`` the process runs until it is stopped. It ends with status 0 on SIGTERM
or on an interrupt from the keyboard, also when that cut a run short. (In a pod that is not
being removed, Kubernetes then starts the container again if the pod's restart policy is
Always, and does not if it is OnFailure.)

A run that is cut short while it lists the store prints no report: nothing was deleted. One
that is cut short while it deletes prints a report of what it deleted until then, with
``stopped`` true. With an object store, a batch of deletions that was on its way at the stop
is counted as not deleted (up to 1,000 objects), although the store may have carried it out.

Three limits. An interrupt from the keyboard is not taken when SIGINT is ignored at the moment
``main`` is called (the usual case: the process was started that way, as a background command
of a shell script is): it stays ignored. An interrupt that
does not come through the store manager's handler (a client library that raises
KeyboardInterrupt itself, or a program that uses a backend under Python's own handler) ends
the run without a report. And once ``main`` has put the earlier handlers back, a further
signal has its ordinary effect until the process has ended, some milliseconds later: as an
ordinary process a second SIGTERM ends it with -15 and a SIGINT with -2; a container's first
process ignores the SIGTERM.
"""

from __future__ import annotations

import argparse
import dataclasses
import logging
import signal
import sys
import time
from contextlib import contextmanager
from typing import Any, Iterator, Sequence

from .backends import StopAsked, make_backend
from .config import ConfigError, load
from .manager import Report, StoreManager

log = logging.getLogger(__name__)

#: Exit status of a single run that SIGTERM cut short: 128 + 15, as for a process the signal ended.
STOPPED_STATUS = 128 + signal.SIGTERM

_STOP_SIGNALS = (signal.SIGTERM, signal.SIGINT)


class _Stop:
    """Whether the process was asked to stop, and what the signal handler may do about it.

    The handler notes the request. It interrupts the main thread (raises KeyboardInterrupt in
    it) only inside ``interruptible()``: at start-up, in the wait between two runs and during
    a call of the object store's client. The store manager's own code has no threads at work
    and holds no lock there. An exception raised by a signal handler lands at an arbitrary
    line; inside the code of a thread pool that can leave a lock taken, and the process then
    never ends. What the object store's client library holds when it is interrupted is not
    known here: the tests use a stand-in for it.
    """

    def __init__(self) -> None:
        self.asked = False
        self.signum = 0
        """The first signal that asked: SIGTERM, or SIGINT (an interrupt from the keyboard)."""
        self.may_interrupt = False
        self.interval = False
        """True once it is known that the process runs with ``--interval``."""

    @contextmanager
    def interruptible(self) -> Iterator[None]:
        was, self.may_interrupt = self.may_interrupt, True
        try:
            if self.asked:              # asked before this block: the handler will not raise again
                raise KeyboardInterrupt
            yield
        finally:
            self.may_interrupt = was


def main(argv: Sequence[str] | None = None) -> int:
    """Run the store manager.

    Called in the main thread, it takes SIGTERM and the interrupt from the keyboard for the
    length of the call: a signal that cuts its work short shows in what it returns or raises;
    one that arrives when a single run is complete changes nothing. An interrupt from the
    keyboard that is ignored when ``main`` is called stays ignored. The handlers it found are
    put back at the end, except one that was set outside Python: Python cannot put that one
    back, so the store manager's stays, with a warning, and that signal has no effect in the
    process from then on. Called in another thread it sets no handler and sees no signal.
    """
    stop = _Stop()
    previous: dict[int, Any] = {}
    try:
        # First of all: until a handler is set, a container's first process ignores SIGTERM.
        _handle_stop_signals(stop, previous)
        try:
            return _main(argv, stop)
        finally:
            # Needed, although ``interruptible()`` sets it back itself: an exception that is not
            # the handler's (the handler of another signal that raises) can leave that block
            # before its ``try`` is entered. After the work the handler must only note a stop,
            # also where it stays set (see ``_restore``).
            stop.may_interrupt = False
    except (KeyboardInterrupt, StopAsked) as exc:
        if stop.interval:
            return 0                    # the loop is ended by a stop or by an interrupt
        if stop.asked and stop.signum == signal.SIGTERM:
            return STOPPED_STATUS       # a single run that SIGTERM cut short
        if isinstance(exc, KeyboardInterrupt):
            raise                       # a single run interrupted from the keyboard: as Python has it
        raise KeyboardInterrupt from None
    finally:
        _restore(previous)


def _main(argv: Sequence[str] | None, stop: _Stop) -> int:
    args = _parser().parse_args(argv)
    stop.interval = args.interval is not None
    logging.basicConfig(stream=sys.stderr, format="%(levelname)s %(name)s: %(message)s",
                        level=logging.DEBUG if args.verbose else logging.WARNING)
    try:
        # Start-up holds nothing, and making the client of an object store can take seconds.
        with stop.interruptible():
            config = load(args.config)
            if args.dry_run:
                config = dataclasses.replace(config, dry_run=True)
            manager = StoreManager(config, make_backend(config, lambda: stop.asked, stop.interruptible))
    except (ConfigError, ImportError) as exc:
        print(f"fhr3.storemgr: {exc}", file=sys.stderr)
        return 2
    # From here the handler only notes a stop while a run is in progress. With a directory the
    # backend's threads look at the note; with an object store the backend lets the handler
    # interrupt its calls of the store, and nothing else.
    if args.interval is None:
        report = _run(manager)
        if report.stopped:
            raise StopAsked             # cut short: not a clean run (see main)
        return 1 if report.error_count else 0
    while not stop.asked:
        # Behind: go straight on to the next part instead of waiting.
        if not _run(manager).behind:
            _wait(args.interval, stop)
    return 0


def _wait(seconds: float, stop: _Stop) -> None:
    """The wait between two runs. Nothing is held here, so the handler may interrupt it."""
    with stop.interruptible():
        time.sleep(seconds)


def _handle_stop_signals(stop: _Stop, previous: dict[int, Any]) -> None:
    """Let SIGTERM, and an interrupt from the keyboard, end the process in an orderly way.

    Kubernetes stops a container with SIGTERM. In a pod the store manager is the first process of
    its container (process 1), and Linux gives process 1 no default action for a signal it has no
    handler for: without a handler the signal is ignored, and Kubernetes waits out the pod's grace
    period before it removes the pod and frees what the pod holds.

    The handlers that were set before are noted in ``previous``. A second signal changes nothing.
    A SIGINT that is ignored when this is called stays ignored, as under Python itself: a shell
    without job control starts its background commands that way, so that an interrupt from the
    keyboard ends the foreground program only.
    """
    def handler(signum: int, frame: Any) -> None:
        if stop.asked:
            return
        stop.asked = True
        stop.signum = signum
        if stop.may_interrupt:
            raise KeyboardInterrupt

    for signum in _STOP_SIGNALS:
        try:
            if signum == signal.SIGINT and signal.getsignal(signum) is signal.SIG_IGN:
                continue
            previous[signum] = signal.signal(signum, handler)
        except ValueError:      # not the main thread (a program that embeds this): its signals are its own
            return


def _restore(previous: dict[int, Any]) -> None:
    """Put back the handlers that ``main`` found, so that a program that calls ``main`` keeps its own."""
    for signum, handler in previous.items():
        if handler is None:
            log.warning("the handler for signal %d was set outside Python and cannot be put back; "
                        "the store manager's handler stays set, and this signal has no effect in "
                        "this process from now on", signum)
            continue
        try:
            signal.signal(signum, handler)
        except ValueError:
            pass


def _run(manager: StoreManager) -> Report:
    report = manager.run_once()
    print(report.to_json(), flush=True)     # flushed so each run reaches the log as it ends
    return report


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m fhr3.storemgr",
        description="Keep a shared KV store within its size budget, time-to-live and current "
                    "configurations. Works on object names and timestamps only.")
    parser.add_argument("--config", required=True, metavar="PATH",
                        help="JSON configuration file (see fhr3.storemgr.config)")
    parser.add_argument("--dry-run", action="store_true",
                        help="report what would be deleted and delete nothing, "
                             "whatever the configuration says")
    schedule = parser.add_mutually_exclusive_group()
    schedule.add_argument("--once", action="store_true", help="run once and exit (the default)")
    schedule.add_argument("--interval", type=_seconds, metavar="SECONDS",
                          help="run repeatedly, sleeping this long between runs")
    parser.add_argument("-v", "--verbose", action="store_true",
                        help="log every deletion (or would-be deletion) to standard error")
    return parser


def _seconds(text: str) -> float:
    value = float(text)
    if not value > 0:
        raise argparse.ArgumentTypeError("must be greater than zero")
    return value
