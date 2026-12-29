"""What the store holds, kept in memory, so that a lookup never touches the file system.

vLLM's file tier answers "is this chunk in the store?" by asking the file system. On a shared
file system that can take longer than the GPU takes to compute the same 16-token chunk again.
And a pod that has just started knows nothing: every chunk the other pods wrote has to be asked
for, one file-system call each.

``StoreIndex`` answers from a dictionary. It learns what the store holds from a *manifest*: a few
append-only files that the writers keep beside the objects::

    <store>/.fhr3-index/<deployment fingerprint>/seg-<end time>-<writer>.log

Each line is ``+<chunk key, hexadecimal> <time written>``. The rules that make this safe when
several pods share one store:

* **One writer per file.** A pod appends only to its own segments, so no two processes ever write
  the same file (appends from several clients of a network file system can overwrite each other).
* **A reader reads each segment once.** A pod that starts reads every segment from the beginning:
  one directory listing and one sequential read per segment, however many chunks they name. After
  that it reads only what was appended since, from the offset it remembers, and stops opening a
  segment once its end time has passed. So a new or restarted pod can fetch what the others wrote
  as soon as it has read the manifest, without having written any of it.
* **Segments are short.** A writer starts a new segment every ``segment_s``. The store manager
  deletes a segment when its last line is older than the store's time-to-live, exactly as it deletes
  the objects the segment names (``fhr3.storemgr.manager``). The index itself never deletes a file.
* **An entry can expire.** With ``ttl_s`` an entry older than that is treated as absent. Set it
  below the store manager's effective time-to-live (``StoreConfig.effective_ttl_s``), so that the
  index stops naming an object before the object is deleted. An object deleted to make room is
  not announced: the first fetch of it fails, vLLM computes the chunk, and ``discard`` is called.
* **A failed fetch is remembered here only.** ``discard`` drops a key from this pod's memory and
  ignores manifest lines for it that are no newer. It is not written to the manifest: the pod
  cannot tell an object that was deleted from one it cannot read, and must not make that claim for
  the other pods.
* **Memory is bounded.** The index lives in the engine's own memory. It holds ``max_entries``
  chunks, and for a moment a little over a tenth more; beyond that the entries written longest
  ago are dropped, which are also the ones the store manager deletes first. Size it to the store:
  the store's budget in bytes over the bytes of one chunk. Records waiting to be written and
  failed fetches remembered are bounded as well.

What the index does not know: objects written by a tier that keeps no manifest (vLLM's own file
tier, or this one with the index off). With the index on, such an object is "not here".

The manifest holds chunk keys: vLLM's block hash and group number, which never leave the pod
otherwise. The store already holds the KV itself under names derived from the same hashes, so
keep the manifest where the store is, under the store's access rules, and nowhere more open.

Cost, for keys of 36 bytes (a SHA-256 block hash and vLLM's 4-byte group number): about 135
bytes of the pod's host memory per chunk the store holds, and 89 bytes of manifest per chunk
written. For 1,000,000 chunks that is 135 MB of memory and a manifest of 89 MB, which a pod
that starts reads once, in sequence. A lookup is one dictionary read.
"""

from __future__ import annotations

import itertools
import os
import re
import secrets
import socket
import threading
import time
from typing import Callable, Iterable

#: The manifest's directory inside a store. The store manager knows this name (``manager``).
INDEX_DIR_NAME = ".fhr3-index"

SEGMENT_PREFIX = "seg-"
SEGMENT_SUFFIX = ".log"

#: A segment covers at most this long, and at least ``MIN_SEGMENT_S``.
MAX_SEGMENT_S = 86400.0
MIN_SEGMENT_S = 60.0

#: Clocks of two pods may differ by this much: a segment is read for this long after its end time.
SKEW_S = 120.0

#: Entries that expired are removed from memory at most this often (and no more often than a
#: twentieth of the time-to-live). A lookup never waits for it: it checks the entry's age itself.
PRUNE_EVERY_S = 300.0

#: The index holds this many chunks unless told otherwise: about 135 MB of the engine's memory.
DEFAULT_MAX_ENTRIES = 1_000_000

#: Over the limit by this factor, the index is cut back to ``TRIM_TO`` of the limit.
OVER_LIMIT = 1.1
TRIM_TO = 0.9

#: Records that could not be written are kept for the next attempt, up to this many.
MAX_QUEUED = 100_000

# Read and applied in pieces of this size, so that a long manifest is never held in memory whole
# and the lock is never held for more than a few milliseconds.
_READ_BYTES = 256 * 1024

_UNSAFE = re.compile(r"[^A-Za-z0-9_.]")


def segment_seconds(ttl_s: float | None) -> float:
    """How long one segment covers: a quarter of the time-to-live, within the two bounds.

    The store manager deletes a segment by the age of its last line, so a segment outlives the
    objects of its first lines by its own length. A quarter keeps that short and leaves about five
    segments per writer in the store.
    """
    if ttl_s is None:
        return MAX_SEGMENT_S
    return min(MAX_SEGMENT_S, max(MIN_SEGMENT_S, ttl_s / 4.0))


def new_writer_name() -> str:
    """A name no other process has: the host, the process and a random part."""
    host = _UNSAFE.sub("_", socket.gethostname())[:40]
    return f"{host}.{os.getpid()}.{secrets.token_hex(4)}"


def is_segment(name: str) -> bool:
    return name.startswith(SEGMENT_PREFIX) and name.endswith(SEGMENT_SUFFIX)


def segment_end(name: str) -> float | None:
    """The time after which nothing more is appended to a segment, from its name."""
    end, dash, _writer = name[len(SEGMENT_PREFIX):-len(SEGMENT_SUFFIX)].partition("-")
    return float(end) if dash and end.isdigit() else None


def parse_record(line: bytes) -> tuple[bytes, float] | None:
    """``(key, time written)`` from one manifest line, or None for a line that is not a record."""
    if not line.startswith(b"+"):
        return None
    key, space, written = line[1:].partition(b" ")
    try:
        return (bytes.fromhex(key.decode("ascii")), float(written)) if space and key else None
    except ValueError:
        return None


class StoreIndex:
    """The keys of the chunks a store holds. ``key in index`` reads memory only."""

    def __init__(self, directory: str | os.PathLike[str], ttl_s: float | None = None,
                 writer: str | None = None, clock: Callable[[], float] = time.time,
                 segment_s: float | None = None, max_entries: int = DEFAULT_MAX_ENTRIES) -> None:
        self.directory = os.fspath(directory)
        self.ttl_s = ttl_s
        self.max_entries = max(1, int(max_entries))
        self.writer = _UNSAFE.sub("_", writer) if writer else new_writer_name()
        self.segment_s = segment_s if segment_s is not None else segment_seconds(ttl_s)
        self._clock = clock
        self._entries: dict[bytes, float] = {}          # key -> when it was last written
        self._gone: dict[bytes, float] = {}             # key -> when a fetch of it failed here
        self._queue: list[bytes] = []                   # this pod's records not yet in the manifest
        self._offsets: dict[str, int] = {}              # segment -> bytes of it already applied
        self._sealed: set[str] = set()                  # segments read in full after their end time
        self._segment: str | None = None
        self._segment_end = 0.0
        self._pruned_at = clock()
        self._lock = threading.Lock()
        self.stats = {"records_read": 0, "records_written": 0, "records_dropped": 0, "bad_records": 0,
                      "segments": 0, "refreshes": 0, "read_errors": 0, "write_errors": 0, "discarded": 0,
                      "pruned": 0}

    def __contains__(self, key: object) -> bool:
        written = self._entries.get(key)                # type: ignore[arg-type]
        return written is not None and (self.ttl_s is None or self._clock() - written <= self.ttl_s)

    def __len__(self) -> int:
        return len(self._entries)

    def add(self, keys: Iterable[bytes]) -> None:
        """These chunks were written to the store just now, by this pod.

        Memory is updated at once; the manifest lines are queued for ``flush``, which does the
        writing off the caller's thread.
        """
        now = self._clock()
        with self._lock:
            for key in keys:
                key = bytes(key)
                self._entries[key] = now
                self._gone.pop(key, None)
                self._queue.append(b"+%s %.3f\n" % (key.hex().encode("ascii"), now))
            if len(self._queue) > 2 * MAX_QUEUED:       # nothing has been flushed for a long time
                del self._queue[:MAX_QUEUED]
                self.stats["records_dropped"] += MAX_QUEUED

    def discard(self, keys: Iterable[bytes]) -> None:
        """A fetch of these chunks failed: stop naming them until someone writes them again."""
        now = self._clock()
        with self._lock:
            for key in keys:
                key = bytes(key)
                if self._entries.pop(key, None) is not None:
                    self.stats["discarded"] += 1
                self._gone[key] = now
                if len(self._gone) > self.max_entries:
                    del self._gone[next(iter(self._gone))]

    def flush(self) -> int:
        """Append the queued records to this writer's segment. Returns how many were written.

        A write that fails keeps its records for the next call: the store may be back by then.
        """
        with self._lock:
            records, self._queue = self._queue, []
        if not records:
            return 0
        try:
            self._append(b"".join(records))
        except OSError:
            self.stats["write_errors"] += 1
            with self._lock:
                kept = (records + self._queue)[-MAX_QUEUED:]
                self.stats["records_dropped"] += len(records) + len(self._queue) - len(kept)
                self._queue = kept
            return 0
        self.stats["records_written"] += len(records)
        return len(records)

    def refresh(self) -> int:
        """Read what other writers appended since the last call. The first call reads it all.

        Returns the number of records read. A store that cannot be read leaves the index as it
        was: the pod then computes what it cannot find, which is slower and never wrong.
        """
        self.stats["refreshes"] += 1
        now = self._clock()
        try:
            names = sorted(name for name in os.listdir(self.directory) if is_segment(name))
        except FileNotFoundError:
            names = []                                  # nobody has written a manifest yet
        except OSError:
            self.stats["read_errors"] += 1
            return 0
        read = 0
        for name in names:
            if name in self._sealed or self._is_mine(name):
                continue
            try:
                read += self._read(name)
            except FileNotFoundError:
                continue                                # deleted by the store manager since the listing
            except OSError:
                self.stats["read_errors"] += 1
                continue
            end = segment_end(name)
            if end is not None and now > end + SKEW_S:
                self._sealed.add(name)                  # its writer has moved on: never opened again
        self._forget_deleted(names)
        self.stats["segments"] = len(names)
        self.stats["records_read"] += read
        if self._over_limit() or now - self._pruned_at >= max(PRUNE_EVERY_S, (self.ttl_s or 0.0) / 20.0):
            self.prune()
        return read

    def prune(self) -> int:
        """Remove from memory what has expired and, above ``max_entries``, what was written longest ago.

        Returns how many entries went. The scan holds the lock, so ``add`` waits for it, which
        is why it is not done more often than it has to be.
        """
        self._pruned_at = now = self._clock()
        cutoff = now - self.ttl_s if self.ttl_s is not None else float("-inf")
        keep = int(self.max_entries * TRIM_TO)
        if len(self._entries) > self.max_entries:
            with self._lock:
                written = list(self._entries.values())
            written.sort()
            cutoff = max(cutoff, written[len(written) - keep])
        if cutoff == float("-inf"):
            return 0
        with self._lock:
            old = [key for key, at in self._entries.items() if at < cutoff]
            if len(self._entries) - len(old) > self.max_entries:        # too many written at one instant
                survivors = (key for key, at in self._entries.items() if at >= cutoff)
                old += list(itertools.islice(survivors, len(self._entries) - len(old) - keep))
            for key in old:
                del self._entries[key]
            for key in [key for key, failed in self._gone.items() if failed < cutoff]:
                del self._gone[key]
        self.stats["pruned"] += len(old)
        return len(old)

    def _over_limit(self) -> bool:
        return len(self._entries) > self.max_entries * OVER_LIMIT

    def _is_mine(self, name: str) -> bool:
        return name.endswith(f"-{self.writer}{SEGMENT_SUFFIX}")

    def _append(self, data: bytes) -> None:
        now = self._clock()
        if self._segment is None or now >= self._segment_end:
            self._segment_end = float(int(now + self.segment_s) + 1)
            self._segment = f"{SEGMENT_PREFIX}{int(self._segment_end)}-{self.writer}{SEGMENT_SUFFIX}"
        path = os.path.join(self.directory, self._segment)
        # Opened and closed for every write: on a network file system other clients see the lines
        # once the file is closed, and no descriptor is left on a file the store manager deleted.
        try:
            handle = open(path, "ab")
        except FileNotFoundError:                       # first write, or the directory was cleaned away
            os.makedirs(self.directory, exist_ok=True)
            handle = open(path, "ab")
        with handle:
            handle.write(data)

    def _read(self, name: str) -> int:
        """Apply the complete lines of one segment that were not applied before."""
        offset, read = self._offsets.get(name, 0), 0
        with open(os.path.join(self.directory, name), "rb") as handle:
            if os.fstat(handle.fileno()).st_size < offset:
                offset = 0                              # replaced by a shorter file: start over
            handle.seek(offset)
            pending = b""
            while block := handle.read(_READ_BYTES):
                data = pending + block
                cut = data.rfind(b"\n") + 1             # a last line still being written waits
                read += self._apply(data[:cut])
                offset += cut
                pending = data[cut:]
                if self._over_limit():                  # a manifest longer than the limit: keep the newest
                    self.prune()
        self._offsets[name] = offset
        return read

    def _apply(self, data: bytes) -> int:
        now, ttl, applied = self._clock(), self.ttl_s, 0
        with self._lock:
            entries, gone = self._entries, self._gone
            for line in data.splitlines():
                record = parse_record(line)
                if record is None:
                    self.stats["bad_records"] += 1
                    continue
                applied += 1
                key, written = record[0], min(record[1], now)   # dated in the future: written now
                if ttl is not None and now - written > ttl:
                    continue
                if written > entries.get(key, 0.0) and written > gone.get(key, 0.0):
                    entries[key] = written
        return applied

    def _forget_deleted(self, names: list[str]) -> None:
        """Drop what is remembered about segments that are no longer in the store."""
        listed = set(names)
        for name in [name for name in self._offsets if name not in listed]:
            del self._offsets[name]
        self._sealed &= listed
