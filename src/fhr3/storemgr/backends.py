"""Where the objects live: a directory tree or an S3-compatible bucket prefix.

A backend lists object names, sizes and last-used times, and deletes by name. It never
opens an object for reading: the store manager holds no keys and has no business with the
KV inside.

Keys are paths relative to the store root with ``/`` separators on both backends, so the
planner in ``manager`` does not care which one it is talking to.
"""

from __future__ import annotations

import os
import stat
import threading
import time
import zlib
from concurrent.futures import Future, ThreadPoolExecutor, wait
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any, Callable, Iterable, Iterator, Protocol, Sequence

from .config import StoreConfig

#: S3 DeleteObjects accepts at most this many keys per request.
S3_DELETE_BATCH = 1000

# Open a directory, and fail rather than follow if the name is a symbolic link. POSIX only,
# as are the engines whose stores this manages.
_DIR_FLAGS = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW

#: The longest a thread waits before it looks again whether the process was asked to stop.
STOP_CHECK_S = 0.05

#: How many directories or objects are handed to the threads at a time. The thread that hands
#: them over sees a stop that is asked meanwhile once the part has been handed over (the pool's
#: threads see it at once), so a part must take well under ``STOP_CHECK_S`` to hand over.
HANDOVER = 2048


class StopAsked(BaseException):
    """The process was asked to stop while a run was in progress.

    Not an ``Exception``: no handler for a fault of the store may take it for one.
    """


def _never() -> bool:
    return False


@contextmanager
def _not_interruptible() -> Iterator[None]:
    yield


_NO_ANSWER = object()


@dataclass(frozen=True)
class ObjectInfo:
    """One stored object as the manager sees it: a name, a size and a time. No content."""

    key: str
    size: int
    last_used: float
    """Seconds since the epoch. What it measures depends on the backend: see ``FsBackend``
    and ``S3Backend``."""


@dataclass
class DeleteResult:
    """What a ``delete`` call did, key by key, so the manager can account for every object."""

    deleted: list[str] = field(default_factory=list)
    missing: list[str] = field(default_factory=list)
    """Already gone when the delete was attempted. Another manager or an operator got there
    first; the outcome is the one wanted, so this is not an error."""
    changed: list[str] = field(default_factory=list)
    """Left in place because they were written or read after they were listed."""
    errors: list[tuple[str, str]] = field(default_factory=list)
    """``(key, why)`` for each object that should have been deleted and was not."""
    stopped: bool = False
    """True when the process was asked to stop before the work was complete: before every
    object had been tried, or (set by the manager) while the directories that the deletions
    emptied were being removed. The lists hold what was done until the stop. With a directory
    the other objects were left as they were; with a bucket the batch that was on its way (up
    to ``S3_DELETE_BATCH`` objects) may have been deleted."""


class Backend(Protocol):
    """What the manager needs from a store."""

    def list(self) -> Iterable[ObjectInfo]:
        """Every object in the store. Raises if the store cannot be listed in full: a
        partial listing would understate the store's size and misjudge a configuration's
        newest object. Raises ``StopAsked``, which is not an ``Exception``, if the process
        was asked to stop meanwhile."""

    def delete(self, objects: Sequence[ObjectInfo]) -> DeleteResult:
        """Delete the objects, as they were listed. Per-object failures are returned, not raised."""

    def remove_empty_dirs(self, keys: Iterable[str]) -> int:
        """Remove the directories that deleting ``keys`` left empty; return how many."""


class FsBackend:
    """A directory tree on a (shared) volume, as written by vLLM's ``fs`` tier.

    Every regular file under ``root`` is an object. Symbolic links, whether to files or to
    directories, are neither followed nor deleted: a link is the one way a tree can lead
    outside its root, and nothing the engines write is a link.

    Directories are opened one path component at a time, relative to the parent's
    descriptor and refusing links. Checking a path and then using it would leave a gap in
    which a directory could be swapped for a link; anything that can write to the store
    could then aim the manager's deletes at another tree.

    ``last_used`` is the modification time unless ``atime_reliable`` is set, in which case
    it is the later of access and modification time. Most volumes are mounted ``relatime``
    or ``noatime``, where the access time lags by up to a day or never moves, so trusting it
    by default would make the manager delete objects that are in constant use.

    Listing and deleting use ``workers`` threads. On a network filesystem every directory read
    and every ``stat`` is a round trip, and vLLM's layout puts most files in a directory of
    their own. One thread makes the round trips one after another, and a large store then
    takes so long to list that the engines have written a good deal more by the end. The
    threads wait on the filesystem, not on each other.

    ``should_stop`` says whether the process was asked to stop (a signal handler sets what it
    reads). A thread looks at it before each directory, before each file of a directory, and
    every ``STOP_CHECK_S`` seconds while it waits for ``max_ops_per_s`` or for another thread;
    not while it is inside a call of the file system. The work is then given up: a listing
    raises ``StopAsked`` (half a listing is of no use), a deletion returns what it did so far.
    The stop is not delivered as an exception raised by the signal handler, because the
    handler runs at an arbitrary point of the calling thread: inside the thread pool's own
    code that can leave a lock taken, and the process then never ends.

    One ``FsBackend`` serves one caller at a time: a fault or a stop in one piece of work makes
    every thread that works for this object give up.
    """

    #: Directories at this depth below the root are the ones a shard selects among. In vLLM's
    #: layout (``<configuration>_r<rank>/<hhh>/<hh>_g<group>/<hash>.bin``) that is ``<hhh>``:
    #: up to 4,096 directories named by the first hash digits, so each holds a fair sample.
    SHARD_DEPTH = 2

    def __init__(self, root: str | os.PathLike[str], atime_reliable: bool = False, workers: int = 32,
                 max_ops_per_s: float | None = None,
                 should_stop: Callable[[], bool] = _never) -> None:
        # Resolved once: the operator may configure a path that is itself a link to the
        # volume. Below this point no link is followed.
        self._root = os.path.realpath(root)
        self._atime_reliable = atime_reliable
        self._workers = max(1, int(workers))
        self._ops_per_s = max_ops_per_s
        self._ops_lock = threading.Lock()
        self._ops_next = 0.0
        self._should_stop = should_stop
        self._abandon = False
        self.left_directories = False
        """True after a ``remove_empty_dirs`` that a stop cut short: some of the directories
        that the deletions emptied are still there."""

    def _check_stop(self) -> None:
        """Give up (raise ``StopAsked``) if the process was asked to stop, or if the work the
        calling thread belongs to was abandoned because of a fault in another thread."""
        if self._abandon or self._should_stop():
            raise StopAsked

    def _spend(self, ops: int) -> None:
        """Wait until ``ops`` more filesystem operations fit under ``max_ops_per_s``.

        The wait is taken in pieces of at most ``STOP_CHECK_S``: one directory of 3,000 files
        under a limit of 300 operations a second is a wait of ten seconds, and a thread that
        sleeps through it would hold the process for as long after a stop. The time left is
        read from the clock after each piece: every sleep takes a little longer than asked,
        so 200 pieces of 0.05 s counted off one by one add up to more than 10 s. (A test that
        replaces ``time.sleep`` must let the clock advance; otherwise this loop spins.)
        """
        self._check_stop()
        if not self._ops_per_s:
            return
        with self._ops_lock:
            now = time.monotonic()
            start = max(now, self._ops_next)
            self._ops_next = start + ops / self._ops_per_s
        while (left := start - time.monotonic()) > 0:
            time.sleep(min(left, STOP_CHECK_S))
            self._check_stop()

    def _await(self, future: Future[Any]) -> Any:
        """The future's result. While it is not there, look each ``STOP_CHECK_S`` for a stop.

        A signal's handler runs in the main thread only, and only once that thread is back in
        Python code. So the main thread must not wait for a directory without a limit: the
        system may hand the signal to another thread.
        """
        while not future.done():
            # A second look: the future's own thread looks too, so without this one the stop
            # is taken when that thread next looks. No test tells the difference.
            self._check_stop()
            wait((future,), timeout=STOP_CHECK_S)
        return future.result()

    def _each(self, pool: ThreadPoolExecutor, fn: Callable[[Any], Any],
              items: Sequence[Any]) -> Iterator[Any]:
        """``fn`` of every item, in the order given, computed by the pool's threads.

        ``pool.map`` hands every item to the pool before the first result is looked at; a
        stop during that leaves a whole level of directories queued. Here the items are
        handed over ``HANDOVER`` at a time and a stop is looked for before each part.
        """
        for start in range(0, len(items), HANDOVER):
            self._check_stop()
            for future in [pool.submit(fn, item) for item in items[start:start + HANDOVER]]:
                yield self._await(future)

    def _all(self, name: str, fn: Callable[[Any], Any], items: Sequence[Any]) -> tuple[list[Any], bool]:
        """``fn`` of every item on a pool of threads, and whether a stop cut the work short.

        After a stop the results are those of the items that were carried out, in the order
        given; what was still queued was dropped, and what a thread had begun was finished or
        given up by that thread.
        """
        futures: list[Future[Any]] = []
        stopped = False
        try:
            with self._pool(name) as pool:
                for start in range(0, len(items), HANDOVER):
                    self._check_stop()
                    part = [pool.submit(fn, item) for item in items[start:start + HANDOVER]]
                    futures.extend(part)
                    for future in part:
                        self._await(future)         # raises what fn raised: a fault, or a stop
        except StopAsked:
            stopped = True
        # The pool has ended, so every future is done or cancelled.
        return [f.result() for f in futures
                if f.done() and not f.cancelled() and f.exception() is None], stopped

    def list(self, shard: tuple[int, int] | None = None) -> Iterator[ObjectInfo]:
        """Every object, in key order. One level of the tree at a time, directories in parallel.

        With ``shard = (k, n)``, only part ``k`` of ``n`` of the directories at ``SHARD_DEPTH``
        is entered: a sample of about one object in ``n``. Files above that depth are always
        listed.
        """
        found: list[ObjectInfo] = []
        level: list[tuple[str, ...]] = [()]
        with self._pool("fhr3-store-list") as pool:
            while level:
                below: list[tuple[str, ...]] = []
                for objects, dirs in self._each(pool, self._scan, level):
                    found.extend(objects)
                    below.extend(dirs)
                if shard is not None and below and len(below[0]) == self.SHARD_DEPTH:
                    k, n = shard
                    below = [d for d in below if zlib.crc32(d[-1].encode()) % n == k]
                level = below
        found.sort(key=lambda obj: obj.key)
        yield from found

    def delete(self, objects: Sequence[ObjectInfo]) -> DeleteResult:
        def one(obj: ObjectInfo) -> DeleteResult:
            mine = DeleteResult()
            self._delete_one(obj, mine)
            return mine

        done, stopped = self._all("fhr3-store-delete", one, objects)
        result = DeleteResult(stopped=stopped)
        for mine in done:                                     # in the order given
            result.deleted.extend(mine.deleted)
            result.missing.extend(mine.missing)
            result.changed.extend(mine.changed)
            result.errors.extend(mine.errors)
        return result

    def remove_empty_dirs(self, keys: Iterable[str]) -> int:
        """Remove the parent directories of ``keys`` that are now empty, never the root.

        Only the parents of deleted objects are tried, not every empty directory in the
        tree: an empty directory elsewhere may be one an engine has just created and is
        about to write its first object into.
        """
        parents = {parts[:depth] for parts in map(_split, keys) for depth in range(1, len(parts))}

        def remove(parts: tuple[str, ...]) -> bool:
            # Before each removal. Without this look the threads would remove on until the
            # main thread looks (``_await``), a moment later. No test tells the difference.
            self._check_stop()
            try:
                with self._open_dir(parts[:-1]) as fd:
                    os.rmdir(parts[-1], dir_fd=fd)
            except OSError:
                return False    # still in use, or already gone; either way not ours to remove
            return True

        removed = 0
        self.left_directories = False
        for depth in sorted({len(p) for p in parents}, reverse=True):          # children first
            done, stopped = self._all("fhr3-store-rmdir", remove,
                                      sorted(p for p in parents if len(p) == depth))
            removed += sum(done)
            if stopped:
                self.left_directories = True    # they stay; a later run does not come back to them
                break
        return removed

    @contextmanager
    def _pool(self, name: str) -> Iterator[ThreadPoolExecutor]:
        """A pool of threads for one piece of work.

        When its block is left by an exception (a stop, or a fault of the store), the threads
        are told to give up, what is still queued is dropped, and the wait is only for what a
        thread has in hand. ``with ThreadPoolExecutor(...)`` would carry out everything that is
        queued before it lets the exception pass: the rest of a level of directories, or the
        rest of the deletions.
        """
        self._abandon = False
        pool = ThreadPoolExecutor(self._workers, thread_name_prefix=name)
        try:
            yield pool
        except BaseException:
            self._abandon = True
            pool.shutdown(wait=True, cancel_futures=True)
            raise
        pool.shutdown(wait=True)

    def _last_used(self, st: os.stat_result) -> float:
        return max(st.st_atime, st.st_mtime) if self._atime_reliable else st.st_mtime

    @contextmanager
    def _open_dir(self, parts: Sequence[str]) -> Iterator[int]:
        """Yield a descriptor for the directory ``root/parts``, following no link on the way."""
        fd = os.open(self._root, _DIR_FLAGS)
        try:
            for part in parts:
                child = os.open(part, _DIR_FLAGS, dir_fd=fd)
                os.close(fd)
                fd = child
            yield fd
        finally:
            os.close(fd)

    def _scan(self, parts: tuple[str, ...]) -> tuple[list[ObjectInfo], list[tuple[str, ...]]]:
        """The objects directly in one directory, and its subdirectories."""
        prefix = "".join(part + "/" for part in parts)
        objects: list[ObjectInfo] = []
        dirs: list[tuple[str, ...]] = []
        try:
            self._spend(len(parts) + 2)             # open each component, then read the directory
            with self._open_dir(parts) as fd:
                names = os.listdir(fd)
                self._spend(len(names))             # one stat each
                for name in names:
                    self._check_stop()              # each file: on a network filesystem a stat is a round trip
                    try:
                        st = os.stat(name, dir_fd=fd, follow_symlinks=False)
                    except FileNotFoundError:
                        continue                # deleted while we were listing
                    if stat.S_ISREG(st.st_mode):
                        objects.append(ObjectInfo(prefix + name, st.st_size, self._last_used(st)))
                    elif stat.S_ISDIR(st.st_mode):
                        dirs.append(parts + (name,))
        except FileNotFoundError:
            if not parts:
                raise                           # no root: a failed listing, never an empty store
            # a subdirectory deleted while we were listing
        return objects, dirs

    def _delete_one(self, obj: ObjectInfo, result: DeleteResult) -> None:
        try:
            parts = _split(obj.key)
            self._spend(len(parts) + 2)             # open each component, stat, unlink
            with self._open_dir(parts[:-1]) as fd:
                st = os.stat(parts[-1], dir_fd=fd, follow_symlinks=False)
                if not stat.S_ISREG(st.st_mode):
                    result.errors.append((obj.key, "no longer a regular file; left alone"))
                elif self._last_used(st) > obj.last_used:
                    result.changed.append(obj.key)
                else:
                    os.unlink(parts[-1], dir_fd=fd)
                    result.deleted.append(obj.key)
        except FileNotFoundError:
            result.missing.append(obj.key)
        except (OSError, ValueError) as exc:
            result.errors.append((obj.key, str(exc)))


def _split(key: str) -> tuple[str, ...]:
    """Split a key into path components, refusing any key that could leave the root."""
    parts = tuple(key.split("/"))
    if any(part in ("", ".", "..") for part in parts):
        raise ValueError(f"not a path inside the store: {key!r}")
    return parts


class S3Backend:
    """A key prefix in an S3-compatible bucket, as written by vLLM's ``obj`` tier.

    ``last_used`` is LastModified, the only time S3 records: the time of the last write,
    not of the last read. ``prefix`` is treated as a directory, so ``prod/a`` manages
    ``prod/a/...`` and never ``prod/ab/...``.

    ``client`` is anything with boto3's ``list_objects_v2`` and ``delete_objects``. Left as
    None, a boto3 client is created; boto3 is imported only then, so the filesystem backend
    carries no dependency.

    On a bucket with versioning enabled a delete only adds a delete marker. Pair the
    manager with a lifecycle rule that expires noncurrent versions, or the bytes stay.

    ``should_stop`` says whether the process was asked to stop; it is looked at before every
    call of the object store. A call can wait for the network for a minute, so a stop must be
    able to end it: ``interruptible`` is a context manager within which the signal handler may
    interrupt the calling thread, and it is entered for the calls of the object store only.
    A listing that is stopped raises ``StopAsked``; a deletion returns what it did so far.
    """

    def __init__(self, bucket: str, prefix: str = "", client: Any = None,
                 endpoint_url: str | None = None,
                 should_stop: Callable[[], bool] = _never,
                 interruptible: Callable[[], Any] = _not_interruptible) -> None:
        self._bucket = bucket
        self._prefix = prefix if not prefix or prefix.endswith("/") else prefix + "/"
        self._client = client if client is not None else _boto3_client(endpoint_url)
        self._should_stop = should_stop
        self._interruptible = interruptible

    def _call(self, name: str, **request: Any) -> Any:
        """One call of the object store; raises ``StopAsked`` for a stop before or during it."""
        if self._should_stop():
            raise StopAsked
        response = _NO_ANSWER
        try:
            with self._interruptible():
                response = getattr(self._client, name)(**request)
        except KeyboardInterrupt:
            if not self._should_stop():
                raise                       # from the keyboard, not from a stop: not ours to take
            if response is _NO_ANSWER:      # the stop came while the call was on its way
                raise StopAsked from None
        return response

    def list(self) -> Iterator[ObjectInfo]:
        request: dict[str, Any] = {"Bucket": self._bucket, "Prefix": self._prefix}
        while True:
            page = self._call("list_objects_v2", **request)
            for item in page.get("Contents", ()):
                key = item["Key"][len(self._prefix):]
                if key and not key.endswith("/"):           # "folder" placeholders are not objects
                    yield ObjectInfo(key, item["Size"], item["LastModified"].timestamp())
            if not page.get("IsTruncated"):
                return
            request["ContinuationToken"] = page["NextContinuationToken"]

    def delete(self, objects: Sequence[ObjectInfo]) -> DeleteResult:
        """Delete in batches of ``S3_DELETE_BATCH``.

        S3 answers "deleted" for a key that was already absent, and the batch call is not
        made conditional on the object being unchanged since it was listed, so ``missing``
        and ``changed`` stay empty.
        """
        result = DeleteResult()
        for start in range(0, len(objects), S3_DELETE_BATCH):
            keys = [obj.key for obj in objects[start:start + S3_DELETE_BATCH]]
            try:
                failed = self._delete_batch(keys)
            except StopAsked:
                # Whether a batch that was on its way was carried out is not known; it is
                # counted as not deleted (up to S3_DELETE_BATCH objects), and the next run
                # lists the bucket again.
                result.stopped = True
                break
            result.deleted.extend(key for key in keys if key not in failed)
            result.errors.extend(failed.items())
        return result

    def remove_empty_dirs(self, keys: Iterable[str]) -> int:
        return 0                                            # an object store has no directories

    def _delete_batch(self, keys: Sequence[str]) -> dict[str, str]:
        """Delete up to one request's worth of keys; return ``{key: why}`` for the failures."""
        targets = [{"Key": self._prefix + key} for key in keys]
        try:
            response = self._call(
                "delete_objects", Bucket=self._bucket, Delete={"Objects": targets, "Quiet": True})
        except Exception as exc:    # botocore's errors share no narrower base class
            return {key: f"{type(exc).__name__}: {exc}" for key in keys}
        return {e["Key"][len(self._prefix):]: f"{e.get('Code')}: {e.get('Message')}"
                for e in response.get("Errors", ())}


def _boto3_client(endpoint_url: str | None) -> Any:
    try:
        import boto3
    except ImportError as exc:
        raise ImportError("the s3 backend needs boto3: pip install 'fhr3[s3]'") from exc
    return boto3.client("s3", endpoint_url=endpoint_url)


def make_backend(config: StoreConfig, should_stop: Callable[[], bool] = _never,
                 interruptible: Callable[[], Any] = _not_interruptible) -> Backend:
    """The backend a configuration describes.

    ``should_stop`` says whether the process was asked to stop; the backend then gives up its
    work (a listing raises ``StopAsked``). ``interruptible`` is used by the object store's
    backend only: see ``S3Backend``.
    """
    if config.backend == "fs":
        return FsBackend(config.root, config.atime_reliable, config.workers, config.max_ops_per_s,
                         should_stop)
    return S3Backend(config.bucket, config.prefix, endpoint_url=config.endpoint_url,
                     should_stop=should_stop, interruptible=interruptible)
