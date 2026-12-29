"""Time how fast a storage tier gives a chunk back: ``fhr3 tier-speed``.

A storage tier behind host memory saves GPU work only if a chunk comes back from it sooner than
the GPU computes it again. The replay cannot know that: it counts a chunk fetched from storage as
free. A tier inside the size and write-rate budgets can still take longer to find and read a
chunk than the GPU takes to compute it, and requests then queue behind the fetches. So before a
storage tier is recommended, the tier is timed from where the replicas run, and the figure is
given to ``fhr3 replay`` (``--storage-fetch-ms-per-chunk``).

    fhr3 tier-speed --root /mnt/fhr3-kv --chunk-bytes 917504 [--chunks 100] [--json]

``--root`` is any directory the replicas can reach: a shared mount, or a directory on the node's
own disk (``--root /mnt/nvme/fhr3-kv``). Timing it takes no GPU time.
``--chunk-bytes`` is the size of one stored object: for 256-token objects (vLLM's
``blocks_per_chunk`` 16 over 16-token blocks) give sixteen times the bytes, and sixteen times the
GPU's milliseconds.

What it does, inside ``--root``:

* If the directory already holds chunk files (a tier in use), it reads a sample of them and asks
  whether they and as many absent names exist. Those files were written by the engines some time
  ago, so the reads are as cold as a replica's would be.
* If not, it writes ``--chunks`` files of ``--chunk-bytes`` into a directory of its own, syncs
  them, times the same operations on them, and deletes them. Reads would then come back from the
  page cache where the filesystem has one, which makes the tier look faster than it is. So, where
  the system offers it (Linux), the kernel is asked to drop the files' pages first
  (``page_cache_drop_asked``); a disk of the node's own obeys, a network filesystem may not. Where
  it was not asked the report says so, and the write time is given as a second witness.
* If the store has a manifest (``.fhr3-index``, kept by FHR's storage tier with ``"index": true``),
  it reads it as a pod that starts would, and says how many chunks it names and how long that took.

Two figures are to be compared with the GPU's. ``fetch_ms_per_chunk`` is finding one chunk that
is there and reading it: what vLLM's own file tier does. ``fetch_ms_per_chunk_indexed`` is reading
it only: what FHR's tier does with its index on, where the lookup is answered from memory. Run it
while the tier is under the load it will have; an idle filesystem answers faster than a busy one.
"""

from __future__ import annotations

import argparse
import json
import os
import secrets
import sys
import time

from ..storemgr.index import INDEX_DIR_NAME, StoreIndex


def _sample(root: str, limit: int, suffix: str = ".bin") -> list[str]:
    """Up to ``limit`` existing chunk files under ``root``, without listing the whole tier."""
    found: list[str] = []
    for directory, _dirs, files in os.walk(root):
        for name in files:
            if name.endswith(suffix):
                found.append(os.path.join(directory, name))
                if len(found) >= limit:
                    return found
    return found


def _time(operation, items) -> float:
    """Mean milliseconds of ``operation`` over ``items``."""
    if not items:
        return float("nan")
    start = time.perf_counter()
    for item in items:
        operation(item)
    return 1000.0 * (time.perf_counter() - start) / len(items)


def _read(path: str) -> int:
    with open(path, "rb") as f:
        return len(f.read())


def _drop_from_page_cache(paths: list[str]) -> bool:
    """Ask the kernel to forget these files' pages, so that the next read comes from the device.

    True if it could be asked for every file. The files must have been synced: only clean pages
    are dropped. Linux has the call; macOS has not.
    """
    advise = getattr(os, "posix_fadvise", None)
    if advise is None:
        return False
    try:
        for path in paths:
            fd = os.open(path, os.O_RDONLY)
            try:
                advise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
            finally:
                os.close(fd)
    except OSError:
        return False
    return True


def manifest(root: str) -> dict | None:
    """Read the store's manifest as a pod that starts would. None if the store has none."""
    base = os.path.join(root, INDEX_DIR_NAME)
    if not os.path.isdir(base):
        return None
    entries = segments = 0
    start = time.perf_counter()
    for deployment in sorted(os.listdir(base)):
        index = StoreIndex(os.path.join(base, deployment), writer="tier-speed")    # reads; never writes
        index.refresh()
        entries += len(index)
        segments += index.stats["segments"]
    return {"index_entries": entries, "index_segments": segments,
            "index_load_ms": round(1000.0 * (time.perf_counter() - start), 3)}


def measure(root: str, chunk_bytes: int, chunks: int = 100) -> dict:
    """Time lookups and reads of chunk-sized files in ``root``. Deletes whatever it wrote."""
    existing = _sample(root, chunks)
    made = None
    write_ms = None
    dropped = False
    if existing:
        files, source = existing, "files the tier already held"
    else:
        made = os.path.join(root, ".fhr3-tier-speed-" + secrets.token_hex(6))
        os.makedirs(made)
        block = secrets.token_bytes(chunk_bytes)
        files = [os.path.join(made, f"{i:06d}.bin") for i in range(chunks)]

        def write(path: str) -> None:
            with open(path, "wb") as f:
                f.write(block)
                f.flush()
                os.fsync(f.fileno())

        write_ms = _time(write, files)
        dropped = _drop_from_page_cache(files)
        source = ("files written for this test" if dropped
                  else "files written for this test (reads may come from the page cache)")
    try:
        size = sum(os.path.getsize(p) for p in files) / len(files)
        found_ms = _time(os.path.exists, files)
        absent_ms = _time(os.path.exists, [p + ".absent" for p in files])
        read_ms = _time(_read, files)
    finally:
        if made is not None:
            for p in files:
                try:
                    os.remove(p)
                except OSError:
                    pass
            try:
                os.rmdir(made)
            except OSError:
                pass
    scale = chunk_bytes / size if size else 1.0          # sampled files of another size: scale the read
    report = {
        "root": root, "chunks_timed": len(files), "source": source, "chunk_bytes": chunk_bytes,
        "sampled_file_bytes": int(size),
        "lookup_ms_when_present": round(found_ms, 3), "lookup_ms_when_absent": round(absent_ms, 3),
        "read_ms_per_chunk": round(read_ms * scale, 3),
        "read_mb_per_s": round(size / 1e6 / (read_ms / 1000.0), 1) if read_ms > 0 else None,
        "fetch_ms_per_chunk": round(found_ms + read_ms * scale, 3),
        "fetch_ms_per_chunk_indexed": round(read_ms * scale, 3),
        "cold": made is None,
    }
    if write_ms is not None:
        report["write_ms_per_chunk_synced"] = round(write_ms, 3)
        report["page_cache_drop_asked"] = dropped
    report.update(manifest(root) or {})
    return report


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="fhr3 tier-speed", description=__doc__.split("\n\n")[0])
    p.add_argument("--root", required=True, help="the tier's directory, as the replicas mount it")
    p.add_argument("--chunk-bytes", type=int, required=True, help="bytes of one chunk: bytes per token times tokens per chunk")
    p.add_argument("--chunks", type=int, default=100, help="how many chunks to time")
    p.add_argument("--gpu-compute-ms-per-chunk", type=float, help="if given, the verdict is printed too")
    p.add_argument("--json", action="store_true")
    a = p.parse_args(argv)
    if a.chunk_bytes <= 0 or a.chunks <= 0:
        p.error("--chunk-bytes and --chunks must be positive")
    if not os.path.isdir(a.root):
        p.error(f"{a.root} is not a directory")
    r = measure(a.root, a.chunk_bytes, a.chunks)
    if a.gpu_compute_ms_per_chunk is not None:
        r["gpu_compute_ms_per_chunk"] = a.gpu_compute_ms_per_chunk
        r["tier_faster_than_gpu"] = r["fetch_ms_per_chunk"] < a.gpu_compute_ms_per_chunk
        r["tier_faster_than_gpu_indexed"] = r["fetch_ms_per_chunk_indexed"] < a.gpu_compute_ms_per_chunk
    if a.json:
        print(json.dumps(r))
        return 0
    print(f"{r['chunks_timed']} chunks of {r['chunk_bytes']:,} bytes in {r['root']}: {r['source']}")
    print(f"  finding a chunk that is there: {r['lookup_ms_when_present']:.2f} ms; one that is not: {r['lookup_ms_when_absent']:.2f} ms")
    print(f"  reading a chunk: {r['read_ms_per_chunk']:.2f} ms ({r['read_mb_per_s']} MB/s)")
    if "write_ms_per_chunk_synced" in r:
        print(f"  writing a chunk and syncing it: {r['write_ms_per_chunk_synced']:.2f} ms")
    print(f"  fetch (find and read): {r['fetch_ms_per_chunk']:.2f} ms per chunk   -> fhr3 replay --storage-fetch-ms-per-chunk {r['fetch_ms_per_chunk']}")
    print(f"  fetch with FHR's index on (read only; the lookup is answered from memory): {r['fetch_ms_per_chunk_indexed']:.2f} ms per chunk")
    if "index_entries" in r:
        print(f"  the store's manifest names {r['index_entries']:,} chunks in {r['index_segments']} segments; "
              f"a pod that starts reads it in {r['index_load_ms']:.0f} ms")
    if not r["cold"] and not r.get("page_cache_drop_asked"):
        print("  These reads may have come from the page cache. Time a tier that the engines have written to, under load, before relying on the figure.")
    elif not r["cold"]:
        print("  The kernel was asked to drop these files from the page cache before they were read. A network filesystem "
              "may not have obeyed: time a tier that the engines have written to, under load, before relying on the figure.")
    if "tier_faster_than_gpu" in r:
        print(f"  the GPU computes a chunk in {a.gpu_compute_ms_per_chunk:.2f} ms: the tier is "
              + ("faster" if r["tier_faster_than_gpu"] else "SLOWER; offloading to it would slow requests down")
              + "; with FHR's index on it is "
              + ("faster" if r["tier_faster_than_gpu_indexed"] else "SLOWER"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
