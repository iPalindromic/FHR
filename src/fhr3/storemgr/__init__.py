"""Store manager: keeps a KV store within budget, and what a pod needs to use the store
quickly.

The store is a directory that vLLM's ``fs`` tier writes to (a shared volume, or a directory on
the node's own disk) or a bucket for its ``obj`` tier. Three things live here:

- ``manager``, ``backends``, ``config``, ``cli``: the job that deletes, described below.
- ``index``: what the store holds, kept in each pod's memory and rebuilt from a manifest in the
  store, so that a lookup never touches the file system and a pod that starts can use what the
  others wrote.
- ``guard``: the decision, made while the pod runs, to let the GPU compute a chunk when fetching
  it has become the slower of the two.

``index`` and ``guard`` are used inside the engine by ``fhr3.policy.vllm_second_write_tier``.

vLLM's ``fs`` and ``obj`` storage tiers have no size limit and never delete, so a
store grows until writes fail or the bill does. The store manager is the job that deletes. It
runs beside the store with access to the store and nothing else::

    python -m fhr3.storemgr --config store.json [--dry-run] [--once | --interval SECONDS]

or, from code::

    config = load("store.json")
    report = StoreManager(config, make_backend(config)).run_once()

What it deletes (``manager``; each policy is switched on by its configuration field):

- **Tenant offboarding** (``purge_prefixes``): everything under the listed sub-paths.
- **Configuration change** (``keep_configs``): a new model, block size or layout writes
  under a new ``<model>_<digest>``; every other top-level configuration is deleted once it
  has been idle for a grace period. Configurations are the top-level directories of the
  store, so point the manager at one namespace when using this.
- **Age** (``ttl_s``): objects not used within the time-to-live.
- **Size** (``max_bytes``): once over budget, the least recently used objects, down to a
  low watermark.

What "used" means. The manager sees names and timestamps only; it never reads an object
and holds no keys, so the time an object was last used is whatever the store records:

- On a filesystem the natural answer is the access time, but most volumes are mounted
  ``relatime`` or ``noatime``, where it lags by up to a day or never moves. So by default
  (``atime_reliable: false``) the *modification* time stands in for last use. That makes
  "least recently used" mean "least recently written", and ageing delete an object a fixed
  time after it was written however often it is read. To keep that from churning objects
  in constant use, the time-to-live is floored at one day in this mode.
- With ``atime_reliable: true`` (a ``strictatime`` mount) last use is the later of access
  and modification time, and the time-to-live floor is one hour.
- On S3 only LastModified exists, so it behaves like the default filesystem mode.

One file is exempt from the age and size policies: ``<configuration>/config.json``, the
record an engine writes once on first start. It is not KV and nothing rewrites it, so it goes
only when its whole configuration goes (a purge or a configuration change).

The manifest files under ``.fhr3-index/`` are deleted by age as the objects they name are, and
by a purge of the sub-path they are in. They are never deleted to make room and are not a
configuration (``manager.is_index_record``).

What it will not do:

- Leave the configured root, or follow a symbolic link: links are skipped, not deleted.
- Delete an object used within ``min_age_s``, or used since it was listed: it may be a
  write in flight.
- Delete more than ``max_delete_per_run`` objects in one run, or anything in a dry run.
- Remove the root, or any directory its own deletions did not empty.
- Treat an object that vanished between listing and deletion as an error.
- Delete anything when the store cannot be listed in full.
"""

from .backends import Backend, DeleteResult, FsBackend, ObjectInfo, S3Backend, StopAsked, make_backend
from .config import ConfigError, StoreConfig, from_dict, load
from .guard import FetchGuard
from .index import INDEX_DIR_NAME, StoreIndex
from .manager import Deletion, Plan, Reason, Report, StoreManager, plan

__all__ = [
    "Backend",
    "ConfigError",
    "DeleteResult",
    "Deletion",
    "FetchGuard",
    "FsBackend",
    "INDEX_DIR_NAME",
    "ObjectInfo",
    "Plan",
    "Reason",
    "Report",
    "S3Backend",
    "StoreConfig",
    "StoreIndex",
    "StoreManager",
    "StopAsked",
    "from_dict",
    "load",
    "make_backend",
    "plan",
]
