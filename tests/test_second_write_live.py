"""Run inside a vLLM image: the storage tier plug-in must load through vLLM's own factory."""

import pytest

tiering = pytest.importorskip("vllm.v1.kv_offload.tiering.factory", reason="needs an installed vLLM with tiering")


def test_tier_class_resolves_through_the_documented_out_of_tree_path():
    from vllm.v1.kv_offload.tiering.base import SecondaryTierManager

    cls = tiering.SecondaryTierFactory.get_tier_class(
        {"type": "SecondWriteTier", "module_path": "fhr3.policy.vllm_second_write_tier"})
    assert issubclass(cls, SecondaryTierManager)
    for name in ("lookup", "submit_store", "submit_load", "get_finished_jobs", "drain_jobs"):
        assert name in cls.__dict__, f"{name} must be implemented by the tier itself"


def test_the_answers_the_index_and_the_guard_give_exist_in_this_vllm():
    """With "index" or "gpu_compute_ms_per_chunk" set, the tier answers a lookup itself with vLLM's HIT and
    MISS, and it finishes a store job that has nothing left to write with a JobResult. If an upgrade
    renames either, this must fail in the image and not on the first request."""
    from vllm.v1.kv_offload.base import LookupResult
    from vllm.v1.kv_offload.tiering.base import JobResult

    assert hasattr(LookupResult, "HIT") and hasattr(LookupResult, "MISS")
    result = JobResult(job_id=1, success=True, transfer_bytes=0)
    assert (result.job_id, result.success, result.transfer_bytes) == (1, True, 0)

    import fhr3.policy.vllm_second_write_tier as tier
    assert tier.LookupResult is LookupResult and tier.SecondWriteTier is not None


def test_vllms_file_tier_names_one_file_per_chunk_which_marking_use_needs():
    """FHR 3.2 refreshes a chunk file's time stamp on use (``mark_used``). It finds the file through the wrapped file
    tier's ``file_mapper.get_file_name``: this vLLM must still have both."""
    from vllm.v1.kv_offload.file_mapper import FileMapper
    from vllm.v1.kv_offload.tiering.fs import manager

    assert callable(getattr(FileMapper, "get_file_name", None))
    assert "file_mapper" in open(manager.__file__).read()
