from __future__ import annotations

import json

from pipelines.full_dataset_construction.modernbert_filter_entrypoint import (
    StreamingMetricAccumulator,
    compact_source_family,
    model_load_kwargs,
    patch_torch_float8_compatibility,
    prediction_row,
)


class _Cuda:
    def __init__(self, available: bool) -> None:
        self._available = available

    def is_available(self) -> bool:
        return self._available


class _Torch:
    bfloat16 = "bfloat16"
    float16 = "float16"
    float32 = "float32"

    def __init__(self, cuda_available: bool) -> None:
        self.cuda = _Cuda(cuda_available)


def test_modernbert_filter_loads_configured_dtype_on_cuda() -> None:
    kwargs = model_load_kwargs(
        {"trust_remote_code": False, "torch_dtype": "bfloat16"},
        _Torch(cuda_available=True),
    )

    assert kwargs == {"trust_remote_code": False, "torch_dtype": "bfloat16"}


def test_modernbert_filter_omits_dtype_without_cuda() -> None:
    kwargs = model_load_kwargs(
        {"trust_remote_code": False, "torch_dtype": "bfloat16"},
        _Torch(cuda_available=False),
    )

    assert kwargs == {"trust_remote_code": False}


def test_patch_torch_float8_compatibility_adds_missing_e8m0_alias() -> None:
    class TorchWithOtherFloat8:
        float8_e4m3fn = "float8_e4m3fn"

    patch_torch_float8_compatibility(TorchWithOtherFloat8)

    assert TorchWithOtherFloat8.float8_e8m0fnu == "float8_e4m3fn"


def test_patch_torch_float8_compatibility_preserves_existing_e8m0() -> None:
    class TorchWithE8M0:
        float8_e8m0fnu = "existing"
        float8_e4m3fn = "other"

    patch_torch_float8_compatibility(TorchWithE8M0)

    assert TorchWithE8M0.float8_e8m0fnu == "existing"


def test_compact_source_family_drops_embedded_queue_source_metadata() -> None:
    raw_source = (
        "synthetic_neg|cross_anchor|source_group=task-1|source_candidate=candidate-1|"
        'source={"abstract":"'
        + ("large metadata " * 100)
        + '"}'
    )

    assert compact_source_family(raw_source) == "synthetic_neg|cross_anchor"


def test_compact_source_family_collapses_json_metadata_source() -> None:
    raw_source = '{"original_query":"Alzheimer disease","domain":"bio","entity":"x"}'

    assert compact_source_family(raw_source) == "json_metadata"


def test_streaming_metrics_do_not_serialize_raw_source_provenance() -> None:
    accumulator = StreamingMetricAccumulator()
    raw_prefix = (
        "synthetic_neg|cross_anchor|source_group=task-1|source_candidate=candidate-1|"
        'source={"abstract":"'
        + ("large metadata " * 100)
    )
    config = {"model": {"model_id": "unit-modernbert"}, "run_name": "unit-run"}
    thresholds = {"abstractive_descriptions": 0.5}

    for index in range(100):
        raw_source = f'{raw_prefix}{index}"}}'
        example = {
            "sample_id": f"sample-{index}",
            "join_key": "sample_id",
            "dataset_setting": "abstractive_descriptions",
            "source": raw_source,
            "source_family": raw_source,
            "split": "test",
            "task_shape": "pairwise",
            "difficulty_level": "queue",
            "difficulty_subset": None,
        }
        row = prediction_row(
            example,
            {"score_positive_label": 0.75},
            config=config,
            thresholds=thresholds,
            thresholds_by_task={},
        )
        accumulator.add_row(example, row)

    metrics = {
        "prediction_summary": accumulator.prediction_summary.as_dict(),
        "by_source_family": accumulator.by_source_family.as_dict(),
        "input_counts": accumulator.input_counts_dict(),
    }
    serialized = json.dumps(metrics, sort_keys=True)

    assert set(metrics["by_source_family"]) == {"synthetic_neg|cross_anchor"}
    assert metrics["input_counts"]["source_families"] == {"synthetic_neg|cross_anchor": 100}
    assert "by_source" not in metrics
    assert "source={" not in serialized
    assert len(serialized.encode("utf-8")) < 10_000


def test_streaming_metrics_do_not_group_by_json_metadata_source() -> None:
    accumulator = StreamingMetricAccumulator()
    config = {"model": {"model_id": "unit-modernbert"}, "run_name": "unit-run"}
    thresholds = {"abstractive_descriptions": 0.5}

    for index in range(100):
        raw_source = json.dumps({"original_query": f"query {index}", "domain": "bio", "metadata": "x" * 500})
        example = {
            "sample_id": f"json-sample-{index}",
            "join_key": "sample_id",
            "dataset_setting": "abstractive_descriptions",
            "source": raw_source,
            "source_family": raw_source,
            "split": "test",
            "task_shape": "pairwise",
            "difficulty_level": "queue",
            "difficulty_subset": None,
        }
        row = prediction_row(
            example,
            {"score_positive_label": 0.75},
            config=config,
            thresholds=thresholds,
            thresholds_by_task={},
        )
        accumulator.add_row(example, row)

    metrics = {
        "by_source_family": accumulator.by_source_family.as_dict(),
        "input_counts": accumulator.input_counts_dict(),
    }
    serialized = json.dumps(metrics, sort_keys=True)

    assert set(metrics["by_source_family"]) == {"json_metadata"}
    assert metrics["input_counts"]["source_families"] == {"json_metadata": 100}
    assert "original_query" not in serialized
    assert len(serialized.encode("utf-8")) < 5_000
