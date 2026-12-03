"""Run ModernBERT remove/retain inference for a full-dataset shard."""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any, Iterable, Iterator, TextIO

try:
    from remove_retain_contract import BINARY_PREDICTION_THRESHOLD, resolve_torch_dtype, write_json, write_jsonl
    from remove_retain_selected_filter_entrypoint import (
        NEUTRAL_STRUCTURED_INPUT_FORMAT,
        TOKENIZER_PAD_TO_MULTIPLE_OF,
        classifier_parse_source,
        classifier_text,
        prediction_outputs_from_scores,
        softmax_positive_scores,
        summarize_prompt_token_counts,
    )
except ModuleNotFoundError:
    from scripts.remove_retain_contract import BINARY_PREDICTION_THRESHOLD, resolve_torch_dtype, write_json, write_jsonl
    from scripts.remove_retain_selected_filter_entrypoint import (
        NEUTRAL_STRUCTURED_INPUT_FORMAT,
        TOKENIZER_PAD_TO_MULTIPLE_OF,
        classifier_parse_source,
        classifier_text,
        prediction_outputs_from_scores,
        softmax_positive_scores,
        summarize_prompt_token_counts,
    )


PASSTHROUGH_FIELDS = (
    "pair_id",
    "positive_example_id",
    "negative_example_id",
    "positive_doc_id",
    "negative_doc_id",
    "anchor_corpus_id",
    "positive_corpus_id",
    "positive_candidate_index",
    "positive_source",
    "positive_specter2_rank",
    "positive_relevance",
    "positive_is_key",
    "negative_corpus_id",
    "negative_candidate_index",
    "negative_source",
    "negative_source_family",
    "negative_specter2_rank",
    "negative_relevance",
    "negative_is_key",
    "task_key",
)

MAX_METRIC_GROUP_KEY_LENGTH = 256
MAX_METRIC_GROUPS = 1000
METRIC_OVERFLOW_GROUP = "__other__"
UNKNOWN_SOURCE_FAMILY = "unknown"
JSON_METADATA_SOURCE_FAMILY = "json_metadata"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--examples-input", required=True)
    parser.add_argument("--model-dir", required=True)
    parser.add_argument("--predictions-output", default=None)
    parser.add_argument("--metrics-output", required=True)
    parser.add_argument("--run-summary-output", required=True)
    parser.add_argument("--decisions-output", default=None)
    parser.add_argument("--shard-index", type=int, default=None)
    parser.add_argument("--shard-count", type=int, default=None)
    return parser.parse_args()


def log_progress(message: str) -> None:
    print(f"[modernbert-filter-entrypoint] {message}", file=sys.stderr, flush=True)


def read_json(path: Path) -> Any:
    return json.loads(path.read_text())


def read_jsonl_gz(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with gzip.open(path, "rt") as handle:
        for line in handle:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def iter_jsonl_gz(path: Path) -> Iterator[dict[str, Any]]:
    with gzip.open(path, "rt") as handle:
        for line in handle:
            if line.strip():
                yield json.loads(line)


def iter_parquet(path: Path, *, batch_size: int = 8192) -> Iterator[dict[str, Any]]:
    import pyarrow.parquet as pq

    parquet_file = pq.ParquetFile(path)
    for batch in parquet_file.iter_batches(batch_size=batch_size):
        for row in batch.to_pylist():
            yield row


def iter_examples(path: Path) -> Iterator[dict[str, Any]]:
    if path.suffix == ".parquet":
        yield from iter_parquet(path)
        return
    if path.name.endswith(".jsonl.gz"):
        yield from iter_jsonl_gz(path)
        return
    raise RuntimeError(f"Unsupported ModernBERT filter examples input format: {path}")


def batched(iterator: Iterable[dict[str, Any]], batch_size: int) -> Iterator[list[dict[str, Any]]]:
    batch: list[dict[str, Any]] = []
    for row in iterator:
        batch.append(row)
        if len(batch) >= batch_size:
            yield batch
            batch = []
    if batch:
        yield batch


def score_summary(rows: list[dict[str, Any]]) -> dict[str, Any]:
    scores = [float(row["score_retain"]) for row in rows if isinstance(row.get("score_retain"), (int, float))]
    keep_count = sum(1 for row in rows if row.get("modernbert_filter_keep") is True)
    return {
        "total": len(rows),
        "valid_scores": len(scores),
        "invalid_scores": len(rows) - len(scores),
        "keep_count": keep_count,
        "drop_count": len(rows) - keep_count,
        "keep_rate": keep_count / len(rows) if rows else None,
        "score_min": min(scores) if scores else None,
        "score_max": max(scores) if scores else None,
        "score_mean": sum(scores) / len(scores) if scores else None,
    }


def grouped_summary(rows: list[dict[str, Any]], key: str) -> dict[str, Any]:
    grouped: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        grouped.setdefault(str(row.get(key)), []).append(row)
    return {group: score_summary(group_rows) for group, group_rows in sorted(grouped.items())}


def bounded_metric_key(value: Any, *, max_length: int = MAX_METRIC_GROUP_KEY_LENGTH) -> str:
    key = str(value).strip() if value is not None else ""
    if not key:
        return UNKNOWN_SOURCE_FAMILY
    if len(key) <= max_length:
        return key
    digest = hashlib.sha256(key.encode("utf-8")).hexdigest()[:12]
    suffix = f"#sha256={digest}"
    return f"{key[: max_length - len(suffix)]}{suffix}"


def compact_source_family(value: Any) -> str:
    source = str(value).strip() if value is not None else ""
    if not source:
        return UNKNOWN_SOURCE_FAMILY
    if source.startswith(("{", "[")):
        return JSON_METADATA_SOURCE_FAMILY
    source = source.split("|source=", 1)[0]
    family_parts: list[str] = []
    for part in source.split("|"):
        part = part.strip()
        if not part:
            continue
        if part.startswith(("{", "[")):
            return JSON_METADATA_SOURCE_FAMILY
        if "=" in part:
            break
        family_parts.append(part)
    if family_parts:
        source = "|".join(family_parts)
    elif "{" in source or "}" in source:
        source = UNKNOWN_SOURCE_FAMILY
    return bounded_metric_key(source)


def source_family_for_metrics(example: dict[str, Any], row: dict[str, Any] | None = None) -> str:
    for source in (
        example.get("source_family"),
        row.get("source_family") if row else None,
        example.get("source"),
        row.get("source") if row else None,
    ):
        family = compact_source_family(source)
        if family != UNKNOWN_SOURCE_FAMILY:
            return family
    return UNKNOWN_SOURCE_FAMILY


def bounded_counter_dict(counter: Counter[str], *, max_items: int = MAX_METRIC_GROUPS) -> dict[str, int]:
    bounded_counts: Counter[str] = Counter()
    for key, count in counter.items():
        bounded_counts[bounded_metric_key(key)] += count
    most_common = bounded_counts.most_common(max_items)
    result = dict(sorted(most_common))
    remainder = sum(bounded_counts.values()) - sum(result.values())
    if remainder:
        result[METRIC_OVERFLOW_GROUP] = result.get(METRIC_OVERFLOW_GROUP, 0) + remainder
    return result


class ScoreSummaryAccumulator:
    def __init__(self) -> None:
        self.total = 0
        self.valid_scores = 0
        self.keep_count = 0
        self.score_sum = 0.0
        self.score_min: float | None = None
        self.score_max: float | None = None

    def add(self, row: dict[str, Any]) -> None:
        self.total += 1
        score = row.get("score_retain")
        if isinstance(score, (int, float)):
            value = float(score)
            self.valid_scores += 1
            self.score_sum += value
            self.score_min = value if self.score_min is None else min(self.score_min, value)
            self.score_max = value if self.score_max is None else max(self.score_max, value)
        if row.get("modernbert_filter_keep") is True:
            self.keep_count += 1

    def as_dict(self) -> dict[str, Any]:
        return {
            "total": self.total,
            "valid_scores": self.valid_scores,
            "invalid_scores": self.total - self.valid_scores,
            "keep_count": self.keep_count,
            "drop_count": self.total - self.keep_count,
            "keep_rate": self.keep_count / self.total if self.total else None,
            "score_min": self.score_min,
            "score_max": self.score_max,
            "score_mean": self.score_sum / self.valid_scores if self.valid_scores else None,
        }


class GroupedScoreSummaryAccumulator:
    def __init__(self, *, max_groups: int = MAX_METRIC_GROUPS) -> None:
        self.groups: dict[str, ScoreSummaryAccumulator] = {}
        self.max_groups = max_groups

    def add(self, key: Any, row: dict[str, Any]) -> None:
        group = bounded_metric_key(key)
        if group not in self.groups and len(self.groups) >= self.max_groups:
            group = METRIC_OVERFLOW_GROUP
        if group not in self.groups:
            self.groups[group] = ScoreSummaryAccumulator()
        self.groups[group].add(row)

    def as_dict(self) -> dict[str, Any]:
        return {group: accumulator.as_dict() for group, accumulator in sorted(self.groups.items())}


class PromptTokenSummaryAccumulator:
    def __init__(self) -> None:
        self.count = 0
        self.total = 0
        self.minimum: int | None = None
        self.maximum: int | None = None

    def add(self, value: int) -> None:
        self.count += 1
        self.total += value
        self.minimum = value if self.minimum is None else min(self.minimum, value)
        self.maximum = value if self.maximum is None else max(self.maximum, value)

    def as_dict(self) -> dict[str, float | int | None]:
        return {
            "prompt_count": self.count,
            "prompt_min": self.minimum,
            "prompt_max": self.maximum,
            "prompt_mean": self.total / self.count if self.count else None,
            "completion_count": 0,
            "completion_min": None,
            "completion_max": None,
            "completion_mean": None,
        }


class StreamingMetricAccumulator:
    def __init__(self) -> None:
        self.prediction_summary = ScoreSummaryAccumulator()
        self.by_dataset_setting = GroupedScoreSummaryAccumulator()
        self.by_source_family = GroupedScoreSummaryAccumulator()
        self.by_split = GroupedScoreSummaryAccumulator()
        self.input_counts = {
            "dataset_settings": Counter(),
            "source_families": Counter(),
            "splits": Counter(),
            "task_shapes": Counter(),
        }
        self.prompt_tokens = PromptTokenSummaryAccumulator()

    def add_row(self, example: dict[str, Any], row: dict[str, Any]) -> None:
        source_family = source_family_for_metrics(example, row)
        self.prediction_summary.add(row)
        self.by_dataset_setting.add(row.get("dataset_setting"), row)
        self.by_source_family.add(source_family, row)
        self.by_split.add(row.get("split"), row)
        self.input_counts["dataset_settings"][example["dataset_setting"]] += 1
        self.input_counts["source_families"][source_family] += 1
        self.input_counts["splits"][example["split"]] += 1
        self.input_counts["task_shapes"][example["task_shape"]] += 1

    def add_prompt_token_count(self, value: int) -> None:
        self.prompt_tokens.add(value)

    def input_counts_dict(self) -> dict[str, dict[str, int]]:
        return {key: bounded_counter_dict(counter) for key, counter in self.input_counts.items()}


def decision_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    fields = (
        "sample_id",
        "modernbert_filter_keep",
        "modernbert_filter_status",
        "filter_reason",
        "score_retain",
        "score_remove",
        "threshold",
        "model_id",
        "run_name",
    )
    return [{field: row.get(field) for field in fields} for row in rows]


def decision_schema() -> Any:
    import pyarrow as pa

    return pa.schema(
        [
            ("sample_id", pa.string()),
            ("modernbert_filter_keep", pa.bool_()),
            ("modernbert_filter_status", pa.string()),
            ("filter_reason", pa.string()),
            ("score_retain", pa.float64()),
            ("score_remove", pa.float64()),
            ("threshold", pa.float64()),
            ("model_id", pa.string()),
            ("run_name", pa.string()),
        ]
    )


def write_decisions_parquet_batches(path: Path, row_batches: Iterable[list[dict[str, Any]]]) -> int:
    try:
        import pyarrow as pa
        import pyarrow.parquet as pq
    except ModuleNotFoundError as exc:
        raise RuntimeError("Writing parquet decisions requires pyarrow") from exc

    path.parent.mkdir(parents=True, exist_ok=True)
    schema = decision_schema()
    row_count = 0
    with pq.ParquetWriter(path, schema=schema, compression="snappy") as writer:
        wrote_batch = False
        for rows in row_batches:
            compact_rows = decision_rows(rows)
            table = pa.Table.from_pylist(compact_rows, schema=schema)
            writer.write_table(table)
            row_count += len(compact_rows)
            wrote_batch = True
        if not wrote_batch:
            writer.write_table(pa.Table.from_pylist([], schema=schema))
    return row_count


def write_decisions(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    compact_rows = decision_rows(rows)
    if path.suffix == ".parquet":
        write_decisions_parquet_batches(path, [rows])
        return
    with path.open("w") as handle:
        fields = tuple(compact_rows[0]) if compact_rows else (
            "sample_id",
            "modernbert_filter_keep",
            "modernbert_filter_status",
            "filter_reason",
            "score_retain",
            "score_remove",
            "threshold",
            "model_id",
            "run_name",
        )
        handle.write("\t".join(fields) + "\n")
        for row in compact_rows:
            handle.write("\t".join("" if row.get(field) is None else str(row.get(field)) for field in fields) + "\n")


class StreamingOutputWriter:
    def __init__(self, *, predictions_output: Path | None, decisions_output: Path | None) -> None:
        self.predictions_handle: TextIO | None = None
        self.decisions_writer: Any | None = None
        self.decisions_schema: Any | None = None
        if predictions_output is not None:
            predictions_output.parent.mkdir(parents=True, exist_ok=True)
            self.predictions_handle = predictions_output.open("w")
        if decisions_output is not None:
            if decisions_output.suffix != ".parquet":
                raise RuntimeError("Streaming decisions output currently requires a .parquet path.")
            try:
                import pyarrow.parquet as pq
            except ModuleNotFoundError as exc:
                raise RuntimeError("Writing parquet decisions requires pyarrow") from exc
            decisions_output.parent.mkdir(parents=True, exist_ok=True)
            self.decisions_schema = decision_schema()
            self.decisions_writer = pq.ParquetWriter(decisions_output, self.decisions_schema, compression="snappy")

    def write(self, rows: list[dict[str, Any]]) -> None:
        if self.predictions_handle is not None:
            for row in rows:
                self.predictions_handle.write(json.dumps(row, sort_keys=True) + "\n")
        if self.decisions_writer is not None:
            import pyarrow as pa

            self.decisions_writer.write_table(pa.Table.from_pylist(decision_rows(rows), schema=self.decisions_schema))

    def close(self) -> None:
        if self.decisions_writer is not None:
            self.decisions_writer.close()
            self.decisions_writer = None
        if self.predictions_handle is not None:
            self.predictions_handle.close()
            self.predictions_handle = None

    def __enter__(self) -> "StreamingOutputWriter":
        return self

    def __exit__(self, exc_type: Any, exc: Any, traceback: Any) -> None:
        self.close()


def threshold_for_example(example: dict[str, Any], thresholds: dict[str, float], thresholds_by_task: dict[str, float]) -> float:
    task_key = example.get("task_key")
    if task_key is not None and str(task_key) in thresholds_by_task:
        return thresholds_by_task[str(task_key)]
    return thresholds[str(example["dataset_setting"])]


def model_load_kwargs(runtime_cfg: dict[str, Any], torch: Any) -> dict[str, Any]:
    kwargs: dict[str, Any] = {"trust_remote_code": bool(runtime_cfg.get("trust_remote_code", False))}
    if torch.cuda.is_available():
        kwargs["torch_dtype"] = resolve_torch_dtype(runtime_cfg, torch)
    return kwargs


def patch_torch_float8_compatibility(torch: Any) -> None:
    """Keep newer Transformers imports working on Beaker images with older Torch."""

    if hasattr(torch, "float8_e8m0fnu"):
        return
    if hasattr(torch, "float8_e4m3fn"):
        torch.float8_e8m0fnu = torch.float8_e4m3fn
    elif hasattr(torch, "uint8"):
        torch.float8_e8m0fnu = torch.uint8


def infer_classifier_batch(
    batch_examples: list[dict[str, Any]],
    *,
    prompt_style: str,
    input_format: str,
    max_sequence_length: int,
    truncation_strategy: str,
    parse_source: str,
    tokenizer: Any,
    model: Any,
    torch: Any,
) -> tuple[list[dict[str, Any]], list[int]]:
    device = next(model.parameters()).device
    texts = [classifier_text(example, prompt_style, input_format) for example in batch_examples]
    encoded = tokenizer(
        texts,
        padding=True,
        truncation=True,
        max_length=max_sequence_length,
        pad_to_multiple_of=TOKENIZER_PAD_TO_MULTIPLE_OF,
        return_tensors="pt",
    )
    prompt_token_counts = [int(mask.sum().item()) for mask in encoded["attention_mask"]]
    encoded = {key: value.to(device) for key, value in encoded.items()}
    with torch.no_grad():
        logits = model(**encoded).logits
    scores = softmax_positive_scores(logits, torch)
    return prediction_outputs_from_scores(batch_examples, scores, parse_source), prompt_token_counts


def infer_with_classifier(
    examples: list[dict[str, Any]],
    config: dict[str, Any],
    tokenizer: Any,
    model: Any,
    torch: Any,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    runtime_cfg = config["runtime"]
    prompt_style = str(config.get("prompt_style", ""))
    input_format = str(runtime_cfg.get("input_format", NEUTRAL_STRUCTURED_INPUT_FORMAT))
    max_sequence_length = int(config["finetune"].get("max_sequence_length", runtime_cfg.get("max_sequence_length", 4096)))
    truncation_strategy = str(runtime_cfg.get("truncation_strategy", "longest_first"))
    batch_size = int(runtime_cfg.get("inference_batch_size", config["finetune"].get("per_device_eval_batch_size", 16)))
    progress_log_interval = int(runtime_cfg.get("progress_log_interval_examples", 0) or 0)
    device = next(model.parameters()).device
    model.eval()
    scores: list[float] = []
    prompt_token_counts: list[int] = []
    started_at = time.time()
    next_progress_log = progress_log_interval
    for batch_start in range(0, len(examples), batch_size):
        batch_examples = examples[batch_start : batch_start + batch_size]
        batch_outputs, batch_prompt_token_counts = infer_classifier_batch(
            batch_examples,
            prompt_style=prompt_style,
            input_format=input_format,
            max_sequence_length=max_sequence_length,
            truncation_strategy=truncation_strategy,
            parse_source=classifier_parse_source(config),
            tokenizer=tokenizer,
            model=model,
            torch=torch,
        )
        prompt_token_counts.extend(batch_prompt_token_counts)
        scores.extend(float(output["score_positive_label"]) for output in batch_outputs)
        processed_count = min(batch_start + len(batch_examples), len(examples))
        if progress_log_interval > 0 and (processed_count >= next_progress_log or processed_count == len(examples)):
            elapsed_seconds = time.time() - started_at
            examples_per_second = processed_count / elapsed_seconds if elapsed_seconds > 0 else None
            rate_text = f"{examples_per_second:.2f} examples/sec" if examples_per_second else "unknown rate"
            log_progress(
                f"processed {processed_count:,}/{len(examples):,} examples "
                f"({processed_count / len(examples):.1%}) in {elapsed_seconds:.1f}s at {rate_text}"
            )
            while next_progress_log <= processed_count:
                next_progress_log += progress_log_interval
    outputs = prediction_outputs_from_scores(examples, scores, classifier_parse_source(config))
    for output, token_count in zip(outputs, prompt_token_counts, strict=True):
        output["prompt_token_count"] = token_count
    return outputs, {
        "backend": "sequence_classification",
        "device": str(device),
        "binary_scoring_method": "sequence_classifier_softmax",
        "binary_prediction_threshold": BINARY_PREDICTION_THRESHOLD,
        "inference_batch_size": batch_size,
        "max_sequence_length": max_sequence_length,
        "pad_to_multiple_of": TOKENIZER_PAD_TO_MULTIPLE_OF,
        "input_format": input_format,
        "truncation_strategy": truncation_strategy,
        "progress_log_interval_examples": progress_log_interval,
        "eval_token_lengths": summarize_prompt_token_counts(prompt_token_counts),
    }


def prediction_row(
    example: dict[str, Any],
    output: dict[str, Any],
    *,
    config: dict[str, Any],
    thresholds: dict[str, float],
    thresholds_by_task: dict[str, float],
) -> dict[str, Any]:
    score = float(output["score_positive_label"])
    setting = str(example["dataset_setting"])
    threshold = threshold_for_example(example, thresholds, thresholds_by_task)
    keep = score >= threshold
    source_family = source_family_for_metrics(example)
    row = {
        "sample_id": example["sample_id"],
        "join_key": example["join_key"],
        "dataset_setting": setting,
        "source": example["source"],
        "source_family": source_family,
        "split": example["split"],
        "task_shape": example["task_shape"],
        "difficulty_level": example.get("difficulty_level"),
        "difficulty_subset": example.get("difficulty_subset"),
        "model_id": config["model"]["model_id"],
        "run_name": config["run_name"],
        "score_retain": score,
        "score_remove": 1.0 - score,
        "threshold": threshold,
        "modernbert_filter_keep": keep,
        "modernbert_filter_status": "retain" if keep else "remove",
        "filter_reason": "modernbert_setting_threshold",
        "prompt_token_count": output.get("prompt_token_count"),
        "completion_token_count": output.get("completion_token_count"),
        "parse_source": output.get("parse_source"),
    }
    if example["join_key"] == "example_id":
        row["example_id"] = example["sample_id"]
        row["record_id"] = None
    else:
        row["example_id"] = None
        row["record_id"] = example["sample_id"]
    for field_name in PASSTHROUGH_FIELDS:
        if field_name in example:
            row[field_name] = example[field_name]
    return row


def runtime_info_payload(
    *,
    backend: str,
    device: Any,
    batch_size: int,
    max_sequence_length: int,
    input_format: str,
    truncation_strategy: str,
    progress_log_interval: int,
    eval_token_lengths: dict[str, Any],
) -> dict[str, Any]:
    return {
        "backend": backend,
        "device": str(device),
        "binary_scoring_method": "sequence_classifier_softmax",
        "binary_prediction_threshold": BINARY_PREDICTION_THRESHOLD,
        "inference_batch_size": batch_size,
        "max_sequence_length": max_sequence_length,
        "pad_to_multiple_of": TOKENIZER_PAD_TO_MULTIPLE_OF,
        "input_format": input_format,
        "truncation_strategy": truncation_strategy,
        "progress_log_interval_examples": progress_log_interval,
        "eval_token_lengths": eval_token_lengths,
    }


def main() -> None:
    args = parse_args()
    config = read_json(Path(args.config))
    log_progress(f"streaming examples from {args.examples_input}")
    shard_index = args.shard_index if args.shard_index is not None else int(config["shard_index"])
    shard_count = args.shard_count if args.shard_count is not None else int(config["shard_count"])
    thresholds = {str(key): float(value) for key, value in config["thresholds"].items()}
    thresholds_by_task = {str(key): float(value) for key, value in (config.get("thresholds_by_task") or {}).items()}

    started_at = time.time()
    try:
        import torch

        patch_torch_float8_compatibility(torch)
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
    except ModuleNotFoundError as exc:
        raise RuntimeError("ModernBERT filter inference requires torch and transformers") from exc

    model_dir = Path(args.model_dir)
    if not model_dir.exists():
        raise RuntimeError(f"Model directory does not exist: {model_dir}")

    runtime_cfg = config["runtime"]
    load_kwargs = model_load_kwargs(runtime_cfg, torch)
    trust_remote_code = load_kwargs["trust_remote_code"]
    log_progress(f"loading tokenizer and model from {model_dir}")
    tokenizer = AutoTokenizer.from_pretrained(model_dir, trust_remote_code=trust_remote_code)
    model = AutoModelForSequenceClassification.from_pretrained(model_dir, **load_kwargs)
    if torch.cuda.is_available():
        model = model.to("cuda")
    log_progress("starting ModernBERT inference")

    prompt_style = str(config.get("prompt_style", ""))
    input_format = str(runtime_cfg.get("input_format", NEUTRAL_STRUCTURED_INPUT_FORMAT))
    max_sequence_length = int(config["finetune"].get("max_sequence_length", runtime_cfg.get("max_sequence_length", 4096)))
    truncation_strategy = str(runtime_cfg.get("truncation_strategy", "longest_first"))
    batch_size = int(runtime_cfg.get("inference_batch_size", config["finetune"].get("per_device_eval_batch_size", 16)))
    progress_log_interval = int(runtime_cfg.get("progress_log_interval_examples", 0) or 0)
    next_progress_log = progress_log_interval
    metric_accumulator = StreamingMetricAccumulator()
    processed_count = 0
    parse_source = classifier_parse_source(config)
    device = next(model.parameters()).device
    model.eval()
    with StreamingOutputWriter(
        predictions_output=Path(args.predictions_output) if args.predictions_output else None,
        decisions_output=Path(args.decisions_output) if args.decisions_output else None,
    ) as output_writer:
        batch_number = 0
        for batch_examples in batched(iter_examples(Path(args.examples_input)), batch_size):
            batch_number += 1
            if batch_number == 1:
                log_progress(f"running inference batch 1 with {len(batch_examples)} examples")
            batch_outputs, prompt_token_counts = infer_classifier_batch(
                batch_examples,
                prompt_style=prompt_style,
                input_format=input_format,
                max_sequence_length=max_sequence_length,
                truncation_strategy=truncation_strategy,
                parse_source=parse_source,
                tokenizer=tokenizer,
                model=model,
                torch=torch,
            )
            for output, token_count in zip(batch_outputs, prompt_token_counts, strict=True):
                output["prompt_token_count"] = token_count
                metric_accumulator.add_prompt_token_count(token_count)
            rows = [
                prediction_row(
                    example,
                    output,
                    config=config,
                    thresholds=thresholds,
                    thresholds_by_task=thresholds_by_task,
                )
                for example, output in zip(batch_examples, batch_outputs, strict=True)
            ]
            output_writer.write(rows)
            for example, row in zip(batch_examples, rows, strict=True):
                metric_accumulator.add_row(example, row)
            processed_count += len(batch_examples)
            if batch_number == 1:
                log_progress(f"finished inference batch 1; processed {processed_count:,} examples")
            if progress_log_interval > 0 and processed_count >= next_progress_log:
                elapsed_seconds = time.time() - started_at
                examples_per_second = processed_count / elapsed_seconds if elapsed_seconds > 0 else None
                rate_text = f"{examples_per_second:.2f} examples/sec" if examples_per_second else "unknown rate"
                log_progress(f"processed {processed_count:,} examples in {elapsed_seconds:.1f}s at {rate_text}")
                while next_progress_log <= processed_count:
                    next_progress_log += progress_log_interval

    runtime_info = runtime_info_payload(
        backend="sequence_classification",
        device=device,
        batch_size=batch_size,
        max_sequence_length=max_sequence_length,
        input_format=input_format,
        truncation_strategy=truncation_strategy,
        progress_log_interval=progress_log_interval,
        eval_token_lengths=metric_accumulator.prompt_tokens.as_dict(),
    )

    metrics = {
        "run_name": config["run_name"],
        "shard_index": shard_index,
        "shard_count": shard_count,
        "thresholds": thresholds,
        "thresholds_by_task": thresholds_by_task,
        "input_count": processed_count,
        "prediction_summary": metric_accumulator.prediction_summary.as_dict(),
        "by_dataset_setting": metric_accumulator.by_dataset_setting.as_dict(),
        "by_source_family": metric_accumulator.by_source_family.as_dict(),
        "by_split": metric_accumulator.by_split.as_dict(),
        "input_counts": metric_accumulator.input_counts_dict(),
        "metric_grouping": {
            "max_group_key_length": MAX_METRIC_GROUP_KEY_LENGTH,
            "max_groups_per_metric": MAX_METRIC_GROUPS,
            "overflow_group": METRIC_OVERFLOW_GROUP,
            "source_grouping": "source_family",
        },
        "runtime": runtime_info,
        "elapsed_seconds": time.time() - started_at,
    }
    summary = {
        "run_name": config["run_name"],
        "shard_index": shard_index,
        "shard_count": shard_count,
        "generated_output_files": [
            *([Path(args.predictions_output).name] if args.predictions_output else []),
            *([Path(args.decisions_output).name] if args.decisions_output else []),
            Path(args.metrics_output).name,
            Path(args.run_summary_output).name,
        ],
        "prediction_summary": metrics["prediction_summary"],
        "elapsed_seconds": metrics["elapsed_seconds"],
    }

    write_json(Path(args.metrics_output), metrics)
    write_json(Path(args.run_summary_output), summary)
    log_progress(f"wrote {processed_count:,} predictions")


if __name__ == "__main__":
    main()
