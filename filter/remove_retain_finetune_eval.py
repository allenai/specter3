"""Select and apply local thresholds for imported remove/retain scores."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any

import yaml

REMOVE_LABEL = "remove"
RETAIN_LABEL = "retain"
LABELS = {REMOVE_LABEL, RETAIN_LABEL}
DEFAULT_PARAMS_KEY = "remove_retain_selected_filter"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--params-path", default="params.yaml")
    parser.add_argument("--params-key", default=DEFAULT_PARAMS_KEY)
    return parser.parse_args()


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open() as handle:
        for raw_line in handle:
            line = raw_line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as handle:
        for row in rows:
            handle.write(json.dumps(row, sort_keys=True) + "\n")


def load_params(path: Path) -> dict[str, Any]:
    with path.open() as handle:
        return yaml.safe_load(handle) or {}


def retain_score(row: dict[str, Any]) -> float | None:
    if isinstance(row.get("score_retain"), (int, float)):
        return float(row["score_retain"])
    if isinstance(row.get("score_remove"), (int, float)):
        return 1.0 - float(row["score_remove"])
    if row.get("positive_label") == RETAIN_LABEL and isinstance(row.get("score_positive_label"), (int, float)):
        return float(row["score_positive_label"])
    return None


def target_label(row: dict[str, Any]) -> str | None:
    label = row.get("target_label", row.get("teacher_label"))
    return str(label) if label in LABELS else None


def threshold_candidates(rows: list[dict[str, Any]], *, include_all_remove: bool) -> list[float]:
    candidates = sorted({float(score) for row in rows if (score := retain_score(row)) is not None}, reverse=True)
    if candidates and include_all_remove:
        candidates.append(candidates[0] + 1e-12)
    return candidates


def metric_summary(rows: list[dict[str, Any]], threshold: float) -> dict[str, Any]:
    scored_rows = [row for row in rows if retain_score(row) is not None and target_label(row) in LABELS]
    predictions = [retain_score(row) >= threshold for row in scored_rows]
    targets = [target_label(row) == RETAIN_LABEL for row in scored_rows]
    true_positive = sum(1 for target, predicted in zip(targets, predictions, strict=True) if target and predicted)
    true_negative = sum(1 for target, predicted in zip(targets, predictions, strict=True) if not target and not predicted)
    false_positive = sum(1 for target, predicted in zip(targets, predictions, strict=True) if not target and predicted)
    false_negative = sum(1 for target, predicted in zip(targets, predictions, strict=True) if target and not predicted)
    precision_denominator = true_positive + false_positive
    recall_denominator = true_positive + false_negative
    precision = true_positive / precision_denominator if precision_denominator else None
    recall = true_positive / recall_denominator if recall_denominator else None
    f1 = None
    if precision is not None and recall is not None and precision + recall:
        f1 = 2 * precision * recall / (precision + recall)
    return {
        "total": len(rows),
        "valid": len(scored_rows),
        "invalid": len(rows) - len(scored_rows),
        "correct": true_positive + true_negative,
        "accuracy": ((true_positive + true_negative) / len(scored_rows)) if scored_rows else None,
        "positive_label": RETAIN_LABEL,
        "negative_label": REMOVE_LABEL,
        "positive_rate": (sum(targets) / len(scored_rows)) if scored_rows else None,
        "predicted_positive_rate": (sum(predictions) / len(scored_rows)) if scored_rows else None,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "threshold": threshold,
        "confusion_matrix": {
            "true_positive": true_positive,
            "true_negative": true_negative,
            "false_positive": false_positive,
            "false_negative": false_negative,
        },
    }


def selection_key(summary: dict[str, Any], threshold: float) -> tuple[float, float, float, float]:
    return (
        -1.0 if summary["f1"] is None else float(summary["f1"]),
        -1.0 if summary["precision"] is None else float(summary["precision"]),
        -1.0 if summary["recall"] is None else float(summary["recall"]),
        threshold,
    )


def select_threshold(rows: list[dict[str, Any]], *, split: str, metric: str) -> tuple[float, dict[str, Any]]:
    if metric != "f1":
        raise RuntimeError(f"Unsupported threshold selection metric: {metric}")
    candidates = threshold_candidates(rows, include_all_remove=True)
    if not candidates:
        raise RuntimeError(f"Threshold selection split {split!r} has no scored rows.")
    best_threshold = candidates[0]
    best_summary = metric_summary(rows, best_threshold)
    best_key = selection_key(best_summary, best_threshold)
    for threshold in candidates[1:]:
        summary = metric_summary(rows, threshold)
        key = selection_key(summary, threshold)
        if key > best_key:
            best_threshold = threshold
            best_summary = summary
            best_key = key
    return best_threshold, {
        "split": split,
        "metric": metric,
        "positive_label": RETAIN_LABEL,
        "tie_breakers": ["precision", "recall", "threshold"],
        "candidate_threshold_count": len(candidates),
        "selected_threshold": best_threshold,
        "selected_metrics": best_summary,
    }


def grouped_metrics(rows: list[dict[str, Any]], threshold: float, key: str) -> dict[str, Any]:
    grouped: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        grouped.setdefault(str(row.get(key)), []).append(row)
    return {group: metric_summary(group_rows, threshold) for group, group_rows in sorted(grouped.items())}


def summarize_counts(rows: list[dict[str, Any]], key: str) -> dict[str, int]:
    return dict(sorted(Counter(str(row.get(key)) for row in rows).items()))


def threshold_prediction_rows(rows: list[dict[str, Any]], threshold: float) -> list[dict[str, Any]]:
    output_rows: list[dict[str, Any]] = []
    for row in rows:
        score = retain_score(row)
        label = target_label(row)
        prediction = None if score is None else RETAIN_LABEL if score >= threshold else REMOVE_LABEL
        output = dict(row)
        output["positive_label"] = RETAIN_LABEL
        output["negative_label"] = REMOVE_LABEL
        output["score_positive_label"] = score
        output["score_retain"] = score
        output["score_remove"] = 1.0 - score if score is not None else None
        output["selected_threshold"] = threshold
        output["thresholded_prediction"] = prediction
        output["thresholded_predicted_binary"] = 1 if prediction == RETAIN_LABEL else 0 if prediction is not None else None
        output["thresholded_is_correct"] = prediction == label if prediction is not None and label is not None else None
        output_rows.append(output)
    return output_rows


def main() -> None:
    args = parse_args()
    params = load_params(Path(args.params_path))
    cfg = params.get(args.params_key)
    if not isinstance(cfg, dict):
        raise RuntimeError(f"params.yaml must define {args.params_key}")
    run_root = Path(str(cfg["run_root"]))
    local_eval_cfg = dict(cfg.get("local_eval", {}))
    selection_cfg = dict(local_eval_cfg.get("threshold_selection", {}))
    selection_split = str(selection_cfg.get("split", "dev"))
    selection_metric = str(selection_cfg.get("metric", "f1"))
    output_dir = run_root / str(local_eval_cfg.get("output_dirname", "local_eval"))
    imported_predictions_path = run_root / "imported_results" / "predictions.jsonl"

    imported_rows = read_jsonl(imported_predictions_path)
    selected_rows = [row for row in imported_rows if row.get("split") == selection_split]
    selected_threshold, selection_summary = select_threshold(
        selected_rows,
        split=selection_split,
        metric=selection_metric,
    )
    prediction_rows = threshold_prediction_rows(imported_rows, selected_threshold)
    split_metrics = {
        split: {
            **metric_summary([row for row in prediction_rows if row.get("split") == split], selected_threshold),
            "by_task_shape": grouped_metrics(
                [row for row in prediction_rows if row.get("split") == split],
                selected_threshold,
                "task_shape",
            ),
            "by_dataset_setting": grouped_metrics(
                [row for row in prediction_rows if row.get("split") == split],
                selected_threshold,
                "dataset_setting",
            ),
            "by_source_family": grouped_metrics(
                [row for row in prediction_rows if row.get("split") == split],
                selected_threshold,
                "source_family",
            ),
        }
        for split in ("dev", "test")
        if any(row.get("split") == split for row in prediction_rows)
    }
    metrics_payload = {
        "run_name": cfg["run_name"],
        "task_type": "binary_classification",
        "contract_mode": "local_remove_retain_threshold_eval",
        "positive_label": RETAIN_LABEL,
        "negative_label": REMOVE_LABEL,
        "scoring_source": str(imported_predictions_path),
        "score_field": "score_retain",
        "input_counts": {
            "rows": len(imported_rows),
            "by_split": summarize_counts(prediction_rows, "split"),
            "target_labels": summarize_counts(prediction_rows, "target_label"),
        },
        "threshold_selection": selection_summary,
        "prediction_summary": metric_summary(prediction_rows, selected_threshold),
        "splits": split_metrics,
        "by_task_shape": grouped_metrics(prediction_rows, selected_threshold, "task_shape"),
        "by_dataset_setting": grouped_metrics(prediction_rows, selected_threshold, "dataset_setting"),
        "by_source_family": grouped_metrics(prediction_rows, selected_threshold, "source_family"),
    }
    run_summary_payload = {
        "run_name": cfg["run_name"],
        "task_type": "binary_classification",
        "contract_mode": "local_remove_retain_threshold_eval",
        "positive_label": RETAIN_LABEL,
        "threshold_selection": selection_summary,
        "prediction_summary": metrics_payload["prediction_summary"],
        "held_out_metrics": split_metrics,
        "generated_output_files": [
            "thresholded_predictions.jsonl",
            "metrics.json",
            "run_summary.json",
        ],
    }
    write_jsonl(output_dir / "thresholded_predictions.jsonl", prediction_rows)
    write_json(output_dir / "metrics.json", metrics_payload)
    write_json(output_dir / "run_summary.json", run_summary_payload)


if __name__ == "__main__":
    main()
