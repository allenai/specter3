"""Per-dataset outputs and the run summary.

Layout of one run directory (one model x one dataset group):

  PerQueryReranking_<dataset>_results.csv   same columns as the dense evaluator's CSV, with the
                                            score-function prefix `maxsim_` (or `cosine_`); its
                                            presence marks the dataset done (resume skips it)
  stats/<dataset>.json                      sample counts, query truncation, wall times
  summary_<run_name>.json                   run metadata + every finished dataset's metrics/stats

The CSV is written last and moved into place atomically, so a preempted job never leaves a
partial CSV that resume would mistake for a finished dataset.
"""
from __future__ import annotations

import csv
import json
import os
import re
import tempfile
from pathlib import Path

from specter3.per_query_eval import (PerQueryRerankingEvaluator, _ordered_metric_keys,
                                     _write_uniform_csv)


def model_slug(model: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", model.strip("/").replace("/", "__"))


def csv_name(dataset: str) -> str:
    return f"{PerQueryRerankingEvaluator.csv_prefix}_{dataset}_results.csv"


def metric_keys(score_fn: str, ndcg_at_k, map_at_k, recall_at_k) -> list[str]:
    return _ordered_metric_keys(score_fn, list(ndcg_at_k), list(map_at_k), list(recall_at_k))


def is_done(run_dir: Path, dataset: str) -> bool:
    return (run_dir / csv_name(dataset)).is_file()


def write_dataset_result(run_dir: Path, dataset: str, metrics: dict, keys: list[str],
                         stats: dict, epoch: int = -1, steps: int = -1) -> Path:
    """Stats JSON, then the CSV (atomic rename). epoch/steps = -1 as in train.py's eval_only."""
    (run_dir / "stats").mkdir(parents=True, exist_ok=True)
    (run_dir / "stats" / f"{dataset}.json").write_text(json.dumps(stats, indent=2))
    with tempfile.TemporaryDirectory(dir=run_dir) as tmp:
        _write_uniform_csv(tmp, csv_name(dataset), ["epoch", "steps"] + keys, keys, metrics,
                           epoch, steps)
        os.replace(Path(tmp) / csv_name(dataset), run_dir / csv_name(dataset))
    return run_dir / csv_name(dataset)


def read_dataset_metrics(run_dir: Path, dataset: str) -> dict:
    with open(run_dir / csv_name(dataset), newline="", encoding="utf-8") as f:
        row = list(csv.DictReader(f))[-1]
    return {k: float(v) for k, v in row.items() if k not in ("epoch", "steps")}


def read_dataset_stats(run_dir: Path, dataset: str) -> dict:
    p = run_dir / "stats" / f"{dataset}.json"
    return json.loads(p.read_text()) if p.is_file() else {}


def write_summary(run_dir: Path, run_name: str, meta: dict, datasets: list[str]) -> Path:
    """Summary over the datasets of this run that have finished so far (rewritten after each)."""
    per_ds = {d: {"metrics": read_dataset_metrics(run_dir, d), "stats": read_dataset_stats(run_dir, d)}
              for d in datasets if is_done(run_dir, d)}
    summary = {**meta, "n_done": len(per_ds), "n_planned": len(datasets),
               "pending": [d for d in datasets if d not in per_ds], "datasets": per_ds}
    path = run_dir / f"summary_{run_name}.json"
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(summary, indent=2, default=str))
    os.replace(tmp, path)
    return path
