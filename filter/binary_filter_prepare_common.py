"""Shared helpers for preparing binary filter bundles."""

from __future__ import annotations

import json
import shlex
from collections import Counter
from pathlib import Path
from typing import Any


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as f:
        for row in rows:
            f.write(json.dumps(row, sort_keys=True) + "\n")


def canonical_example_sort_key(example: dict[str, Any]) -> tuple[str, str, str, str, str]:
    return (
        str(example.get("sample_id", "")),
        str(example.get("task_shape", "")),
        str(example.get("dataset_setting", "")),
        str(example.get("split", "")),
        json.dumps(example, sort_keys=True, separators=(",", ":")),
    )


def read_filtered_examples(
    path: Path,
    allowed_labels: set[str],
    allowed_splits: set[str] | None = None,
    *,
    label_field: str = "teacher_label",
    required_task_shape: str | None = None,
    allowed_dataset_settings: set[str] | None = None,
    finalization_status: str | None = None,
    label_status: str | None = None,
    split_assignment_status: str | None = None,
) -> list[dict[str, Any]]:
    examples: list[dict[str, Any]] = []
    allowed_splits = allowed_splits or set()
    allowed_dataset_settings = allowed_dataset_settings or set()
    with path.open() as f:
        for raw_line in f:
            line = raw_line.strip()
            if not line:
                continue
            row = json.loads(line)
            if row.get(label_field) not in allowed_labels:
                continue
            if required_task_shape is not None and row.get("task_shape") != required_task_shape:
                continue
            if finalization_status is not None and row.get("finalization_status") != finalization_status:
                continue
            if label_status is not None and row.get("label_status") != label_status:
                continue
            if split_assignment_status is not None and row.get("split_assignment_status") != split_assignment_status:
                continue
            if allowed_splits and row.get("split") not in allowed_splits:
                continue
            if allowed_dataset_settings and row.get("dataset_setting") not in allowed_dataset_settings:
                continue
            examples.append(row)
    return sorted(examples, key=canonical_example_sort_key)


def summarize_examples(examples: list[dict[str, Any]]) -> dict[str, Any]:
    by_setting = Counter(example["dataset_setting"] for example in examples)
    by_source = Counter(example["source_family"] for example in examples)
    by_split = Counter(example["split"] for example in examples)
    return {
        "count": len(examples),
        "dataset_settings": dict(sorted(by_setting.items())),
        "source_families": dict(sorted(by_source.items())),
        "splits": dict(sorted(by_split.items())),
    }


def runtime_install_command(runtime_cfg: dict[str, Any], python_executable: str) -> str:
    packages = [str(package) for package in runtime_cfg.get("pip_packages", []) if str(package).strip()]
    if not packages:
        return "true"
    quoted_packages = " ".join(shlex.quote(package) for package in packages)
    return f"{python_executable} -m pip install --quiet --no-cache-dir {quoted_packages}"
