"""Prepare a deterministic binary remove/retain fine-tune bundle."""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path
from typing import Any

try:
    from beaker_bundle_common import (
        beaker_run_paths,
        git_commit_sha,
        load_params,
        reset_dir,
        sha256_file,
        sha256_json,
        sha256_text,
        write_json,
    )
    from binary_filter_prepare_common import (
        read_filtered_examples,
        runtime_install_command,
        summarize_examples,
        write_jsonl,
    )
except ModuleNotFoundError:
    from scripts.beaker_bundle_common import (
        beaker_run_paths,
        git_commit_sha,
        load_params,
        reset_dir,
        sha256_file,
        sha256_json,
        sha256_text,
        write_json,
    )
    from scripts.binary_filter_prepare_common import (
        read_filtered_examples,
        runtime_install_command,
        summarize_examples,
        write_jsonl,
    )


def stage_support_scripts(input_bundle: Path, script_paths: list[str]) -> list[dict[str, Any]]:
    bundled: list[dict[str, Any]] = []
    for script_path in script_paths:
        source = Path(script_path)
        destination = input_bundle / source.name
        shutil.copy2(source, destination)
        bundled.append(
            {
                "name": destination.name,
                "source_path": str(source),
                "sha256": sha256_text(destination.read_text()),
            }
        )
    return bundled


def bundle_artifact(path: Path) -> dict[str, str]:
    return {
        "name": path.name,
        "sha256": sha256_file(path),
    }


def is_pointwise_prompt_style(prompt_style: str | None) -> bool:
    return str(prompt_style or "").strip() == "pointwise_binary_remove_retain_v1"


def source_negative_text(example: dict[str, Any]) -> str:
    if example.get("source_negative") is not None:
        return str(example["source_negative"]).strip()
    if example.get("task_shape") == "pairwise":
        return str(example.get("text_b", "")).strip()
    if example.get("task_shape") == "triplet":
        return str(example.get("text_c", "")).strip()
    raise ValueError(f"Unsupported task_shape for pointwise projection: {example.get('task_shape')!r}")


def anchor_text(example: dict[str, Any]) -> str:
    if example.get("source_positive_a") is not None:
        return str(example["source_positive_a"]).strip()
    return str(example.get("text_a", "")).strip()


def project_pointwise_example(example: dict[str, Any]) -> dict[str, Any]:
    projected = dict(example)
    negative_text = source_negative_text(example)
    projected["source_negative"] = negative_text
    projected["input_mode"] = "pointwise"
    if example.get("task_shape") == "pairwise":
        projected["text_a"] = negative_text
        projected["text_b"] = ""
        projected["text_c"] = ""
        projected.pop("source_positive_a", None)
        return projected
    if example.get("task_shape") == "triplet":
        projected["text_a"] = anchor_text(example)
        projected["text_b"] = negative_text
        projected["text_c"] = ""
        return projected
    raise ValueError(f"Unsupported task_shape for pointwise projection: {example.get('task_shape')!r}")


def maybe_project_pointwise_examples(examples: list[dict[str, Any]], prompt_style: str | None) -> list[dict[str, Any]]:
    if not is_pointwise_prompt_style(prompt_style):
        return examples
    return [project_pointwise_example(example) for example in examples]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--params-key", default="remove_retain_selected_filter")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    params = load_params()
    beaker_cfg = params["beaker"]
    run_cfg = params[args.params_key]
    source_cfg = run_cfg["source"]
    runtime_cfg = run_cfg["runtime"]
    paths = beaker_run_paths(run_cfg["run_root"])
    docker_image = run_cfg.get("docker_image", beaker_cfg["docker_image"])
    python_executable = str(runtime_cfg.get("python_executable", "python"))
    task_type = str(run_cfg["task_type"])
    if task_type != "finetune_binary_classification":
        raise ValueError(f"Unsupported remove/retain fine-tune task_type: {task_type}")

    reset_dir(paths["input_bundle"])
    paths["beaker_dir"].mkdir(parents=True, exist_ok=True)
    paths["imported_results"].mkdir(parents=True, exist_ok=True)
    paths["reports"].mkdir(parents=True, exist_ok=True)

    pairwise_source = Path(source_cfg["pairwise_samples"])
    triplet_source = Path(source_cfg["triplet_samples"])
    label_field = str(source_cfg.get("label_field", "teacher_label"))
    allowed_labels = {str(label) for label in source_cfg["target_labels"]}
    train_splits = {str(split) for split in source_cfg.get("train_splits", [])}
    eval_splits = {str(split) for split in source_cfg.get("eval_splits", [])}
    finalization_status = source_cfg.get("finalization_status", "labeled")
    label_status = source_cfg.get("label_status", "valid")
    split_assignment_status = source_cfg.get("split_assignment_status", "assigned")
    if not train_splits:
        raise RuntimeError(f"{args.params_key}.source.train_splits must not be empty.")
    if not eval_splits:
        raise RuntimeError(f"{args.params_key}.source.eval_splits must not be empty.")

    read_kwargs = {
        "label_field": label_field,
        "finalization_status": finalization_status,
        "label_status": label_status,
        "split_assignment_status": split_assignment_status,
    }
    train_pairwise_examples = read_filtered_examples(
        pairwise_source,
        allowed_labels,
        train_splits,
        required_task_shape="pairwise",
        **read_kwargs,
    )
    train_triplet_examples = read_filtered_examples(
        triplet_source,
        allowed_labels,
        train_splits,
        required_task_shape="triplet",
        **read_kwargs,
    )
    eval_pairwise_examples = read_filtered_examples(
        pairwise_source,
        allowed_labels,
        eval_splits,
        required_task_shape="pairwise",
        **read_kwargs,
    )
    eval_triplet_examples = read_filtered_examples(
        triplet_source,
        allowed_labels,
        eval_splits,
        required_task_shape="triplet",
        **read_kwargs,
    )
    if not train_pairwise_examples and not train_triplet_examples:
        raise RuntimeError("No train examples were found for the fine-tune bundle.")
    if not eval_pairwise_examples and not eval_triplet_examples:
        raise RuntimeError("No eval examples were found for the fine-tune bundle.")

    prompt_style = str(run_cfg["prompt_style"])
    train_pairwise_examples = maybe_project_pointwise_examples(train_pairwise_examples, prompt_style)
    train_triplet_examples = maybe_project_pointwise_examples(train_triplet_examples, prompt_style)
    eval_pairwise_examples = maybe_project_pointwise_examples(eval_pairwise_examples, prompt_style)
    eval_triplet_examples = maybe_project_pointwise_examples(eval_triplet_examples, prompt_style)

    train_pairwise_bundle = paths["input_bundle"] / run_cfg["train_pairwise_filename"]
    train_triplet_bundle = paths["input_bundle"] / run_cfg["train_triplet_filename"]
    eval_pairwise_bundle = paths["input_bundle"] / run_cfg["eval_pairwise_filename"]
    eval_triplet_bundle = paths["input_bundle"] / run_cfg["eval_triplet_filename"]
    write_jsonl(train_pairwise_bundle, train_pairwise_examples)
    write_jsonl(train_triplet_bundle, train_triplet_examples)
    write_jsonl(eval_pairwise_bundle, eval_pairwise_examples)
    write_jsonl(eval_triplet_bundle, eval_triplet_examples)

    entrypoint_source = Path(run_cfg["entrypoint_script"])
    entrypoint_bundle = paths["input_bundle"] / entrypoint_source.name
    shutil.copy2(entrypoint_source, entrypoint_bundle)
    bundled_support_scripts = stage_support_scripts(paths["input_bundle"], list(run_cfg.get("support_scripts", [])))

    spec_template_source = Path(run_cfg["spec_template"])
    spec_template_bundle = paths["input_bundle"] / run_cfg["bundle_spec_filename"]
    shutil.copy2(spec_template_source, spec_template_bundle)

    expected_output_files = list(run_cfg["expected_output_files"])
    adapter_output_dirname = str(run_cfg["adapter_output_dirname"])
    run_config_path = paths["input_bundle"] / run_cfg["request_filename"]
    run_config_payload = {
        "run_name": run_cfg["run_name"],
        "task_type": task_type,
        "contract_mode": run_cfg["contract_mode"],
        "model": run_cfg["model"],
        "prompt_style": prompt_style,
        "runtime": runtime_cfg,
        "finetune": run_cfg["finetune"],
        "inference": run_cfg["inference"],
        "source": {
            "label_field": label_field,
            "target_labels": sorted(allowed_labels),
            "train_splits": sorted(train_splits),
            "eval_splits": sorted(eval_splits),
        },
        "train_pairwise_filename": train_pairwise_bundle.name,
        "train_triplet_filename": train_triplet_bundle.name,
        "eval_pairwise_filename": eval_pairwise_bundle.name,
        "eval_triplet_filename": eval_triplet_bundle.name,
        "expected_output_files": expected_output_files,
        "adapter_output_dirname": adapter_output_dirname,
    }
    write_json(run_config_path, run_config_payload)

    functional_artifacts = [
        bundle_artifact(train_pairwise_bundle),
        bundle_artifact(train_triplet_bundle),
        bundle_artifact(eval_pairwise_bundle),
        bundle_artifact(eval_triplet_bundle),
        bundle_artifact(run_config_path),
        bundle_artifact(entrypoint_bundle),
        *(bundle_artifact(paths["input_bundle"] / script_info["name"]) for script_info in bundled_support_scripts),
        bundle_artifact(spec_template_bundle),
    ]
    submit_manifest = {
        "run_name": run_cfg["run_name"],
        "run_root": run_cfg["run_root"],
        "task_type": task_type,
        "contract_mode": run_cfg["contract_mode"],
        "workspace": beaker_cfg["workspace"],
        "budget": beaker_cfg["budget"],
        "docker_image": docker_image,
        "priority": run_cfg.get("priority", beaker_cfg["priority"]),
        "preemptible": beaker_cfg["preemptible"],
        "result_path": beaker_cfg["result_path"],
        "input_mount_path": beaker_cfg["input_mount_path"],
        "dataset_prefix": run_cfg["dataset_prefix"],
        "experiment_prefix": run_cfg["experiment_prefix"],
        "spec_template": str(spec_template_source),
        "spec_template_filename": spec_template_bundle.name,
        "spec_template_sha256": sha256_text(spec_template_source.read_text()),
        "request_filename": run_config_path.name,
        "entrypoint_filename": entrypoint_bundle.name,
        "entrypoint_sha256": sha256_text(entrypoint_bundle.read_text()),
        "support_scripts": [
            {
                "name": script_info["name"],
                "sha256": script_info["sha256"],
            }
            for script_info in bundled_support_scripts
        ],
        "resources": run_cfg["resources"],
        "clusters": run_cfg["clusters"],
        "allowed_task_retries": run_cfg["allowed_task_retries"],
        "expected_output_files": expected_output_files,
        "adapter_output_dirname": adapter_output_dirname,
        "input_artifacts": functional_artifacts,
        "template_values": {
            "DOCKER_IMAGE": docker_image,
            "BUDGET": beaker_cfg["budget"],
            "PRIORITY": str(run_cfg.get("priority", beaker_cfg["priority"])),
            "RESULT_PATH": beaker_cfg["result_path"],
            "INPUT_MOUNT_PATH": beaker_cfg["input_mount_path"],
            "ENTRYPOINT_FILENAME": entrypoint_bundle.name,
            "REQUEST_FILENAME": run_config_path.name,
            "TRAIN_PAIRWISE_FILENAME": train_pairwise_bundle.name,
            "TRAIN_TRIPLET_FILENAME": train_triplet_bundle.name,
            "EVAL_PAIRWISE_FILENAME": eval_pairwise_bundle.name,
            "EVAL_TRIPLET_FILENAME": eval_triplet_bundle.name,
            "PREDICTIONS_FILENAME": expected_output_files[0],
            "METRICS_FILENAME": expected_output_files[1],
            "RUN_SUMMARY_FILENAME": expected_output_files[2],
            "ADAPTER_DIRNAME": adapter_output_dirname,
            "MODEL_ID": run_cfg["model"]["model_id"],
            "TASK_TYPE": task_type,
            "MEMORY": run_cfg["resources"]["memory"],
            "SHARED_MEMORY": run_cfg["resources"]["shared_memory"],
            "PYTHON_EXECUTABLE": python_executable,
            "RUNTIME_PIP_INSTALL_COMMAND": runtime_install_command(runtime_cfg, python_executable),
        },
    }
    bundle_hash = sha256_json(submit_manifest)
    submit_manifest["bundle_hash"] = bundle_hash
    submit_manifest["dataset_name"] = f"{run_cfg['dataset_prefix']}-{bundle_hash[:12]}"
    submit_manifest["experiment_name"] = f"{run_cfg['experiment_prefix']}-{bundle_hash[:12]}"
    write_json(paths["input_bundle"] / "manifest.json", submit_manifest)

    provenance_payload = {
        **submit_manifest,
        "git_commit": git_commit_sha(),
        "model": run_cfg["model"],
        "runtime": runtime_cfg,
        "finetune": run_cfg["finetune"],
        "input_artifacts": [
            {
                "name": train_pairwise_bundle.name,
                "source_path": str(pairwise_source),
                "source_sha256": sha256_file(pairwise_source),
                "bundle_sha256": sha256_file(train_pairwise_bundle),
                "summary": summarize_examples(train_pairwise_examples),
            },
            {
                "name": train_triplet_bundle.name,
                "source_path": str(triplet_source),
                "source_sha256": sha256_file(triplet_source),
                "bundle_sha256": sha256_file(train_triplet_bundle),
                "summary": summarize_examples(train_triplet_examples),
            },
            {
                "name": eval_pairwise_bundle.name,
                "source_path": str(pairwise_source),
                "source_sha256": sha256_file(pairwise_source),
                "bundle_sha256": sha256_file(eval_pairwise_bundle),
                "summary": summarize_examples(eval_pairwise_examples),
            },
            {
                "name": eval_triplet_bundle.name,
                "source_path": str(triplet_source),
                "source_sha256": sha256_file(triplet_source),
                "bundle_sha256": sha256_file(eval_triplet_bundle),
                "summary": summarize_examples(eval_triplet_examples),
            },
        ],
        "source_filter": {
            "label_field": label_field,
            "target_labels": sorted(allowed_labels),
            "finalization_status": finalization_status,
            "label_status": label_status,
            "split_assignment_status": split_assignment_status,
            "train_splits": sorted(train_splits),
            "eval_splits": sorted(eval_splits),
        },
    }
    write_json(paths["input_bundle"] / "provenance.json", provenance_payload)


if __name__ == "__main__":
    main()
