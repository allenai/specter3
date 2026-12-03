"""Train and evaluate the selected ModernBERT remove/retain filter."""

from __future__ import annotations

import argparse
import inspect
import time
from collections import Counter
from pathlib import Path
from typing import Any

try:
    from remove_retain_contract import (
        BINARY_PREDICTION_THRESHOLD,
        REMOVE_LABEL,
        RETAIN_LABEL,
        binary_score_value,
        build_prediction_rows,
        fake_inference,
        label_to_binary,
        log_loss_binary,
        normalize_binary_target_label,
        read_json,
        read_jsonl,
        roc_auc_score_binary,
        resolve_torch_dtype,
        summarize_counts,
        summarize_prompt_lengths,
        write_json,
        write_jsonl,
    )
except ModuleNotFoundError:
    from scripts.remove_retain_contract import (
        BINARY_PREDICTION_THRESHOLD,
        REMOVE_LABEL,
        RETAIN_LABEL,
        binary_score_value,
        build_prediction_rows,
        fake_inference,
        label_to_binary,
        log_loss_binary,
        normalize_binary_target_label,
        read_json,
        read_jsonl,
        roc_auc_score_binary,
        resolve_torch_dtype,
        summarize_counts,
        summarize_prompt_lengths,
        write_json,
        write_jsonl,
    )


THRESHOLD_DECISION_FIELDS = {
    "prediction",
    "predicted_binary",
    "is_correct",
    "threshold",
}
NEUTRAL_STRUCTURED_INPUT_FORMAT = "remove_retain_neutral_structured_v1"
TOKENIZER_PAD_TO_MULTIPLE_OF = 8


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--train-pairwise-input", required=True)
    parser.add_argument("--train-triplet-input", required=True)
    parser.add_argument("--eval-pairwise-input", required=True)
    parser.add_argument("--eval-triplet-input", required=True)
    parser.add_argument("--predictions-output", required=True)
    parser.add_argument("--metrics-output", required=True)
    parser.add_argument("--run-summary-output", required=True)
    parser.add_argument("--adapter-output-dir", required=True)
    parser.add_argument("--backend", choices=("sequence_classification", "fake"), default=None)
    parser.add_argument("--max-eval-examples", type=int, default=None)
    return parser.parse_args()


def slice_examples(
    pairwise_examples: list[dict[str, Any]],
    triplet_examples: list[dict[str, Any]],
    max_examples: int | None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    if max_examples is None or max_examples < 0:
        return pairwise_examples, triplet_examples
    remaining = max_examples
    pairwise_slice = pairwise_examples[:remaining]
    remaining -= len(pairwise_slice)
    triplet_slice = triplet_examples[: max(remaining, 0)]
    return pairwise_slice, triplet_slice


def clean_text(value: Any) -> str:
    return str(value or "").strip()


def selected_filter_text(example: dict[str, Any]) -> str:
    dataset_setting = clean_text(example.get("dataset_setting")) or "unknown"
    task_shape = clean_text(example.get("task_shape"))
    prefix: list[str] = [f"Dataset setting: {dataset_setting}", f"Task shape: {task_shape}"]
    if task_shape == "pairwise":
        return "\n\n".join(
            [
                *prefix,
                f"Query:\n{clean_text(example.get('query'))}",
                f"Reference known relevant text:\n{clean_text(example.get('text_a'))}",
                f"Candidate under review:\n{clean_text(example.get('text_b'))}",
            ]
        )
    if task_shape == "triplet":
        return "\n\n".join(
            [
                *prefix,
                f"Anchor text:\n{clean_text(example.get('text_a'))}",
                f"Reference known relevant text:\n{clean_text(example.get('text_b'))}",
                f"Candidate under review:\n{clean_text(example.get('text_c'))}",
            ]
        )
    raise ValueError(f"Unsupported task_shape for neutral structured classifier input: {task_shape!r}")


def classifier_text(example: dict[str, Any], prompt_style: str, input_format: str) -> str:
    if input_format != NEUTRAL_STRUCTURED_INPUT_FORMAT:
        raise ValueError(f"Unsupported classifier input_format: {input_format!r}")
    return selected_filter_text(example)


def target_id(example: dict[str, Any], prompt_style: str) -> int:
    label = normalize_binary_target_label(example.get("teacher_label"), prompt_style)
    if label not in {REMOVE_LABEL, RETAIN_LABEL}:
        raise ValueError(f"Missing or unsupported teacher_label: {example.get('teacher_label')!r}")
    return label_to_binary(label, RETAIN_LABEL)


def count_trainable_parameters(model: Any) -> dict[str, int]:
    trainable = 0
    total = 0
    for parameter in model.parameters():
        param_count = parameter.numel()
        total += param_count
        if parameter.requires_grad:
            trainable += param_count
    return {"trainable_parameters": trainable, "total_parameters": total}


def parameter_dtype_counts(model: Any) -> dict[str, int]:
    counts: Counter[str] = Counter()
    for parameter in model.parameters():
        counts[str(parameter.dtype)] += parameter.numel()
    return dict(sorted(counts.items()))


def model_file_inventory(model_output_dir: Path) -> list[str]:
    return sorted(
        str(path.relative_to(model_output_dir.parent))
        for path in model_output_dir.rglob("*")
        if path.is_file()
    )


def raw_score_prediction_row(row: dict[str, Any]) -> dict[str, Any]:
    cleaned = dict(row)
    for field_name in THRESHOLD_DECISION_FIELDS:
        cleaned.pop(field_name, None)
    return cleaned


def raw_score_summary(rows: list[dict[str, Any]]) -> dict[str, Any]:
    valid_rows = [
        row
        for row in rows
        if binary_score_value(row) is not None
        and row.get("target_label") in {REMOVE_LABEL, RETAIN_LABEL}
    ]
    scores = [float(binary_score_value(row)) for row in valid_rows]
    targets = [label_to_binary(str(row["target_label"]), RETAIN_LABEL) for row in valid_rows]
    return {
        "total": len(rows),
        "valid": len(valid_rows),
        "invalid": len(rows) - len(valid_rows),
        "positive_label": RETAIN_LABEL,
        "score_field": "score_retain",
        "auc": roc_auc_score_binary(targets, scores),
        "log_loss": log_loss_binary(targets, scores),
        "positive_rate": (sum(targets) / len(targets)) if targets else None,
        "score_mean": (sum(scores) / len(scores)) if scores else None,
    }


def raw_score_metrics_by_group(rows: list[dict[str, Any]], key: str) -> dict[str, Any]:
    grouped: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        grouped.setdefault(str(row.get(key)), []).append(row)
    return {group: raw_score_summary(group_rows) for group, group_rows in sorted(grouped.items())}


def build_training_args_kwargs(
    finetune_cfg: dict[str, Any],
    runtime_cfg: dict[str, Any],
    model_output_dir: Path,
    torch: Any,
    training_args_cls: Any,
) -> dict[str, Any]:
    kwargs: dict[str, Any] = {
        "output_dir": str(model_output_dir.parent / "trainer_state"),
        "seed": int(finetune_cfg.get("seed", 0)),
        "learning_rate": float(finetune_cfg.get("learning_rate", 2e-5)),
        "num_train_epochs": float(finetune_cfg.get("train_epochs", 2)),
        "per_device_train_batch_size": int(finetune_cfg.get("per_device_train_batch_size", 8)),
        "per_device_eval_batch_size": int(finetune_cfg.get("per_device_eval_batch_size", 16)),
        "gradient_accumulation_steps": int(finetune_cfg.get("gradient_accumulation_steps", 1)),
        "save_strategy": str(finetune_cfg.get("save_strategy", "epoch")),
        "save_total_limit": int(finetune_cfg.get("save_total_limit", 2)),
        "logging_steps": int(finetune_cfg.get("logging_steps", 20)),
        "report_to": [],
        "remove_unused_columns": False,
        "lr_scheduler_type": str(finetune_cfg.get("lr_scheduler_type", "linear")),
        "warmup_ratio": float(finetune_cfg.get("warmup_ratio", 0.06)),
        "weight_decay": float(finetune_cfg.get("weight_decay", 0.01)),
        "max_grad_norm": float(finetune_cfg.get("max_grad_norm", 1.0)),
        "bf16": torch.cuda.is_available() and str(runtime_cfg.get("torch_dtype", "")).lower() == "bfloat16",
        "fp16": torch.cuda.is_available() and str(runtime_cfg.get("torch_dtype", "")).lower() == "float16",
    }
    signature = inspect.signature(training_args_cls.__init__)
    optimizer = str(finetune_cfg.get("optimizer", "adamw_torch"))
    eval_strategy = str(finetune_cfg.get("evaluation_strategy", "epoch"))
    if "optim" in signature.parameters:
        kwargs["optim"] = optimizer
    if "load_best_model_at_end" in signature.parameters:
        kwargs["load_best_model_at_end"] = bool(finetune_cfg.get("load_best_model_at_end", True))
    if "metric_for_best_model" in signature.parameters:
        kwargs["metric_for_best_model"] = str(finetune_cfg.get("metric_for_best_model", "eval_loss"))
    if "greater_is_better" in signature.parameters:
        kwargs["greater_is_better"] = bool(finetune_cfg.get("greater_is_better", False))
    if "gradient_checkpointing" in signature.parameters:
        kwargs["gradient_checkpointing"] = bool(finetune_cfg.get("gradient_checkpointing", False))
    if "evaluation_strategy" in signature.parameters:
        kwargs["evaluation_strategy"] = eval_strategy
    elif "eval_strategy" in signature.parameters:
        kwargs["eval_strategy"] = eval_strategy
    else:
        raise RuntimeError("TrainingArguments does not accept evaluation_strategy or eval_strategy.")
    return kwargs


def softmax_positive_scores(logits: Any, torch: Any) -> list[float]:
    probabilities = torch.softmax(logits, dim=-1)
    return [float(value) for value in probabilities[:, 1].detach().cpu().tolist()]


def classifier_parse_source(config: dict[str, Any], *, fake: bool = False) -> str:
    family = clean_text(config.get("model", {}).get("family")) or "encoder"
    prefix = "fake_" if fake else ""
    return f"{prefix}{family}_sequence_classifier"


def prediction_outputs_from_scores(
    examples: list[dict[str, Any]],
    scores: list[float],
    parse_source: str,
) -> list[dict[str, Any]]:
    outputs: list[dict[str, Any]] = []
    for score in scores:
        predicted_label = RETAIN_LABEL if score >= BINARY_PREDICTION_THRESHOLD else REMOVE_LABEL
        outputs.append(
            {
                "raw_output": predicted_label,
                "parsed_answer": predicted_label,
                "binary_prediction": predicted_label,
                "consensus_prediction": None,
                "explanation": None,
                "parse_source": parse_source,
                "score_positive_label": score,
                "candidate_probabilities": {
                    REMOVE_LABEL: 1.0 - score,
                    RETAIN_LABEL: score,
                },
                "prompt_token_count": None,
                "completion_token_count": None,
            }
        )
    if len(outputs) != len(examples):
        raise RuntimeError("Classifier output count does not match input example count.")
    return outputs


def classifier_metric_payload(scores: list[float], targets: list[int]) -> dict[str, Any]:
    predictions = [score >= BINARY_PREDICTION_THRESHOLD for score in scores]
    true_positive = sum(1 for target, predicted in zip(targets, predictions, strict=True) if target == 1 and predicted)
    true_negative = sum(1 for target, predicted in zip(targets, predictions, strict=True) if target == 0 and not predicted)
    false_positive = sum(1 for target, predicted in zip(targets, predictions, strict=True) if target == 0 and predicted)
    false_negative = sum(1 for target, predicted in zip(targets, predictions, strict=True) if target == 1 and not predicted)
    precision_denominator = true_positive + false_positive
    recall_denominator = true_positive + false_negative
    precision = true_positive / precision_denominator if precision_denominator else None
    recall = true_positive / recall_denominator if recall_denominator else None
    f1 = 2 * precision * recall / (precision + recall) if precision is not None and recall is not None and precision + recall else None
    return {
        "accuracy": ((true_positive + true_negative) / len(targets)) if targets else None,
        "auc": roc_auc_score_binary(targets, scores),
        "log_loss": log_loss_binary(targets, scores),
        "precision": precision,
        "recall": recall,
        "f1": f1,
    }


def compute_metrics_builder(torch: Any) -> Any:
    def compute_metrics(eval_prediction: Any) -> dict[str, Any]:
        logits, labels = eval_prediction
        logits_tensor = torch.tensor(logits)
        scores = softmax_positive_scores(logits_tensor, torch)
        targets = [int(label) for label in labels]
        return classifier_metric_payload(scores, targets)

    return compute_metrics


def encode_example(
    example: dict[str, Any],
    tokenizer: Any,
    *,
    prompt_style: str,
    input_format: str,
    max_sequence_length: int,
    truncation_strategy: str,
) -> dict[str, Any]:
    return tokenizer(
        classifier_text(example, prompt_style, input_format),
        truncation=True,
        max_length=max_sequence_length,
    )


def percentile(values: list[int], quantile: float) -> int | None:
    if not values:
        return None
    if quantile <= 0:
        return min(values)
    if quantile >= 1:
        return max(values)
    index = round((len(values) - 1) * quantile)
    return sorted(values)[index]


def integer_summary(values: list[int]) -> dict[str, float | int | None]:
    return {
        "count": len(values),
        "min": min(values) if values else None,
        "max": max(values) if values else None,
        "mean": (sum(values) / len(values)) if values else None,
        "p50": percentile(values, 0.50),
        "p90": percentile(values, 0.90),
        "p95": percentile(values, 0.95),
        "p99": percentile(values, 0.99),
    }


def summarize_prompt_token_counts(prompt_counts: list[int]) -> dict[str, float | int | None]:
    return {
        "prompt_count": len(prompt_counts),
        "prompt_min": min(prompt_counts) if prompt_counts else None,
        "prompt_max": max(prompt_counts) if prompt_counts else None,
        "prompt_mean": (sum(prompt_counts) / len(prompt_counts)) if prompt_counts else None,
        "completion_count": 0,
        "completion_min": None,
        "completion_max": None,
        "completion_mean": None,
    }


def tokenize_examples(
    examples: list[dict[str, Any]],
    tokenizer: Any,
    *,
    prompt_style: str,
    input_format: str,
    max_sequence_length: int,
    truncation_strategy: str,
) -> list[dict[str, Any]]:
    tokenized_rows: list[dict[str, Any]] = []
    for example in examples:
        tokenized = encode_example(
            example,
            tokenizer,
            prompt_style=prompt_style,
            input_format=input_format,
            max_sequence_length=max_sequence_length,
            truncation_strategy=truncation_strategy,
        )
        tokenized["labels"] = target_id(example, prompt_style)
        tokenized_rows.append(tokenized)
    return tokenized_rows


def build_padding_collator(tokenizer: Any, data_collator_cls: Any) -> Any:
    return data_collator_cls(
        tokenizer=tokenizer,
        pad_to_multiple_of=TOKENIZER_PAD_TO_MULTIPLE_OF,
    )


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
    device = next(model.parameters()).device
    model.eval()
    scores: list[float] = []
    prompt_token_counts: list[int] = []
    for batch_start in range(0, len(examples), batch_size):
        batch_examples = examples[batch_start : batch_start + batch_size]
        texts = [classifier_text(example, prompt_style, input_format) for example in batch_examples]
        encoded = tokenizer(
            texts,
            padding=True,
            truncation=True,
            max_length=max_sequence_length,
            pad_to_multiple_of=TOKENIZER_PAD_TO_MULTIPLE_OF,
            return_tensors="pt",
        )
        prompt_token_counts.extend(int(mask.sum().item()) for mask in encoded["attention_mask"])
        encoded = {key: value.to(device) for key, value in encoded.items()}
        with torch.no_grad():
            logits = model(**encoded).logits
        scores.extend(softmax_positive_scores(logits, torch))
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
        "eval_token_lengths": summarize_prompt_token_counts(prompt_token_counts),
    }


def run_fake_finetune(
    train_examples: list[dict[str, Any]],
    eval_examples: list[dict[str, Any]],
    model_output_dir: Path,
    config: dict[str, Any],
) -> tuple[list[dict[str, Any]], dict[str, Any], dict[str, Any]]:
    model_output_dir.mkdir(parents=True, exist_ok=True)
    write_json(
        model_output_dir / "model_stub.json",
        {
            "backend": "fake",
            "train_example_count": len(train_examples),
            "created_for_validation": True,
        },
    )
    inference_outputs = fake_inference(eval_examples, task_type="binary_classification", config=config)
    for output in inference_outputs:
        output["parse_source"] = classifier_parse_source(config, fake=True)
    runtime_info = {
        "backend": "fake",
        "prompt_style": str(config.get("prompt_style", "")),
        "input_format": str(config.get("runtime", {}).get("input_format", NEUTRAL_STRUCTURED_INPUT_FORMAT)),
    }
    training_info = {
        "backend": "fake",
        "train_example_count": len(train_examples),
        "model_artifacts": model_file_inventory(model_output_dir),
    }
    return inference_outputs, runtime_info, training_info


def run_sequence_classifier_finetune(
    train_examples: list[dict[str, Any]],
    eval_examples: list[dict[str, Any]],
    dev_examples: list[dict[str, Any]],
    config: dict[str, Any],
    model_output_dir: Path,
) -> tuple[list[dict[str, Any]], dict[str, Any], dict[str, Any]]:
    try:
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer, DataCollatorWithPadding, Trainer, TrainingArguments
    except ModuleNotFoundError as exc:
        raise RuntimeError(
            "sequence_classification backend requires torch and transformers in the runtime environment"
        ) from exc

    runtime_cfg = config["runtime"]
    finetune_cfg = config["finetune"]
    model_id = config["model"]["model_id"]
    prompt_style = str(config.get("prompt_style", ""))
    input_format = str(runtime_cfg.get("input_format", NEUTRAL_STRUCTURED_INPUT_FORMAT))
    truncation_strategy = str(runtime_cfg.get("truncation_strategy", "longest_first"))
    trust_remote_code = bool(runtime_cfg.get("trust_remote_code", False))
    max_sequence_length = int(finetune_cfg.get("max_sequence_length", runtime_cfg.get("max_sequence_length", 4096)))
    torch_dtype = resolve_torch_dtype(runtime_cfg, torch)

    tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=trust_remote_code)
    model_kwargs: dict[str, Any] = {
        "num_labels": 2,
        "id2label": {0: REMOVE_LABEL, 1: RETAIN_LABEL},
        "label2id": {REMOVE_LABEL: 0, RETAIN_LABEL: 1},
        "trust_remote_code": trust_remote_code,
    }
    load_trainable_weights_in_low_precision = bool(
        finetune_cfg.get("load_trainable_weights_in_low_precision", False)
    )
    if torch.cuda.is_available() and load_trainable_weights_in_low_precision:
        model_kwargs["torch_dtype"] = torch_dtype
    model = AutoModelForSequenceClassification.from_pretrained(model_id, **model_kwargs)
    if "reference_compile" in runtime_cfg and hasattr(model.config, "reference_compile"):
        model.config.reference_compile = bool(runtime_cfg["reference_compile"])
    if torch.cuda.is_available():
        model = model.to("cuda")

    train_dataset = tokenize_examples(
        train_examples,
        tokenizer,
        prompt_style=prompt_style,
        input_format=input_format,
        max_sequence_length=max_sequence_length,
        truncation_strategy=truncation_strategy,
    )
    eval_dataset = tokenize_examples(
        dev_examples,
        tokenizer,
        prompt_style=prompt_style,
        input_format=input_format,
        max_sequence_length=max_sequence_length,
        truncation_strategy=truncation_strategy,
    )
    training_args = TrainingArguments(
        **build_training_args_kwargs(finetune_cfg, runtime_cfg, model_output_dir, torch, TrainingArguments)
    )
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        data_collator=build_padding_collator(tokenizer, DataCollatorWithPadding),
        compute_metrics=compute_metrics_builder(torch),
    )
    train_result = trainer.train()

    save_model_artifacts = bool(finetune_cfg.get("save_model_artifacts", True))
    if save_model_artifacts:
        model_output_dir.mkdir(parents=True, exist_ok=True)
        trainer.save_model(model_output_dir)
        tokenizer.save_pretrained(model_output_dir)

    inference_outputs, runtime_info = infer_with_classifier(eval_examples, config, tokenizer, model, torch)
    training_info = {
        "backend": "sequence_classification",
        "model_id": model_id,
        "input_format": input_format,
        "truncation_strategy": truncation_strategy,
        "max_sequence_length": max_sequence_length,
        "train_example_count": len(train_examples),
        "dev_monitor_count": len(dev_examples),
        "epochs": float(finetune_cfg.get("train_epochs", 2)),
        "training_loss": getattr(train_result, "training_loss", None),
        "train_runtime_seconds": getattr(train_result, "metrics", {}).get("train_runtime"),
        "train_samples_per_second": getattr(train_result, "metrics", {}).get("train_samples_per_second"),
        "parameter_counts": count_trainable_parameters(model),
        "parameter_dtype_counts": parameter_dtype_counts(model),
        "load_trainable_weights_in_low_precision": load_trainable_weights_in_low_precision,
        "save_model_artifacts": save_model_artifacts,
        "model_artifacts": model_file_inventory(model_output_dir),
        "class_counts": dict(sorted(Counter(target_id(example, prompt_style) for example in train_examples).items())),
        "train_prompt_lengths": summarize_prompt_token_counts([len(row["input_ids"]) for row in train_dataset]),
        "dev_monitor_prompt_lengths": summarize_prompt_token_counts([len(row["input_ids"]) for row in eval_dataset]),
        "pad_to_multiple_of": TOKENIZER_PAD_TO_MULTIPLE_OF,
    }
    return inference_outputs, runtime_info, training_info


def main() -> None:
    args = parse_args()
    config = read_json(Path(args.config))
    task_type = str(config["task_type"])
    if task_type != "finetune_binary_classification":
        raise ValueError(f"Unsupported fine-tune task_type: {task_type}")

    backend = args.backend or str(config.get("runtime", {}).get("backend", "sequence_classification"))
    train_pairwise_examples = read_jsonl(Path(args.train_pairwise_input))
    train_triplet_examples = read_jsonl(Path(args.train_triplet_input))
    eval_pairwise_examples = read_jsonl(Path(args.eval_pairwise_input))
    eval_triplet_examples = read_jsonl(Path(args.eval_triplet_input))
    max_train_examples = config.get("runtime", {}).get("max_train_samples")
    if max_train_examples is not None:
        max_train_examples = int(max_train_examples)
    max_eval_examples = args.max_eval_examples
    if max_eval_examples is None:
        configured_max_eval = config.get("runtime", {}).get("max_samples")
        max_eval_examples = None if configured_max_eval is None else int(configured_max_eval)

    train_pairwise_examples, train_triplet_examples = slice_examples(
        train_pairwise_examples,
        train_triplet_examples,
        max_train_examples,
    )
    eval_pairwise_examples, eval_triplet_examples = slice_examples(
        eval_pairwise_examples,
        eval_triplet_examples,
        max_eval_examples,
    )
    train_examples = train_pairwise_examples + train_triplet_examples
    eval_examples = eval_pairwise_examples + eval_triplet_examples
    dev_examples = [example for example in eval_examples if example.get("split") == "dev"]
    if not train_examples:
        raise RuntimeError("No train examples were available for fine-tuning.")
    if not eval_examples:
        raise RuntimeError("No held-out eval examples were available for fine-tuning.")
    if not dev_examples:
        raise RuntimeError("No dev examples were available for fine-tune monitoring.")

    model_output_dir = Path(args.adapter_output_dir)
    started_at = time.time()
    if backend == "fake":
        inference_outputs, runtime_info, training_info = run_fake_finetune(
            train_examples,
            eval_examples,
            model_output_dir,
            config,
        )
    elif backend == "sequence_classification":
        inference_outputs, runtime_info, training_info = run_sequence_classifier_finetune(
            train_examples,
            eval_examples,
            dev_examples,
            config,
            model_output_dir,
        )
    else:
        raise ValueError(f"Unsupported backend: {backend}")
    elapsed_seconds = time.time() - started_at

    thresholded_prediction_rows = build_prediction_rows(
        eval_examples,
        inference_outputs,
        run_name=config["run_name"],
        model_id=config["model"]["model_id"],
        task_type="binary_classification",
        prompt_style=str(config.get("prompt_style", "")),
    )
    prediction_rows = [raw_score_prediction_row(row) for row in thresholded_prediction_rows]
    write_jsonl(Path(args.predictions_output), prediction_rows)

    split_metrics = {
        split: {
            "input_counts": {
                "task_shapes": summarize_counts([row for row in prediction_rows if row.get("split") == split], "task_shape"),
                "dataset_settings": summarize_counts(
                    [row for row in prediction_rows if row.get("split") == split], "dataset_setting"
                ),
                "source_families": summarize_counts(
                    [row for row in prediction_rows if row.get("split") == split], "source_family"
                ),
                "target_labels": summarize_counts(
                    [row for row in prediction_rows if row.get("split") == split], "target_label"
                ),
            },
            **raw_score_summary([row for row in prediction_rows if row.get("split") == split]),
            "by_task_shape": raw_score_metrics_by_group(
                [row for row in prediction_rows if row.get("split") == split], "task_shape"
            ),
            "by_dataset_setting": raw_score_metrics_by_group(
                [row for row in prediction_rows if row.get("split") == split], "dataset_setting"
            ),
            "by_source_family": raw_score_metrics_by_group(
                [row for row in prediction_rows if row.get("split") == split], "source_family"
            ),
        }
        for split in ("dev", "test")
        if any(row.get("split") == split for row in prediction_rows)
    }
    metrics_payload = {
        "run_name": config["run_name"],
        "task_type": "binary_classification",
        "contract_mode": config["contract_mode"],
        "model": config["model"],
        "runtime": runtime_info,
        "training": training_info,
        "input_counts": {
            "train_pairwise": len(train_pairwise_examples),
            "train_triplet": len(train_triplet_examples),
            "eval_pairwise": len(eval_pairwise_examples),
            "eval_triplet": len(eval_triplet_examples),
            "train_total": len(train_examples),
            "eval_total": len(eval_examples),
            "by_split": summarize_counts(prediction_rows, "split"),
        },
        "prediction_summary": raw_score_summary(prediction_rows),
        "by_task_shape": raw_score_metrics_by_group(prediction_rows, "task_shape"),
        "by_dataset_setting": raw_score_metrics_by_group(prediction_rows, "dataset_setting"),
        "by_source_family": raw_score_metrics_by_group(prediction_rows, "source_family"),
        "splits": split_metrics,
        "parse_sources": summarize_counts(prediction_rows, "parse_source"),
        "token_lengths": summarize_prompt_lengths(prediction_rows),
        "sequence_length_diagnostics": {
            "train": training_info.get("train_prompt_lengths"),
            "dev_monitor": training_info.get("dev_monitor_prompt_lengths"),
            "eval": runtime_info.get("eval_token_lengths"),
        },
        "elapsed_seconds": elapsed_seconds,
    }
    write_json(Path(args.metrics_output), metrics_payload)

    summary_payload = {
        "run_name": config["run_name"],
        "task_type": task_type,
        "contract_mode": config["contract_mode"],
        "model": config["model"],
        "runtime": runtime_info,
        "training": training_info,
        "generated_output_files": [
            Path(args.predictions_output).name,
            Path(args.metrics_output).name,
            Path(args.run_summary_output).name,
            model_output_dir.name,
        ],
        "example_count": len(prediction_rows),
        "prediction_summary": metrics_payload["prediction_summary"],
        "held_out_metrics": split_metrics,
        "elapsed_seconds": elapsed_seconds,
    }
    write_json(Path(args.run_summary_output), summary_payload)


if __name__ == "__main__":
    main()
