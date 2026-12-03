from __future__ import annotations

from pathlib import Path

import scripts.remove_retain_selected_filter_entrypoint as selected_filter_entrypoint
from scripts.remove_retain_contract import read_json, read_jsonl, write_json, write_jsonl
from scripts.remove_retain_selected_filter_entrypoint import (
    TOKENIZER_PAD_TO_MULTIPLE_OF,
    build_padding_collator,
    classifier_text,
    main,
    summarize_prompt_token_counts,
)


def _example(sample_id: str, split: str, label: str, task_shape: str) -> dict[str, str]:
    row = {
        "sample_id": sample_id,
        "split": split,
        "teacher_label": label,
        "teacher_raw_label": label,
        "task_shape": task_shape,
        "dataset_setting": "quote",
        "source_family": "sqa_model_counts",
        "prompt_version": "binary_remove_retain_v1",
    }
    if task_shape == "pairwise":
        return {
            **row,
            "query": "kinase inhibition",
            "text_a": "reference text about kinase inhibition",
            "text_b": "candidate negative text",
        }
    return {
        **row,
        "text_a": "anchor text about a method",
        "text_b": "positive text about that method",
        "text_c": "negative text about another method",
    }


def test_selected_filter_neutral_structured_text_avoids_candidate_negative_tag() -> None:
    text = classifier_text(
        _example("dev-pair", "dev", "retain", "pairwise"),
        prompt_style="binary_remove_retain_v1",
        input_format="remove_retain_neutral_structured_v1",
    )

    assert "Reference known relevant text:\nreference text about kinase inhibition" in text
    assert "Candidate under review:\ncandidate negative text" in text
    assert "Candidate negative:" not in text
    assert "Decision:" not in text


def test_summarize_prompt_token_counts_matches_prediction_length_shape() -> None:
    assert summarize_prompt_token_counts([4, 6]) == {
        "prompt_count": 2,
        "prompt_min": 4,
        "prompt_max": 6,
        "prompt_mean": 5,
        "completion_count": 0,
        "completion_min": None,
        "completion_max": None,
        "completion_mean": None,
    }


def test_build_padding_collator_pads_to_tensor_core_multiple() -> None:
    class FakeDataCollatorWithPadding:
        def __init__(self, **kwargs):
            self.kwargs = kwargs

    tokenizer = object()
    collator = build_padding_collator(tokenizer, FakeDataCollatorWithPadding)

    assert collator.kwargs == {
        "tokenizer": tokenizer,
        "pad_to_multiple_of": TOKENIZER_PAD_TO_MULTIPLE_OF,
    }


def test_fake_selected_filter_entrypoint_writes_score_schema(
    tmp_path: Path,
    monkeypatch,
) -> None:
    config_path = tmp_path / "run_config.json"
    train_pairwise = tmp_path / "train_pairwise.jsonl"
    train_triplet = tmp_path / "train_triplet.jsonl"
    eval_pairwise = tmp_path / "eval_pairwise.jsonl"
    eval_triplet = tmp_path / "eval_triplet.jsonl"
    predictions = tmp_path / "predictions.jsonl"
    metrics = tmp_path / "metrics.json"
    summary = tmp_path / "run_summary.json"
    model_dir = tmp_path / "model"

    write_json(
        config_path,
        {
            "run_name": "modernbert-selected-filter-test",
            "task_type": "finetune_binary_classification",
            "contract_mode": "modernbert_selected_remove_retain_filter_finetune",
            "model": {"family": "modernbert", "model_id": "answerdotai/ModernBERT-large"},
            "prompt_style": "binary_remove_retain_v1",
            "runtime": {"backend": "fake", "input_format": "remove_retain_neutral_structured_v1"},
            "finetune": {"max_sequence_length": 128},
        },
    )
    write_jsonl(train_pairwise, [_example("train-pair", "train", "retain", "pairwise")])
    write_jsonl(train_triplet, [_example("train-trip", "train", "remove", "triplet")])
    write_jsonl(eval_pairwise, [_example("dev-pair", "dev", "retain", "pairwise")])
    write_jsonl(eval_triplet, [_example("test-trip", "test", "remove", "triplet")])

    monkeypatch.setattr(
        "sys.argv",
        [
            "remove_retain_selected_filter_entrypoint.py",
            "--config",
            str(config_path),
            "--train-pairwise-input",
            str(train_pairwise),
            "--train-triplet-input",
            str(train_triplet),
            "--eval-pairwise-input",
            str(eval_pairwise),
            "--eval-triplet-input",
            str(eval_triplet),
            "--predictions-output",
            str(predictions),
            "--metrics-output",
            str(metrics),
            "--run-summary-output",
            str(summary),
            "--adapter-output-dir",
            str(model_dir),
        ],
    )

    main()

    rows = read_jsonl(predictions)
    assert len(rows) == 2
    assert {row["parse_source"] for row in rows} == {"fake_modernbert_sequence_classifier"}
    assert {row["positive_label"] for row in rows} == {"retain"}
    assert all(isinstance(row["score_retain"], float) for row in rows)
    metrics_payload = read_json(metrics)
    assert metrics_payload["runtime"]["backend"] == "fake"
    assert metrics_payload["runtime"]["input_format"] == "remove_retain_neutral_structured_v1"
    assert read_json(summary)["generated_output_files"][-1] == "model"


def test_sequence_classifier_entrypoint_wires_prompt_length_diagnostics(
    tmp_path: Path,
    monkeypatch,
) -> None:
    config_path = tmp_path / "run_config.json"
    train_pairwise = tmp_path / "train_pairwise.jsonl"
    train_triplet = tmp_path / "train_triplet.jsonl"
    eval_pairwise = tmp_path / "eval_pairwise.jsonl"
    eval_triplet = tmp_path / "eval_triplet.jsonl"
    predictions = tmp_path / "predictions.jsonl"
    metrics = tmp_path / "metrics.json"
    summary = tmp_path / "run_summary.json"
    model_dir = tmp_path / "model"
    train_lengths = summarize_prompt_token_counts([10, 20])
    dev_lengths = summarize_prompt_token_counts([12])
    eval_lengths = summarize_prompt_token_counts([14, 16])

    write_json(
        config_path,
        {
            "run_name": "modernbert-selected-filter-test",
            "task_type": "finetune_binary_classification",
            "contract_mode": "modernbert_selected_remove_retain_filter_finetune",
            "model": {"family": "modernbert", "model_id": "answerdotai/ModernBERT-large"},
            "prompt_style": "binary_remove_retain_v1",
            "runtime": {
                "backend": "sequence_classification",
                "input_format": "remove_retain_neutral_structured_v1",
            },
            "finetune": {"max_sequence_length": 128},
        },
    )
    write_jsonl(train_pairwise, [_example("train-pair", "train", "retain", "pairwise")])
    write_jsonl(train_triplet, [_example("train-trip", "train", "remove", "triplet")])
    write_jsonl(eval_pairwise, [_example("dev-pair", "dev", "retain", "pairwise")])
    write_jsonl(eval_triplet, [_example("test-trip", "test", "remove", "triplet")])

    def fake_run_sequence_classifier_finetune(
        train_examples,
        eval_examples,
        dev_examples,
        config,
        model_output_dir,
    ):
        outputs = [
            {
                "raw_output": "retain",
                "parsed_answer": "retain",
                "binary_prediction": "retain",
                "consensus_prediction": None,
                "explanation": None,
                "parse_source": "modernbert_sequence_classifier",
                "score_positive_label": 0.75,
                "candidate_probabilities": {"remove": 0.25, "retain": 0.75},
                "prompt_token_count": 14,
                "completion_token_count": None,
            },
            {
                "raw_output": "remove",
                "parsed_answer": "remove",
                "binary_prediction": "remove",
                "consensus_prediction": None,
                "explanation": None,
                "parse_source": "modernbert_sequence_classifier",
                "score_positive_label": 0.25,
                "candidate_probabilities": {"remove": 0.75, "retain": 0.25},
                "prompt_token_count": 16,
                "completion_token_count": None,
            },
        ]
        runtime_info = {
            "backend": "sequence_classification",
            "input_format": "remove_retain_neutral_structured_v1",
            "eval_token_lengths": eval_lengths,
        }
        training_info = {
            "backend": "sequence_classification",
            "train_prompt_lengths": train_lengths,
            "dev_monitor_prompt_lengths": dev_lengths,
        }
        return outputs, runtime_info, training_info

    monkeypatch.setattr(
        selected_filter_entrypoint,
        "run_sequence_classifier_finetune",
        fake_run_sequence_classifier_finetune,
    )
    monkeypatch.setattr(
        "sys.argv",
        [
            "remove_retain_selected_filter_entrypoint.py",
            "--config",
            str(config_path),
            "--train-pairwise-input",
            str(train_pairwise),
            "--train-triplet-input",
            str(train_triplet),
            "--eval-pairwise-input",
            str(eval_pairwise),
            "--eval-triplet-input",
            str(eval_triplet),
            "--predictions-output",
            str(predictions),
            "--metrics-output",
            str(metrics),
            "--run-summary-output",
            str(summary),
            "--adapter-output-dir",
            str(model_dir),
        ],
    )

    main()

    diagnostics = read_json(metrics)["sequence_length_diagnostics"]
    assert diagnostics == {
        "train": train_lengths,
        "dev_monitor": dev_lengths,
        "eval": eval_lengths,
    }
