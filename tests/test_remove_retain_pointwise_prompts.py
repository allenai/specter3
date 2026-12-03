from __future__ import annotations

from scripts.remove_retain_pointwise_contract import (
    POINTWISE_REMOVE_RETAIN_PROMPT_STYLE,
    binary_choice_to_label,
    build_prediction_rows,
    build_user_prompt,
    normalize_binary_target_label,
)


def test_pairwise_pointwise_prompt_omits_reference_positive() -> None:
    prompt = build_user_prompt(
        {
            "task_shape": "pairwise",
            "dataset_setting": "quote",
            "query": "target query",
            "text_a": "Reference positive text",
            "text_b": "Candidate negative text",
        },
        "binary_classification",
        POINTWISE_REMOVE_RETAIN_PROMPT_STYLE,
    )

    assert "Query:" in prompt
    assert "Candidate negative item under review:" in prompt
    assert "Candidate negative text" in prompt
    assert "Reference positive text" not in prompt
    assert "You do not see a reference positive." in prompt
    assert '"answer": "remove" or "retain" or "borderline"' in prompt


def test_triplet_pointwise_prompt_omits_positive() -> None:
    prompt = build_user_prompt(
        {
            "task_shape": "triplet",
            "dataset_setting": "statement",
            "text_a": "Anchor text",
            "text_b": "Positive text",
            "text_c": "Negative text",
        },
        "binary_classification",
        POINTWISE_REMOVE_RETAIN_PROMPT_STYLE,
    )

    assert "Anchor item:" in prompt
    assert "Candidate negative item under review:" in prompt
    assert "Anchor text" in prompt
    assert "Negative text" in prompt
    assert "Positive text" not in prompt
    assert "You do not see the reference positive." in prompt


def test_pointwise_paper_prompts_use_paper_wording() -> None:
    pairwise_prompt = build_user_prompt(
        {
            "task_shape": "pairwise",
            "dataset_setting": "paper",
            "candidate_type": "title+abstract",
            "query": "target query",
            "text_a": "Reference positive paper",
            "text_b": "Candidate negative paper",
        },
        "binary_classification",
        POINTWISE_REMOVE_RETAIN_PROMPT_STYLE,
    )

    assert "Candidate negative paper under review (title + abstract):" in pairwise_prompt
    assert "Reference positive paper" not in pairwise_prompt


def test_pointwise_borderline_maps_to_operational_remove() -> None:
    assert binary_choice_to_label({}, "borderline", POINTWISE_REMOVE_RETAIN_PROMPT_STYLE) == "remove"
    assert normalize_binary_target_label("borderline", POINTWISE_REMOVE_RETAIN_PROMPT_STYLE) == "remove"


def test_pointwise_prediction_rows_preserve_difficulty_metadata() -> None:
    rows = build_prediction_rows(
        [
            {
                "sample_id": "sample-1",
                "candidate_id": "candidate-1",
                "split": "dev",
                "task_shape": "triplet",
                "dataset_setting": "statement",
                "source_family": "sqa",
                "difficulty_level": "hard",
                "difficulty_subset": "same_section",
                "teacher_label": "retain",
                "teacher_raw_label": "retain",
                "prompt_version": "pointwise_binary_remove_retain_v1",
            }
        ],
        [
            {
                "raw_output": '{"answer": "retain"}',
                "parsed_answer": "retain",
                "binary_prediction": "retain",
                "parse_source": "json",
                "explanation": None,
            }
        ],
        run_name="pointwise-test",
        model_id="gemini/test",
        task_type="binary_classification",
        prompt_style=POINTWISE_REMOVE_RETAIN_PROMPT_STYLE,
    )

    assert rows[0]["input_mode"] == "pointwise"
    assert rows[0]["difficulty_level"] == "hard"
    assert rows[0]["difficulty_subset"] == "same_section"
    assert rows[0]["target_label"] == "retain"
    assert rows[0]["prediction"] == "retain"
