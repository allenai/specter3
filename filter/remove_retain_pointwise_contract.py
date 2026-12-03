"""Pointwise prompting and scoring helpers for remove/retain approximation."""

from __future__ import annotations

from typing import Any

try:
    from remove_retain_prompt_format import explicit_uses_paper_prompt
except ModuleNotFoundError:
    from scripts.remove_retain_prompt_format import explicit_uses_paper_prompt

try:
    from remove_retain_contract import (
        BINARY_PREDICTION_THRESHOLD,
        BORDERLINE_LABEL,
        REMOVE_LABEL,
        RETAIN_LABEL,
        binary_score_value,
        binary_schema_for_rows,
        apply_chat_template_text,
        build_model_input,
        binary_candidate_completions,
        extract_json_object,
        label_to_binary,
        log_loss_binary,
        map_remove_retain_label_to_binary,
        metrics_by_group,
        normalize_remove_retain_output_label,
        parse_model_output,
        resolve_torch_dtype,
        roc_auc_score_binary,
        score_candidate_completion,
        score_candidate_completions_batched,
        summarize_counts,
        summarize_prompt_lengths,
        summary_for_rows,
    )
except ModuleNotFoundError:
    from scripts.remove_retain_contract import (
        BINARY_PREDICTION_THRESHOLD,
        BORDERLINE_LABEL,
        REMOVE_LABEL,
        RETAIN_LABEL,
        binary_score_value,
        binary_schema_for_rows,
        apply_chat_template_text,
        build_model_input,
        binary_candidate_completions,
        extract_json_object,
        label_to_binary,
        log_loss_binary,
        map_remove_retain_label_to_binary,
        metrics_by_group,
        normalize_remove_retain_output_label,
        parse_model_output,
        resolve_torch_dtype,
        roc_auc_score_binary,
        score_candidate_completion,
        score_candidate_completions_batched,
        summarize_counts,
        summarize_prompt_lengths,
        summary_for_rows,
    )


POINTWISE_REMOVE_RETAIN_PROMPT_STYLE = "pointwise_binary_remove_retain_v1"

SYSTEM_PROMPT = (
    "You are a careful scientific relevance assessor. Follow the user instructions exactly "
    "and answer with only the requested label."
)

PAIRWISE_POINTWISE_PROMPT_TEMPLATE = """\
You are auditing whether a designated source-negative item should be removed from a scientific retrieval training or evaluation set.

You only see the query and the source-negative item under review. You do not see a reference positive.

Query:
{query}

Candidate negative item under review:
{negative_text}

Question:
Should this item be removed because it is too relevant to the query to remain a valid negative?

Decision rule:
- Answer `remove` if the item appears to satisfy the query's specific scientific information need, claim, method, population, intervention, modality, outcome, dataset, or evidence requirement.
- Answer `retain` if the item is only broadly related, shares general topic or keywords, gives background context, or misses the query's specific facet.
- Answer `borderline` if the item may partially satisfy the query, is ambiguous, or is near the removal boundary.
- This is a conservative negative filter. Do not remove items for broad topical overlap alone.

Return a JSON object with exactly this schema:
{{
  "answer": "remove" or "retain" or "borderline"
}}

Do not return any extra fields.
"""

PAIRWISE_PAPER_POINTWISE_PROMPT_TEMPLATE = """\
You are auditing whether a designated source-negative paper should be removed from a scientific retrieval training or evaluation set.

You only see the query and the source-negative paper under review. You do not see a reference positive paper.
The text below is a paper title-and-abstract summary, not the full paper. Use it to infer likely paper relevance conservatively.

Query:
{query}

Candidate negative paper under review (title + abstract):
{negative_text}

Question:
Should this paper be removed because it is too relevant to the query to remain a valid negative?

Decision rule:
- Answer `remove` if the paper appears to satisfy the query's specific scientific information need, claim, method, population, intervention, modality, outcome, dataset, or evidence requirement.
- Answer `retain` if the paper is only broadly related, shares general topic or keywords, gives background context, or misses the query's specific facet.
- Answer `borderline` if the paper may partially satisfy the query, is ambiguous, or is near the removal boundary.
- This is a conservative negative filter. Do not remove papers for broad topical overlap alone.

Return a JSON object with exactly this schema:
{{
  "answer": "remove" or "retain" or "borderline"
}}

Do not return any extra fields.
"""

TRIPLET_POINTWISE_PROMPT_TEMPLATE = """\
You are auditing whether a designated source-negative item should be removed from a scientific similarity training or evaluation set.

You only see the anchor and the source-negative item under review. You do not see the reference positive.

Anchor item:
{anchor_text}

Candidate negative item under review:
{negative_text}

Question:
Should this negative item be removed because it is too strong a match to the anchor to remain a valid negative?

Decision rule:
- Answer `remove` if the negative item closely matches the anchor's specific scientific point, such as its concrete method, finding, dataset, claim, problem facet, evidence role, setup, or main contribution.
- Answer `retain` if the negative item is only broadly related, shares field or terminology, gives background context, or matches a different scientific point.
- Answer `borderline` if the item partially matches the anchor, could plausibly serve as a neighbor, or is near the removal boundary.
- Do not remove items for broad topical overlap alone.

Return a JSON object with exactly this schema:
{{
  "answer": "remove" or "retain" or "borderline"
}}

Do not return any extra fields.
"""

TRIPLET_PAPER_POINTWISE_PROMPT_TEMPLATE = """\
You are auditing whether a designated source-negative paper should be removed from a scientific neighbor training or evaluation set.

You only see the anchor paper and the source-negative paper under review. You do not see the reference positive paper.
The texts below are paper title-and-abstract summaries, not full papers. Treat them as evidence about the papers' likely full contents.

Anchor paper (title + abstract):
{anchor_text}

Candidate negative paper under review (title + abstract):
{negative_text}

Question:
Should this negative paper be removed because it is too strong a scientific neighbor of the anchor to remain a valid negative?

Decision rule:
- Answer `remove` if the negative paper closely matches the anchor paper's main scientific contribution, such as its concrete method, finding, dataset, claim, problem facet, evidence role, setup, or technical objective.
- Answer `retain` if the negative paper is only broadly related, shares field or terminology, gives background context, or matches a different scientific point.
- Answer `borderline` if the paper partially matches the anchor, could plausibly serve as a scientific neighbor, or is near the removal boundary.
- Do not remove papers for broad topical overlap alone.

Return a JSON object with exactly this schema:
{{
  "answer": "remove" or "retain" or "borderline"
}}

Do not return any extra fields.
"""


def uses_paper_prompt(example: dict[str, Any]) -> bool:
    return explicit_uses_paper_prompt(example)


def is_pointwise_remove_retain_prompt_style(prompt_style: str | None) -> bool:
    return str(prompt_style or "").strip() == POINTWISE_REMOVE_RETAIN_PROMPT_STYLE


def require_pointwise_remove_retain_prompt_style(prompt_style: str | None) -> None:
    if not is_pointwise_remove_retain_prompt_style(prompt_style):
        raise ValueError(f"Unsupported pointwise remove/retain prompt style: {prompt_style!r}")


def system_prompt_for(task_type: str, prompt_style: str | None) -> str:
    if task_type != "binary_classification":
        raise ValueError(f"Unsupported task_type for pointwise remove/retain contract: {task_type!r}")
    require_pointwise_remove_retain_prompt_style(prompt_style)
    return SYSTEM_PROMPT


def source_negative_text(example: dict[str, Any]) -> str:
    if example.get("source_negative") is not None:
        return str(example["source_negative"]).strip()
    if example.get("task_shape") == "pairwise":
        return str(example["text_b"]).strip()
    if example.get("task_shape") == "triplet":
        return str(example["text_c"]).strip()
    raise ValueError(f"Unsupported task shape: {example.get('task_shape')!r}")


def anchor_text(example: dict[str, Any]) -> str:
    if example.get("source_positive_a") is not None:
        return str(example["source_positive_a"]).strip()
    return str(example["text_a"]).strip()


def build_user_prompt(example: dict[str, Any], task_type: str, prompt_style: str | None = None) -> str:
    system_prompt_for(task_type, prompt_style)
    task_shape = example["task_shape"]
    if task_shape == "pairwise":
        template = PAIRWISE_PAPER_POINTWISE_PROMPT_TEMPLATE if uses_paper_prompt(example) else PAIRWISE_POINTWISE_PROMPT_TEMPLATE
        return template.format(
            query=str(example.get("query", "")).strip(),
            negative_text=source_negative_text(example),
        )
    if task_shape == "triplet":
        template = TRIPLET_PAPER_POINTWISE_PROMPT_TEMPLATE if uses_paper_prompt(example) else TRIPLET_POINTWISE_PROMPT_TEMPLATE
        return template.format(
            anchor_text=anchor_text(example),
            negative_text=source_negative_text(example),
        )
    raise ValueError(f"Unsupported task shape: {task_shape}")


def normalize_binary_target_label(raw_label: Any, prompt_style: str | None) -> str | None:
    require_pointwise_remove_retain_prompt_style(prompt_style)
    return map_remove_retain_label_to_binary(raw_label)


def binary_choice_to_label(example: dict[str, Any], choice: str | None, prompt_style: str | None) -> str | None:
    del example
    require_pointwise_remove_retain_prompt_style(prompt_style)
    return map_remove_retain_label_to_binary(choice)


def binary_choice_for_example(example: dict[str, Any], prompt_style: str | None) -> str:
    require_pointwise_remove_retain_prompt_style(prompt_style)
    raw_teacher_label = normalize_remove_retain_output_label(example.get("teacher_raw_label"))
    if raw_teacher_label is not None:
        return raw_teacher_label
    target_label = normalize_binary_target_label(example.get("teacher_label"), prompt_style)
    if target_label is None:
        raise ValueError(f"Missing or unsupported teacher_label: {example.get('teacher_label')!r}")
    return target_label


def binary_completion_for_example(example: dict[str, Any], prompt_style: str | None) -> str:
    return binary_choice_for_example(example, prompt_style)


def binary_candidate_completions(example: dict[str, Any], prompt_style: str | None) -> dict[str, str]:
    del example
    require_pointwise_remove_retain_prompt_style(prompt_style)
    return {label: label for label in (REMOVE_LABEL, RETAIN_LABEL, BORDERLINE_LABEL)}


def binary_choice_to_consensus_label(example: dict[str, Any], choice: str | None, prompt_style: str | None) -> None:
    del example, choice
    require_pointwise_remove_retain_prompt_style(prompt_style)
    return None


def score_positive_label_from_probabilities(
    example: dict[str, Any],
    probabilities: dict[str, float],
    prompt_style: str | None,
) -> float | None:
    del example
    require_pointwise_remove_retain_prompt_style(prompt_style)
    retain_probability = probabilities.get(RETAIN_LABEL)
    if retain_probability is not None:
        return float(retain_probability)
    operational_remove_probability = 0.0
    has_operational_remove_probability = False
    for label in (REMOVE_LABEL, BORDERLINE_LABEL):
        if label in probabilities:
            operational_remove_probability += float(probabilities[label])
            has_operational_remove_probability = True
    return 1.0 - operational_remove_probability if has_operational_remove_probability else None


def token_set(text: str) -> set[str]:
    import re

    return {token for token in re.findall(r"[a-z0-9]+", text.lower()) if len(token) > 1}


def fake_binary_score(example: dict[str, Any]) -> float:
    if example["task_shape"] == "pairwise":
        query_tokens = token_set(str(example.get("query", "")))
        negative_overlap = len(query_tokens & token_set(source_negative_text(example)))
        return 0.25 if negative_overlap >= max(2, len(query_tokens) // 5) else 0.75
    anchor_tokens = token_set(anchor_text(example))
    negative_overlap = len(anchor_tokens & token_set(source_negative_text(example)))
    return 0.25 if negative_overlap >= max(2, len(anchor_tokens) // 5) else 0.75


def fake_inference(
    examples: list[dict[str, Any]],
    task_type: str,
    config: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    prompt_style = str((config or {}).get("prompt_style", POINTWISE_REMOVE_RETAIN_PROMPT_STYLE))
    system_prompt_for(task_type, prompt_style)
    outputs: list[dict[str, Any]] = []
    for example in examples:
        score_positive_label = fake_binary_score(example)
        predicted_label = RETAIN_LABEL if score_positive_label >= BINARY_PREDICTION_THRESHOLD else REMOVE_LABEL
        probabilities = {
            RETAIN_LABEL: score_positive_label,
            REMOVE_LABEL: 1.0 - score_positive_label,
        }
        outputs.append(
            {
                "raw_output": predicted_label,
                "parsed_answer": predicted_label,
                "binary_prediction": predicted_label,
                "consensus_prediction": None,
                "explanation": None,
                "parse_source": "fake_scored_candidates",
                "score_positive_label": score_positive_label,
                "candidate_probabilities": probabilities,
            }
        )
    return outputs


def score_binary_examples(
    examples: list[dict[str, Any]],
    config: dict[str, Any],
    tokenizer: Any,
    model: Any,
    torch: Any,
    device: str,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    runtime_cfg = config["runtime"]
    prompt_style = str(config.get("prompt_style", POINTWISE_REMOVE_RETAIN_PROMPT_STYLE))
    max_input_tokens = int(runtime_cfg.get("max_input_tokens", 4096))
    use_chat_template = bool(runtime_cfg.get("use_chat_template", True))
    candidate_logprob_batch_size = int(runtime_cfg.get("candidate_logprob_batch_size", runtime_cfg.get("batch_size", 1)))
    scored_candidates: list[tuple[int, str, str, str]] = []
    per_example_candidates: list[dict[str, str]] = []
    for example_index, example in enumerate(examples):
        prompt_text = build_model_input(
            tokenizer,
            build_user_prompt(example, task_type="binary_classification", prompt_style=prompt_style),
            use_chat_template=use_chat_template,
            system_prompt=system_prompt_for("binary_classification", prompt_style),
            disable_thinking=True,
        )
        candidates = binary_candidate_completions(example, prompt_style)
        per_example_candidates.append(candidates)
        for choice, completion_text in candidates.items():
            scored_candidates.append((example_index, choice, prompt_text, completion_text))

    scored_outputs = score_candidate_completions_batched(
        model=model,
        tokenizer=tokenizer,
        prompt_and_completion_texts=[
            (prompt_text, completion_text)
            for _example_index, _choice, prompt_text, completion_text in scored_candidates
        ],
        max_input_tokens=max_input_tokens,
        device=device,
        torch=torch,
        batch_size=candidate_logprob_batch_size,
    )

    per_example_scores: list[dict[str, float]] = [{} for _ in examples]
    per_example_token_counts: list[dict[str, int]] = [{} for _ in examples]
    per_example_prompt_counts: list[int | None] = [None for _ in examples]
    for (example_index, choice, _prompt_text, _completion_text), (logprob, prompt_tokens, completion_tokens) in zip(
        scored_candidates,
        scored_outputs,
        strict=True,
    ):
        per_example_scores[example_index][choice] = logprob
        per_example_token_counts[example_index][choice] = completion_tokens
        if per_example_prompt_counts[example_index] is None:
            per_example_prompt_counts[example_index] = prompt_tokens

    outputs: list[dict[str, Any]] = []
    for example_index, example in enumerate(examples):
        candidate_scores = per_example_scores[example_index]
        candidate_token_counts = per_example_token_counts[example_index]
        prompt_token_count = per_example_prompt_counts[example_index]
        max_logprob = max(candidate_scores.values())
        normalized = {choice: __import__("math").exp(score - max_logprob) for choice, score in candidate_scores.items()}
        total = sum(normalized.values())
        probabilities = {choice: score / total for choice, score in normalized.items()} if total else {}
        score_positive_label = score_positive_label_from_probabilities(example, probabilities, prompt_style)
        predicted_label = (
            RETAIN_LABEL
            if score_positive_label is not None and score_positive_label >= BINARY_PREDICTION_THRESHOLD
            else REMOVE_LABEL
        )
        top_choice = max(candidate_scores, key=candidate_scores.get)
        outputs.append(
            {
                "raw_output": per_example_candidates[example_index][top_choice],
                "parsed_answer": top_choice,
                "binary_prediction": predicted_label,
                "consensus_prediction": None,
                "explanation": None,
                "parse_source": "scored_candidates",
                "score_positive_label": score_positive_label,
                "candidate_probabilities": probabilities,
                "prompt_token_count": prompt_token_count,
                "completion_token_count": candidate_token_counts.get(top_choice),
            }
        )
    return outputs, {
        "binary_scoring_method": "candidate_logprob",
        "binary_prediction_threshold": BINARY_PREDICTION_THRESHOLD,
        "prompt_style": prompt_style,
        "max_input_tokens": max_input_tokens,
        "candidate_logprob_batch_size": candidate_logprob_batch_size,
    }


def build_prediction_rows(
    examples: list[dict[str, Any]],
    inference_outputs: list[dict[str, Any]],
    run_name: str,
    model_id: str,
    task_type: str,
    prompt_style: str | None = None,
) -> list[dict[str, Any]]:
    system_prompt_for(task_type, prompt_style)
    rows: list[dict[str, Any]] = []
    for example, output in zip(examples, inference_outputs, strict=True):
        score_positive_label = output.get("score_positive_label")
        if output.get("binary_prediction") is not None:
            predicted_label = map_remove_retain_label_to_binary(output["binary_prediction"])
        elif score_positive_label is not None:
            predicted_label = RETAIN_LABEL if float(score_positive_label) >= BINARY_PREDICTION_THRESHOLD else REMOVE_LABEL
        else:
            predicted_label = binary_choice_to_label(example, output["parsed_answer"], prompt_style)
        target_label = normalize_binary_target_label(example.get("teacher_label"), prompt_style)
        is_correct = predicted_label == target_label if predicted_label is not None and target_label is not None else None
        row = {
            "run_name": run_name,
            "sample_id": example["sample_id"],
            "candidate_id": example.get("candidate_id", example["sample_id"]),
            "split": example.get("split"),
            "task_shape": example["task_shape"],
            "dataset_setting": example["dataset_setting"],
            "source_family": example.get("source_family"),
            "difficulty_level": example.get("difficulty_level"),
            "difficulty_subset": example.get("difficulty_subset"),
            "prompt_version": example.get("prompt_version"),
            "prompt_style": prompt_style,
            "input_mode": "pointwise",
            "model_id": model_id,
            "target_label": target_label,
            "teacher_raw_label": example.get("teacher_raw_label"),
            "raw_output": output["raw_output"],
            "parsed_answer": output["parsed_answer"],
            "prediction": predicted_label,
            "parse_source": output["parse_source"],
            "explanation": output.get("explanation"),
            "is_correct": is_correct,
            "prompt_token_count": output.get("prompt_token_count"),
            "completion_token_count": output.get("completion_token_count"),
            "positive_label": RETAIN_LABEL,
            "target_binary": 1 if target_label == RETAIN_LABEL else 0 if target_label is not None else None,
            "predicted_binary": 1 if predicted_label == RETAIN_LABEL else 0 if predicted_label is not None else None,
            "score_positive_label": score_positive_label,
            "score_retain": score_positive_label,
            "score_remove": 1.0 - float(score_positive_label) if score_positive_label is not None else None,
            "threshold": BINARY_PREDICTION_THRESHOLD,
        }
        if output.get("candidate_probabilities") is not None:
            row["candidate_probabilities"] = output["candidate_probabilities"]
        rows.append(row)
    return rows


__all__ = [
    "BORDERLINE_LABEL",
    "POINTWISE_REMOVE_RETAIN_PROMPT_STYLE",
    "build_prediction_rows",
    "build_user_prompt",
    "binary_choice_to_label",
    "binary_choice_to_consensus_label",
    "binary_schema_for_rows",
    "binary_completion_for_example",
    "binary_score_value",
    "apply_chat_template_text",
    "build_model_input",
    "extract_json_object",
    "fake_inference",
    "label_to_binary",
    "log_loss_binary",
    "metrics_by_group",
    "normalize_binary_target_label",
    "parse_model_output",
    "resolve_torch_dtype",
    "roc_auc_score_binary",
    "score_binary_examples",
    "score_positive_label_from_probabilities",
    "summarize_counts",
    "summarize_prompt_lengths",
    "summary_for_rows",
    "system_prompt_for",
]
