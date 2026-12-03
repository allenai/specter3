"""Prompting, scoring, and metrics helpers for remove/retain binary tasks."""

from __future__ import annotations

import inspect
import json
import math
import re
from collections import Counter
from pathlib import Path
from typing import Any

try:
    from remove_retain_prompt_format import explicit_uses_paper_prompt
except ModuleNotFoundError:
    from scripts.remove_retain_prompt_format import explicit_uses_paper_prompt


REMOVE_LABEL = "remove"
RETAIN_LABEL = "retain"
BORDERLINE_LABEL = "borderline"
REMOVE_RETAIN_LABELS = (REMOVE_LABEL, RETAIN_LABEL)
REMOVE_RETAIN_OUTPUT_LABELS = (REMOVE_LABEL, RETAIN_LABEL, BORDERLINE_LABEL)
REMOVE_RETAIN_PROMPT_STYLE = "binary_remove_retain_v1"
BINARY_PREDICTION_THRESHOLD = 0.5

SYSTEM_PROMPT = (
    "You are a careful scientific relevance assessor. Follow the user instructions exactly "
    "and answer with only the requested label."
)

PAIRWISE_REMOVE_RETAIN_PROMPT_TEMPLATE = """\
You are deciding whether the candidate negative text should be removed from a training or evaluation negative pool for a scientific search query.

Output exactly one label: remove, retain, or borderline.
Choose remove only if Text B is clearly too relevant to the query to remain a valid negative compared with Text A.
Choose retain if Text B still looks like an acceptable negative.
Choose borderline if Text B is only somewhat related, ambiguous, uncertain, or near the removal boundary.

Query:
{query}

Reference positive text A:
{text_a}

Candidate negative text B:
{text_b}
"""

PAIRWISE_PAPER_REMOVE_RETAIN_PROMPT_TEMPLATE = """\
You are deciding whether the candidate negative paper should be removed from a training or evaluation negative pool for a scientific search query.

The candidate texts are title-and-abstract summaries rather than full papers.
Output exactly one label: remove, retain, or borderline.
Choose remove only if Paper B is clearly too relevant to the query, based on likely full-paper contents, to remain a valid negative compared with Paper A.
Choose retain if Paper B still looks like an acceptable negative.
Choose borderline if Paper B is only somewhat related, ambiguous, uncertain, or near the removal boundary.

Query:
{query}

Reference positive paper A (title + abstract):
{text_a}

Candidate negative paper B (title + abstract):
{text_b}
"""

TRIPLET_REMOVE_RETAIN_PROMPT_TEMPLATE = """\
You are deciding whether the candidate negative excerpt should be removed from a training or evaluation negative pool.

The excerpts are labeled by role: anchor, positive, and negative.

Compare the positive and negative only with respect to the anchor excerpt's specific scientific point: the concrete method, finding, dataset, claim, problem facet, or evidence role expressed by the anchor.
Do not decide based on broad topic overlap alone.

Output exactly one label: remove, retain, or borderline.
Choose remove if the negative excerpt is as good as or better than the positive excerpt as a match to the anchor's specific scientific point.
Choose retain only if the positive excerpt is a meaningfully better match to the anchor's specific scientific point than the negative excerpt.
Choose borderline if the case is ambiguous, uncertain, or neither excerpt is clearly stronger.

Anchor excerpt:
{text_a}

Positive excerpt:
{text_b}

Negative excerpt:
{text_c}
"""

TRIPLET_PAPER_REMOVE_RETAIN_PROMPT_TEMPLATE = """\
You are deciding whether a paper-neighbor triplet should keep its candidate negative paper in a training or evaluation negative pool.

The candidate texts are title-and-abstract summaries rather than full papers.
Treat them as evidence about the papers' likely full contents.

The papers are labeled by role: anchor, positive, and negative.

Compare the positive and negative only with respect to the anchor paper's main scientific contribution: the concrete method, finding, dataset, claim, problem facet, or evidence role expressed by the anchor.
Do not decide based on broad topic overlap alone.

Output exactly one label: remove, retain, or borderline.
Choose remove if the negative paper is as good as or better than the positive paper as a match to the anchor's main scientific contribution.
Choose retain only if the positive paper is a meaningfully better match to the anchor's main scientific contribution than the negative paper.
Choose borderline if the case is ambiguous, uncertain, or neither paper is clearly stronger.

Anchor paper (title + abstract):
{text_a}

Positive paper (title + abstract):
{text_b}

Negative paper (title + abstract):
{text_c}
"""


def read_json(path: Path) -> dict[str, Any]:
    with path.open() as handle:
        return json.load(handle)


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
    with path.open("w") as handle:
        json.dump(payload, handle, indent=2, sort_keys=True)


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as handle:
        for row in rows:
            handle.write(json.dumps(row, sort_keys=True) + "\n")


def uses_paper_prompt(example: dict[str, Any]) -> bool:
    return explicit_uses_paper_prompt(example)


def is_remove_retain_prompt_style(prompt_style: str | None) -> bool:
    return str(prompt_style or "").strip() == REMOVE_RETAIN_PROMPT_STYLE


def require_remove_retain_prompt_style(prompt_style: str | None) -> None:
    if not is_remove_retain_prompt_style(prompt_style):
        raise ValueError(f"Unsupported remove/retain prompt style: {prompt_style!r}")


def binary_target_label_field(example: dict[str, Any], prompt_style: str | None) -> str:
    del example
    require_remove_retain_prompt_style(prompt_style)
    return "teacher_label"


def binary_positive_label(prompt_style: str | None) -> str:
    require_remove_retain_prompt_style(prompt_style)
    return RETAIN_LABEL


def binary_negative_label(prompt_style: str | None) -> str:
    require_remove_retain_prompt_style(prompt_style)
    return REMOVE_LABEL


def system_prompt_for(task_type: str, prompt_style: str | None) -> str:
    if task_type != "binary_classification":
        raise ValueError(f"Unsupported task_type for remove/retain contract: {task_type!r}")
    require_remove_retain_prompt_style(prompt_style)
    return SYSTEM_PROMPT


def build_user_prompt(example: dict[str, Any], task_type: str, prompt_style: str | None = None) -> str:
    system_prompt_for(task_type, prompt_style)
    task_shape = example["task_shape"]
    if task_shape == "pairwise":
        template = PAIRWISE_PAPER_REMOVE_RETAIN_PROMPT_TEMPLATE if uses_paper_prompt(example) else PAIRWISE_REMOVE_RETAIN_PROMPT_TEMPLATE
        return template.format(
            query=example.get("query", "").strip(),
            text_a=example["text_a"].strip(),
            text_b=example["text_b"].strip(),
        )
    if task_shape == "triplet":
        template = TRIPLET_PAPER_REMOVE_RETAIN_PROMPT_TEMPLATE if uses_paper_prompt(example) else TRIPLET_REMOVE_RETAIN_PROMPT_TEMPLATE
        return template.format(
            text_a=example["text_a"].strip(),
            text_b=example["text_b"].strip(),
            text_c=example["text_c"].strip(),
        )
    raise ValueError(f"Unsupported task shape: {task_shape}")


def normalize_remove_retain_output_label(raw_label: Any) -> str | None:
    if not isinstance(raw_label, str):
        return None
    compact = re.sub(r"[^a-z]+", "", raw_label.lower())
    if compact == REMOVE_LABEL:
        return REMOVE_LABEL
    if compact == RETAIN_LABEL:
        return RETAIN_LABEL
    if compact == BORDERLINE_LABEL:
        return BORDERLINE_LABEL
    return None


def map_remove_retain_label_to_binary(raw_label: Any) -> str | None:
    label = normalize_remove_retain_output_label(raw_label)
    if label == BORDERLINE_LABEL:
        return REMOVE_LABEL
    if label in REMOVE_RETAIN_LABELS:
        return label
    return None


def normalize_remove_retain_label(raw_label: Any) -> str | None:
    return map_remove_retain_label_to_binary(raw_label)


def normalize_binary_target_label(raw_label: Any, prompt_style: str | None) -> str | None:
    require_remove_retain_prompt_style(prompt_style)
    return map_remove_retain_label_to_binary(raw_label)


def extract_json_object(raw_text: str) -> dict[str, Any] | None:
    for candidate in re.findall(r"\{.*?\}", raw_text, flags=re.DOTALL):
        try:
            payload = json.loads(candidate)
        except json.JSONDecodeError:
            continue
        if isinstance(payload, dict):
            return payload
    return None


def normalize_binary_decision(raw_answer: Any, example: dict[str, Any]) -> str | None:
    del example
    return normalize_remove_retain_output_label(raw_answer)


def parse_model_output(
    raw_text: str,
    example: dict[str, Any],
    task_type: str,
) -> tuple[str | None, str | None, str]:
    if task_type != "binary_classification":
        raise ValueError(f"Unsupported task_type for remove/retain output parsing: {task_type!r}")
    json_payload = extract_json_object(raw_text)
    if json_payload is not None:
        answer = normalize_binary_decision(
            json_payload.get("answer") or json_payload.get("label") or json_payload.get("prediction"),
            example,
        )
        explanation = json_payload.get("explanation")
        if answer is not None:
            return answer, explanation if isinstance(explanation, str) else None, "json"
    answer_match = re.search(r"\b(REMOVE|RETAIN|BORDERLINE)\b", raw_text.upper())
    if answer_match:
        answer = normalize_binary_decision(answer_match.group(1), example)
        if answer is not None:
            return answer, None, "regex"
    return None, None, "unparsed"


def binary_candidate_completions(example: dict[str, Any], prompt_style: str | None) -> dict[str, str]:
    del example
    require_remove_retain_prompt_style(prompt_style)
    return {label: label for label in REMOVE_RETAIN_OUTPUT_LABELS}


def binary_choice_to_label(example: dict[str, Any], choice: str | None, prompt_style: str | None) -> str | None:
    del example
    require_remove_retain_prompt_style(prompt_style)
    return map_remove_retain_label_to_binary(choice)


def binary_choice_to_consensus_label(example: dict[str, Any], choice: str | None, prompt_style: str | None) -> None:
    del example, choice
    require_remove_retain_prompt_style(prompt_style)
    return None


def binary_choice_for_example(example: dict[str, Any], prompt_style: str | None) -> str:
    require_remove_retain_prompt_style(prompt_style)
    raw_teacher_label = normalize_remove_retain_output_label(example.get("teacher_raw_label"))
    if raw_teacher_label is not None:
        return raw_teacher_label
    target_label = normalize_binary_target_label(example.get("teacher_label"), prompt_style)
    if target_label is None:
        raise ValueError(f"Missing or unsupported teacher_label: {example.get('teacher_label')!r}")
    return target_label


def binary_completion_for_example(example: dict[str, Any], prompt_style: str | None) -> str:
    return binary_choice_for_example(example, prompt_style)


def score_positive_label_from_probabilities(
    example: dict[str, Any],
    probabilities: dict[str, float],
    prompt_style: str | None,
) -> float | None:
    del example
    require_remove_retain_prompt_style(prompt_style)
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


def label_to_binary(label: str, positive_label: str) -> int:
    return 1 if label == positive_label else 0


def token_set(text: str) -> set[str]:
    return {token for token in re.findall(r"[a-z0-9]+", text.lower()) if len(token) > 1}


def fake_binary_score(example: dict[str, Any]) -> float:
    if example["task_shape"] == "pairwise":
        query_tokens = token_set(example.get("query", ""))
        score_a = len(query_tokens & token_set(example["text_a"]))
        score_b = len(query_tokens & token_set(example["text_b"]))
        return 0.25 if score_b >= score_a else 0.75
    anchor_tokens = token_set(example["text_a"])
    positive_overlap = len(anchor_tokens & token_set(example["text_b"]))
    negative_overlap = len(anchor_tokens & token_set(example["text_c"]))
    return 0.25 if negative_overlap >= positive_overlap else 0.75


def fake_inference(
    examples: list[dict[str, Any]],
    task_type: str,
    config: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    prompt_style = str((config or {}).get("prompt_style", REMOVE_RETAIN_PROMPT_STYLE))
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


def score_candidate_completion(
    model: Any,
    tokenizer: Any,
    prompt_text: str,
    completion_text: str,
    max_input_tokens: int,
    device: str,
    torch: Any,
) -> tuple[float, int, int]:
    prompt_ids = list(tokenizer(prompt_text, add_special_tokens=False)["input_ids"])
    completion_ids = list(tokenizer(completion_text, add_special_tokens=False)["input_ids"])
    if not completion_ids:
        raise RuntimeError("Binary candidate completion tokenized to an empty sequence.")
    available_prompt_tokens = max_input_tokens - len(completion_ids)
    if available_prompt_tokens <= 0:
        raise RuntimeError("max_input_tokens is too small for the binary completion candidate.")
    prompt_ids = prompt_ids[-available_prompt_tokens:]
    input_ids = prompt_ids + completion_ids
    attention_mask = [1] * len(input_ids)
    input_tensor = torch.tensor([input_ids], dtype=torch.long, device=device)
    attention_tensor = torch.tensor([attention_mask], dtype=torch.long, device=device)
    with torch.no_grad():
        outputs = model(input_ids=input_tensor, attention_mask=attention_tensor)
    logits = outputs.logits[0]
    total_logprob = 0.0
    completion_start = len(prompt_ids)
    for token_index in range(completion_start, len(input_ids)):
        token_id = input_ids[token_index]
        log_probs = torch.log_softmax(logits[token_index - 1], dim=-1)
        total_logprob += float(log_probs[token_id].item())
    return total_logprob, len(prompt_ids), len(completion_ids)


def _tokenized_candidate_inputs(
    tokenizer: Any,
    prompt_text: str,
    completion_text: str,
    max_input_tokens: int,
) -> tuple[list[int], list[int]]:
    prompt_ids = list(tokenizer(prompt_text, add_special_tokens=False)["input_ids"])
    completion_ids = list(tokenizer(completion_text, add_special_tokens=False)["input_ids"])
    if not completion_ids:
        raise RuntimeError("Binary candidate completion tokenized to an empty sequence.")
    available_prompt_tokens = max_input_tokens - len(completion_ids)
    if available_prompt_tokens <= 0:
        raise RuntimeError("max_input_tokens is too small for the binary completion candidate.")
    return prompt_ids[-available_prompt_tokens:], completion_ids


def score_candidate_completions_batched(
    model: Any,
    tokenizer: Any,
    prompt_and_completion_texts: list[tuple[str, str]],
    max_input_tokens: int,
    device: str,
    torch: Any,
    batch_size: int,
) -> list[tuple[float, int, int]]:
    """Score candidate completion logprobs with padded batched forward passes."""

    if batch_size <= 1:
        return [
            score_candidate_completion(
                model=model,
                tokenizer=tokenizer,
                prompt_text=prompt_text,
                completion_text=completion_text,
                max_input_tokens=max_input_tokens,
                device=device,
                torch=torch,
            )
            for prompt_text, completion_text in prompt_and_completion_texts
        ]

    pad_token_id = tokenizer.pad_token_id
    if pad_token_id is None:
        pad_token_id = tokenizer.eos_token_id
    if pad_token_id is None:
        raise RuntimeError("Tokenizer must define pad_token_id or eos_token_id for batched scoring.")

    tokenized_rows: list[dict[str, Any]] = []
    for prompt_text, completion_text in prompt_and_completion_texts:
        prompt_ids, completion_ids = _tokenized_candidate_inputs(
            tokenizer,
            prompt_text,
            completion_text,
            max_input_tokens,
        )
        input_ids = prompt_ids + completion_ids
        tokenized_rows.append(
            {
                "input_ids": input_ids,
                "prompt_token_count": len(prompt_ids),
                "completion_token_count": len(completion_ids),
            }
        )

    results: list[tuple[float, int, int]] = []
    for batch_start in range(0, len(tokenized_rows), batch_size):
        batch_rows = tokenized_rows[batch_start : batch_start + batch_size]
        max_length = max(len(row["input_ids"]) for row in batch_rows)
        padded_input_ids: list[list[int]] = []
        attention_masks: list[list[int]] = []
        left_pad_lengths: list[int] = []
        for row in batch_rows:
            input_ids = row["input_ids"]
            left_pad = max_length - len(input_ids)
            left_pad_lengths.append(left_pad)
            padded_input_ids.append([pad_token_id] * left_pad + input_ids)
            attention_masks.append([0] * left_pad + [1] * len(input_ids))

        input_tensor = torch.tensor(padded_input_ids, dtype=torch.long, device=device)
        attention_tensor = torch.tensor(attention_masks, dtype=torch.long, device=device)
        with torch.no_grad():
            outputs = model(input_ids=input_tensor, attention_mask=attention_tensor)
        logits = outputs.logits

        for batch_index, row in enumerate(batch_rows):
            left_pad = left_pad_lengths[batch_index]
            input_ids = row["input_ids"]
            completion_start = left_pad + int(row["prompt_token_count"])
            completion_end = left_pad + len(input_ids)
            total_logprob = 0.0
            for token_index in range(completion_start, completion_end):
                token_id = int(padded_input_ids[batch_index][token_index])
                log_probs = torch.log_softmax(logits[batch_index, token_index - 1], dim=-1)
                total_logprob += float(log_probs[token_id].item())
            results.append(
                (
                    total_logprob,
                    int(row["prompt_token_count"]),
                    int(row["completion_token_count"]),
                )
            )
    return results


def score_binary_examples(
    examples: list[dict[str, Any]],
    config: dict[str, Any],
    tokenizer: Any,
    model: Any,
    torch: Any,
    device: str,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    runtime_cfg = config["runtime"]
    prompt_style = str(config.get("prompt_style", REMOVE_RETAIN_PROMPT_STYLE))
    max_input_tokens = int(runtime_cfg.get("max_input_tokens", 4096))
    use_chat_template = bool(runtime_cfg.get("use_chat_template", True))
    candidate_logprob_batch_size = int(runtime_cfg.get("candidate_logprob_batch_size", runtime_cfg.get("batch_size", 1)))
    scored_candidates: list[tuple[int, str, str, str]] = []
    per_example_candidates: list[dict[str, str]] = []
    prompt_texts: list[str] = []
    for example_index, example in enumerate(examples):
        prompt_text = build_model_input(
            tokenizer,
            build_user_prompt(example, task_type="binary_classification", prompt_style=prompt_style),
            use_chat_template=use_chat_template,
            system_prompt=system_prompt_for("binary_classification", prompt_style),
            disable_thinking=True,
        )
        prompt_texts.append(prompt_text)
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
        normalized = {choice: math.exp(score - max_logprob) for choice, score in candidate_scores.items()}
        total = sum(normalized.values())
        probabilities = {choice: score / total for choice, score in normalized.items()} if total else {}
        score_positive_label = score_positive_label_from_probabilities(example, probabilities, prompt_style)
        predicted_label = RETAIN_LABEL if score_positive_label is not None and score_positive_label >= BINARY_PREDICTION_THRESHOLD else REMOVE_LABEL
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


def resolve_torch_dtype(runtime_cfg: dict[str, Any], torch: Any) -> Any:
    dtype_name = str(runtime_cfg.get("torch_dtype", "float16")).lower()
    if dtype_name == "bfloat16":
        return torch.bfloat16
    if dtype_name == "float16":
        return torch.float16
    if dtype_name == "float32":
        return torch.float32
    raise ValueError(f"Unsupported torch_dtype: {dtype_name}")


def apply_chat_template_text(
    tokenizer: Any,
    messages: list[dict[str, str]],
    *,
    add_generation_prompt: bool,
    disable_thinking: bool = False,
) -> str:
    kwargs: dict[str, Any] = {"tokenize": False, "add_generation_prompt": add_generation_prompt}
    if disable_thinking:
        try:
            signature = inspect.signature(tokenizer.apply_chat_template)
        except (TypeError, ValueError):
            signature = None
        if signature is None or "enable_thinking" in signature.parameters:
            kwargs["enable_thinking"] = False
    try:
        return tokenizer.apply_chat_template(messages, **kwargs)
    except TypeError:
        if "enable_thinking" not in kwargs:
            raise
        kwargs.pop("enable_thinking")
        return tokenizer.apply_chat_template(messages, **kwargs)


def build_model_input(
    tokenizer: Any,
    prompt: str,
    use_chat_template: bool,
    system_prompt: str = SYSTEM_PROMPT,
    disable_thinking: bool = False,
) -> str:
    if use_chat_template and hasattr(tokenizer, "apply_chat_template"):
        return apply_chat_template_text(
            tokenizer,
            [{"role": "system", "content": system_prompt}, {"role": "user", "content": prompt}],
            add_generation_prompt=True,
            disable_thinking=disable_thinking,
        )
    return f"{system_prompt}\n\n{prompt}"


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
            "split": example.get("split"),
            "task_shape": example["task_shape"],
            "dataset_setting": example["dataset_setting"],
            "source_family": example.get("source_family"),
            "prompt_version": example.get("prompt_version"),
            "model_id": model_id,
            "target_label": target_label,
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


def summarize_counts(rows: list[dict[str, Any]], key: str) -> dict[str, int]:
    counts = Counter(str(row[key]) for row in rows)
    return dict(sorted(counts.items()))


def accuracy_summary(rows: list[dict[str, Any]]) -> dict[str, Any]:
    total = len(rows)
    valid = [row for row in rows if row.get("prediction") is not None and row.get("target_label") is not None]
    correct = sum(1 for row in valid if row.get("is_correct") is True)
    return {
        "total": total,
        "valid": len(valid),
        "invalid": total - len(valid),
        "correct": correct,
        "accuracy": (correct / len(valid)) if valid else None,
    }


def binary_schema_for_rows(rows: list[dict[str, Any]]) -> dict[str, Any]:
    del rows
    return {"positive_label": RETAIN_LABEL, "negative_label": REMOVE_LABEL, "labels": REMOVE_RETAIN_LABELS}


def binary_score_value(row: dict[str, Any]) -> float | None:
    score = row.get("score_retain")
    if score is None and row.get("positive_label") == RETAIN_LABEL:
        score = row.get("score_positive_label")
    if score is None and row.get("score_remove") is not None:
        score = 1.0 - float(row["score_remove"])
    return float(score) if score is not None else None


def roc_auc_score_binary(targets: list[int], scores: list[float]) -> float | None:
    positives = int(sum(targets))
    negatives = int(len(targets) - positives)
    if positives == 0 or negatives == 0:
        return None
    order = sorted(range(len(scores)), key=lambda index: scores[index])
    ranks = [0.0] * len(scores)
    rank = 1.0
    index = 0
    while index < len(scores):
        next_index = index + 1
        while next_index < len(scores) and scores[order[next_index]] == scores[order[index]]:
            next_index += 1
        average_rank = (rank + (rank + (next_index - index) - 1.0)) / 2.0
        for ordered_index in order[index:next_index]:
            ranks[ordered_index] = average_rank
        rank += next_index - index
        index = next_index
    sum_positive_ranks = sum(ranks[index] for index, target in enumerate(targets) if target == 1)
    return (sum_positive_ranks - positives * (positives + 1) / 2.0) / (positives * negatives)


def log_loss_binary(targets: list[int], scores: list[float]) -> float | None:
    if not scores:
        return None
    total = 0.0
    for target, score in zip(targets, scores, strict=True):
        clipped = min(max(float(score), 1e-15), 1 - 1e-15)
        total += -(target * math.log(clipped) + (1 - target) * math.log(1 - clipped))
    return total / len(scores)


def binary_summary_from_scores(rows: list[dict[str, Any]]) -> dict[str, Any]:
    valid_rows = [
        row
        for row in rows
        if binary_score_value(row) is not None and row.get("target_label") in REMOVE_RETAIN_LABELS
    ]
    total = len(rows)
    scores = [binary_score_value(row) for row in valid_rows]
    targets = [label_to_binary(str(row["target_label"]), RETAIN_LABEL) for row in valid_rows]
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
        "total": total,
        "valid": len(valid_rows),
        "invalid": total - len(valid_rows),
        "correct": true_positive + true_negative,
        "accuracy": ((true_positive + true_negative) / len(valid_rows)) if valid_rows else None,
        "positive_rate": (sum(targets) / len(valid_rows)) if valid_rows else None,
        "predicted_positive_rate": (sum(predictions) / len(valid_rows)) if valid_rows else None,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "auc": roc_auc_score_binary(targets, scores),
        "log_loss": log_loss_binary(targets, scores),
        "positive_label": RETAIN_LABEL,
        "threshold": BINARY_PREDICTION_THRESHOLD,
        "confusion_matrix": {
            "true_positive": true_positive,
            "true_negative": true_negative,
            "false_positive": false_positive,
            "false_negative": false_negative,
        },
    }


def binary_classification_summary(rows: list[dict[str, Any]]) -> dict[str, Any]:
    if any(binary_score_value(row) is not None for row in rows):
        return binary_summary_from_scores(rows)
    summary = accuracy_summary(rows)
    valid = [row for row in rows if row.get("prediction") is not None and row.get("target_label") is not None]
    true_positive = sum(1 for row in valid if row["prediction"] == RETAIN_LABEL and row["target_label"] == RETAIN_LABEL)
    true_negative = sum(1 for row in valid if row["prediction"] == REMOVE_LABEL and row["target_label"] == REMOVE_LABEL)
    false_positive = sum(1 for row in valid if row["prediction"] == RETAIN_LABEL and row["target_label"] == REMOVE_LABEL)
    false_negative = sum(1 for row in valid if row["prediction"] == REMOVE_LABEL and row["target_label"] == RETAIN_LABEL)
    precision_denominator = true_positive + false_positive
    recall_denominator = true_positive + false_negative
    precision = true_positive / precision_denominator if precision_denominator else None
    recall = true_positive / recall_denominator if recall_denominator else None
    f1 = 2 * precision * recall / (precision + recall) if precision is not None and recall is not None and precision + recall else None
    return {
        **summary,
        "positive_label": RETAIN_LABEL,
        "threshold": None,
        "positive_rate": (sum(1 for row in valid if row["target_label"] == RETAIN_LABEL) / len(valid)) if valid else None,
        "predicted_positive_rate": (sum(1 for row in valid if row["prediction"] == RETAIN_LABEL) / len(valid)) if valid else None,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "auc": None,
        "log_loss": None,
        "confusion_matrix": {
            "true_positive": true_positive,
            "true_negative": true_negative,
            "false_positive": false_positive,
            "false_negative": false_negative,
        },
    }


def summary_for_rows(rows: list[dict[str, Any]], task_type: str) -> dict[str, Any]:
    if task_type != "binary_classification":
        raise ValueError(f"Unsupported task_type for remove/retain summary: {task_type!r}")
    return binary_classification_summary(rows)


def metrics_by_group(rows: list[dict[str, Any]], key: str, task_type: str) -> dict[str, Any]:
    grouped: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        grouped.setdefault(str(row.get(key)), []).append(row)
    return {group_key: summary_for_rows(group_rows, task_type) for group_key, group_rows in sorted(grouped.items())}


def summarize_prompt_lengths(rows: list[dict[str, Any]]) -> dict[str, float | int | None]:
    prompt_counts = [int(row["prompt_token_count"]) for row in rows if isinstance(row.get("prompt_token_count"), int)]
    completion_counts = [
        int(row["completion_token_count"]) for row in rows if isinstance(row.get("completion_token_count"), int)
    ]
    return {
        "prompt_count": len(prompt_counts),
        "prompt_min": min(prompt_counts) if prompt_counts else None,
        "prompt_max": max(prompt_counts) if prompt_counts else None,
        "prompt_mean": (sum(prompt_counts) / len(prompt_counts)) if prompt_counts else None,
        "completion_count": len(completion_counts),
        "completion_min": min(completion_counts) if completion_counts else None,
        "completion_max": max(completion_counts) if completion_counts else None,
        "completion_mean": (sum(completion_counts) / len(completion_counts)) if completion_counts else None,
    }
