"""Gemini labelling prompts for the false-negative filter's training data.

Each (query or anchor, positive, source negative) example is shown to Gemini 3.1 Pro, which answers remove /
retain / borderline; borderline counts as remove. The ModernBERT filter in ``filter/`` is trained on these labels.
Prompt version: strict_false_negative_remove_retain_v5. Extracted unchanged from the dataset-construction code.
"""
from __future__ import annotations

import json
import re
from typing import Any, Literal

from pydantic import BaseModel

MODEL = "gemini-3.1-pro-preview"
PROMPT_VERSION = "strict_false_negative_remove_retain_v5"

REMOVE_DECISION = "remove"
RETAIN_DECISION = "retain"
BORDERLINE_DECISION = "borderline"
VALID_TEACHER_LABELS = {REMOVE_DECISION, RETAIN_DECISION, BORDERLINE_DECISION}
OPERATIONAL_TEACHER_LABELS = {REMOVE_DECISION, RETAIN_DECISION}

PAIRWISE_PROMPT_TEMPLATE = """\
You are auditing whether a designated source-negative item should be removed from a scientific retrieval training set.

Query:
{query}

Source-positive text:
{positive_text}

Source-negative text under review:
{negative_text}

Question:
Should the source-negative text be removed because it is clearly too relevant to this query to remain a negative?

Decision rule:
- Answer `remove` only if keeping the reviewed text as a negative would be clearly wrong.
- Answer `borderline` if the reviewed text is somewhat related, ambiguous, uncertain, or near the removal boundary.
- Shared domain, overlapping keywords, or general topical relatedness are not enough on their own.
- If the reviewed text misses the specific query facet, information need, claim, population, intervention, modality, or outcome that makes the positive text relevant, answer `retain`.
- Generic background, neighboring subtopics, and broad review-style overlap should usually be `retain`.
- This is a conservative negative-only filter. Use `borderline` rather than forcing a hard remove/retain choice near the boundary.

Return a JSON object with exactly this schema:
{{
  "answer": "remove" or "retain" or "borderline"
}}

Do not return any extra fields.
"""

PAIRWISE_PAPER_PROMPT_TEMPLATE = """\
You are auditing whether a designated source-negative paper should be removed from a scientific retrieval training set.

The texts below are paper title-and-abstract summaries, not full papers.
Use them to infer likely paper relevance conservatively.

Query:
{query}

Source-positive paper (title + abstract):
{positive_text}

Source-negative paper under review (title + abstract):
{negative_text}

Question:
Should the source-negative paper be removed because it is clearly too relevant to this query to remain a negative?

Decision rule:
- Answer `remove` only if keeping the reviewed paper as a negative would be clearly wrong.
- Answer `borderline` if the reviewed paper is somewhat related, ambiguous, uncertain, or near the removal boundary.
- Shared domain, overlapping keywords, or general topical relatedness are not enough on their own.
- If the reviewed paper misses the specific query facet, information need, claim, population, intervention, modality, or outcome that makes the positive paper relevant, answer `retain`.
- Generic background, neighboring subtopics, and broad review-style overlap should usually be `retain`.
- This is a conservative negative-only filter. Use `borderline` rather than forcing a hard remove/retain choice near the boundary.

Return a JSON object with exactly this schema:
{{
  "answer": "remove" or "retain" or "borderline"
}}

Do not return any extra fields.
"""

TRIPLET_PROMPT_TEMPLATE = """\
You are auditing whether a designated source-negative excerpt should be removed from a scientific similarity training set.

Ignore any query context. The excerpts are labeled by role: anchor, positive, and negative.
Compare the positive and negative only with respect to the anchor excerpt's specific scientific point: the concrete method, finding, dataset, claim, problem facet, or evidence role expressed by the anchor.
Do not decide based on broad topic overlap alone.

Anchor excerpt:
{positive_a}

Positive excerpt:
{positive_b}

Negative excerpt under review:
{negative_text}

Question:
Should the negative excerpt be removed because it is as good as or better than the positive excerpt relative to the anchor?

Decision rule:
- Answer `remove` if the negative excerpt is as good as or better than the positive excerpt as a match to the anchor's specific scientific point.
- Answer `retain` if the positive excerpt is a meaningfully better match to the anchor's specific scientific point than the negative excerpt.
- Answer `borderline` if the case is ambiguous, uncertain, near the removal boundary, or neither excerpt is clearly stronger.
- Shared domain, overlapping keywords, or broad topical relatedness are not enough on their own.
- Answer `remove` only if keeping the reviewed excerpt as a negative would be clearly wrong.

Return a JSON object with exactly this schema:
{{
  "answer": "remove" or "retain" or "borderline"
}}

Do not return any extra fields.
"""

TRIPLET_PAPER_PROMPT_TEMPLATE = """\
You are auditing whether a paper-neighbor triplet should be kept in a scientific neighbor training set.

The texts below are paper title-and-abstract summaries, not full papers.
Treat them as evidence about the papers' likely full contents.
The papers are labeled by role: anchor, positive, and negative.

Your job is to make an anchor-centered relative comparison.

Core question:
Is the positive paper a meaningfully better scientific neighbor of the anchor than the negative paper?

Important:
- Do not judge the positive paper in isolation.
- Do not judge the negative paper in isolation.
- Compare both papers only with respect to the anchor.
- Judge them relative to the anchor's main scientific contribution, not relative to the field in general.

Step 1:
Identify the anchor's main scientific contribution.
Focus on its main method, main problem, and main evidence or setup.

Step 2:
Compare the positive and negative relative to that contribution.

What should count strongly:
- closer match to the anchor's main method, framework, proof strategy, modeling approach, or analytical approach
- closer match to the anchor's main problem, claim, or technical objective
- closer match to the anchor's evidence, setup, materials, system, dataset, population, or evaluation context
- being more directly informative for understanding the anchor's actual contribution

What should count weakly by itself:
- broad field overlap
- shared keywords or terminology
- high-level topical similarity without similar scientific role
- being generally related to the same area

Anchor paper (title + abstract):
{positive_a}

Positive paper (title + abstract):
{positive_b}

Negative paper under review (title + abstract):
{negative_text}

Question:
Should the negative paper be removed because it is as good as or better than the positive paper relative to the anchor?

Decision rule:
- Answer `retain` if the positive is clearly more informative than the negative for understanding the anchor's main contribution.
- Answer `remove` if the negative is as informative as or more informative than the positive for understanding the anchor's main contribution.
- Answer `remove` if the negative could plausibly replace the positive as the designated scientific neighbor.
- Answer `borderline` if the positive and negative match different important aspects of the anchor and neither is clearly stronger overall, or if the case is ambiguous, uncertain, or near the removal boundary.
- A weak positive does not by itself imply `remove` if the negative is still clearly worse.

Return a JSON object with exactly this schema:
{{
  "answer": "remove" or "retain" or "borderline"
}}

Do not return any extra fields.
"""


class TeacherDecision(BaseModel):
    answer: Literal["remove", "retain", "borderline"]


def operational_teacher_label(raw_label: Any) -> str | None:
    if raw_label == BORDERLINE_DECISION:
        return REMOVE_DECISION
    if raw_label in OPERATIONAL_TEACHER_LABELS:
        return str(raw_label)
    return None


def extract_teacher_payload(raw_response: str | None) -> tuple[str | None, str | None]:
    if not raw_response:
        return None, None
    for candidate in re.findall(r"\{.*?\}", raw_response, flags=re.DOTALL):
        try:
            payload = TeacherDecision.model_validate_json(candidate)
            return payload.answer, operational_teacher_label(payload.answer)
        except Exception:  # noqa: BLE001
            continue
    try:
        payload = TeacherDecision.model_validate_json(raw_response)
        return payload.answer, operational_teacher_label(payload.answer)
    except Exception:  # noqa: BLE001
        pass
    try:
        payload = json.loads(raw_response)
    except Exception:  # noqa: BLE001
        return None, None
    if not isinstance(payload, dict):
        payload = None
    if isinstance(payload, dict):
        answer = payload.get("answer")
        normalized = operational_teacher_label(answer)
        if normalized is not None:
            return answer, normalized
    match = re.search(r"\b(remove|retain|borderline)\b", raw_response.lower())
    if match:
        answer = match.group(1)
        return answer, operational_teacher_label(answer)
    return None, None


def render_prompt(row: dict[str, Any]) -> str:
    if row["task_shape"] == "pairwise":
        template = PAIRWISE_PAPER_PROMPT_TEMPLATE if row["uses_paper_prompt"] else PAIRWISE_PROMPT_TEMPLATE
        return template.format(
            query=row["query"],
            positive_text=row["source_positive_a"],
            negative_text=row["source_negative"],
        )
    template = TRIPLET_PAPER_PROMPT_TEMPLATE if row["uses_paper_prompt"] else TRIPLET_PROMPT_TEMPLATE
    return template.format(
        positive_a=row["source_positive_a"],
        positive_b=row["source_positive_b"],
        negative_text=row["source_negative"],
    )
