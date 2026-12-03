"""Prompt-format metadata helpers for remove/retain tasks."""

from __future__ import annotations

from typing import Any


SNIPPET_CANDIDATE_TYPE = "snippet"
TITLE_ABSTRACT_CANDIDATE_TYPE = "title+abstract"
VALID_CANDIDATE_TYPES = {SNIPPET_CANDIDATE_TYPE, TITLE_ABSTRACT_CANDIDATE_TYPE}


def normalize_candidate_type(value: Any) -> str:
    return str(value or "").strip().lower()


def require_candidate_type(value: Any, *, context: str = "candidate_type") -> str:
    candidate_type = normalize_candidate_type(value)
    if candidate_type not in VALID_CANDIDATE_TYPES:
        supported = ", ".join(sorted(VALID_CANDIDATE_TYPES))
        raise ValueError(f"Unsupported {context}: {value!r}. Supported values: {supported}")
    return candidate_type


def explicit_uses_paper_prompt(example: dict[str, Any]) -> bool:
    if example.get("uses_paper_prompt") is not None:
        value = example["uses_paper_prompt"]
        if isinstance(value, str):
            normalized = value.strip().lower()
            if normalized in {"1", "true", "yes"}:
                return True
            if normalized in {"0", "false", "no"}:
                return False
        return bool(value)
    candidate_type = normalize_candidate_type(example.get("candidate_type"))
    if not candidate_type:
        return False
    return require_candidate_type(candidate_type) == TITLE_ABSTRACT_CANDIDATE_TYPE
