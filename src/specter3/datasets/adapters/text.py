"""Text rendering shared by the paper and reviewer-profile adapters."""

from __future__ import annotations

from typing import Any, Iterable, Mapping

PROFILE_SEPARATOR = "\n\n---\n\n"
REFERENCE_COLUMN = "upstream_ref"


def title_abstract(title: Any, abstract: Any) -> str:
    return f"Title: {(title or '').strip()}\n\nAbstract: {(abstract or '').strip()}"


def paper_text(title: Any, abstract: Any) -> str:
    return title_abstract(title, abstract).strip()


def profile_text(papers: Iterable[Mapping[str, Any]]) -> str:
    """Reviewer profile: each paper rendered and joined, then stripped once."""
    return PROFILE_SEPARATOR.join(
        title_abstract(paper.get("title"), paper.get("abstract")) for paper in papers
    ).strip()
