"""Task instructions and how they are formatted.

One instruction per task of the data release, keyed by the release's part name. A query is encoded as
``Instruct: {instruction}\nQuery: {text}``; documents are encoded as they are. Tasks whose two sides are the same
kind of text (paper to paper, passage to passage, author records) have no instruction in the released models: both
sides are encoded as documents, so one stored vector per document serves as query and as candidate.

The training configs carry the same strings inline (``prompt:`` of each dataset).
"""
from __future__ import annotations

from specter3.instructions import DOC_EXTRA, doc_prefix, format_doc, format_query, query_prefix  # noqa: F401

# Instruction of each task as the released models were trained and are evaluated; None = no instruction.
TASK_PROMPTS: dict[str, str | None] = {
    "abstractive_descriptions": "Given a query that uses an abstractive description or high level group term, find passages from scientific papers that answer the query and match any concrete entity of the group.",
    "belb_entity_linking": "Given a biomedical text passage with a marked entity mention, find the corresponding knowledge base (KB) entity.",
    "bioasq_task_b_answer_reranking": "Given a biomedical question, find relevant answer texts.",
    "bioasq_task_b_synergy_paper_relevance": "Given a biomedical question, find relevant scientific papers using their title and abstract.",
    "bioasq_task_b_synergy_snippet_reranking": "Given a biomedical question, find relevant passages from scientific papers.",
    "citations_mix5": None,
    "cure_snippet_relevance": "Given a clinical question, find relevant passages from scientific papers.",
    "gsrm": None,
    "healthver_snippet_relevance": "Given a health-related claim, find passages from scientific papers that support or refute it.",
    "mdcr": None,
    "mesh_v8j": None,
    "mir": "Given a research proposal, find abstracts of scientific papers with a methodological citation relationship to it.",
    "paper": "Given a query, find relevant scientific papers using their title and abstract.",
    "paper_pf_required_criteria": "Given a query, find relevant scientific papers using their title and abstract.",
    "patent_citations": None,
    "patentmatch": "Given a claim from a patent application, find passages from other patents that support or refute it.",
    "qasper_evidence_reranking": "Given a question about a scientific paper, find passages from the paper that provide evidence for its answer.",
    "quote": "Given a query, find relevant passages from scientific papers.",
    "quote_long_context": "Given a query, find relevant passages from scientific papers.",
    "quote_pf_required_criteria": "Given a query, find relevant passages from scientific papers.",
    "s2and_author_disambiguation": None,
    "scifact_paper_relevance": "Given a scientific claim, find scientific papers using their title and abstract that support or refute it.",
    "search": "Given a query, find relevant scientific papers using their title and abstract.",
    "statement": None,
}

# Instruction for the document-to-document tasks, for models that are prompted on them (baselines that expect an
# instruction on every query, and the prompt ablations).
SYMMETRIC_TASK_PROMPTS: dict[str, str] = {
    "citations_mix5": "Given a scientific paper title and abstract, find other scientific papers using their title and abstract which have a citation relationship with it.",
    "gsrm": "Given the title and abstract of a scientific paper written by a reviewer, find other scientific papers using their title and abstract that they would be suitable to review.",
    "mdcr": "Given a scientific paper title and abstract, find other scientific papers using their title and abstract which have a citation relationship with it.",
    "mesh_v8j": "Given a scientific paper title and abstract, find other scientific papers using their title and abstract that share the same Medical Subject Headings (MeSH) with it.",
    "patent_citations": "Given a patent title and abstract, find patents and scientific papers using their title and abstract which have citation relationships to it.",
    "statement": "Given a passage from a scientific paper, find related passages from scientific papers.",
}


def task_prompt(part: str, prompt_symmetric: bool = False) -> str | None:
    """Instruction for a task; with prompt_symmetric, document-to-document tasks get their instruction too."""
    p = TASK_PROMPTS[part]
    if p is None and prompt_symmetric:
        return SYMMETRIC_TASK_PROMPTS.get(part)
    return p
