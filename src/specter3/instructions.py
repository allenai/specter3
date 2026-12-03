"""Instruction / prompt formatting shared by the training and eval paths.

Single source of truth for how a task's ``prompt`` + TYPE fields become the text
the model sees, so the training path (Sentence-Transformers per-column
``prompts`` dict) and the eval path (``per_query_eval``) can't drift. Historically
they did: training prepended the bare prompt while eval wrapped it as
``Instruct: ...\\nQuery: ...``.

A task carries three flat registry fields:
  - ``prompt``          fills the {prompt} slot: an intent token ("q2d"/"d2d") OR
                        an NL sentence. Empty => no instruction (raw text).
  - ``query_type``      query TYPE prefix (e.g. "Title_Abs_Paper", "Passage_Patent").
  - ``candidate_type``  document/candidate TYPE prefix.

Format (applied only when ``prompt`` is non-empty):

    query = "Instruct: {prompt}\\n" + ("{query_type}: " if query_type else "Query: ") + text
    doc   =                          ("{candidate_type}: " if candidate_type else "")  + text
"""
from __future__ import annotations


def query_prefix(prompt: str | None, qtype: str | None) -> str:
    """Fixed string prepended to query text (empty when unprompted).

    ``query_prefix(...) + text == format_query(prompt, qtype, text)`` — this is
    what lets the training path express the same formatting as a plain ST
    per-column prompt (ST does ``prompt + text``)."""
    if not prompt:
        return ""
    return f"Instruct: {prompt}\n" + (f"{qtype}: " if qtype else "Query: ")


# candidate_type sentinel: documents get the same instruction prefix as the query ("Instruct: {prompt}\nQuery: "),
# i.e. symmetric prompting. Used by the prompt-format runs (configs/recipe_mt_p85k5_fmt_*.yaml).
SAME_AS_QUERY = "@query"

# Model-specific document prompt (ModelConfig.doc_prompt, set once by scripts/train.py), prepended to EVERY document text before any
# task prefix, prompted or not -- e.g. Octen-Embedding's single-space document prompt. "" (default) leaves all formats unchanged.
DOC_EXTRA = ""


def doc_prefix(prompt: str | None, dtype: str | None) -> str:
    """Fixed string prepended to document text (empty when unprompted or when the
    task defines no candidate TYPE). ``dtype == SAME_AS_QUERY`` gives documents the
    query's instruction prefix (with the generic "Query: " label)."""
    if not prompt or not dtype:
        return DOC_EXTRA
    if dtype == SAME_AS_QUERY:
        return DOC_EXTRA + query_prefix(prompt, None)
    return DOC_EXTRA + f"{dtype}: "


def format_query(prompt: str | None, qtype: str | None, text: str) -> str:
    if not prompt:
        return text
    return query_prefix(prompt, qtype) + text


def format_doc(prompt: str | None, dtype: str | None, text: str) -> str:
    if not prompt:
        return DOC_EXTRA + text
    return doc_prefix(prompt, dtype) + text
