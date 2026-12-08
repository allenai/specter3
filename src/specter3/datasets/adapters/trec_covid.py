"""TREC-COVID: COVID-19 topic-to-paper relevance (Voorhees et al., via BEIR).

Upstream: BEIR ``trec-covid.zip``
(``https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/trec-covid.zip``,
Last-Modified 2021-04-20), pinned by SHA-256 and size. ``trec-covid/corpus.jsonl``
and ``trec-covid/queries.jsonl`` are streamed from the zip.

Query ids are BEIR topic ids (``"27"``) and document ids are CORD-19 ``cord_uid``
values (the BEIR corpus ``_id``), so there is no reference column:

- Query text joins the stripped topic ``metadata.query``, question ``text`` and
  ``metadata.narrative`` as ``{query} [SEP] {question} [SEP] {narrative}``.
- Documents render as ``Title: {title}\\n\\nAbstract: {text}`` with both fields
  stripped, keeping both labels when a field is empty. The whole text is then
  stripped and passed through the formatted-dataset paper check: text that
  lacks ``\\n\\nAbstract: `` (an empty abstract) is split at its first blank
  line and re-rendered as a paper, so ``Title: T`` with no abstract becomes
  ``Title: Title: T\\n\\nAbstract: Abstract:``. ``section_title`` is empty.

TREC-COVID topics and relevance judgments are NIST's; CORD-19 documents remain
under the terms of their sources.
"""

from __future__ import annotations

import io
import json
import zipfile
from collections.abc import Iterator, Mapping
from pathlib import Path
from typing import Any

from specter3.datasets.adapters import Adapter, UpstreamFile, register
from specter3.datasets.download import wayback
from specter3.datasets.manifest import ArtifactManifest

LICENSE = "TREC-COVID: NIST; CORD-19 documents under their sources' terms"
ARCHIVE_ROOT = "trec-covid"
QUERY_SEPARATOR = " [SEP] "

BEIR_URL = "https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/trec-covid.zip"
SHA256 = "120f42a7864d2214234537733c0d2c6684e42fdfafff2c5eacf98afca6656aa0"
UPSTREAM = UpstreamFile(
    key="beir_trec_covid",
    filename="beir-2021-04-20/trec-covid.zip",
    sha256=SHA256,
    size=73876720,
    url=BEIR_URL,
    description="BEIR TREC-COVID zip (CORD-19 corpus, topics, qrels)",
    license=LICENSE,
    mirrors=(wayback(BEIR_URL, "20250504011326"),),
)


def _stripped(value: Any) -> str:
    return str(value or "").strip()


def query_text(record: Mapping[str, Any]) -> str:
    metadata = record.get("metadata") or {}
    return QUERY_SEPARATOR.join(
        _stripped(value)
        for value in (metadata.get("query"), record.get("text"), metadata.get("narrative"))
    ).strip()


def _paper_text(title: str, abstract: str) -> str:
    title, abstract = title.strip(), abstract.strip()
    if title and abstract:
        return f"Title: {title}\n\nAbstract: {abstract}"
    if title:
        return f"Title: {title}"
    return f"Abstract: {abstract}" if abstract else ""


def document_text(title: Any, abstract: Any) -> str:
    text = f"Title: {_stripped(title)}\n\nAbstract: {_stripped(abstract)}".strip()
    if text.startswith("Title: ") and "\n\nAbstract: " in text:
        return text
    head, separator, tail = text.partition("\n\n")
    if not separator or not head.strip() or not tail.strip():
        return text
    return _paper_text(head, tail)


def _jsonl(archive: zipfile.ZipFile, name: str) -> Iterator[dict[str, Any]]:
    with archive.open(f"{ARCHIVE_ROOT}/{name}") as member:
        for line in io.TextIOWrapper(member, encoding="utf-8"):
            if line.strip():
                yield json.loads(line)


def load(path: Path) -> tuple[dict[str, str], dict[str, str]]:
    """Rendered documents and query text, both by BEIR ``_id``."""
    with zipfile.ZipFile(path) as archive:
        corpus = {
            str(record["_id"]): document_text(record.get("title"), record.get("text"))
            for record in _jsonl(archive, "corpus.jsonl")
        }
        queries = {
            str(record["_id"]): query_text(record) for record in _jsonl(archive, "queries.jsonl")
        }
    return corpus, queries


class TrecCovidResolver:
    def __init__(self, corpus: Mapping[str, str], queries: Mapping[str, str]):
        self.corpus = corpus
        self.queries = queries

    def query_text(self, column: str, row: Mapping[str, Any]) -> str | None:
        return self.queries.get(row.get("query_id")) if column == "query_text" else None

    def document_text(self, column: str, row: Mapping[str, Any]) -> str | None:
        text = self.corpus.get(row.get("doc_id"))
        if text is None:
            return None
        if column == "section_title":
            return ""
        return text if column == "text" else None


class TrecCovidAdapter(Adapter):
    name = "trec_covid"
    datasets = ("trec_covid",)
    upstream_files = (UPSTREAM,)

    def open(self, files: Mapping[str, Path], manifest: ArtifactManifest) -> TrecCovidResolver:
        return TrecCovidResolver(*load(files[UPSTREAM.key]))


register(TrecCovidAdapter())
