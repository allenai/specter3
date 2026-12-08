"""SciDocs: title-to-paper relatedness (Cohan et al., via BEIR).

Upstream: BEIR ``scidocs.zip``
(``https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/scidocs.zip``,
Last-Modified 2021-03-01), pinned by SHA-256 and size. ``scidocs/corpus.jsonl``
and ``scidocs/queries.jsonl`` are streamed from the zip; only ``title`` and
``text`` are kept.

Query and document ids are BEIR ``_id`` values, so there is no reference
column:

- Query text is the stripped BEIR query ``text`` (a paper title).
- A document with a title and an abstract renders as
  ``Title: {title}\\n\\nAbstract: {text}``. A title-only document is the bare
  title. When the abstract already starts with the title (compared case- and
  whitespace-insensitively, also after a ``title: `` or ``descriptor: ``
  prefix), the document is the bare abstract. Every field is stripped.
"""

from __future__ import annotations

import io
import json
import zipfile
from pathlib import Path
from typing import Any, Iterator, Mapping

from specter3.datasets.adapters import Adapter, UpstreamFile, register
from specter3.datasets.download import wayback
from specter3.datasets.manifest import ArtifactManifest

LICENSE = "CC BY-SA (SciDocs, redistributed by BEIR)"
ARCHIVE_ROOT = "scidocs"
TITLE_PREFIXES = ("", "title: ", "descriptor: ")

BEIR_URL = "https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/scidocs.zip"
UPSTREAM = UpstreamFile(
    key="beir_scidocs",
    filename="beir-2021-03-01/scidocs.zip",
    sha256="96640201687767c9b1fcc5af7a80b90fb325b37fa25329c2586c25edcfa17ef1",
    size=142471588,
    url=BEIR_URL,
    description="BEIR SciDocs zip (corpus, queries, qrels)",
    license=LICENSE,
    mirrors=(wayback(BEIR_URL, "20250504011423"),),
)


def _folded(text: str) -> str:
    return " ".join(text.casefold().split())


def starts_with_title(text: str, title: str) -> bool:
    folded_text, folded_title = _folded(text), _folded(title)
    if not folded_text or not folded_title:
        return False
    return any(folded_text.startswith(prefix + folded_title) for prefix in TITLE_PREFIXES)


def document_text(title: Any, abstract: Any) -> str:
    title, abstract = (title or "").strip(), (abstract or "").strip()
    if title and abstract:
        return (
            abstract
            if starts_with_title(abstract, title)
            else f"Title: {title}\n\nAbstract: {abstract}"
        )
    return title or abstract


def _jsonl(archive: zipfile.ZipFile, name: str) -> Iterator[dict[str, Any]]:
    with archive.open(f"{ARCHIVE_ROOT}/{name}") as member:
        for line in io.TextIOWrapper(member, encoding="utf-8"):
            if line.strip():
                yield json.loads(line)


def load(path: Path) -> tuple[dict[str, tuple[str, str]], dict[str, str]]:
    """Corpus ``(title, text)`` and query text, both by BEIR ``_id``."""
    with zipfile.ZipFile(path) as archive:
        corpus = {
            record["_id"]: (record.get("title") or "", record.get("text") or "")
            for record in _jsonl(archive, "corpus.jsonl")
        }
        queries = {
            record["_id"]: record.get("text") or "" for record in _jsonl(archive, "queries.jsonl")
        }
    return corpus, queries


class SciDocsResolver:
    def __init__(self, corpus: Mapping[str, tuple[str, str]], queries: Mapping[str, str]):
        self.corpus = corpus
        self.queries = queries

    def query_text(self, column: str, row: Mapping[str, Any]) -> str | None:
        if column != "query_text" or row.get("query_id") not in self.queries:
            return None
        return self.queries[row["query_id"]].strip()

    def document_text(self, column: str, row: Mapping[str, Any]) -> str | None:
        record = self.corpus.get(row.get("doc_id"))
        if record is None:
            return None
        if column == "section_title":
            return ""
        return document_text(*record) if column == "text" else None


class SciDocsAdapter(Adapter):
    name = "scidocs"
    datasets = ("scidocs_title_abstract_relatedness",)
    upstream_files = (UPSTREAM,)

    def open(self, files: Mapping[str, Path], manifest: ArtifactManifest) -> SciDocsResolver:
        return SciDocsResolver(*load(files[UPSTREAM.key]))


register(SciDocsAdapter())
