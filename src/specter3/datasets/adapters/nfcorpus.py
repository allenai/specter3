"""NFCorpus: nutrition and medical query-to-paper relevance (Boteva et al., via BEIR).

Upstream: BEIR ``nfcorpus.zip``
(``https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/nfcorpus.zip``,
Last-Modified 2021-01-15), pinned by SHA-256 and size. ``nfcorpus/corpus.jsonl``
and ``nfcorpus/queries.jsonl`` are read from the zip.

The filtering-queue artifact keys queries by ``md5(query_text)[:8]`` over the
BEIR query text, and documents by ``original_document_id``, the BEIR ``MED-*``
corpus id; so there is no reference column:

- Query text is the stripped BEIR query text that hashes to the
  ``query_id``. Several BEIR ids can share one text; different texts never
  collide in the pinned zip, and a colliding key would resolve to nothing.
- Documents render as ``Title: {title}\\n\\nAbstract: {text}`` with both fields
  stripped. ``section_title`` is empty.
"""

from __future__ import annotations

import hashlib
import io
import json
import zipfile
from pathlib import Path
from typing import Any, Iterator, Mapping

from specter3.datasets.adapters import Adapter, UpstreamFile, register
from specter3.datasets.adapters.text import title_abstract
from specter3.datasets.download import software_heritage, wayback
from specter3.datasets.manifest import ArtifactManifest

LICENSE = "NFCorpus terms: academic use, no redistribution license"
ARCHIVE_ROOT = "nfcorpus"
QUERY_KEY_LENGTH = 8

BEIR_URL = "https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/nfcorpus.zip"
SHA256 = "efe5be03f8c5b86a5870102d0599d227c8c6e2484328e68c6522560385671b0b"
UPSTREAM = UpstreamFile(
    key="beir_nfcorpus",
    filename="beir-2021-01-15/nfcorpus.zip",
    sha256=SHA256,
    size=2448432,
    url=BEIR_URL,
    description="BEIR NFCorpus zip (corpus, queries, qrels)",
    license=LICENSE,
    mirrors=(wayback(BEIR_URL, "20250628051701"), software_heritage(SHA256)),
)


def query_key(text: str) -> str:
    return hashlib.md5(text.encode("utf-8")).hexdigest()[:QUERY_KEY_LENGTH]


def _jsonl(archive: zipfile.ZipFile, name: str) -> Iterator[dict[str, Any]]:
    with archive.open(f"{ARCHIVE_ROOT}/{name}") as member:
        for line in io.TextIOWrapper(member, encoding="utf-8"):
            if line.strip():
                yield json.loads(line)


def queries_by_key(texts: list[str]) -> dict[str, str | None]:
    """Query text by ``md5(text)[:8]``; ``None`` where different texts collide."""
    keyed: dict[str, str | None] = {}
    for text in texts:
        key = query_key(text)
        keyed[key] = text if keyed.get(key, text) == text else None
    return keyed


def load(path: Path) -> tuple[dict[str, str], dict[str, str | None]]:
    """Rendered documents by BEIR ``_id`` and query text by ``md5(text)[:8]``."""
    with zipfile.ZipFile(path) as archive:
        corpus = {
            record["_id"]: title_abstract(record.get("title"), record.get("text"))
            for record in _jsonl(archive, "corpus.jsonl")
        }
        queries = queries_by_key(
            [(record.get("text") or "").strip() for record in _jsonl(archive, "queries.jsonl")]
        )
    return corpus, queries


def corpus_id(row: Mapping[str, Any]) -> str:
    return row.get("original_document_id") or (row.get("doc_id") or "").rsplit(":", 1)[-1]


class NfCorpusResolver:
    def __init__(self, corpus: Mapping[str, str], queries: Mapping[str, str | None]):
        self.corpus = corpus
        self.queries = queries

    def query_text(self, column: str, row: Mapping[str, Any]) -> str | None:
        return self.queries.get(row.get("query_id")) if column == "query_text" else None

    def document_text(self, column: str, row: Mapping[str, Any]) -> str | None:
        text = self.corpus.get(corpus_id(row))
        if text is None:
            return None
        if column == "section_title":
            return ""
        return text if column == "text" else None


class NfCorpusAdapter(Adapter):
    name = "nfcorpus"
    datasets = ("filtering_queue_nfcorpus_v1",)
    upstream_files = (UPSTREAM,)

    def open(self, files: Mapping[str, Path], manifest: ArtifactManifest) -> NfCorpusResolver:
        return NfCorpusResolver(*load(files[UPSTREAM.key]))


register(NfCorpusAdapter())
