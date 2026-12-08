"""TREC BioGen 2024: citation attribution of LLM answer sentences to PubMed.

Upstream:

- NIST ``biogen_collection_v3.json``, pinned by SHA-256 and size. It holds every
  assessed answer sentence and its cited PMIDs. Queries are answer sentences,
  ``trec_biogen:sentence:{topic}:{run_id}:{answer_sentence_id}``, with
  citation-only bracket spans (``[12345]``, ``[PMID: 1, 2]``) removed and
  spacing normalized.
- PubMed titles and abstracts, fetched LIVE through NCBI EFetch. Documents are
  ``trec_biogen:pubmed:{pmid}`` and render as ``Title: ...\\n\\nAbstract: ...``
  (``Title: ...`` or ``Abstract: ...`` alone when the other part is empty).
  Labeled abstract parts render as ``LABEL: text`` and parts join with a space.

PubMed has no snapshot API, and the published text was fetched on 2026-05-14,
so this adapter sets ``live_upstream``: a PubMed record revised since then
(title or abstract corrections, added structured labels, retractions) no longer
matches its hash. Such documents show as drift; ``pull --allow-partial`` drops
them and the rows that reference them. PMIDs come from the manifest's document
ids and are fetched in the deterministic batches of
``specter3.datasets.adapters.pubmed`` (set ``NCBI_API_KEY`` to use a key).

NIST TREC data is distributed for research use; PubMed records fall under the
NLM terms and conditions.
"""

from __future__ import annotations

import json
import re
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any, Mapping

from specter3.datasets.adapters import Adapter, UpstreamFile, UpstreamReferenceError, register
from specter3.datasets.adapters.pubmed import efetch_batches
from specter3.datasets.manifest import ArtifactManifest

NIST_DATA = "https://trec.nist.gov/data/biogen"
NIST_LICENSE = "NIST TREC data, research use"
QUERY_PREFIX = "trec_biogen:sentence:"
DOCUMENT_PREFIX = "trec_biogen:pubmed:"

COLLECTION = UpstreamFile(
    key="biogen_collection_v3",
    filename="nist/biogen_collection_v3.json",
    sha256="78449ef270e60abe0c268fa446ade23737164bba44c37308e216529fa63d066d",
    size=11128359,
    url=f"{NIST_DATA}/biogen_collection_v3.json",
    description="TREC BioGen 2024 assessed answer sentences and citations",
    license=NIST_LICENSE,
)

CITATION_TOKEN = r"['\"]?(?:PMID\s*:?\s*)?\d+['\"]?"
CITATION_BODY = re.compile(
    rf"^\s*{CITATION_TOKEN}(?:\s*(?:,|;|\band\b)\s*{CITATION_TOKEN})*\s*$", re.IGNORECASE
)
BRACKET = re.compile(r"\[([^\[\]]*)\]")
WHITESPACE = re.compile(r"\s+")
SPACE_BEFORE_PUNCTUATION = re.compile(r"\s+([,.;:!?])")
PUNCTUATION_ONLY = re.compile(r"^[,.;:!?]+$")


def clean_sentence(value: Any) -> str:
    """Remove citation-only bracket spans and normalize the spacing around them."""

    def replace(match: re.Match[str]) -> str:
        return "" if CITATION_BODY.fullmatch(match.group(1)) else match.group(0)

    cleaned = BRACKET.sub(replace, str(value or ""))
    cleaned = SPACE_BEFORE_PUNCTUATION.sub(r"\1", WHITESPACE.sub(" ", cleaned).strip())
    return "" if PUNCTUATION_ONLY.fullmatch(cleaned) else cleaned


def sentence_texts(collection: list[dict[str, Any]]) -> dict[str, str]:
    """Cleaned answer sentence text by query id."""
    texts = {}
    for question in collection:
        topic = str(question["question_id"])
        for run_id, answer in question["machine_generated_answers"].items():
            for sentence in answer.get("answer_sentences") or []:
                query_id = f"{QUERY_PREFIX}{topic}:{run_id}:{sentence['answer_sentence_id']}"
                texts[query_id] = clean_sentence(sentence.get("answer_sentence"))
    return texts


def _element_text(element: ET.Element | None) -> str:
    if element is None:
        return ""
    return " ".join(part.strip() for part in element.itertext() if part and part.strip())


def parse_article(article: ET.Element) -> tuple[str, str, str]:
    """PMID, title and abstract of one ``PubmedArticle``."""
    citation = article.find("MedlineCitation")
    if citation is None or citation.find("Article") is None:
        raise UpstreamReferenceError("PubmedArticle without MedlineCitation/Article")
    pmid = (citation.findtext("PMID") or "").strip()
    record = citation.find("Article")
    parts = []
    for part in record.findall("Abstract/AbstractText"):
        text = _element_text(part)
        if text:
            label = part.attrib.get("Label")
            parts.append(f"{label}: {text}" if label else text)
    return pmid, _element_text(record.find("ArticleTitle")), " ".join(parts)


def paper_text(title: str, abstract: str) -> str:
    title, abstract = title.strip(), abstract.strip()
    if title and abstract:
        return f"Title: {title}\n\nAbstract: {abstract}"
    if title:
        return f"Title: {title}"
    return f"Abstract: {abstract}" if abstract else ""


def parse_efetch(path: Path) -> dict[str, str]:
    """Rendered paper text by PMID for one EFetch XML response."""
    papers = {}
    for article in ET.parse(path).getroot().findall("PubmedArticle"):
        pmid, title, abstract = parse_article(article)
        papers[pmid] = paper_text(title, abstract)
    return papers


def document_pmid(doc_id: str) -> str:
    if not doc_id.startswith(DOCUMENT_PREFIX):
        raise UpstreamReferenceError(f"unexpected TREC BioGen document id {doc_id!r}")
    return doc_id.removeprefix(DOCUMENT_PREFIX)


def manifest_pmids(document_rows: list[dict[str, Any]]) -> list[str]:
    return sorted({document_pmid(row["doc_id"]) for row in document_rows}, key=int)


class TrecBioGenResolver:
    def __init__(self, sentences: Mapping[str, str], papers: Mapping[str, str]):
        self.sentences = sentences
        self.papers = papers

    def query_text(self, column: str, row: Mapping[str, Any]) -> str | None:
        if column != "query_text":
            return None
        return self.sentences.get(row["query_id"])

    def document_text(self, column: str, row: Mapping[str, Any]) -> str | None:
        if column != "text":
            return None
        return self.papers.get(document_pmid(row["doc_id"]))


class TrecBioGenAdapter(Adapter):
    name = "trec_biogen"
    datasets = ("trec_biogen_paper_relevance",)
    upstream_files = (COLLECTION,)
    live_upstream = True

    def extra_files(
        self, manifest: ArtifactManifest, query_rows, document_rows
    ) -> list[UpstreamFile]:
        return efetch_batches(manifest_pmids(document_rows))

    def open(self, files: Mapping[str, Path], manifest: ArtifactManifest) -> TrecBioGenResolver:
        collection = json.loads(files[COLLECTION.key].read_text(encoding="utf-8"))
        papers: dict[str, str] = {}
        for key in sorted(files):
            if key.startswith("efetch/"):
                papers.update(parse_efetch(files[key]))
        return TrecBioGenResolver(sentence_texts(collection), papers)


register(TrecBioGenAdapter())
