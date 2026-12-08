"""Mesh (v8b, v8j): papers sharing Medical Subject Headings, as a DERIVED release.

The internal Mesh artifacts were built from the PubMed 2026 baseline (MeSH
labels) plus Semantic Scholar title/abstract text for about 88% of documents.
That S2 text cannot be recreated from public sources, so the public release
derives every document's text from PubMed instead: ``Title: {TI}\\n\\nAbstract:
{AB}`` from the current MEDLINE record (NCBI EFetch). The manifest's text
hashes are of that PubMed text. Splits, labels and candidate order are
identical to the internal artifact; document text is not.

Internal ids embed MeSH heading names, e.g. ``mesh_pos[D007333:Insulin
Resistance]``. The release ships only the descriptor id (``mesh_pos[D007333]``)
in every copied column, so rebuilt ids differ from the internal ones by that
rewrite (``public_id``).

Each document's ``upstream_ref`` column holds its PMID. PubMed records can be
revised after publication, so drift is routine (``live_upstream``): a clean
pull of v1.0 one day after it was built found 9 revised records. ``pull``
therefore writes Mesh splits partially by default (``partial_by_default``),
dropping the changed documents and the rows that reference them; ``--exact``
fails instead.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Mapping

from specter3.datasets.adapters import Adapter, UpstreamFile, UpstreamReferenceError, register
from specter3.datasets.adapters.pubmed import efetch_batches, parse_medline, render_medline
from specter3.datasets.adapters.text import REFERENCE_COLUMN
from specter3.datasets.manifest import ArtifactManifest

# Publish-time only: S2 corpus id -> PMID map built from the internal
# SciRepEvalV2 parquets (pipelines/public_release/mesh_pmid_map.py).
PMID_MAP = UpstreamFile(
    key="mesh_pmid_map",
    filename="mesh_pmid_map.json",
    sha256=None,
    user_supplied=True,
    description="internal corpus id -> PMID map (publishers only)",
)
RELEASE_NOTE = (
    "Derived release: document text is rendered from current PubMed MEDLINE records (NCBI EFetch), not the "
    "Semantic Scholar text of the internal artifact. Ids carry MeSH descriptor ids without heading names: "
    "internal '[D007333:<heading>]' becomes '[D007333]'. Splits, labels and candidate order are unchanged."
)
# A MeSH descriptor id plus heading name inside an internal id or source value.
NAMED_DESCRIPTOR = re.compile(r"\[(D\d+):[^\[\]\"]*\]")


def strip_descriptor_names(value: str) -> str:
    return NAMED_DESCRIPTOR.sub(r"[\1]", value)


PREFIX = "medline"


def medline_batches(pmids) -> list[UpstreamFile]:
    return efetch_batches(pmids, rettype="medline", prefix=PREFIX)


def document_pmid(document: Mapping[str, Any], corpus_to_pmid: Mapping[str, str]) -> str:
    original = document["original_document_id"]
    if document["document_kind"] == "anchor":
        return original
    if original.startswith("pmid_"):
        return original.removeprefix("pmid_")
    if original not in corpus_to_pmid:
        raise UpstreamReferenceError(f"{document['doc_id']}: corpus id {original} has no PMID")
    return corpus_to_pmid[original]


def _pmids(document_rows) -> list[str]:
    return sorted({row[REFERENCE_COLUMN] for row in document_rows}, key=int)


class MeshResolver:
    def __init__(self, medline_files: list[Path]):
        self.records: dict[str, Any] = {}
        for path in medline_files:
            self.records.update(parse_medline(path))

    def query_text(self, column: str, row: Mapping[str, Any]) -> str | None:
        return None

    def document_text(self, column: str, row: Mapping[str, Any]) -> str | None:
        if column == "section_title":
            return ""
        if column != "text":
            return None
        record = self.records.get(row[REFERENCE_COLUMN])
        return render_medline(record) if record else None


class MeshAdapter(Adapter):
    name = "mesh"
    datasets = ("filtering_queue_mesh_v8b_v2", "filtering_queue_mesh_v8j_v2")
    upstream_files = ()
    live_upstream = True
    partial_by_default = True
    derived_text = True
    release_notes = (RELEASE_NOTE,)

    def extra_files(
        self, manifest: ArtifactManifest, query_rows, document_rows
    ) -> list[UpstreamFile]:
        return medline_batches(_pmids(document_rows))

    def public_id(self, value: str) -> str:
        return strip_descriptor_names(value)

    def open(self, files: Mapping[str, Path], manifest: ArtifactManifest) -> MeshResolver:
        return MeshResolver(
            [path for key, path in sorted(files.items()) if key.startswith(f"{PREFIX}/")]
        )

    def references(self, fetch, dataset, query_rows, document_rows):
        corpus_to_pmid = json.loads(fetch([PMID_MAP])[PMID_MAP.key].read_text())
        return {
            "documents": {
                REFERENCE_COLUMN: {
                    row["doc_id"]: document_pmid(row, corpus_to_pmid) for row in document_rows
                }
            }
        }

    def derived_texts(self, fetch, dataset, query_rows, document_rows, references):
        pmid_by_doc = references["documents"][REFERENCE_COLUMN]
        resolver = MeshResolver(list(fetch(medline_batches(pmid_by_doc.values())).values()))
        texts = {
            doc_id: resolver.document_text("text", {REFERENCE_COLUMN: pmid})
            for doc_id, pmid in pmid_by_doc.items()
        }
        missing = sorted(
            {pmid_by_doc[doc_id] for doc_id, text in texts.items() if text is None}, key=int
        )
        # A few PMIDs may have been deleted from PubMed; many more means a bad fetch.
        if len(missing) > max(10, len(pmid_by_doc) // 1000):
            raise UpstreamReferenceError(
                f"{len(missing)} PMIDs missing from EFetch, e.g. {missing[:5]}"
            )
        return {"documents": {"text": texts}}


register(MeshAdapter())
