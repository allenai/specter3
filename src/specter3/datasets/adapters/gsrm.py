"""GSRM: gold-standard reviewer-paper matching (Stelmakh et al.).

Upstream: https://github.com/niharshah/goldstandard-reviewer-paper-match,
pinned at one commit. Its ``data/`` folder holds expertise ratings, participant
paper lists and Semantic Scholar paper title/abstract JSON. Only the paper
files named by the manifest are downloaded (``raw.githubusercontent.com`` at the
pinned commit); the manifest's text hashes verify their content.

Documents are papers (``Title: ...\\n\\nAbstract: ...``) or reviewer profiles:
the participant's papers, stable-sorted by year descending, the first 20,
joined with ``\\n\\n---\\n\\n``. The manifest's ``upstream_ref`` column lists the
paper ids behind every document, so pulls never re-derive profiles.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Mapping

from specter3.datasets.adapters import Adapter, UpstreamReferenceError, UpstreamFile, register
from specter3.datasets.adapters.text import REFERENCE_COLUMN, paper_text, profile_text
from specter3.datasets.manifest import ArtifactManifest

REPOSITORY = "niharshah/goldstandard-reviewer-paper-match"
COMMIT = "00296730e3ebe058c7b4cc567cd52208ca80735c"
RAW_DATA = f"https://raw.githubusercontent.com/{REPOSITORY}/{COMMIT}/data"
LICENSE = (
    "Ratings CC BY 4.0; participant and paper files under Semantic Scholar terms (LICENSE-DATA.md)"
)
PROFILE_SIZE = 20
ANCHOR_ID = re.compile(r"^gsrm_(?P<participant>.+)_pair\d+$")


def paper_file(paper_id: str) -> UpstreamFile:
    path = f"papers/{paper_id}.json"
    return UpstreamFile(
        key=path,
        filename=f"{COMMIT}/{path}",
        sha256=None,
        url=f"{RAW_DATA}/{path}",
        license=LICENSE,
    )


def participant_file(participant_id: str) -> UpstreamFile:
    path = f"participants/{participant_id}.json"
    return UpstreamFile(
        key=path,
        filename=f"{COMMIT}/{path}",
        sha256=None,
        url=f"{RAW_DATA}/{path}",
        license=LICENSE,
    )


def candidate_paper_id(document: Mapping[str, Any]) -> str:
    source = document.get("source") or ""
    if "source_candidate=" in source:
        return source.split("source_candidate=", 1)[1].split("|", 1)[0]
    return document["original_document_id"]


def anchor_participant_id(document: Mapping[str, Any]) -> str:
    match = ANCHOR_ID.match(document["original_document_id"])
    if not match:
        raise UpstreamReferenceError(
            f"unexpected GSRM anchor id {document['original_document_id']!r}"
        )
    return match.group("participant")


def profile_papers(
    participant: Mapping[str, Any], papers: Mapping[str, Mapping[str, Any]]
) -> list[str]:
    """Participant paper ids in file order, stable-sorted by year descending, first 20."""
    ids = [entry["paperId"] for entry in participant["papers"] if entry["paperId"] in papers]
    ids.sort(key=lambda paper_id: -(papers[paper_id].get("year") or 0))
    return ids[:PROFILE_SIZE]


def _load(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _reference_paper_ids(document_rows) -> list[str]:
    ids: set[str] = set()
    for row in document_rows:
        ids.update(json.loads(row[REFERENCE_COLUMN])["papers"])
    return sorted(ids)


class GsrmResolver:
    def __init__(self, files: Mapping[str, Path]):
        self.files = files
        self.papers: dict[str, dict[str, Any]] = {}

    def paper(self, paper_id: str) -> dict[str, Any] | None:
        if paper_id not in self.papers:
            path = self.files.get(f"papers/{paper_id}.json")
            if path is None:
                return None
            self.papers[paper_id] = _load(path)
        return self.papers[paper_id]

    def query_text(self, column: str, row: Mapping[str, Any]) -> str | None:
        return None

    def document_text(self, column: str, row: Mapping[str, Any]) -> str | None:
        if column == "section_title":
            return ""
        if column != "text":
            return None
        reference = json.loads(row[REFERENCE_COLUMN])
        papers = [self.paper(paper_id) for paper_id in reference["papers"]]
        if any(paper is None for paper in papers):
            return None
        if reference["kind"] == "profile":
            return profile_text(papers)
        return paper_text(papers[0].get("title"), papers[0].get("abstract"))


class GsrmAdapter(Adapter):
    name = "gsrm"
    datasets = ("filtering_queue_gsrm_v1",)
    upstream_files = ()

    def extra_files(
        self, manifest: ArtifactManifest, query_rows, document_rows
    ) -> list[UpstreamFile]:
        return [paper_file(paper_id) for paper_id in _reference_paper_ids(document_rows)]

    def open(self, files: Mapping[str, Path], manifest: ArtifactManifest) -> GsrmResolver:
        return GsrmResolver(files)

    def references(self, fetch, dataset, query_rows, document_rows):
        participants = sorted(
            {
                anchor_participant_id(row)
                for row in document_rows
                if row["document_kind"] == "anchor"
            }
        )
        participant_paths = fetch([participant_file(participant) for participant in participants])
        participant_records = {
            participant: _load(participant_paths[participant_file(participant).key])
            for participant in participants
        }
        paper_ids = {
            candidate_paper_id(row) for row in document_rows if row["document_kind"] != "anchor"
        }
        for record in participant_records.values():
            paper_ids.update(entry["paperId"] for entry in record["papers"])
        paper_paths = fetch([paper_file(paper_id) for paper_id in sorted(paper_ids)])
        papers = {paper_id: _load(paper_paths[paper_file(paper_id).key]) for paper_id in paper_ids}

        references: dict[str, str] = {}
        for row in document_rows:
            if row["document_kind"] == "anchor":
                ids = profile_papers(participant_records[anchor_participant_id(row)], papers)
                text = profile_text(papers[paper_id] for paper_id in ids)
                reference = {"kind": "profile", "papers": ids}
            else:
                paper_id = candidate_paper_id(row)
                text = paper_text(papers[paper_id].get("title"), papers[paper_id].get("abstract"))
                reference = {"kind": "paper", "papers": [paper_id]}
            if text != row["text"]:
                raise UpstreamReferenceError(
                    f"{row['doc_id']}: upstream rendering does not match the published text"
                )
            references[row["doc_id"]] = json.dumps(reference, separators=(",", ":"))
        return {"documents": {REFERENCE_COLUMN: references}}


register(GsrmAdapter())
