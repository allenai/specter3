"""LR-Bench: reviewer-paper matching (paper-centric and reviewer-centric).

Upstream: Hugging Face dataset ``Gnociew/LR-bench`` pinned at one revision.
``evaluations_pc.json`` pairs an anchor paper with a positive and a negative
reviewer; ``evaluations_rc.json`` pairs an anchor reviewer with a positive and
a negative paper. Reviewer ``papers`` fields are Python-literal strings.

The manifest's ``upstream_ref`` column gives each document's record index and
role (``anchor``, ``positive`` or ``negative``). Papers render as
``Title: ...\\n\\nAbstract: ...``; reviewers render as all their papers joined
with ``\\n\\n---\\n\\n``.

The upstream dataset declares no license.
"""

from __future__ import annotations

import ast
import json
import re
from pathlib import Path
from typing import Any, Mapping

from specter3.datasets.adapters import (
    Adapter,
    UpstreamReferenceError,
    UpstreamFile,
    match_reference,
    register,
)
from specter3.datasets.adapters.text import REFERENCE_COLUMN, paper_text, profile_text
from specter3.datasets.manifest import ArtifactManifest

REPOSITORY = "Gnociew/LR-bench"
REVISION = "6b950b4a6f309d4e6fd3749744d2ddd9005fa6f8"
LICENSE = "No license declared upstream (research use)"
ROLES = ("anchor", "positive", "negative")
SOURCE_GROUP = re.compile(r"source_group=lrbench_(?:pc|rc)_(?P<record>\d+)\|")

UPSTREAM = {
    "pc": UpstreamFile(
        key="evaluations_pc",
        filename=f"{REVISION}/evaluations_pc.json",
        sha256="07c9bb8bc4e64b35277a632ed84f2604d8d84ade4eee7da89a9e6e86eba9942a",
        size=3865221,
        url=f"https://huggingface.co/datasets/{REPOSITORY}/resolve/{REVISION}/evaluations_pc.json",
        license=LICENSE,
    ),
    "rc": UpstreamFile(
        key="evaluations_rc",
        filename=f"{REVISION}/evaluations_rc.json",
        sha256="39d54eade077be62aa03553172aa30cdcc15fd63a2c5d2cabb95f34959109d54",
        size=12586228,
        url=f"https://huggingface.co/datasets/{REPOSITORY}/resolve/{REVISION}/evaluations_rc.json",
        license=LICENSE,
    ),
}


def task_kind(dataset_setting: str) -> str:
    kind = dataset_setting.rsplit("_", 1)[-1]
    if kind not in UPSTREAM:
        raise UpstreamReferenceError(f"unexpected LR-Bench setting {dataset_setting!r}")
    return kind


def _papers(value: Any) -> list[dict[str, Any]]:
    return ast.literal_eval(value) if isinstance(value, str) else list(value)


def render(records: list[dict[str, Any]], kind: str, record: int, role: str) -> str:
    entry = records[record][role]
    reviewer = (kind == "pc") == (role != "anchor")
    if reviewer:
        return profile_text(_papers(entry["papers"]))
    return paper_text(entry.get("paper_title"), entry.get("abstract"))


def candidate_locators(
    records: list[dict[str, Any]], document: Mapping[str, Any]
) -> list[tuple[int, str]]:
    """Upstream (record, role) pairs that may have produced a document."""
    if document["document_kind"] == "anchor":
        return [(int(document["original_document_id"].rsplit("_", 1)[1]), "anchor")]
    source = document.get("source") or ""
    match = SOURCE_GROUP.search(source)
    if match:
        return [(int(match.group("record")), source.rsplit("_", 1)[1])]
    upstream_id = document["original_document_id"]
    return [
        (index, role)
        for index, record in enumerate(records)
        for role in ("positive", "negative")
        if (record[role].get("author_id") or record[role].get("paper_id")) == upstream_id
    ]


class LrBenchResolver:
    def __init__(self, records: list[dict[str, Any]], kind: str):
        self.records = records
        self.kind = kind

    def query_text(self, column: str, row: Mapping[str, Any]) -> str | None:
        return None

    def document_text(self, column: str, row: Mapping[str, Any]) -> str | None:
        if column == "section_title":
            return ""
        if column != "text":
            return None
        reference = json.loads(row[REFERENCE_COLUMN])
        if reference["record"] >= len(self.records) or reference["role"] not in ROLES:
            return None
        return render(self.records, self.kind, reference["record"], reference["role"])


def _load(path: Path) -> list[dict[str, Any]]:
    return json.loads(path.read_text(encoding="utf-8"))


class LrBenchAdapter(Adapter):
    name = "lrbench"
    datasets = ("filtering_queue_lrbench_pc_v1", "filtering_queue_lrbench_rc_v1")
    upstream_files = tuple(UPSTREAM.values())

    def open(self, files: Mapping[str, Path], manifest: ArtifactManifest) -> LrBenchResolver:
        kind = task_kind(manifest.dataset_setting)
        return LrBenchResolver(_load(files[UPSTREAM[kind].key]), kind)

    def references(self, fetch, dataset, query_rows, document_rows):
        kind = task_kind(document_rows[0]["dataset_setting"])
        records = _load(fetch([UPSTREAM[kind]])[UPSTREAM[kind].key])
        references = {}
        for row in document_rows:
            record, role = match_reference(
                row["text"],
                candidate_locators(records, row),
                lambda locator: render(records, kind, *locator),
            )
            references[row["doc_id"]] = json.dumps(
                {"record": record, "role": role}, separators=(",", ":")
            )
        return {"documents": {REFERENCE_COLUMN: references}}


register(LrBenchAdapter())
