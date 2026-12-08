"""Ids-only test haystacks: export a haystack artifact, rebuild it, verify it."""

from __future__ import annotations

import json
from pathlib import Path

import pyarrow.parquet as pq
import pytest

from specter3.datasets.export import ExportError, export_haystack_artifact
from specter3.datasets.formatted import (
    read_document_store,
    read_query_records,
    write_document_store,
    write_query_records,
)
from specter3.datasets.manifest import ArtifactManifest
from specter3.datasets.reconstruct import (
    PARITY_EXACT,
    PARITY_FAILED,
    PARITY_PARTIAL,
    load_artifact,
    load_side,
    reconstruct,
    verify,
)

QUERY_TEXT = {"q1": "Does vitamin D reduce fractures?"}
DOC_TEXT = {
    "d1": "Title: Vitamin D trial\n\nAbstract: Fewer fractures.",
    "d2": "Title: Unrelated\n\nAbstract: Nothing here.",
    "d3": "Title: Sleep study\n\nAbstract: Caffeine delays sleep.",
    "a1": "Title: Anchor paper\n\nAbstract: Its text is query q2.",
}
QUERY_POLICIES = {"query_id": "copy", "query_text": "sha256", "anchor_doc_id": "copy", "split": "copy"}
DOCUMENT_POLICIES = {"doc_id": "copy", "dataset_setting": "copy", "text": "sha256"}


class Resolver:
    """Rebuilds q1 by id; q2 only through its anchor document a1."""

    def __init__(self, documents=DOC_TEXT):
        self.documents = documents

    def query_text(self, column, row):
        return QUERY_TEXT.get(row.get("query_id")) if column == "query_text" else None

    def document_text(self, column, row):
        return self.documents.get(row.get("doc_id")) if column == "text" else None


def write_haystack(root: Path) -> Path:
    haystack = root / "test_haystack"
    write_query_records(
        haystack,
        [
            {"query_id": "q1", "query_text": QUERY_TEXT["q1"], "anchor_doc_id": None, "split": "test"},
            {"query_id": "q2", "query_text": DOC_TEXT["a1"], "anchor_doc_id": "a1", "split": "test"},
        ],
        list(QUERY_POLICIES),
        "queries",
    )
    write_query_records(
        haystack,
        [
            {"query_id": "q1", "doc_id": "d1", "label": 1, "skip": False, "split": "test"},
            {"query_id": "q2", "doc_id": "d3", "label": 1, "skip": False, "split": "test"},
            {"query_id": "q2", "doc_id": "d2", "label": 0, "skip": True, "split": "test"},
        ],
        ["query_id", "doc_id", "label", "skip", "split"],
        "qrels",
    )
    write_query_records(
        haystack,
        [{"doc_id": d, "split": "test"} for d in ("d1", "d2", "d3")],
        ["doc_id", "split"],
        "corpus",
    )
    write_query_records(
        haystack, [{"doc_id": "d2b", "canonical_doc_id": "d2", "split": "test"}],
        ["doc_id", "canonical_doc_id", "split"], "doc_aliases",
    )
    write_document_store(
        haystack,
        [{"doc_id": d, "dataset_setting": "toy", "text": DOC_TEXT[d]} for d in ("d1", "d2", "d3")],
        list(DOCUMENT_POLICIES),
    )
    # The test split's store holds the anchor.
    write_document_store(
        root / "test",
        [{"doc_id": "a1", "dataset_setting": "toy", "text": DOC_TEXT["a1"]}],
        list(DOCUMENT_POLICIES),
    )
    return haystack


@pytest.fixture
def artifact(tmp_path):
    (tmp_path / "test").mkdir()
    haystack = write_haystack(tmp_path)
    out = tmp_path / "artifact"
    export_haystack_artifact(
        haystack, out, dataset="toy", variant="test_haystack", adapter="toy",
        collection_version="", source_version="v-test", query_policies=QUERY_POLICIES,
        document_policies=DOCUMENT_POLICIES, anchors_root=tmp_path / "test",
    )
    return out


def test_haystack_artifact_ships_ids_and_hashes_only(artifact):
    manifest = ArtifactManifest.read(artifact / "artifact.json")
    assert manifest.haystack and manifest.anchors is not None
    assert set(manifest.tables) == {"qrels", "corpus", "doc_aliases"}
    files = {p.name for p in artifact.iterdir()}
    assert files == {"artifact.json", "queries.parquet", "documents.parquet", "anchors.parquet",
                     "qrels.parquet", "corpus.parquet", "doc_aliases.parquet"}
    for name in ("queries.parquet", "documents.parquet", "anchors.parquet"):
        columns = pq.read_table(artifact / name).column_names
        assert "text" not in columns and "query_text" not in columns
    raw = (artifact / "artifact.json").read_text()
    assert all(text not in raw for text in (*QUERY_TEXT.values(), *DOC_TEXT.values()))
    assert json.loads(raw)["layout"] == "haystack"


def test_rebuild_and_verify_exact(artifact, tmp_path):
    manifest, queries, documents = load_artifact(artifact)
    out = tmp_path / "rebuilt"
    result = reconstruct(manifest, queries, documents, Resolver(), out, side=load_side(artifact, manifest))
    assert result.parity == PARITY_EXACT and result.contract["passed"]
    rebuilt = {r["query_id"]: r for r in read_query_records(out, "queries").to_pylist()}
    assert rebuilt["q2"]["query_text"] == DOC_TEXT["a1"] and rebuilt["q2"]["split"] == "test"
    assert sorted(read_document_store(out).column("doc_id").to_pylist()) == ["d1", "d2", "d3"]
    assert len(read_query_records(out, "qrels")) == 3
    check = verify(out, manifest, queries, documents)
    assert check["parity"], check


def test_changed_upstream_fails_or_drops_with_partial(artifact, tmp_path):
    manifest, queries, documents = load_artifact(artifact)
    side = load_side(artifact, manifest)
    changed = Resolver({**DOC_TEXT, "d3": "something else"})
    failed = reconstruct(manifest, queries, documents, changed, tmp_path / "a", side=side)
    assert failed.parity == PARITY_FAILED
    partial = reconstruct(manifest, queries, documents, changed, tmp_path / "b", side=side, allow_partial=True)
    assert partial.parity == PARITY_PARTIAL and partial.contract["passed"]
    qrels = read_query_records(tmp_path / "b", "qrels").to_pylist()
    assert {r["doc_id"] for r in qrels} == {"d1", "d2"}
    assert not verify(tmp_path / "b", manifest)["parity"]
    check = verify(tmp_path / "b", manifest, queries, documents, side)
    assert not check["parity"] and check["subset"], check
    assert not verify(tmp_path / "b", manifest, queries, documents)["subset"]
    # A full rebuild with a qrels row the release does not have is not a subset.
    qrels.append({**qrels[0], "doc_id": "d3"})
    write_query_records(tmp_path / "b", qrels, list(qrels[0]), "qrels")
    assert not verify(tmp_path / "b", manifest, queries, documents, side)["subset"]


def test_query_text_must_equal_its_anchor(tmp_path):
    (tmp_path / "test").mkdir()
    haystack = write_haystack(tmp_path)
    write_document_store(
        tmp_path / "test", [{"doc_id": "a1", "dataset_setting": "toy", "text": "other"}],
        list(DOCUMENT_POLICIES),
    )
    with pytest.raises(ExportError, match="differ from their anchor"):
        export_haystack_artifact(
            haystack, tmp_path / "artifact", dataset="toy", variant="test_haystack", adapter="toy",
            collection_version="", source_version="v-test", query_policies=QUERY_POLICIES,
            document_policies=DOCUMENT_POLICIES, anchors_root=tmp_path / "test",
        )
