from __future__ import annotations

import json
import shutil

import pyarrow.parquet as pq
import pytest

from conftest import DOC_TEXT, DOCUMENT_POLICIES, QUERY_POLICIES, QUERY_TEXT, write_source_dataset
from specter3.datasets.export import ExportError, export_artifact
from specter3.datasets.formatted import read_query_records, write_query_records
from specter3.datasets.manifest import ArtifactManifest, ColumnSpec, normalize_text, text_sha256


def test_normalize_text_only_unifies_unicode_and_line_endings():
    assert normalize_text("café\r\nline\rend") == "café\nline\nend"
    assert normalize_text("  keeps  spaces ") == "  keeps  spaces "
    assert text_sha256(None) is None
    assert text_sha256("café") == text_sha256("café")


def test_column_spec_rejects_unknown_policy():
    with pytest.raises(ValueError):
        ColumnSpec("text", "maybe")
    assert ColumnSpec("text", "sha256").manifest_column == "text__sha256"
    assert ColumnSpec("metadata", "drop").manifest_column is None


def test_export_ships_hashes_not_text(toy_release):
    artifact = toy_release["artifact"]
    manifest = ArtifactManifest.read(artifact / "artifact.json")
    assert manifest.query_records.rows == 3
    assert manifest.documents.rows == 4
    assert manifest.expected["query_records"]["splits"] == {
        "dev": {"rows": 2, "queries": 2},
        "test": {"rows": 1, "queries": 1},
    }
    payload = b"".join(path.read_bytes() for path in artifact.iterdir())
    for text in list(QUERY_TEXT.values()) + list(DOC_TEXT.values()):
        assert text.encode("utf-8") not in payload
    documents = pq.read_table(artifact / "documents.parquet")
    assert "metadata" not in documents.column_names
    assert "text" not in documents.column_names
    assert documents.column("text__sha256").to_pylist()[0] == text_sha256(DOC_TEXT["d1"])


def test_manifest_json_round_trip(toy_release):
    path = toy_release["artifact"] / "artifact.json"
    manifest = ArtifactManifest.read(path)
    assert ArtifactManifest.from_json(json.loads(json.dumps(manifest.to_json()))) == manifest
    broken = manifest.to_json() | {"schema_version": "other/v9"}
    with pytest.raises(ValueError):
        ArtifactManifest.from_json(broken)


def test_export_fails_closed_on_unlisted_column(toy_release, tmp_path):
    policies = dict(DOCUMENT_POLICIES)
    del policies["metadata"]
    with pytest.raises(ExportError, match="metadata"):
        export_artifact(
            toy_release["source"],
            tmp_path / "out",
            dataset="toy_dataset",
            variant="base",
            adapter="toy",
            collection_version="v0",
            source_version="v1",
            query_policies=QUERY_POLICIES,
            document_policies=policies,
        )


def test_export_requires_copied_keys(toy_release, tmp_path):
    with pytest.raises(ExportError, match="row_id"):
        export_artifact(
            toy_release["source"],
            tmp_path / "out",
            dataset="toy_dataset",
            variant="base",
            adapter="toy",
            collection_version="v0",
            source_version="v1",
            query_policies=QUERY_POLICIES | {"row_id": "sha256"},
            document_policies=DOCUMENT_POLICIES,
        )


def test_reference_columns_ship_but_stay_out_of_output(toy_release, tmp_path):
    manifest = export_artifact(
        toy_release["source"],
        tmp_path / "out",
        dataset="toy_dataset",
        variant="base",
        adapter="toy",
        collection_version="v0",
        source_version="v1",
        query_policies=QUERY_POLICIES,
        document_policies=DOCUMENT_POLICIES,
        document_references={"pmid": {"d1": "123"}},
    )
    documents = pq.read_table(tmp_path / "out" / "documents.parquet").to_pylist()
    assert {row["doc_id"]: row["pmid"] for row in documents}["d1"] == "123"
    assert "pmid" not in [column.name for column in manifest.documents.output_columns]


def test_export_rejects_text_in_candidate_payloads(tmp_path):
    source = tmp_path / "source"
    write_source_dataset(source)
    rows = read_query_records(source).to_pylist()
    rows[0]["candidates"] = json.dumps([{"doc_id": "d1", "label": 1, "text": "leaked abstract"}])
    shutil.rmtree(source / "query_records")
    write_query_records(source, rows, list(QUERY_POLICIES))
    with pytest.raises(ExportError, match="text"):
        export_artifact(
            source,
            tmp_path / "out",
            dataset="toy_dataset",
            variant="base",
            adapter="toy",
            collection_version="v0",
            source_version="v1",
            query_policies=QUERY_POLICIES,
            document_policies=DOCUMENT_POLICIES,
        )
