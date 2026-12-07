from __future__ import annotations

import dataclasses
import json
import zipfile
from pathlib import Path

import pytest

from specter3.datasets.adapters import get_adapter, load_builtin_adapters
from specter3.datasets.adapters import scidocs
from specter3.datasets.cli import main
from specter3.datasets.export import export_artifact, release_artifact
from specter3.datasets.formatted import (
    read_document_store,
    read_query_records,
    write_document_store,
    write_query_records,
)
from specter3.datasets.manifest import ReleaseIndex, file_sha256

DATASET = "scidocs_title_abstract_relatedness"
QUERY_POLICIES = {
    "row_id": "copy",
    "query_id": "copy",
    "query_text": "sha256",
    "candidates": "copy",
    "dataset_setting": "copy",
    "split": "copy",
}
DOCUMENT_POLICIES = {
    "doc_id": "copy",
    "dataset_setting": "copy",
    "source": "copy",
    "document_kind": "copy",
    "text": "sha256",
    "metadata": "drop",
}
CORPUS = [
    {"_id": "aa11", "title": " Graph Networks ", "text": "We study graphs. ", "metadata": {}},
    {"_id": "bb22", "title": "Only A Title", "text": "", "metadata": {}},
    {
        "_id": "cc33",
        "title": "Deep Parsing",
        "text": "Deep  parsing: a survey of parsers.",
        "metadata": {},
    },
    {"_id": "dd44", "title": "", "text": "An untitled abstract.", "metadata": {}},
]
QUERIES = [{"_id": "q1", "text": " Learning on Graphs ", "metadata": {}}]
EXPECTED_TEXT = {
    "aa11": "Title: Graph Networks\n\nAbstract: We study graphs.",
    "bb22": "Only A Title",
    "cc33": "Deep  parsing: a survey of parsers.",
    "dd44": "An untitled abstract.",
}

load_builtin_adapters()


def _write_zip(path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("scidocs/corpus.jsonl", "".join(json.dumps(row) + "\n" for row in CORPUS))
        archive.writestr(
            "scidocs/queries.jsonl", "".join(json.dumps(row) + "\n" for row in QUERIES)
        )
        archive.writestr("scidocs/qrels/test.tsv", "query-id\tcorpus-id\tscore\nq1\taa11\t1\n")
    return path


@pytest.fixture
def adapter(tmp_path, monkeypatch):
    path = _write_zip(tmp_path / "upstream" / "scidocs.zip")
    upstream = dataclasses.replace(
        scidocs.UPSTREAM, url=path.as_uri(), sha256=file_sha256(path), size=path.stat().st_size
    )
    monkeypatch.setattr(scidocs, "UPSTREAM", upstream)
    adapter = get_adapter("scidocs")
    monkeypatch.setattr(adapter, "upstream_files", (upstream,))
    return adapter


def test_document_text_formats_are_pinned():
    assert scidocs.document_text(" A ", " b ") == "Title: A\n\nAbstract: b"
    assert scidocs.document_text("A title", None) == "A title"
    assert scidocs.document_text(None, "Just text") == "Just text"
    assert (
        scidocs.document_text("Deep Parsing", "DEEP parsing, revisited")
        == "DEEP parsing, revisited"
    )
    assert (
        scidocs.document_text("Deep Parsing", "Title: deep parsing. Body")
        == "Title: deep parsing. Body"
    )
    assert (
        scidocs.document_text("Deep Parsing", "Parsing deeply")
        == "Title: Deep Parsing\n\nAbstract: Parsing deeply"
    )


def test_round_trip_is_exact(tmp_path, adapter):
    candidates = json.dumps(
        [{"doc_id": doc_id, "label": int(doc_id == "aa11")} for doc_id in sorted(EXPECTED_TEXT)],
        separators=(",", ":"),
    )
    rows = [
        {
            "row_id": "r0",
            "query_id": "q1",
            "query_text": "Learning on Graphs",
            "candidates": candidates,
            "split": "test",
        }
    ]
    source = tmp_path / "source"
    write_query_records(
        source, [row | {"dataset_setting": DATASET} for row in rows], list(QUERY_POLICIES)
    )
    write_document_store(
        source,
        [
            {
                "doc_id": doc_id,
                "dataset_setting": DATASET,
                "source": "x",
                "document_kind": "negative",
                "text": text,
                "metadata": "{}",
            }
            for doc_id, text in EXPECTED_TEXT.items()
        ],
        list(DOCUMENT_POLICIES),
    )
    release = tmp_path / "release"
    artifact_dir = release / "artifacts" / DATASET / "base"
    manifest = export_artifact(
        source,
        artifact_dir,
        dataset=DATASET,
        variant="base",
        adapter="scidocs",
        collection_version="v0",
        source_version="v6",
        query_policies=QUERY_POLICIES,
        document_policies=DOCUMENT_POLICIES,
    )
    ReleaseIndex("test", "v0", False, [release_artifact(release, artifact_dir, manifest)]).write(
        release
    )
    out = tmp_path / "out"
    assert (
        main(
            [
                "--cache",
                str(tmp_path / "cache"),
                "pull",
                "--release",
                str(release),
                "--out",
                str(out),
            ]
        )
        == 0
    )
    root = out / DATASET / "base"
    assert json.loads((root / "stats.json").read_text())["parity"] == "exact"
    assert {
        row["doc_id"]: row["text"] for row in read_document_store(root).to_pylist()
    } == EXPECTED_TEXT
    assert [row["query_text"] for row in read_query_records(root).to_pylist()] == [
        "Learning on Graphs"
    ]
