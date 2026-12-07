from __future__ import annotations

import dataclasses
import json
import zipfile
from pathlib import Path

import pytest

from specter3.datasets.adapters import get_adapter, load_builtin_adapters, trec_covid
from specter3.datasets.cli import main
from specter3.datasets.export import export_artifact, release_artifact
from specter3.datasets.formatted import (
    read_document_store,
    read_query_records,
    write_document_store,
    write_query_records,
)
from specter3.datasets.manifest import ReleaseIndex, file_sha256

DATASET = "trec_covid"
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
    {"_id": "b4gfbenh", "title": " Asymptomatic carriers ", "text": "We study carriers. "},
    {"_id": "0nh58odf", "title": "Low risk of presymptomatic spread?", "text": ""},
    {"_id": "1s2zsqoq", "title": "", "text": "An untitled abstract."},
]
QUERIES = [
    {
        "_id": "27",
        "text": " what is known about asymptomatic infection? ",
        "metadata": {"query": "coronavirus asymptomatic", "narrative": " Studies of carriers. "},
    },
    {"_id": "28", "text": "what drugs are active?", "metadata": {"query": "drugs"}},
]
EXPECTED_QUERIES = {
    "27": "coronavirus asymptomatic [SEP] what is known about asymptomatic infection?"
    " [SEP] Studies of carriers.",
    "28": "drugs [SEP] what drugs are active? [SEP]",
}
EXPECTED_TEXT = {
    "b4gfbenh": "Title: Asymptomatic carriers\n\nAbstract: We study carriers.",
    "0nh58odf": "Title: Title: Low risk of presymptomatic spread?\n\nAbstract: Abstract:",
    "1s2zsqoq": "Title: \n\nAbstract: An untitled abstract.",
}

load_builtin_adapters()


def _write_zip(path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr(
            "trec-covid/corpus.jsonl", "".join(json.dumps(row) + "\n" for row in CORPUS)
        )
        archive.writestr(
            "trec-covid/queries.jsonl", "".join(json.dumps(row) + "\n" for row in QUERIES)
        )
        archive.writestr(
            "trec-covid/qrels/test.tsv", "query-id\tcorpus-id\tscore\n27\tb4gfbenh\t2\n"
        )
    return path


@pytest.fixture
def adapter(tmp_path, monkeypatch):
    path = _write_zip(tmp_path / "upstream" / "trec-covid.zip")
    upstream = dataclasses.replace(
        trec_covid.UPSTREAM, url=path.as_uri(), sha256=file_sha256(path), size=path.stat().st_size
    )
    monkeypatch.setattr(trec_covid, "UPSTREAM", upstream)
    adapter = get_adapter("trec_covid")
    monkeypatch.setattr(adapter, "upstream_files", (upstream,))
    return adapter


def test_text_formats_are_pinned():
    assert trec_covid.document_text(" A ", " b ") == "Title: A\n\nAbstract: b"
    assert trec_covid.document_text("A", None) == "Title: Title: A\n\nAbstract: Abstract:"
    assert trec_covid.document_text(None, "b") == "Title: \n\nAbstract: b"
    assert trec_covid.document_text(None, None) == "Title: Title:\n\nAbstract: Abstract:"
    assert trec_covid.query_text(QUERIES[0]) == EXPECTED_QUERIES["27"]
    assert trec_covid.query_text({"text": "q"}) == "[SEP] q [SEP]"


def test_round_trip_is_exact(tmp_path, adapter):
    candidates = json.dumps(
        [{"doc_id": doc_id, "label": int(doc_id == "b4gfbenh")} for doc_id in EXPECTED_TEXT],
        separators=(",", ":"),
    )
    rows = [
        {
            "row_id": f"r{query_id}",
            "query_id": query_id,
            "query_text": text,
            "candidates": candidates,
            "split": "test",
        }
        for query_id, text in EXPECTED_QUERIES.items()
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
                "source": "external:trec_covid",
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
        adapter="trec_covid",
        collection_version="v0",
        source_version="v1",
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
    assert {
        row["query_id"]: row["query_text"] for row in read_query_records(root).to_pylist()
    } == EXPECTED_QUERIES
