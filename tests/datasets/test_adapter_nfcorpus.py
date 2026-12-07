from __future__ import annotations

import dataclasses
import hashlib
import json
import zipfile
from pathlib import Path

import pytest

from specter3.datasets.adapters import get_adapter, load_builtin_adapters
from specter3.datasets.adapters import nfcorpus
from specter3.datasets.cli import main
from specter3.datasets.export import export_artifact, release_artifact
from specter3.datasets.formatted import (
    read_document_store,
    read_query_records,
    write_document_store,
    write_query_records,
)
from specter3.datasets.manifest import ReleaseIndex, file_sha256

DATASET = "filtering_queue_nfcorpus_v1"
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
    "corpus_id": "copy",
    "original_document_id": "copy",
    "item_id": "copy",
    "quote_idx": "copy",
    "text": "sha256",
    "section_title": "sha256",
}
CORPUS = [
    {"_id": "MED-1", "title": " Statins and cancer ", "text": "Statins lower risk. "},
    {"_id": "MED-2", "title": "Coffee", "text": "Coffee and sleep."},
]
# PLAIN-1 and PLAIN-2 share one text (as in BEIR NFCorpus); both map to one key.
QUERIES = [
    {"_id": "PLAIN-1", "text": "statins"},
    {"_id": "PLAIN-2", "text": "statins"},
    {"_id": "PLAIN-3", "text": " coffee "},
]

load_builtin_adapters()


def md5_key(text: str) -> str:
    return hashlib.md5(text.encode("utf-8")).hexdigest()[:8]


def _write_zip(path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("nfcorpus/corpus.jsonl", "".join(json.dumps(row) + "\n" for row in CORPUS))
        archive.writestr(
            "nfcorpus/queries.jsonl", "".join(json.dumps(row) + "\n" for row in QUERIES)
        )
    return path


@pytest.fixture
def adapter(tmp_path, monkeypatch):
    path = _write_zip(tmp_path / "upstream" / "nfcorpus.zip")
    upstream = dataclasses.replace(
        nfcorpus.UPSTREAM, url=path.as_uri(), sha256=file_sha256(path), size=path.stat().st_size
    )
    monkeypatch.setattr(nfcorpus, "UPSTREAM", upstream)
    adapter = get_adapter("nfcorpus")
    monkeypatch.setattr(adapter, "upstream_files", (upstream,))
    return adapter


def test_query_keys_are_md5_prefixes():
    assert nfcorpus.query_key("statins") == "c6bef7cd"
    assert nfcorpus.queries_by_key(["statins", "statins"]) == {"c6bef7cd": "statins"}


def test_colliding_query_keys_resolve_to_nothing(monkeypatch):
    monkeypatch.setattr(nfcorpus, "query_key", lambda text: "k")
    keyed = nfcorpus.queries_by_key(["a", "b", "a"])
    assert keyed == {"k": None}
    assert nfcorpus.NfCorpusResolver({}, keyed).query_text("query_text", {"query_id": "k"}) is None


def _doc(source: str, med_id: str, text: str) -> dict:
    return {
        "doc_id": f"nfcorpus:{source}:title+abstract:candidate:{med_id}",
        "dataset_setting": "nfcorpus",
        "source": source,
        "document_kind": "title+abstract",
        "corpus_id": "",
        "original_document_id": med_id,
        "item_id": med_id,
        "quote_idx": "",
        "text": text,
        "section_title": "",
    }


def test_round_trip_is_exact(tmp_path, adapter):
    documents = [
        _doc("nfcorpus_pos", "MED-1", "Title: Statins and cancer\n\nAbstract: Statins lower risk."),
        _doc("nfcorpus_neg", "MED-2", "Title: Coffee\n\nAbstract: Coffee and sleep."),
    ]
    positive, negative = (document["doc_id"] for document in documents)
    rows = [
        {
            "row_id": f"queue:nfcorpus:test:{md5_key(text)}:{doc_id}",
            "query_id": md5_key(text),
            "query_text": text,
            "candidates": json.dumps(
                [{"doc_id": doc_id, "label": 1}, {"doc_id": other, "label": 0}],
                separators=(",", ":"),
            ),
            "split": "test",
        }
        for text, doc_id, other in (("statins", positive, negative), ("coffee", negative, positive))
    ]
    source = tmp_path / "source"
    write_query_records(
        source, [row | {"dataset_setting": "nfcorpus"} for row in rows], list(QUERY_POLICIES)
    )
    write_document_store(source, documents, list(DOCUMENT_POLICIES))
    release = tmp_path / "release"
    artifact_dir = release / "artifacts" / DATASET / "base"
    manifest = export_artifact(
        source,
        artifact_dir,
        dataset=DATASET,
        variant="base",
        adapter="nfcorpus",
        collection_version="v0",
        source_version="v1/r4",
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
    rebuilt = read_document_store(root).to_pylist()
    assert {row["doc_id"]: row["text"] for row in rebuilt} == {
        document["doc_id"]: document["text"] for document in documents
    }
    assert {row["section_title"] for row in rebuilt} == {""}
    assert [row["query_text"] for row in read_query_records(root).to_pylist()] == [
        "statins",
        "coffee",
    ]
