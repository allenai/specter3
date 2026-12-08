from __future__ import annotations

import dataclasses
import io
import json
import tarfile
from pathlib import Path

import pytest

from specter3.datasets.adapters import get_adapter, load_builtin_adapters
from specter3.datasets.adapters import healthver
from specter3.datasets.cli import main
from specter3.datasets.export import export_artifact, release_artifact
from specter3.datasets.formatted import (
    read_document_store,
    read_query_records,
    write_document_store,
    write_query_records,
)
from specter3.datasets.manifest import ReleaseIndex, file_sha256

DATASET = "healthver_snippet_relevance"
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
    {
        "doc_id": 7,
        "title": " Masks and droplets ",
        "abstract": ["Masks block droplets. ", " Fit matters."],
        "structured": False,
    },
    {
        "doc_id": 12,
        "title": "Vitamin D",
        "abstract": ["No effect on infection."],
        "structured": False,
    },
]
CLAIMS = {
    "train": [{"id": 3, "claim": " Masks stop spread. ", "evidence": {}, "doc_ids": [7]}],
    "dev": [{"id": 3, "claim": "Vitamin D cures COVID-19.", "evidence": {}, "doc_ids": [12]}],
    "test": [],
}

DOCUMENTS = {
    "healthver:document:7:snippet:0": "Masks and droplets\n\nMasks block droplets.",
    "healthver:document:7:snippet:1": "Masks and droplets\n\nFit matters.",
    "healthver:document:12:snippet:0": "Vitamin D\n\nNo effect on infection.",
}

load_builtin_adapters()


def _write_tarball(path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    members = {"corpus.jsonl": CORPUS} | {
        f"claims_{split}.jsonl": rows for split, rows in CLAIMS.items()
    }
    with tarfile.open(path, "w:gz") as archive:
        for name, rows in members.items():
            payload = "".join(json.dumps(row) + "\n" for row in rows).encode("utf-8")
            info = tarfile.TarInfo(f"data/healthver/{name}")
            info.size = len(payload)
            archive.addfile(info, io.BytesIO(payload))
    return path


@pytest.fixture
def archive(tmp_path, monkeypatch):
    path = _write_tarball(tmp_path / "upstream" / "data.tar.gz")
    upstream = dataclasses.replace(
        healthver.UPSTREAM, sha256=file_sha256(path), size=path.stat().st_size
    )
    monkeypatch.setattr(healthver, "UPSTREAM", upstream)
    monkeypatch.setattr(get_adapter("healthver"), "upstream_files", (upstream,))
    return path


def test_archive_is_user_supplied_and_never_downloaded():
    assert healthver.UPSTREAM.user_supplied
    assert healthver.UPSTREAM.url is None
    assert "--source longchecker_data=" in healthver.UPSTREAM.instructions


def test_snippet_text_format_is_pinned():
    assert (
        healthver.snippet_text(" Masks and droplets ", " Fit matters.")
        == "Masks and droplets\n\nFit matters."
    )


def _candidates(*pairs):
    return json.dumps(
        [{"doc_id": doc_id, "label": label} for doc_id, label in pairs], separators=(",", ":")
    )


def _release(tmp_path) -> Path:
    rows = [
        {
            "row_id": "r0",
            "query_id": "healthver:train:claim:3",
            "query_text": "Masks stop spread.",
            "candidates": _candidates(
                ("healthver:document:7:snippet:0", 1), ("healthver:document:12:snippet:0", 0)
            ),
            "split": "train",
        },
        {
            "row_id": "r1",
            "query_id": "healthver:dev:claim:3",
            "query_text": "Vitamin D cures COVID-19.",
            "candidates": _candidates(
                ("healthver:document:12:snippet:0", 1), ("healthver:document:7:snippet:1", 0)
            ),
            "split": "dev",
        },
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
                "document_kind": "positive",
                "text": text,
                "metadata": "{}",
            }
            for doc_id, text in DOCUMENTS.items()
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
        adapter="healthver",
        collection_version="v0",
        source_version="v5",
        query_policies=QUERY_POLICIES,
        document_policies=DOCUMENT_POLICIES,
    )
    ReleaseIndex("test", "v0", False, [release_artifact(release, artifact_dir, manifest)]).write(
        release
    )
    return release


def test_round_trip_is_exact(tmp_path, archive):
    release = _release(tmp_path)
    out = tmp_path / "out"
    source = f"longchecker_data={archive}"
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
                "--source",
                source,
            ]
        )
        == 0
    )
    root = out / DATASET / "base"
    assert json.loads((root / "stats.json").read_text())["parity"] == "exact"
    assert {
        row["doc_id"]: row["text"] for row in read_document_store(root).to_pylist()
    } == DOCUMENTS
    assert {row["row_id"]: row["query_text"] for row in read_query_records(root).to_pylist()} == {
        "r0": "Masks stop spread.",
        "r1": "Vitamin D cures COVID-19.",
    }


def test_pull_without_the_archive_stops_with_instructions(tmp_path, archive, capsys):
    release = _release(tmp_path)
    cache = tmp_path / "cache"
    assert (
        main(
            [
                "--cache",
                str(cache),
                "pull",
                "--release",
                str(release),
                "--out",
                str(tmp_path / "out"),
            ]
        )
        == 2
    )
    error = capsys.readouterr().err
    assert "pass --source longchecker_data=/path/to/data.tar.gz" in error
    assert "github.com/dwadden/multivers" in error
    assert not (cache / "upstream").exists()
    assert not (tmp_path / "out").exists()


def test_unknown_ids_resolve_to_nothing(tmp_path):
    resolver = healthver.HealthVerResolver(
        *healthver.load(_write_tarball(tmp_path / "data.tar.gz"))
    )
    assert resolver.document_text("text", {"doc_id": "healthver:document:7:snippet:2"}) is None
    assert resolver.document_text("text", {"doc_id": "healthver:document:99:snippet:0"}) is None
    assert resolver.query_text("query_text", {"query_id": "healthver:test:claim:3"}) is None
