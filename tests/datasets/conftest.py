from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from specter3.datasets.adapters import Adapter, UpstreamFile, register, unregister
from specter3.datasets.export import export_artifact, release_artifact, split_files
from specter3.datasets.formatted import write_document_store, write_json, write_query_records
from specter3.datasets.manifest import BASE_VARIANT, ReleaseIndex, file_sha256
from specter3.datasets.release import MANIFEST_SCHEMA, RELEASE_MANIFEST

QUERY_TEXT = {
    "q1": "Does vitamin D reduce fractures?",
    "q2": "Is caféine linked to sleep loss?",
    "q3": "Masks reduce transmission.",
}
DOC_TEXT = {
    "d1": "Title: Vitamin D trial\n\nAbstract: Fewer fractures.",
    "d2": "Title: Unrelated\n\nAbstract: Nothing here.",
    "d3": "Title: Sleep study\n\nAbstract: Caffeine delays sleep.",
    "d4": "Title: Masks\n\nAbstract: Masks reduce spread.",
}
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


def candidates(*pairs: tuple[str, int]) -> str:
    return json.dumps(
        [{"doc_id": doc_id, "label": label} for doc_id, label in pairs], separators=(",", ":")
    )


def write_source_dataset(root: Path) -> None:
    rows = [
        {
            "row_id": "r1",
            "query_id": "q1",
            "query_text": QUERY_TEXT["q1"],
            "candidates": candidates(("d1", 1), ("d2", 0)),
            "dataset_setting": "toy",
            "split": "dev",
        },
        {
            "row_id": "r2",
            "query_id": "q2",
            "query_text": QUERY_TEXT["q2"],
            "candidates": candidates(("d2", 0), ("d3", 1)),
            "dataset_setting": "toy",
            "split": "dev",
        },
        {
            "row_id": "r3",
            "query_id": "q3",
            "query_text": QUERY_TEXT["q3"],
            "candidates": candidates(("d4", 1), ("d1", 0)),
            "dataset_setting": "toy",
            "split": "test",
        },
    ]
    write_query_records(root, rows, list(QUERY_POLICIES))
    documents = [
        {
            "doc_id": doc_id,
            "dataset_setting": "toy",
            "source": "toy",
            "document_kind": "paper",
            "text": text,
            "metadata": json.dumps({"restricted_abstract": text}),
        }
        for doc_id, text in DOC_TEXT.items()
    ]
    write_document_store(root, documents, list(DOCUMENT_POLICIES))


def write_upstream(path: Path, query_text=None, doc_text=None) -> Path:
    payload = {"queries": query_text or QUERY_TEXT, "documents": doc_text or DOC_TEXT}
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload))
    return path


class ToyResolver:
    def __init__(self, payload):
        self.payload = payload

    def query_text(self, column, row):
        return self.payload["queries"].get(row["query_id"])

    def document_text(self, column, row):
        return self.payload["documents"].get(row["doc_id"])


class ToyAdapter(Adapter):
    name = "toy"
    datasets = ("toy_dataset",)

    def __init__(self, upstream: Path, user_supplied: bool = False):
        self.upstream_files = (
            UpstreamFile(
                key="toy_source",
                filename="toy_source.json",
                sha256=file_sha256(upstream),
                url=None if user_supplied else upstream.as_uri(),
                user_supplied=user_supplied,
                description="toy upstream JSON",
            ),
        )

    def open(self, files, manifest):
        return ToyResolver(json.loads(files["toy_source"].read_text()))


@pytest.fixture
def toy_release(tmp_path: Path) -> dict[str, Path]:
    source = tmp_path / "source"
    write_source_dataset(source)
    release = tmp_path / "release"
    artifact_dir = release / "artifacts" / "toy_dataset" / BASE_VARIANT
    manifest = export_artifact(
        source,
        artifact_dir,
        dataset="toy_dataset",
        variant=BASE_VARIANT,
        adapter="toy",
        collection_version="v0",
        source_version="v1",
        query_policies=QUERY_POLICIES,
        document_policies=DOCUMENT_POLICIES,
    )
    ReleaseIndex(
        release_version="test",
        collection_version="v0",
        publishable=False,
        artifacts=[release_artifact(release, artifact_dir, manifest)],
    ).write(release)
    upstream = write_upstream(tmp_path / "upstream" / "toy_source.json")
    return {
        "tmp": tmp_path,
        "source": source,
        "release": release,
        "artifact": artifact_dir,
        "upstream": upstream,
    }


@pytest.fixture
def toy_adapter(toy_release):
    adapter = register(ToyAdapter(toy_release["upstream"]))
    yield adapter
    unregister(adapter.name)


HOSTED_SPLITS = ("train", "dev")


def write_hosted_split(root: Path, split: str) -> None:
    """A small formatted task dataset, as the release hosts it."""
    rows = [
        {
            "row_id": f"{split}-r{index}",
            "query_id": f"{split}-q{index}",
            "query_text": f"hosted query {index} ({split})",
            "candidates": candidates((f"{split}-d{index}", 1), (f"{split}-d{index + 1}", 0)),
            "dataset_setting": "toy",
            "split": split,
        }
        for index in range(2)
    ]
    write_query_records(root, rows, list(QUERY_POLICIES))
    documents = [
        {"doc_id": f"{split}-d{index}", "text": f"hosted document {index} ({split})"}
        for index in range(3)
    ]
    write_document_store(root, documents, ["doc_id", "text"])
    write_json(root / "manifest.json", {"dataset_name": "toy_hosted", "split": split})
    write_json(root / "stats.json", {"query_records": {"rows": len(rows)}})


@pytest.fixture
def full_release(tmp_path: Path) -> dict[str, Path]:
    """A release with one hosted part (two splits) and one ids-only part.

    The ids-only part is the toy dataset rebuilt by ``ToyAdapter``; tests
    register the adapter they need.
    """
    release = tmp_path / "release"
    hosted_splits = {}
    for split in HOSTED_SPLITS:
        root = release / "data" / "toy_hosted" / split
        write_hosted_split(root, split)
        hosted_splits[split] = {"root": f"data/toy_hosted/{split}", "files": split_files(root)}
    source = tmp_path / "source"
    write_source_dataset(source)
    artifact_dir = release / "ids_only" / "toy_dataset" / "eval"
    export_artifact(
        source,
        artifact_dir,
        dataset="toy_dataset",
        variant=BASE_VARIANT,
        adapter="toy",
        collection_version="v0",
        source_version="v1",
        query_policies=QUERY_POLICIES,
        document_policies=DOCUMENT_POLICIES,
    )
    manifest = {
        "schema_version": MANIFEST_SCHEMA,
        "version": "test",
        "collection_version": "v0",
        "parts": [
            {"name": "toy_hosted", "route": "data", "splits": hosted_splits},
            {
                "name": "toy_dataset",
                "route": "ids_only",
                "adapter": "toy",
                "splits": {
                    "eval": {
                        "root": "ids_only/toy_dataset/eval",
                        "files": split_files(artifact_dir),
                    }
                },
            },
        ],
    }
    (release / RELEASE_MANIFEST).write_text(json.dumps(manifest, indent=2))
    upstream = write_upstream(tmp_path / "upstream" / "toy_source.json")
    return {
        "tmp": tmp_path,
        "release": release,
        "upstream": upstream,
        "manifest": release / RELEASE_MANIFEST,
    }
