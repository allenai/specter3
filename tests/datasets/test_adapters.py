from __future__ import annotations

import dataclasses
import json
from pathlib import Path

import pytest

from specter3.datasets.adapters import (
    UpstreamReferenceError,
    fetch_upstream,
    get_adapter,
    load_builtin_adapters,
)
from specter3.datasets.adapters import gsrm, lrbench
from specter3.datasets.adapters.text import paper_text, profile_text
from specter3.datasets.cli import main
from specter3.datasets.export import export_artifact, release_artifact
from specter3.datasets.formatted import (
    read_document_store,
    write_document_store,
    write_query_records,
)
from specter3.datasets.manifest import ReleaseIndex, file_sha256

QUERY_POLICIES = {
    "row_id": "copy",
    "query_id": "copy",
    "doc_id": "copy",
    "candidates": "copy",
    "dataset_setting": "copy",
    "split": "copy",
}
DOCUMENT_POLICIES = {
    "doc_id": "copy",
    "dataset_setting": "copy",
    "source": "copy",
    "document_kind": "copy",
    "original_document_id": "copy",
    "text": "sha256",
    "section_title": "sha256",
}

load_builtin_adapters()


def test_text_formats_are_pinned():
    assert paper_text(" A title ", "An abstract. ") == "Title: A title\n\nAbstract: An abstract."
    assert paper_text("Only title", None) == "Title: Only title\n\nAbstract:"
    assert profile_text([{"title": "A", "abstract": "x"}, {"title": "B", "abstract": ""}]) == (
        "Title: A\n\nAbstract: x\n\n---\n\nTitle: B\n\nAbstract:"
    )


def _doc(setting, doc_id, kind, original, text, source):
    return {
        "doc_id": doc_id,
        "dataset_setting": setting,
        "source": source,
        "document_kind": kind,
        "original_document_id": original,
        "text": text,
        "section_title": "",
    }


def _row(row_id, query_id, anchor, positive, negatives, split="test"):
    candidates = [{"doc_id": positive, "label": 1}] + [
        {"doc_id": doc_id, "label": 0} for doc_id in negatives
    ]
    return {
        "row_id": row_id,
        "query_id": query_id,
        "doc_id": anchor,
        "candidates": json.dumps(
            sorted(candidates, key=lambda c: c["doc_id"]), separators=(",", ":")
        ),
        "split": split,
    }


def _publish_and_pull(tmp_path: Path, adapter, dataset: str, setting: str, rows, documents) -> Path:
    source = tmp_path / "source"
    write_query_records(
        source, [row | {"dataset_setting": setting} for row in rows], list(QUERY_POLICIES)
    )
    write_document_store(source, documents, list(DOCUMENT_POLICIES))
    references = adapter.references(
        lambda ups: fetch_upstream(ups, tmp_path / "publish_cache"), dataset, rows, documents
    )
    release = tmp_path / "release"
    artifact_dir = release / "artifacts" / dataset / "base"
    manifest = export_artifact(
        source,
        artifact_dir,
        dataset=dataset,
        variant="base",
        adapter=adapter.name,
        collection_version="v0",
        source_version="v1",
        query_policies=QUERY_POLICIES,
        document_policies=DOCUMENT_POLICIES,
        document_references=references["documents"],
    )
    ReleaseIndex("test", "v0", False, [release_artifact(release, artifact_dir, manifest)]).write(
        release
    )
    out = tmp_path / "out"
    code = main(
        ["--cache", str(tmp_path / "cache"), "pull", "--release", str(release), "--out", str(out)]
    )
    assert code == 0
    return out / dataset / "base"


@pytest.fixture
def lr_upstream(tmp_path, monkeypatch):
    records = {
        "pc": [
            {
                "anchor": {
                    "paper_id": "paper_1",
                    "paper_title": "Anchor paper",
                    "abstract": "About graphs.",
                },
                "positive": {
                    "author_id": "author_1",
                    "score": "5",
                    "papers": str([{"title": "G1", "abstract": "graphs"}]),
                },
                "negative": {
                    "author_id": "author_2",
                    "score": "1",
                    "papers": str(
                        [{"title": "V1", "abstract": "vision"}, {"title": "V2", "abstract": ""}]
                    ),
                },
            }
        ]
    }
    patched = {}
    for kind, data in records.items():
        path = tmp_path / "upstream" / f"evaluations_{kind}.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(data))
        patched[kind] = dataclasses.replace(
            lrbench.UPSTREAM[kind],
            url=path.as_uri(),
            sha256=file_sha256(path),
            size=path.stat().st_size,
        )
    patched["rc"] = lrbench.UPSTREAM["rc"]
    monkeypatch.setattr(lrbench, "UPSTREAM", patched)
    adapter = get_adapter("lrbench")
    monkeypatch.setattr(adapter, "upstream_files", (patched["pc"],))
    return adapter


def test_lrbench_pc_round_trip(tmp_path, lr_upstream):
    setting = "lrbench_pc"
    anchor = "lrbench_pc:split:test:anchor:lrbench_pc_0"
    positive = "lrbench_pc:lrbench_pc_positive:reviewer_profile:candidate:author_1"
    negative = "lrbench_pc:lrbench_pc_negative:reviewer_profile:candidate:author_2"
    documents = [
        _doc(
            setting,
            anchor,
            "anchor",
            "lrbench_pc_0",
            "Title: Anchor paper\n\nAbstract: About graphs.",
            "lrbench_pc_positive",
        ),
        _doc(
            setting,
            positive,
            "reviewer_profile",
            "author_1",
            "Title: G1\n\nAbstract: graphs",
            "lrbench_pc_positive",
        ),
        _doc(
            setting,
            negative,
            "reviewer_profile",
            "author_2",
            "Title: V1\n\nAbstract: vision\n\n---\n\nTitle: V2\n\nAbstract:",
            "lrbench_pc_negative",
        ),
    ]
    rows = [_row("r0", "lrbench_pc_0", anchor, positive, [negative])]
    root = _publish_and_pull(
        tmp_path, lr_upstream, "filtering_queue_lrbench_pc_v1", setting, rows, documents
    )
    rebuilt = {row["doc_id"]: row["text"] for row in read_document_store(root).to_pylist()}
    assert rebuilt == {document["doc_id"]: document["text"] for document in documents}


def test_lrbench_reference_requires_matching_text(lr_upstream, tmp_path):
    document = _doc(
        "lrbench_pc",
        "x",
        "reviewer_profile",
        "author_1",
        "Title: G1\n\nAbstract: edited",
        "lrbench_pc_positive",
    )
    with pytest.raises(UpstreamReferenceError):
        lr_upstream.references(
            lambda ups: fetch_upstream(ups, tmp_path / "c"),
            "filtering_queue_lrbench_pc_v1",
            [],
            [document],
        )


@pytest.fixture
def gsrm_upstream(tmp_path, monkeypatch):
    data = tmp_path / "gsrm_data"
    papers = {
        "p_old": {"title": "Old work", "abstract": "Early.", "year": 2010},
        "p_new": {"title": "New work", "abstract": "Recent. ", "year": 2021},
        "p_mid": {"title": "Mid work", "abstract": "", "year": 2015},
        "c_hi": {"title": "Higher", "abstract": "Rated high.", "year": 2020},
        "c_lo": {"title": "Lower", "abstract": "Rated low.", "year": 2019},
    }
    for paper_id, paper in papers.items():
        path = data / "papers" / f"{paper_id}.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(paper))
    participant = {
        "authorId": "42",
        "papers": [{"paperId": "p_old"}, {"paperId": "p_new"}, {"paperId": "p_mid"}],
    }
    (data / "participants").mkdir()
    (data / "participants" / "42.json").write_text(json.dumps(participant))
    monkeypatch.setattr(gsrm, "RAW_DATA", data.as_uri())
    return get_adapter("gsrm")


def test_gsrm_round_trip_with_profiles_and_cross_anchor_negatives(tmp_path, gsrm_upstream):
    setting = "gsrm"
    anchor = "gsrm:split:test:anchor:gsrm_42_pair0"
    positive = "gsrm:gsrm_higher:title+abstract:candidate:c_hi"
    negative = "gsrm:gsrm_lower:title+abstract:candidate:c_lo"
    synthetic = "gsrm:synthetic_neg|cross_anchor|source_group=gsrm_7_pair1|source_candidate=p_old|source=gsrm_higher:title+abstract"
    profile = "Title: New work\n\nAbstract: Recent.\n\n---\n\nTitle: Mid work\n\nAbstract: \n\n---\n\nTitle: Old work\n\nAbstract: Early."
    documents = [
        _doc(setting, anchor, "anchor", "gsrm_42_pair0", profile, "gsrm_higher"),
        _doc(
            setting,
            positive,
            "title+abstract",
            "c_hi",
            "Title: Higher\n\nAbstract: Rated high.",
            "gsrm_higher",
        ),
        _doc(
            setting,
            negative,
            "title+abstract",
            "c_lo",
            "Title: Lower\n\nAbstract: Rated low.",
            "gsrm_lower",
        ),
        _doc(
            setting,
            synthetic,
            "title+abstract",
            "cross_anchor_abc",
            "Title: Old work\n\nAbstract: Early.",
            "synthetic_neg|cross_anchor|source_group=gsrm_7_pair1|source_candidate=p_old|source=gsrm_higher",
        ),
    ]
    rows = [_row("r0", "gsrm_42_pair0", anchor, positive, [negative, synthetic])]
    root = _publish_and_pull(
        tmp_path, gsrm_upstream, "filtering_queue_gsrm_v1", setting, rows, documents
    )
    rebuilt = {row["doc_id"]: row["text"] for row in read_document_store(root).to_pylist()}
    assert rebuilt == {document["doc_id"]: document["text"] for document in documents}
    stats = json.loads((root / "stats.json").read_text())
    assert stats["parity"] == "exact"


def test_gsrm_profile_order_is_year_descending_and_capped():
    papers = {f"p{i}": {"year": 2000 + (i % 3)} for i in range(25)}
    participant = {"papers": [{"paperId": f"p{i}"} for i in range(25)] + [{"paperId": "missing"}]}
    ids = gsrm.profile_papers(participant, papers)
    assert len(ids) == 20
    assert [papers[paper_id]["year"] for paper_id in ids] == sorted(
        (papers[i]["year"] for i in ids), reverse=True
    )
    assert ids[:3] == ["p2", "p5", "p8"]
