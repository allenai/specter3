from __future__ import annotations

import dataclasses
import json
from pathlib import Path

import pytest

from specter3.datasets.adapters import get_adapter, load_builtin_adapters
from specter3.datasets.adapters import pubmed, trec_biogen
from specter3.datasets.cli import main
from specter3.datasets.export import export_artifact, release_artifact
from specter3.datasets.formatted import (
    read_document_store,
    read_query_records,
    write_document_store,
    write_query_records,
)
from specter3.datasets.manifest import ReleaseIndex, file_sha256

load_builtin_adapters()

DATASET = "trec_biogen_paper_relevance"
QUERY_POLICIES = {
    "row_id": "copy",
    "profile": "copy",
    "source": "copy",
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

COLLECTION = [
    {
        "question_id": "116",
        "machine_generated_answers": {
            "run_a": {
                "answer_sentences": [
                    {
                        "answer_sentence_id": 0,
                        "answer_sentence": "Weight loss helps with sleep apnea [PMID: 111, 2222] .",
                        "citation_assessment": [{"cited_pmid": "111"}, {"cited_pmid": "2222"}],
                    },
                    {
                        "answer_sentence_id": 1,
                        "answer_sentence": " [111] ",
                        "citation_assessment": [{"cited_pmid": "111"}],
                    },
                ]
            },
            "run_b": {
                "answer_sentences": [
                    {
                        "answer_sentence_id": 2,
                        "answer_sentence": "CPAP [the standard of care] works ['2222'; 33].",
                        "citation_assessment": [{"cited_pmid": "2222"}],
                    }
                ]
            },
        },
    }
]

EFETCH_XML = """<?xml version="1.0" ?>
<PubmedArticleSet>
<PubmedArticle><MedlineCitation><PMID Version="1">111</PMID><Article>
<ArticleTitle>Weight loss and <i>sleep</i> apnea.</ArticleTitle>
<Abstract>
<AbstractText Label="BACKGROUND">Obesity  is common.</AbstractText>
<AbstractText Label="RESULTS">Apnea fell by <sup>2</sup> points.</AbstractText>
<AbstractText>Unlabeled tail.</AbstractText>
</Abstract></Article></MedlineCitation></PubmedArticle>
<PubmedArticle><MedlineCitation><PMID Version="1">2222</PMID><Article>
<ArticleTitle>CPAP therapy.</ArticleTitle>
<Abstract><AbstractText>CPAP reduces events.</AbstractText></Abstract>
</Article></MedlineCitation></PubmedArticle>
<PubmedArticle><MedlineCitation><PMID Version="1">33</PMID><Article>
<ArticleTitle>A title only record.</ArticleTitle>
</Article></MedlineCitation></PubmedArticle>
</PubmedArticleSet>
"""

QUERY_TEXT = {
    "trec_biogen:sentence:116:run_a:0": "Weight loss helps with sleep apnea.",
    "trec_biogen:sentence:116:run_b:2": "CPAP [the standard of care] works.",
}
DOCUMENT_TEXT = {
    "trec_biogen:pubmed:111": (
        "Title: Weight loss and sleep apnea.\n\n"
        "Abstract: BACKGROUND: Obesity  is common. RESULTS: Apnea fell by 2 points. Unlabeled tail."
    ),
    "trec_biogen:pubmed:2222": "Title: CPAP therapy.\n\nAbstract: CPAP reduces events.",
    "trec_biogen:pubmed:33": "Title: A title only record.",
}


def test_clean_sentence_strips_citation_brackets_only():
    assert trec_biogen.clean_sentence("A [1, 2 and PMID:3] b [note] .") == "A b [note]."
    assert trec_biogen.clean_sentence(" [123] ") == ""
    assert trec_biogen.clean_sentence("  .") == ""
    assert trec_biogen.clean_sentence(None) == ""


@pytest.fixture
def biogen_upstream(tmp_path, monkeypatch):
    upstream = tmp_path / "upstream"
    upstream.mkdir()
    collection = upstream / "biogen_collection_v3.json"
    collection.write_text(json.dumps(COLLECTION))
    efetch = upstream / "efetch.xml"
    efetch.write_text(EFETCH_XML)
    pinned = dataclasses.replace(
        trec_biogen.COLLECTION,
        url=collection.as_uri(),
        sha256=file_sha256(collection),
        size=collection.stat().st_size,
    )
    monkeypatch.setattr(trec_biogen, "COLLECTION", pinned)
    monkeypatch.setattr(pubmed, "EFETCH", efetch.as_uri())
    adapter = get_adapter("trec_biogen")
    monkeypatch.setattr(adapter, "upstream_files", (pinned,))
    return {"adapter": adapter, "efetch": efetch}


def _publish(tmp_path: Path, adapter) -> Path:
    source = tmp_path / "source"
    candidates = lambda positive, negative: json.dumps(  # noqa: E731
        [{"doc_id": positive, "label": 1}, {"doc_id": negative, "label": 0}], separators=(",", ":")
    )
    rows = [
        {
            "row_id": f"r{index}",
            "profile": "train",
            "source": f"external:{DATASET}",
            "query_id": query_id,
            "query_text": text,
            "candidates": candidates(positive, "trec_biogen:pubmed:33"),
            "dataset_setting": DATASET,
            "split": "test",
        }
        for index, ((query_id, text), positive) in enumerate(
            zip(QUERY_TEXT.items(), ["trec_biogen:pubmed:111", "trec_biogen:pubmed:2222"])
        )
    ]
    write_query_records(source, rows, list(QUERY_POLICIES))
    documents = [
        {
            "doc_id": doc_id,
            "dataset_setting": DATASET,
            "source": f"external:{DATASET}",
            "document_kind": "positive",
            "text": text,
            "metadata": json.dumps({"abstract": text}),
        }
        for doc_id, text in DOCUMENT_TEXT.items()
    ]
    write_document_store(source, documents, list(DOCUMENT_POLICIES))
    release = tmp_path / "release"
    artifact_dir = release / "artifacts" / DATASET / "base"
    manifest = export_artifact(
        source,
        artifact_dir,
        dataset=DATASET,
        variant="base",
        adapter=adapter.name,
        collection_version="v0",
        source_version="v7",
        query_policies=QUERY_POLICIES,
        document_policies=DOCUMENT_POLICIES,
    )
    ReleaseIndex("test", "v0", False, [release_artifact(release, artifact_dir, manifest)]).write(
        release
    )
    return release


def _pull(tmp_path: Path, release: Path, cache: str, *extra: str) -> tuple[int, Path]:
    out = tmp_path / f"out_{cache}"
    code = main(
        [
            "--cache",
            str(tmp_path / cache),
            "pull",
            "--release",
            str(release),
            "--out",
            str(out),
            *extra,
        ]
    )
    return code, out / DATASET / "base"


def test_trec_biogen_round_trip(tmp_path, biogen_upstream):
    release = _publish(tmp_path, biogen_upstream["adapter"])
    code, root = _pull(tmp_path, release, "cache")
    assert code == 0
    documents = {row["doc_id"]: row["text"] for row in read_document_store(root).to_pylist()}
    queries = {row["query_id"]: row["query_text"] for row in read_query_records(root).to_pylist()}
    assert documents == DOCUMENT_TEXT
    assert queries == QUERY_TEXT
    assert json.loads((root / "stats.json").read_text())["parity"] == "exact"


def test_trec_biogen_drift_fails_then_partial(tmp_path, biogen_upstream):
    release = _publish(tmp_path, biogen_upstream["adapter"])
    biogen_upstream["efetch"].write_text(
        EFETCH_XML.replace("CPAP reduces events.", "CPAP reduces events (corrected).")
    )
    code, root = _pull(tmp_path, release, "cache")
    assert code == 1
    report = json.loads((root.parent / "base.discrepancies.json").read_text())
    assert report["counts"] == {"documents.text.changed": 1}
    assert report["examples"][0]["key"] == "trec_biogen:pubmed:2222"

    code, root = _pull(tmp_path, release, "cache", "--allow-partial")
    assert code == 0
    stats = json.loads((root / "stats.json").read_text())
    assert stats["parity"] == "partial"
    assert stats["dropped"] == {"query_records": 1, "documents": 1}
    assert [row["query_id"] for row in read_query_records(root).to_pylist()] == [
        "trec_biogen:sentence:116:run_a:0"
    ]
