"""PatenTEB: patents rendered from the pinned Hugging Face parquet files."""

from __future__ import annotations

from types import SimpleNamespace

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from specter3.datasets.adapters import get_adapter
from specter3.datasets.adapters import patenteb as pt
from specter3.datasets.download import DownloadError, FileSpec, fetch, hf_dataset_file


def test_render_labels_sep_parts_and_strips_them():
    assert pt.render("a title [SEP] an abstract [SEP] a claim") == (
        "Title: a title\n\nAbstract: an abstract\n\nClaim: a claim"
    )
    # title2full's full_text is "abstract [SEP] claim" and renders by position.
    assert pt.render("abstract text [SEP]  claim text") == "Title: abstract text\n\nAbstract: claim text"
    assert pt.render("a solution only") == "Abstract: a solution only"
    assert pt.render("t [SEP] . starts with a period") == "Title: t\n\nAbstract: . starts with a period"
    with pytest.raises(ValueError):
        pt.render("a [SEP] b [SEP] c [SEP] d")


def test_patent_id_from_candidate_anchor_and_cross_anchor_ids():
    assert pt.patent_id("patenteb_retrieval_IN:patenteb_pos|CITES:title+abstract:candidate:045-476-845-655-444") == (
        "045-476-845-655-444"
    )
    assert pt.patent_id("patenteb_retrieval_IN:split:test:anchor:180-087-479-103-257") == "180-087-479-103-257"
    assert pt.patent_id(
        "patenteb_title2full:synthetic_neg|cross_anchor|source_group=00060432|source_candidate=092-368-866-870-52X"
        "|source=patenteb_pos|title2full|ipc=B32:title+abstract:candidate:cross_anchor_641cb4d3bf463c0b"
    ) == "092-368-866-870-52X"


def _write(path, rows):
    pq.write_table(pa.Table.from_pylist(rows), path)
    return path


def test_retrieval_queries_are_anchor_patents(tmp_path):
    path = _write(tmp_path / "r.parquet", [
        {"q": "q-1", "pos": "p-1", "neg": "n-1", "q_text": "qt [SEP] qa", "pos_text": "pt [SEP] pa [SEP] pc",
         "neg_text": "nt [SEP] na"},
        {"q": "q-1", "pos": "p-2", "neg": "n-1", "q_text": "qt [SEP] qa", "pos_text": "p2 [SEP] a2",
         "neg_text": "nt [SEP] na"},
    ])
    resolver = pt.PatentebResolver(*pt.load(path, "retrieval_IN"))
    assert resolver.query_text("query_text", {"query_id": "q-1"}) == "Title: qt\n\nAbstract: qa"
    doc = {"doc_id": "patenteb_retrieval_IN:patenteb_pos|CITES:title+abstract:candidate:p-1"}
    assert resolver.document_text("text", doc) == "Title: pt\n\nAbstract: pa\n\nClaim: pc"
    assert resolver.document_text("section_title", doc) == ""
    assert resolver.document_text("text", {"doc_id": "x:anchor:q-1"}) == "Title: qt\n\nAbstract: qa"
    assert resolver.document_text("text", {"doc_id": "x:candidate:missing"}) is None


def test_asymmetric_query_ids_are_md5_prefixes(tmp_path):
    path = _write(tmp_path / "t.parquet", [
        {"q": "p-1", "problem": "reduce noise", "solution": "use a damper"},
    ])
    resolver = pt.PatentebResolver(*pt.load(path, "problem2solution"))
    qid = pt.query_id("reduce noise")
    assert len(qid) == 8 and resolver.query_text("query_text", {"query_id": qid}) == "reduce noise"
    assert resolver.document_text("text", {"doc_id": "x:candidate:p-1"}) == "Abstract: use a damper"


def test_conflicting_upstream_text_fails(tmp_path):
    path = _write(tmp_path / "c.parquet", [
        {"q": "p-1", "title": "t", "full_text": "a [SEP] b"},
        {"q": "p-1", "title": "t", "full_text": "other"},
    ])
    with pytest.raises(ValueError, match="two different texts"):
        pt.load(path, "title2full")


def test_adapter_fetches_only_its_task_file():
    adapter = get_adapter("patenteb")
    assert set(adapter.datasets) == set(pt.DATASETS) and len(pt.DATASETS) == 8
    manifest = SimpleNamespace(dataset="patenteb_retrieval_out")
    [file] = adapter.extra_files(manifest, [], [])
    assert file.key == "patenteb_retrieval_out"
    assert file.url == "hf://datasets/datalyes/retrieval_OUT@d156b1ec2d307af32a366c9c44fedc56808ed49b/test/data.parquet"
    assert file.sha256 and file.size


def test_each_part_names_its_gated_dataset_page():
    adapter = get_adapter("patenteb")
    assert adapter.access_pages("patenteb_retrieval_out") == (
        "https://huggingface.co/datasets/datalyes/retrieval_OUT",
    )
    assert adapter.access_pages("patenteb_title2full") == (
        "https://huggingface.co/datasets/datalyes/title2full",
    )
    every = adapter.access_pages("unknown")
    assert len(every) == 8 and len(set(every)) == 8
    for part in pt.DATASETS:
        [page] = adapter.access_pages(part)
        [file] = adapter.extra_files(SimpleNamespace(dataset=part), [], [])
        assert file.access_url == page
        assert file.url.startswith("hf://datasets/" + page.removeprefix("https://huggingface.co/datasets/") + "@")


def test_hf_urls_go_through_huggingface_hub(tmp_path, monkeypatch):
    import huggingface_hub

    source = tmp_path / "data.parquet"
    source.write_bytes(b"parquet bytes")
    calls = []

    def fake_download(**kwargs):
        calls.append(kwargs)
        return str(source)

    monkeypatch.setattr(huggingface_hub, "hf_hub_download", fake_download)
    url = hf_dataset_file("datalyes/title2full", "abc123", "test/data.parquet")
    spec = FileSpec(url=url, filename="t/test/data.parquet", size=len(b"parquet bytes"))
    path = fetch(spec, tmp_path / "cache")
    assert path.read_bytes() == b"parquet bytes"
    assert calls[0]["repo_id"] == "datalyes/title2full" and calls[0]["revision"] == "abc123"
    assert calls[0]["filename"] == "test/data.parquet" and calls[0]["repo_type"] == "dataset"
    with pytest.raises(DownloadError, match="expected hf://"):
        fetch(FileSpec(url="hf://datasets/datalyes/x/test.parquet", filename="y"), tmp_path / "c2")
