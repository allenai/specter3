from __future__ import annotations

import json

import pytest

from specter3.datasets.adapters import (
    UpstreamReferenceError,
    fetch_upstream,
    get_adapter,
    load_builtin_adapters,
)
from specter3.datasets.adapters import mesh, pubmed
from specter3.datasets.adapters.text import REFERENCE_COLUMN
from specter3.datasets.cli import main
from specter3.datasets.download import CorruptDownload
from specter3.datasets.export import ExportError, export_artifact, release_artifact
from specter3.datasets.formatted import (
    read_document_store,
    read_query_records,
    write_document_store,
    write_query_records,
)
from specter3.datasets.manifest import ArtifactManifest, ReleaseIndex

load_builtin_adapters()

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
MEDLINE = """
PMID- 111
OWN - NLM
TI  - Anchor in vivo study with a title that wraps onto a 
      second line.
AB  - BACKGROUND: Why. RESULTS: What 
      happened.
FAU - Doe, Jane

PMID- 222
TI  - Positive paper.
AB  - Plain abstract.

PMID- 333
TI  - Negative without abstract
"""


def test_medline_parsing_and_rendering(tmp_path):
    path = tmp_path / "batch.txt"
    path.write_text(MEDLINE)
    records = pubmed.parse_medline(path)
    assert records["111"] == {
        "TI": "Anchor in vivo study with a title that wraps onto a second line.",
        "AB": "BACKGROUND: Why. RESULTS: What happened.",
    }
    assert pubmed.render_medline(records["333"]) == "Title: Negative without abstract\n\nAbstract:"


def test_corrupt_efetch_bodies_are_rejected(tmp_path):
    path = tmp_path / "batch.txt"
    path.write_text(MEDLINE)
    pubmed.check_medline(path)
    # Observed failures: a proxy error appended after a cut record, and an HTML page spliced in.
    path.write_text(
        MEDLINE + "AB  - Cut off mid\n+Error%3A+CEFetchPApplication%3A%3Aproxy_stream()\n"
    )
    with pytest.raises(CorruptDownload, match="proxy_stream"):
        pubmed.check_medline(path)
    path.write_text(MEDLINE + "      background-image: url(x);\n    .usa-list:last-child{\n")
    with pytest.raises(CorruptDownload):
        pubmed.check_medline(path)

    xml = tmp_path / "batch.xml"
    xml.write_text("<PubmedArticleSet><PubmedArticle/></PubmedArticleSet>")
    pubmed.check_xml(xml)
    xml.write_text("<PubmedArticleSet><PubmedArticle/>Error: proxy_stream()")
    with pytest.raises(CorruptDownload, match="malformed"):
        pubmed.check_xml(xml)


def test_efetch_batches_are_deterministic_posts():
    pmids = ["30", "4", "1200"] + [str(i) for i in range(5000, 6100)]
    batches = pubmed.efetch_batches(pmids, rettype="medline", prefix="medline")
    assert [len(batch.post_data.split("id=")[1].split("&")[0].split(",")) for batch in batches] == [
        1000,
        103,
    ]
    assert batches[0].post_data.split("id=")[1].startswith("4,30,1200,5000")
    assert "rettype=medline" in batches[0].post_data and batches[0].key.startswith("medline/")
    assert batches == pubmed.efetch_batches(
        list(reversed(pmids)), rettype="medline", prefix="medline"
    )
    assert all(batch.url == pubmed.EFETCH and batch.max_workers for batch in batches)


def _doc(doc_id, kind, original, text):
    return {
        "doc_id": doc_id,
        "dataset_setting": "mesh_v8b",
        "source": "mesh_pos[D1:Heading Name]",
        "document_kind": kind,
        "original_document_id": original,
        "text": text,
        "section_title": "",
    }


@pytest.fixture
def mesh_fixture(tmp_path, monkeypatch):
    efetch = tmp_path / "efetch.txt"
    efetch.write_text(MEDLINE)
    monkeypatch.setattr(pubmed, "EFETCH", efetch.as_uri())
    pmid_map = tmp_path / "map.json"
    pmid_map.write_text(json.dumps({"9001": "222"}))
    documents = [
        _doc(
            "mesh_v8b:split:dev_in:anchor:111",
            "anchor",
            "111",
            "Title: S2 anchor text\n\nAbstract: differs",
        ),
        _doc(
            "mesh_v8b:mesh_pos[D1:Heading Name]:title+abstract:candidate:9001",
            "title+abstract",
            "9001",
            "S2 positive",
        ),
        _doc(
            "mesh_v8b:mesh_neg[D1:Heading Name]:title+abstract:candidate:pmid_333",
            "title+abstract",
            "pmid_333",
            "S2 negative",
        ),
    ]
    candidates = json.dumps(
        [
            {"doc_id": documents[2]["doc_id"], "label": 0},
            {"doc_id": documents[1]["doc_id"], "label": 1},
        ],
        separators=(",", ":"),
    )
    rows = [
        {
            "row_id": "queue:dev_in:111:mesh_pos[D1:Heading Name]:9001",
            "query_id": "111",
            "doc_id": documents[0]["doc_id"],
            "candidates": candidates,
            "split": "dev_in",
        }
    ]
    return {"tmp": tmp_path, "map": pmid_map, "documents": documents, "rows": rows}


def test_mesh_derived_release_round_trip(mesh_fixture):
    tmp, documents, rows = mesh_fixture["tmp"], mesh_fixture["documents"], mesh_fixture["rows"]
    adapter = get_adapter("mesh")
    source = tmp / "source"
    write_query_records(
        source, [row | {"dataset_setting": "mesh_v8b"} for row in rows], list(QUERY_POLICIES)
    )
    write_document_store(source, documents, list(DOCUMENT_POLICIES))

    def fetch(ups):
        return fetch_upstream(ups, tmp / "publish_cache", {"mesh_pmid_map": mesh_fixture["map"]})

    references = adapter.references(fetch, "filtering_queue_mesh_v8b_v2", rows, documents)
    assert references["documents"][REFERENCE_COLUMN] == {
        documents[0]["doc_id"]: "111",
        documents[1]["doc_id"]: "222",
        documents[2]["doc_id"]: "333",
    }
    overrides = adapter.derived_texts(
        fetch, "filtering_queue_mesh_v8b_v2", rows, documents, references
    )
    release = tmp / "release"
    artifact_dir = release / "artifacts" / "filtering_queue_mesh_v8b_v2" / "base"
    manifest = export_artifact(
        source,
        artifact_dir,
        dataset="filtering_queue_mesh_v8b_v2",
        variant="base",
        adapter="mesh",
        collection_version="v0",
        source_version="v2/r4",
        query_policies=QUERY_POLICIES,
        document_policies=DOCUMENT_POLICIES,
        document_references=references["documents"],
        text_overrides=overrides,
        notes=list(adapter.release_notes),
        public_id=adapter.public_id,
    )
    assert ArtifactManifest.read(artifact_dir / "artifact.json").notes == [mesh.RELEASE_NOTE]
    for path in artifact_dir.iterdir():
        assert b"Heading Name" not in path.read_bytes(), path.name
    ReleaseIndex("test", "v0", False, [release_artifact(release, artifact_dir, manifest)]).write(
        release
    )
    out = tmp / "out"
    assert (
        main(["--cache", str(tmp / "cache"), "pull", "--release", str(release), "--out", str(out)])
        == 0
    )
    root = out / "filtering_queue_mesh_v8b_v2" / "base"
    assert json.loads((root / "stats.json").read_text())["parity"] == "exact"
    rebuilt = {
        row["doc_id"]: (row["source"], row["text"]) for row in read_document_store(root).to_pylist()
    }
    assert rebuilt == {
        documents[0]["doc_id"]: (
            "mesh_pos[D1]",
            "Title: Anchor in vivo study with a title that wraps onto a second line.\n\n"
            "Abstract: BACKGROUND: Why. RESULTS: What happened.",
        ),
        "mesh_v8b:mesh_pos[D1]:title+abstract:candidate:9001": (
            "mesh_pos[D1]",
            "Title: Positive paper.\n\nAbstract: Plain abstract.",
        ),
        "mesh_v8b:mesh_neg[D1]:title+abstract:candidate:pmid_333": (
            "mesh_pos[D1]",
            "Title: Negative without abstract\n\nAbstract:",
        ),
    }
    [row] = read_query_records(root).to_pylist()
    assert row["row_id"] == "queue:dev_in:111:mesh_pos[D1]:9001"
    assert [candidate["doc_id"] for candidate in json.loads(row["candidates"])] == [
        "mesh_v8b:mesh_neg[D1]:title+abstract:candidate:pmid_333",
        "mesh_v8b:mesh_pos[D1]:title+abstract:candidate:9001",
    ]


def test_descriptor_names_are_stripped_from_ids():
    assert mesh.strip_descriptor_names(
        "mesh_neg[D000067128:Carcinoma, Renal Cell]:title+abstract:candidate:1"
    ) == ("mesh_neg[D000067128]:title+abstract:candidate:1")
    assert (
        mesh.strip_descriptor_names('[{"doc_id":"x:mesh_pos[D1:A (b) - c]:y","label":1}]')
        == '[{"doc_id":"x:mesh_pos[D1]:y","label":1}]'
    )
    assert (
        mesh.strip_descriptor_names("mesh_v8b:split:dev_in:anchor:111")
        == "mesh_v8b:split:dev_in:anchor:111"
    )


def test_id_rewrite_must_keep_ids_unique(mesh_fixture):
    tmp, documents, rows = mesh_fixture["tmp"], mesh_fixture["documents"], mesh_fixture["rows"]
    clash = documents[1] | {
        "doc_id": "mesh_v8b:mesh_pos[D1:Other Name]:title+abstract:candidate:9001"
    }
    source = tmp / "clash"
    write_query_records(
        source, [row | {"dataset_setting": "mesh_v8b"} for row in rows], list(QUERY_POLICIES)
    )
    write_document_store(source, documents + [clash], list(DOCUMENT_POLICIES))
    with pytest.raises(ExportError, match="duplicate 'doc_id'"):
        export_artifact(
            source,
            tmp / "clash_out",
            dataset="filtering_queue_mesh_v8b_v2",
            variant="base",
            adapter="mesh",
            collection_version="v0",
            source_version="v2/r4",
            query_policies=QUERY_POLICIES,
            document_policies=DOCUMENT_POLICIES,
            public_id=get_adapter("mesh").public_id,
        )


def test_mesh_reference_requires_a_pmid_for_every_corpus_id(mesh_fixture):
    document = mesh_fixture["documents"][1] | {"original_document_id": "424242"}
    with pytest.raises(UpstreamReferenceError):
        mesh.document_pmid(document, {"9001": "222"})


def test_text_overrides_must_cover_every_row(mesh_fixture):
    tmp, documents, rows = mesh_fixture["tmp"], mesh_fixture["documents"], mesh_fixture["rows"]
    source = tmp / "source2"
    write_query_records(
        source, [row | {"dataset_setting": "mesh_v8b"} for row in rows], list(QUERY_POLICIES)
    )
    write_document_store(source, documents, list(DOCUMENT_POLICIES))
    with pytest.raises(ExportError, match="misses 2 rows"):
        export_artifact(
            source,
            tmp / "out",
            dataset="filtering_queue_mesh_v8b_v2",
            variant="base",
            adapter="mesh",
            collection_version="v0",
            source_version="v2/r4",
            query_policies=QUERY_POLICIES,
            document_policies=DOCUMENT_POLICIES,
            text_overrides={"documents": {"text": {documents[0]["doc_id"]: "x"}}},
        )
