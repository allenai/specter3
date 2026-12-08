from __future__ import annotations

import dataclasses
import gzip
import io
import json
import zipfile
from pathlib import Path

import pytest

from specter3.datasets.adapters import belb, get_adapter, load_builtin_adapters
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

DATASET = "belb_entity_linking"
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
    "document_kind": "copy",
    "text": "sha256",
    "metadata": "drop",
}

# Synthetic PubTator: the title holds a U+200E mark, the second annotation's
# start offset is one character early, and PMID 300 is in no split file.
PUBTATOR = (
    "100|t|Gene X‎study\n"
    "100|a|Gene X binds protein Y.\n"
    "100\t0\t6\tGene X\tT103\tUMLS:C0000001\n"
    "100\t19\t25\tbinds\tT038\tUMLS:C0000002\n"
    "\n"
    "200|t|Fever\n"
    "200|a|Fever in kids.\n"
    "200\t15\t19\tkids\tT098\tUMLS:C0000003\n"
    "\n"
    "300|t|Ignored\n"
    "300|a|Not in a split.\n"
    "300\t0\t7\tIgnored\tT000\tUMLS:C0000009\n"
    "\n"
)
SPLITS = {"train": "100\n", "dev": "200\n", "test": "\n"}
LONG_DEFINITION = " ".join(f"w{i}" for i in range(1, 206))


def _mrconso(cui: str, lat: str, sab: str, tty: str, text: str) -> str:
    return f"{cui}|{lat}|P|L1|PF|S1|Y|A1||||{sab}|{tty}|code|{text}|0|N|256|\n"


def _mrdef(cui: str, sab: str, definition: str) -> str:
    return f"{cui}|A1|AT1||{sab}|{definition}|N||\n"


MRCONSO = "".join(
    [
        _mrconso("C0000001", "ENG", "MSH", "PT", "Gene X"),
        _mrconso("C0000001", "ENG", "MSH", "SY", "gene x"),
        _mrconso("C0000001", "ENG", "NCI", "PN", "Gene-X protein"),
        _mrconso("C0000001", "ENG", "MTH", "PN", "GX"),
        _mrconso("C0000001", "FRE", "MSHFRE", "PN", "G"),
        _mrconso("C0000002", "ENG", "CSP", "PT", "binding"),
        _mrconso("C0000002", "ENG", "CSP", "SY", "Binds"),
        _mrconso("C0000003", "ENG", "MTH", "PN", "Child"),
        *(
            _mrconso("C0000003", "ENG", "MSH", "SY", name)
            for name in ("Youngster", "Kids", "Kid", "Minor", "Juvenile")
        ),
        _mrconso("C0000003", "ENG", "MSH", "SY", "Children"),
        _mrconso("C0000003", "ENG", "SNOMEDCT_US", "SY", "child (person)"),
        _mrconso("C0000099", "ENG", "MSH", "PN", "Unused"),
    ]
)
MRDEF = "".join(
    [
        _mrdef("C0000001", "NCI", "A gene."),
        _mrdef("C0000001", "MSH", "A gene that binds things."),
        _mrdef("C0000002", "CSP", "A much longer definition of binding."),
        _mrdef("C0000002", "CSP", "  Joining   two things. "),
        _mrdef("C0000003", "NCI", LONG_DEFINITION),
    ]
)

QUERY_TEXT = {
    "belb:medmentions_st21pv:train:mention:100:0": "Context:\n[MS] Gene X [ME] study\nGene X binds protein Y.",
    "belb:medmentions_st21pv:train:mention:100:1": "Context:\nGene X study\nGene X [MS] binds [ME] protein Y.",
    "belb:medmentions_st21pv:dev:mention:200:0": "Context:\nFever\nFever in [MS] kids [ME].",
}
GOLD = {
    "belb:medmentions_st21pv:train:mention:100:0": "C0000001",
    "belb:medmentions_st21pv:train:mention:100:1": "C0000002",
    "belb:medmentions_st21pv:dev:mention:200:0": "C0000003",
}
CONCEPT_TEXT = {
    "C0000001": "Preferred name: GX\nDefinition: A gene that binds things.\nAliases: Gene X; Gene-X protein",
    "C0000002": "Preferred name: Binds\nDefinition: Joining two things.\nAliases: binding",
    "C0000003": "Preferred name: Child\nDefinition: "
    + " ".join(f"w{i}" for i in range(1, 201))
    + "\nAliases: Children; Juvenile; Kid; Kids; Minor",
}


def _gz(text: str) -> bytes:
    return gzip.compress(text.encode("utf-8"))


def write_fake_umls(path: Path) -> Path:
    """Same nested layout as umls-2017AA-full.zip; MRCONSO is split mid-line across .aa/.ab."""
    raw = MRCONSO.encode("utf-8")
    cut = raw.index(b"Kids") + 2
    inner = io.BytesIO()
    with zipfile.ZipFile(inner, "w", zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("2017AA/META/", "")
        archive.writestr("2017AA/META/MRCUI.RRF.gz", _gz("unused\n"))
        archive.writestr("2017AA/META/MRDEF.RRF.gz", _gz(MRDEF))
        archive.writestr("2017AA/META/MRCONSO.RRF.aa.gz", gzip.compress(raw[:cut]))
        archive.writestr("2017AA/META/MRSAB.RRF.gz", _gz("unused\n"))
        archive.writestr("2017AA/META/MRCONSO.RRF.ab.gz", gzip.compress(raw[cut:]))
        archive.writestr("2017AA/META/MRSTY.RRF.gz", _gz("unused\n"))
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("2017AA-full/", "")
        archive.writestr("2017AA-full/2017aa-1-meta.nlm", inner.getvalue())
        archive.writestr("2017AA-full/2017aa-2-meta.nlm", b"")
        archive.writestr("2017AA-full/README.txt", "synthetic")
    return path


def _pin(upstream, path: Path):
    return dataclasses.replace(
        upstream, url=path.as_uri(), sha256=file_sha256(path), size=path.stat().st_size
    )


@pytest.fixture
def belb_upstream(tmp_path, monkeypatch):
    upstream = tmp_path / "upstream"
    upstream.mkdir()
    corpus = upstream / "corpus_pubtator.txt.gz"
    corpus.write_bytes(_gz(PUBTATOR))
    splits = {}
    for split, text in SPLITS.items():
        path = upstream / f"corpus_pubtator_pmids_{belb.SPLIT_FILES[split]}.txt"
        path.write_text(text)
        splits[split] = _pin(belb.SPLIT_PMIDS[split], path)
    umls = write_fake_umls(upstream / "umls-2017AA-full.zip")
    pinned_umls = dataclasses.replace(belb.UMLS, sha256=file_sha256(umls), size=umls.stat().st_size)
    pinned_corpus = _pin(belb.CORPUS, corpus)
    monkeypatch.setattr(belb, "CORPUS", pinned_corpus)
    monkeypatch.setattr(belb, "SPLIT_PMIDS", splits)
    monkeypatch.setattr(belb, "UMLS", pinned_umls)
    adapter = get_adapter("belb")
    monkeypatch.setattr(adapter, "upstream_files", (pinned_corpus, *splits.values(), pinned_umls))
    return {
        "adapter": adapter,
        "umls": umls,
        "files": {pinned_corpus.key: corpus, pinned_umls.key: umls}
        | {
            up.key: upstream / f"corpus_pubtator_pmids_{belb.SPLIT_FILES[split]}.txt"
            for split, up in splits.items()
        },
    }


def _source_rows():
    rows = []
    for index, (query_id, gold) in enumerate(GOLD.items()):
        negative = "C0000003" if gold != "C0000003" else "C0000001"
        candidates = sorted(
            [
                {"doc_id": f"belb:umls:{gold}", "label": 1},
                {"doc_id": f"belb:umls:{negative}", "label": 0},
            ],
            key=lambda c: c["doc_id"],
        )
        rows.append(
            {
                "row_id": f"r{index}",
                "query_id": query_id,
                "query_text": QUERY_TEXT[query_id],
                "candidates": json.dumps(candidates, separators=(",", ":")),
                "dataset_setting": DATASET,
                "split": query_id.split(":")[2],
            }
        )
    documents = [
        {
            "doc_id": f"belb:umls:{cui}",
            "dataset_setting": DATASET,
            "document_kind": "positive",
            "text": text,
            "metadata": json.dumps({"candidate": {"preferred_name": "restricted"}}),
        }
        for cui, text in CONCEPT_TEXT.items()
    ]
    return rows, documents


def test_belb_text_recipes_are_pinned(belb_upstream):
    resolver = belb_upstream["adapter"].open(belb_upstream["files"], None)
    for query_id, text in QUERY_TEXT.items():
        assert resolver.query_text("query_text", {"query_id": query_id}) == text
    for cui, text in CONCEPT_TEXT.items():
        assert resolver.document_text("text", {"doc_id": f"belb:umls:{cui}"}) == text
    # Concepts outside the MedMentions split documents are never loaded.
    assert set(resolver.concepts) == {"C0000001", "C0000002", "C0000003"}
    assert (
        resolver.query_text("query_text", {"query_id": "belb:medmentions_st21pv:dev:mention:100:0"})
        is None
    )
    assert (
        resolver.query_text(
            "query_text", {"query_id": "belb:medmentions_st21pv:train:mention:100:9"}
        )
        is None
    )


def test_belb_zip_walker_streams_nested_members(belb_upstream):
    with zipfile.ZipFile(belb_upstream["umls"]) as archive, archive.open(belb.META_ARCHIVE) as meta:
        concepts = belb.read_umls_concepts(meta, ["C0000003", "C0000099"])
    assert concepts["C0000003"].names == {
        "Child",
        "Children",
        "Juvenile",
        "Kid",
        "Kids",
        "Minor",
        "Youngster",
        "child (person)",
    }
    assert concepts["C0000099"].text() == "Preferred name: Unused"


def test_belb_publish_pull_exact_parity(tmp_path, belb_upstream, capsys):
    rows, documents = _source_rows()
    source = tmp_path / "source"
    write_query_records(source, rows, list(QUERY_POLICIES))
    write_document_store(source, documents, list(DOCUMENT_POLICIES))
    release = tmp_path / "release"
    artifact_dir = release / "artifacts" / DATASET / "base"
    manifest = export_artifact(
        source,
        artifact_dir,
        dataset=DATASET,
        variant="base",
        adapter="belb",
        collection_version="v0",
        source_version="v8",
        query_policies=QUERY_POLICIES,
        document_policies=DOCUMENT_POLICIES,
        upstream=[upstream.to_json() for upstream in belb_upstream["adapter"].upstream_files],
    )
    ReleaseIndex("test", "v0", False, [release_artifact(release, artifact_dir, manifest)]).write(
        release
    )
    out = tmp_path / "out"
    pull = [
        "--cache",
        str(tmp_path / "cache"),
        "pull",
        "--release",
        str(release),
        "--out",
        str(out),
    ]

    assert main(pull) == 2
    assert "pass --source umls_2017aa=/path/to/umls-2017AA-full.zip" in capsys.readouterr().err

    assert main([*pull, "--source", f"umls_2017aa={belb_upstream['umls']}"]) == 0
    assert "exact parity" in capsys.readouterr().out
    root = out / DATASET / "base"
    rebuilt_queries = {
        row["query_id"]: row["query_text"] for row in read_query_records(root).to_pylist()
    }
    rebuilt_documents = read_document_store(root).to_pylist()
    assert rebuilt_queries == QUERY_TEXT
    assert {row["doc_id"]: row["text"] for row in rebuilt_documents} == {
        f"belb:umls:{cui}": text for cui, text in CONCEPT_TEXT.items()
    }
    assert "metadata" not in rebuilt_documents[0]
    assert json.loads((root / "stats.json").read_text())["parity"] == "exact"
