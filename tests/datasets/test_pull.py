from __future__ import annotations

import json

import pytest

from conftest import DOC_TEXT, ToyAdapter, write_upstream
from specter3.datasets.adapters import register, unregister
from specter3.datasets.cli import main
from specter3.datasets.formatted import (
    read_document_store,
    read_query_records,
    write_document_store,
)
from specter3.datasets.manifest import ReleaseIndex
from specter3.datasets.release import Release, SelectionError, select_splits


def _pull(toy_release, *extra):
    out = toy_release["tmp"] / "out"
    cache = toy_release["tmp"] / "cache"
    code = main(
        [
            "--cache",
            str(cache),
            "pull",
            "--release",
            str(toy_release["release"]),
            "--out",
            str(out),
            *extra,
        ]
    )
    return code, out


def test_pull_reconstructs_exact_parity(toy_release, toy_adapter):
    code, out = _pull(toy_release)
    assert code == 0
    root = out / "toy_dataset" / "base"
    queries = read_query_records(root).to_pylist()
    assert sorted(row["row_id"] for row in queries) == ["r1", "r2", "r3"]
    assert {row["split"] for row in queries} == {"dev", "test"}
    documents = read_document_store(root)
    assert "metadata" not in documents.column_names
    assert (
        dict(zip(documents.column("doc_id").to_pylist(), documents.column("text").to_pylist()))
        == DOC_TEXT
    )
    stats = json.loads((root / "stats.json").read_text())
    assert stats["parity"] == "exact"
    assert stats["contract_passed"] is True
    verify_code = main(
        [
            "--cache",
            str(toy_release["tmp"] / "cache"),
            "verify",
            str(root),
            "--release",
            str(toy_release["release"]),
            "--target",
            "toy_dataset:base",
        ]
    )
    assert verify_code == 0


def test_upstream_drift_fails_by_default(toy_release):
    drifted = write_upstream(
        toy_release["tmp"] / "drifted" / "toy_source.json",
        doc_text=DOC_TEXT | {"d2": "Title: Unrelated\n\nAbstract: Revised record."},
    )
    adapter = register(ToyAdapter(drifted))
    try:
        code, out = _pull(toy_release)
        assert code == 1
        assert not (out / "toy_dataset" / "base").exists()
        report = json.loads((out / "toy_dataset" / "base.discrepancies.json").read_text())
        assert report["counts"] == {"documents.text.changed": 1}

        code, out = _pull(toy_release, "--allow-partial")
        assert code == 0
        root = out / "toy_dataset" / "base"
        assert [row["row_id"] for row in read_query_records(root).to_pylist()] == ["r3"]
        stats = json.loads((root / "stats.json").read_text())
        assert stats["parity"] == "partial"
        assert stats["dropped"] == {"query_records": 2, "documents": 1}
        assert json.loads((root / "manifest.json").read_text())["parity"] == "partial"
    finally:
        unregister(adapter.name)


def _verify(toy_release, root, *extra):
    return main(
        [
            "--cache",
            str(toy_release["tmp"] / "cache"),
            "verify",
            str(root),
            "--release",
            str(toy_release["release"]),
            "--target",
            "toy_dataset:base",
            *extra,
        ]
    )


class PartialByDefaultAdapter(ToyAdapter):
    partial_by_default = True


def test_partial_by_default_adapter_writes_matching_rows(toy_release, capsys):
    drifted = write_upstream(
        toy_release["tmp"] / "drifted" / "toy_source.json",
        doc_text=DOC_TEXT | {"d2": "Title: Unrelated\n\nAbstract: Revised record."},
    )
    adapter = register(PartialByDefaultAdapter(drifted))
    try:
        code, out = _pull(toy_release, "--exact")
        assert code == 1
        assert not (out / "toy_dataset" / "base").exists()
        assert "rerun without --exact" in capsys.readouterr().err

        code, out = _pull(toy_release)
        assert code == 0
        root = out / "toy_dataset" / "base"
        assert [row["row_id"] for row in read_query_records(root).to_pylist()] == ["r3"]
        assert json.loads((root / "manifest.json").read_text())["parity"] == "partial"
        assert "written partially by default; --exact fails instead" in capsys.readouterr().out

        assert _verify(toy_release, root) == 0
        assert "OK, PARTIAL (written without 2 rows, 1 documents" in capsys.readouterr().out

    finally:
        unregister(adapter.name)


def test_verify_rejects_a_partial_copy_with_changed_text(toy_release, capsys):
    drifted = write_upstream(
        toy_release["tmp"] / "drifted" / "toy_source.json",
        doc_text=DOC_TEXT | {"d2": "Title: Unrelated\n\nAbstract: Revised record."},
    )
    adapter = register(ToyAdapter(drifted))
    try:
        code, out = _pull(toy_release, "--allow-partial")
        assert code == 0
        root = out / "toy_dataset" / "base"
        assert _verify(toy_release, root) == 0
        store = read_document_store(root)
        rows = store.to_pylist()
        rows[0]["text"] = "tampered"
        write_document_store(root, rows, store.column_names)
        capsys.readouterr()
        assert _verify(toy_release, root) == 1
        assert "MISMATCH (written with --allow-partial)" in capsys.readouterr().out
    finally:
        unregister(adapter.name)


def test_allow_partial_and_exact_are_exclusive(toy_release):
    with pytest.raises(SystemExit) as error:
        _pull(toy_release, "--allow-partial", "--exact")
    assert error.value.code == 2


def test_missing_upstream_record_is_a_discrepancy(toy_release):
    missing = write_upstream(
        toy_release["tmp"] / "missing" / "toy_source.json",
        doc_text={key: value for key, value in DOC_TEXT.items() if key != "d4"},
    )
    adapter = register(ToyAdapter(missing))
    try:
        code, out = _pull(toy_release)
        assert code == 1
        report = json.loads((out / "toy_dataset" / "base.discrepancies.json").read_text())
        assert report["counts"] == {"documents.text.missing": 1}
    finally:
        unregister(adapter.name)


def test_user_supplied_prerequisite_is_reported(toy_release, capsys):
    adapter = register(ToyAdapter(toy_release["upstream"], user_supplied=True))
    try:
        code, _ = _pull(toy_release)
        assert code == 2
        assert "--source toy_source=" in capsys.readouterr().err
        code, _ = _pull(toy_release, "--source", f"toy_source={toy_release['upstream']}")
        assert code == 0
    finally:
        unregister(adapter.name)


def test_unavailable_adapter_is_reported(toy_release, capsys):
    code, _ = _pull(toy_release)
    assert code == 2
    assert "adapter 'toy' is not in this version" in capsys.readouterr().err


def test_select_splits(toy_release):
    index = ReleaseIndex.from_json(
        json.loads((toy_release["release"] / "release.json").read_text())
    )
    release = Release.from_reconstruction_index(index)

    def targets(*args, **kwargs):
        return [item.split.target for item in select_splits(release, *args, **kwargs)]

    assert targets([]) == ["toy_dataset:base"]
    assert targets(["toy_dataset:base"]) == ["toy_dataset:base"]
    assert targets(["toy_dataset"], ["base"]) == ["toy_dataset:base"]
    assert [item.explicit for item in select_splits(release, [])] == [False]
    assert [item.explicit for item in select_splits(release, ["toy_dataset"])] == [True]
    with pytest.raises(SelectionError, match="unknown part"):
        select_splits(release, ["other"])
    with pytest.raises(SelectionError, match="no matching split"):
        select_splits(release, ["toy_dataset:gpt"])
    with pytest.raises(SelectionError, match="no matching split"):
        select_splits(release, ["toy_dataset"], ["gpt"])


def test_s3_release_is_mirrored_with_the_aws_cli(tmp_path, monkeypatch):
    from specter3.datasets import sources

    calls = []
    monkeypatch.setattr(sources.shutil, "which", lambda name: "/usr/bin/aws")
    monkeypatch.setattr(sources.subprocess, "run", lambda command, check: calls.append(command))
    source = sources.open_source("s3://bucket/release/v1/", tmp_path)
    assert calls[0][:3] == ["aws", "s3", "sync"] and calls[0][4] == "s3://bucket/release/v1"
    assert source.base == calls[0][5] and source.location == "s3://bucket/release/v1/"
    monkeypatch.setattr(sources.shutil, "which", lambda name: None)
    with pytest.raises(sources.ReleaseError, match="AWS CLI"):
        sources.open_source("s3://bucket/release/v1", tmp_path)


def test_user_supplied_file_is_checked_before_any_work(toy_release, capsys):
    import dataclasses

    adapter = ToyAdapter(toy_release["upstream"], user_supplied=True)
    adapter.upstream_files = (
        dataclasses.replace(adapter.upstream_files[0], instructions="Get it from the provider."),
    )
    register(adapter)
    wrong = toy_release["tmp"] / "wrong.json"
    wrong.write_text("{}")
    try:
        # Pulling the whole release skips a part without its file (nothing written: exit 2) and
        # fails one with a wrong file (exit 1); naming the part makes either a usage error.
        absent = toy_release["tmp"] / "absent.json"
        cases = [
            ([], "pass --source toy_source=", 2),
            (["--source", f"toy_source={absent}"], "does not exist", 1),
            (["--source", f"toy_source={wrong}"], "is not the expected toy_source.json", 1),
            (["toy_dataset"], "pass --source toy_source=", 2),
            (["toy_dataset", "--source", f"toy_source={wrong}"], "is not the expected", 2),
        ]
        for extra, message, expected in cases:
            code, out = _pull(toy_release, *extra)
            err = capsys.readouterr().err
            assert code == expected
            assert message in err and "Get it from the provider." in err
            assert not out.exists()
            assert not (toy_release["tmp"] / "cache" / "upstream").exists()
    finally:
        unregister(adapter.name)


def test_failed_targets_are_summarized(toy_release, capsys):
    missing = write_upstream(
        toy_release["tmp"] / "missing" / "toy_source.json",
        doc_text={key: value for key, value in DOC_TEXT.items() if key != "d4"},
    )
    adapter = register(ToyAdapter(missing))
    try:
        code, _ = _pull(toy_release)
        assert code == 1
        assert (
            "1 of 1 targets failed and were not written:\n  - toy_dataset:base"
            in capsys.readouterr().err
        )
    finally:
        unregister(adapter.name)
