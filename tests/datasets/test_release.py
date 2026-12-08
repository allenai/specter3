"""Release manifest, Hub resolution and the hosted + rebuilt pull, against a local fixture release."""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from types import SimpleNamespace

import pytest
from conftest import DOC_TEXT, HOSTED_SPLITS, ToyAdapter

from specter3.datasets import sources
from specter3.datasets.adapters import register, unregister
from specter3.datasets.cli import main
from specter3.datasets.formatted import read_document_store
from specter3.datasets.release import Release, ReleaseError, SelectionError, select_splits


@pytest.fixture
def toy(full_release):
    adapter = register(ToyAdapter(full_release["upstream"]))
    yield adapter
    unregister(adapter.name)


@pytest.fixture
def toy_user_supplied(full_release):
    adapter = register(ToyAdapter(full_release["upstream"], user_supplied=True))
    yield adapter
    unregister(adapter.name)


def run(full_release, command, *extra, release=None):
    cache = full_release["tmp"] / "cache"
    release = release or str(full_release["release"])
    return main(["--cache", str(cache), command, *extra, "--release", release])


def pull(full_release, *extra, release=None):
    out = full_release["tmp"] / "out"
    return run(full_release, "pull", "--out", str(out), *extra, release=release), out


def same_files(left: Path, right: Path) -> bool:
    names = sorted(path.relative_to(left) for path in left.rglob("*") if path.is_file())
    other = sorted(path.relative_to(right) for path in right.rglob("*") if path.is_file())
    return names == other and all(
        (left / name).read_bytes() == (right / name).read_bytes() for name in names
    )


def test_list_shows_hosted_and_rebuilt_parts(full_release, toy_user_supplied, capsys):
    assert run(full_release, "list") == 0
    out = capsys.readouterr().out
    hosted = next(line for line in out.splitlines() if line.strip().startswith("toy_hosted"))
    rebuilt = next(line for line in out.splitlines() if line.strip().startswith("toy_dataset"))
    assert "hosted" in hosted and "train, dev" in hosted and "KB" in hosted
    assert "rebuilt" in rebuilt and "--source toy_source=/path/to/toy_source.json" in rebuilt


class GatedToyAdapter(ToyAdapter):
    def access_pages(self, part):
        return ("https://huggingface.co/datasets/owner/toy",)


def test_list_names_gated_datasets_and_their_pages(full_release, capsys):
    adapter = register(GatedToyAdapter(full_release["upstream"]))
    try:
        assert run(full_release, "list") == 0
    finally:
        unregister(adapter.name)
    out = capsys.readouterr().out
    rebuilt = next(line for line in out.splitlines() if line.strip().startswith("toy_dataset"))
    assert "a Hugging Face login with access to its gated dataset (see below)" in rebuilt
    gated = out.split("\ngated: ", 1)[1]
    assert "request access" in gated and "hf auth login" in gated
    assert "https://huggingface.co/datasets/owner/toy  toy_dataset" in gated


def test_list_without_gated_parts_has_no_gated_section(full_release, toy, capsys):
    assert run(full_release, "list") == 0
    assert "gated:" not in capsys.readouterr().out


def test_pull_writes_hosted_and_rebuilt_parts_into_one_layout(full_release, toy, capsys):
    code, out = pull(full_release)
    assert code == 0, capsys.readouterr().err
    for split in HOSTED_SPLITS:
        assert same_files(
            out / "toy_hosted" / split, full_release["release"] / "data" / "toy_hosted" / split
        )
    rebuilt = out / "toy_dataset" / "eval"
    documents = read_document_store(rebuilt)
    assert (
        dict(zip(documents.column("doc_id").to_pylist(), documents.column("text").to_pylist()))
        == DOC_TEXT
    )
    manifest = json.loads((rebuilt / "manifest.json").read_text())
    assert manifest["parity"] == "exact"
    assert (
        manifest["generation"]["part"] == "toy_dataset"
        and manifest["generation"]["split"] == "eval"
    )
    assert "3 written, 0 skipped, 0 failed" in capsys.readouterr().out

    # The whole output, and each split on its own, verify without the data being fetched again.
    shutil.rmtree(full_release["tmp"] / "cache" / "releases")
    shutil.rmtree(full_release["tmp"] / "cache" / "upstream")
    assert run(full_release, "verify", str(out)) == 0
    assert run(full_release, "verify", str(out / "toy_hosted" / "dev")) == 0
    assert run(full_release, "verify", str(rebuilt)) == 0
    assert not (full_release["tmp"] / "cache" / "releases" / "data").exists()
    assert not (full_release["tmp"] / "cache" / "upstream").exists()


def test_rerun_reuses_the_cache_and_the_output(full_release, toy, capsys):
    assert pull(full_release)[0] == 0
    capsys.readouterr()
    assert pull(full_release)[0] == 0
    assert "toy_hosted:train: hosted, already up to date" in capsys.readouterr().out


def test_hosted_checksum_mismatch_fails_that_split_only(full_release, toy, capsys):
    tampered = full_release["release"] / "data" / "toy_hosted" / "dev" / "stats.json"
    tampered.write_text(tampered.read_text() + " ")
    code, out = pull(full_release)
    err = capsys.readouterr().err
    assert code == 1
    assert "toy_hosted:dev: FAILED" in err and "1 of 3 targets failed" in err
    assert not (out / "toy_hosted" / "dev").exists()
    assert not (out / "toy_hosted" / ".dev.partial").exists()
    assert (out / "toy_hosted" / "train").is_dir() and (out / "toy_dataset" / "eval").is_dir()


def test_hosted_only_skips_upstream_downloads(full_release, toy, capsys):
    code, out = pull(full_release, "--hosted-only")
    assert code == 0
    assert sorted(path.name for path in (out / "toy_hosted").iterdir()) == ["dev", "train"]
    assert not (out / "toy_dataset").exists()
    assert not (full_release["tmp"] / "cache" / "upstream").exists()
    code, _ = pull(full_release, "--hosted-only", "toy_dataset")
    assert code == 2
    assert "not hosted" in capsys.readouterr().err


def test_one_split_of_one_part(full_release, toy):
    code, out = pull(full_release, "toy_hosted:dev")
    assert code == 0
    assert [path.name for path in out.iterdir()] == ["toy_hosted"]
    assert [path.name for path in (out / "toy_hosted").iterdir()] == ["dev"]
    code, out = pull(full_release, "toy_hosted", "--split", "train")
    assert sorted(path.name for path in (out / "toy_hosted").iterdir()) == ["dev", "train"]


def test_missing_user_file_skips_that_part_only(full_release, toy_user_supplied, capsys):
    code, out = pull(full_release)
    captured = capsys.readouterr()
    assert code == 0
    assert (
        "toy_dataset:eval: SKIPPED, needs toy upstream JSON; pass --source toy_source="
        in captured.err
    )
    assert "2 written, 1 skipped, 0 failed" in captured.out
    assert (out / "toy_hosted" / "train").is_dir() and not (out / "toy_dataset").exists()

    # Named explicitly, the missing file is an error, as is a wrong path.
    code, _ = pull(full_release, "toy_dataset")
    assert code == 2 and "--source toy_source=" in capsys.readouterr().err
    code, _ = pull(
        full_release, "toy_dataset", "--source", f"toy_source={full_release['upstream']}x"
    )
    assert code == 2 and "does not exist" in capsys.readouterr().err


def test_wrong_user_file_fails_that_part_only(full_release, toy_user_supplied, capsys):
    wrong = full_release["tmp"] / "wrong.json"
    wrong.write_text("{}")
    code, out = pull(full_release, "--source", f"toy_source={wrong}")
    captured = capsys.readouterr()
    assert code == 1
    assert "toy_dataset:eval: FAILED, --source toy_source=" in captured.err
    assert "is not the expected toy_source.json" in captured.err
    assert "2 written, 0 skipped, 1 failed" in captured.out
    assert (out / "toy_hosted" / "dev").is_dir() and not (out / "toy_dataset").exists()
    assert not (full_release["tmp"] / "cache" / "upstream").exists()


def test_missing_user_file_can_be_added_later(full_release, toy_user_supplied):
    code, out = pull(full_release)
    assert code == 0 and not (out / "toy_dataset").exists()

    code, out = pull(full_release, "--source", f"toy_source={full_release['upstream']}")
    assert code == 0
    assert (out / "toy_dataset" / "eval" / "document_store.arrow").is_file()


def test_unknown_source_key_is_an_error(full_release, toy, capsys):
    code, out = pull(full_release, "--source", f"umls={full_release['upstream']}")
    assert code == 2
    assert "unknown --source key(s) umls" in capsys.readouterr().err
    assert not out.exists()


def test_verify_detects_changed_copies(full_release, toy, capsys):
    code, out = pull(full_release)
    assert code == 0
    (out / "toy_hosted" / "train" / "manifest.json").write_text("{}")
    assert run(full_release, "verify", str(out / "toy_hosted" / "train")) == 1
    assert "MISMATCH" in capsys.readouterr().out
    assert run(full_release, "verify", str(out / "toy_hosted" / "dev")) == 0
    capsys.readouterr()

    rebuilt = out / "toy_dataset" / "eval"
    shutil.rmtree(rebuilt / "query_records" / "dataset_setting=toy" / "split=test")
    assert run(full_release, "verify", str(rebuilt), "--json") == 1
    result = json.loads(capsys.readouterr().out)[0]
    assert result["matches"] == {"query_records": False, "documents": True}
    assert run(full_release, "verify", str(out)) == 1


def test_verify_names_a_target_for_other_layouts(full_release, toy, capsys):
    code, out = pull(full_release, "toy_hosted:dev")
    moved = full_release["tmp"] / "elsewhere"
    shutil.move(out / "toy_hosted" / "dev", moved)
    assert run(full_release, "verify", str(moved)) == 2
    assert "pass --target" in capsys.readouterr().err
    assert run(full_release, "verify", str(moved), "--target", "toy_hosted:dev") == 0


# Release manifest validation


def _manifest(full_release) -> dict:
    return json.loads(full_release["manifest"].read_text())


def test_manifest_round_trip_and_selection(full_release):
    release = Release.from_json(_manifest(full_release))
    assert [part.name for part in release.parts] == ["toy_hosted", "toy_dataset"]
    assert [split.target for split in release.splits()] == [
        "toy_hosted:train",
        "toy_hosted:dev",
        "toy_dataset:eval",
    ]
    hosted_only = select_splits(release, [], hosted_only=True)
    assert [item.split.target for item in hosted_only] == ["toy_hosted:train", "toy_hosted:dev"]
    assert [item.split.target for item in select_splits(release, [], ["dev"])] == ["toy_hosted:dev"]
    with pytest.raises(SelectionError, match="nothing to pull"):
        select_splits(release, [], ["missing"])


@pytest.mark.parametrize(
    ("edit", "message"),
    [
        (
            lambda m: m.update(schema_version="specter3_release_manifest/v9"),
            "unsupported release manifest",
        ),
        (lambda m: m["parts"][1].pop("adapter"), "needs an adapter"),
        (lambda m: m["parts"][0].update(route="mirror"), "route must be one of"),
        (
            lambda m: m["parts"][0]["splits"]["dev"]["files"].update(
                {"../escape": {"sha256": "0" * 64}}
            ),
            "stay inside",
        ),
        (lambda m: m["parts"][0]["splits"]["dev"].update(root="/abs"), "stay inside"),
        (
            lambda m: m["parts"][0]["splits"]["dev"]["files"].update({"x": {"sha256": "abc"}}),
            "needs a sha256",
        ),
        (
            lambda m: m["parts"][1]["splits"]["eval"]["files"].pop("artifact.json"),
            "needs artifact.json",
        ),
        (lambda m: m["parts"].append(m["parts"][0]), "more than once"),
        (lambda m: m["parts"][0].update(name="../up"), "invalid part name"),
    ],
)
def test_manifest_validation(full_release, edit, message):
    manifest = _manifest(full_release)
    edit(manifest)
    with pytest.raises(ReleaseError, match=message):
        Release.from_json(manifest)


# Hugging Face resolution (no network: hf_hub_download is replaced by a local copy)


@pytest.mark.parametrize(
    ("location", "repo", "revision"),
    [
        ("allenai/specter3-data@v1.0", "allenai/specter3-data", "v1.0"),
        ("hf://datasets/allenai/specter3-data@2026.12", "allenai/specter3-data", "2026.12"),
        ("hf://allenai/specter3-data", "allenai/specter3-data", "main"),
        ("allenai/specter3-data@refs/pr/1", "allenai/specter3-data", "refs/pr/1"),
    ],
)
def test_hub_locations(tmp_path, location, repo, revision):
    source = sources.open_source(location, tmp_path)
    assert isinstance(source, sources.HubSource)
    assert (source.repo_id, source.revision) == (repo, revision)
    assert source.directory.is_relative_to(tmp_path / "hub")


def test_other_locations(tmp_path, monkeypatch):
    local = tmp_path / "allenai" / "release@v1"
    local.mkdir(parents=True)
    monkeypatch.chdir(tmp_path)
    assert isinstance(sources.open_source("allenai/release@v1", tmp_path), sources.UrlSource)
    assert isinstance(
        sources.open_source("https://example.org/release", tmp_path), sources.UrlSource
    )
    with pytest.raises(ReleaseError, match="hf_repo"):
        sources.open_source("allenai/no-version", tmp_path)
    with pytest.raises(ReleaseError, match="hf_repo"):
        sources.open_source("./missing-dir", tmp_path)


@pytest.fixture
def fake_hub(full_release, monkeypatch):
    """Serve ``full_release`` as dataset repo allenai/toy at revision v1."""
    calls = []

    def download(*, repo_id, filename, repo_type, revision, local_dir, **extra):
        calls.append(
            {
                "repo_id": repo_id,
                "filename": filename,
                "repo_type": repo_type,
                "revision": revision,
                **extra,
            }
        )
        assert (repo_id, repo_type, revision) == ("allenai/toy", "dataset", "v1")
        assert "token" not in extra  # huggingface_hub reads HF_TOKEN or the stored login itself
        target = Path(local_dir) / filename
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(full_release["release"] / filename, target)
        return str(target)

    monkeypatch.setattr(sources, "hf_hub_download", download)
    return calls


def test_pull_from_the_hub(full_release, toy, fake_hub, capsys):
    code, out = pull(full_release, release="allenai/toy@v1")
    assert code == 0, capsys.readouterr().err
    assert same_files(
        out / "toy_hosted" / "train", full_release["release"] / "data" / "toy_hosted" / "train"
    )
    assert (out / "toy_dataset" / "eval" / "document_store.arrow").is_file()
    fetched = [call["filename"] for call in fake_hub]
    assert fetched[0] == "release_manifest.json"
    assert "data/toy_hosted/dev/document_store.arrow" in fetched
    assert "ids_only/toy_dataset/eval/artifact.json" in fetched

    # Cached, verified files are not requested again; only the manifest is.
    fake_hub.clear()
    shutil.rmtree(out)
    assert pull(full_release, release="allenai/toy@v1")[0] == 0
    assert [call["filename"] for call in fake_hub] == ["release_manifest.json"]
    assert run(full_release, "verify", str(out), release="allenai/toy@v1") == 0


def test_hub_file_that_differs_from_the_manifest_is_refetched_then_rejected(
    full_release, toy, fake_hub, capsys
):
    (full_release["release"] / "data" / "toy_hosted" / "train" / "stats.json").write_text("{}")
    code, out = pull(full_release, "toy_hosted", release="allenai/toy@v1")
    assert code == 1
    assert "toy_hosted:train: FAILED" in capsys.readouterr().err
    assert any(call.get("force_download") for call in fake_hub)
    assert not (out / "toy_hosted" / "train").exists() and (out / "toy_hosted" / "dev").is_dir()


def test_private_repo_without_access_explains_login(full_release, monkeypatch, capsys):
    from huggingface_hub.utils import RepositoryNotFoundError, RevisionNotFoundError

    response = SimpleNamespace(
        headers={}, status_code=401, request=None, url="https://huggingface.co"
    )

    def denied(**kwargs):
        raise RepositoryNotFoundError("401 Client Error", response=response)

    monkeypatch.setattr(sources, "hf_hub_download", denied)
    assert run(full_release, "list", release="allenai/toy@v1") == 2
    err = capsys.readouterr().err
    assert "allenai/toy not found" in err and "HF_TOKEN" in err and "hf auth login" in err

    def no_revision(**kwargs):
        raise RevisionNotFoundError("404 Client Error", response=response)

    monkeypatch.setattr(sources, "hf_hub_download", no_revision)
    assert run(full_release, "list", release="allenai/toy@v9") == 2
    assert "has no version 'v9'" in capsys.readouterr().err


def test_hub_revision_without_a_release(full_release, monkeypatch, tmp_path):
    from huggingface_hub.utils import EntryNotFoundError

    def missing(**kwargs):
        raise EntryNotFoundError(f"404 {kwargs['filename']}")

    monkeypatch.setattr(sources, "hf_hub_download", missing)
    with pytest.raises(ReleaseError, match="no release found at allenai/toy@v1"):
        sources.open_release(sources.open_source("allenai/toy@v1", tmp_path))
