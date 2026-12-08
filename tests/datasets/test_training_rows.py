"""An ids-only train split's training_rows.parquet reaches the rebuilt split."""

from __future__ import annotations

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from conftest import DOC_TEXT, ToyAdapter, write_upstream

from specter3.datasets.adapters import register, unregister
from specter3.datasets.cli import main
from specter3.datasets.export import release_artifact
from specter3.datasets.manifest import ReleaseIndex, file_sha256
from specter3.datasets.reconstruct import TRAINING_ROWS, load_artifact

TRAINED = {"r1": ["d2"], "r2": ["d1"], "r3": ["d2"]}


@pytest.fixture
def trained_release(toy_release):
    """The toy release with training rows next to its artifact, as an ids-only train split ships them."""
    artifact = toy_release["artifact"]
    pq.write_table(
        pa.table(
            {
                "row_id": list(TRAINED),
                "query_id": ["q1", "q2", "q3"],
                "negative_doc_ids": list(TRAINED.values()),
            }
        ),
        artifact / TRAINING_ROWS,
    )
    manifest, _, _ = load_artifact(artifact)
    ReleaseIndex(
        release_version="test",
        collection_version="v0",
        publishable=False,
        artifacts=[release_artifact(toy_release["release"], artifact, manifest)],
    ).write(toy_release["release"])
    return toy_release


def _run(release, command, *args):
    return main(
        [
            "--cache",
            str(release["tmp"] / "cache"),
            command,
            *args,
            "--release",
            str(release["release"]),
        ]
    )


def test_pull_copies_training_rows_and_verify_checks_them(trained_release, toy_adapter, capsys):
    out = trained_release["tmp"] / "out"
    assert _run(trained_release, "pull", "--out", str(out)) == 0
    root = out / "toy_dataset" / "base"
    assert file_sha256(root / TRAINING_ROWS) == file_sha256(
        trained_release["artifact"] / TRAINING_ROWS
    )
    assert _run(trained_release, "verify", str(root), "--target", "toy_dataset:base") == 0

    pq.write_table(
        pa.table({"row_id": ["r1"], "query_id": ["q1"], "negative_doc_ids": [["d4"]]}),
        root / TRAINING_ROWS,
    )
    capsys.readouterr()
    assert _run(trained_release, "verify", str(root), "--target", "toy_dataset:base") == 1
    assert f"{TRAINING_ROWS} differs from the release" in capsys.readouterr().out

    (root / TRAINING_ROWS).unlink()
    assert _run(trained_release, "verify", str(root), "--target", "toy_dataset:base") == 1
    assert f"{TRAINING_ROWS} is missing" in capsys.readouterr().out


def test_partial_pull_keeps_the_training_rows_of_rebuilt_rows(trained_release):
    drifted = write_upstream(
        trained_release["tmp"] / "drifted" / "toy_source.json",
        doc_text=DOC_TEXT | {"d2": "Title: Unrelated\n\nAbstract: Revised record."},
    )
    adapter = register(ToyAdapter(drifted))
    try:
        out = trained_release["tmp"] / "out"
        assert _run(trained_release, "pull", "--allow-partial", "--out", str(out)) == 0
        root = out / "toy_dataset" / "base"
        assert pq.read_table(root / TRAINING_ROWS).column("row_id").to_pylist() == ["r3"]
        assert _run(trained_release, "verify", str(root), "--target", "toy_dataset:base") == 0
    finally:
        unregister(adapter.name)
