"""Install and verify the hosted (``route: data``) splits of a release."""

from __future__ import annotations

import os
import shutil
from pathlib import Path
from typing import Any

from specter3.datasets.download import ChecksumMismatch, FileSpec, verify as verify_file
from specter3.datasets.release import Split
from specter3.datasets.sources import Source, fetch_split


def _link_or_copy(source: Path, target: Path) -> None:
    """Hard-link a verified cache file into the output (same disk), else copy it.

    A link saves disk space for large splits. Editing the output in place would
    also change the cached copy; the next pull or verify then finds the checksum
    mismatch and fetches the file again.
    """
    target.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.link(source, target)
    except OSError:
        shutil.copyfile(source, target)


def verify_hosted(root: Path, split: Split) -> dict[str, Any]:
    """Check a downloaded hosted split file by file against the release manifest."""
    missing, mismatched = [], []
    for relative, info in sorted(split.files.items()):
        path = root / relative
        if not path.is_file():
            missing.append(relative)
            continue
        spec = FileSpec(url="", filename=relative, sha256=info.get("sha256"), size=info.get("size"))
        try:
            verify_file(path, spec)
        except ChecksumMismatch:
            mismatched.append(relative)
    listed = set(split.files)
    extra = (
        sorted(
            path.relative_to(root).as_posix()
            for path in root.rglob("*")
            if path.is_file() and path.relative_to(root).as_posix() not in listed
        )
        if root.is_dir()
        else []
    )
    return {
        "target": split.target,
        "route": split.route,
        "files": len(split.files),
        "missing": missing,
        "mismatched": mismatched,
        "extra": extra,
        "ok": not missing and not mismatched,
    }


def install_hosted(source: Source, split: Split, output: Path, *, workers: int = 8) -> bool:
    """Download one hosted split and write it to ``output``.

    Files are fetched into the cache and verified first; the output is then
    assembled next to ``output`` and moved into place, so a failed pull never
    leaves a half-written split. Returns False when ``output`` already held
    exactly the release's files and nothing was written.
    """
    if output.is_dir() and verify_hosted(output, split)["ok"]:
        return False
    paths = fetch_split(source, split, workers=workers)
    staging = output.with_name(f".{output.name}.partial")
    if staging.exists():
        shutil.rmtree(staging)
    for relative, path in paths.items():
        _link_or_copy(path, staging / relative)
    if output.exists():
        shutil.rmtree(output)
    staging.rename(output)
    return True
