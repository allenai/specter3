"""The SPECTER3 release manifest and target selection.

A release is a location (a Hugging Face dataset repository at a revision, a
local directory, a URL prefix or an ``s3://`` prefix, see ``sources``) whose
root holds ``release_manifest.json``::

    {
      "schema_version": "specter3_release_manifest/v1",
      "version": "2026.12",
      "collection_version": "v124",
      "publishable": true,
      "parts": [
        {
          "name": "search",
          "route": "data",
          "splits": {
            "train": {
              "root": "data/search/train",
              "files": {
                "manifest.json": {"sha256": "<64 hex>", "size": 1234},
                "document_store.arrow": {"sha256": "<64 hex>", "size": 5678}
              }
            }
          }
        },
        {
          "name": "belb_entity_linking",
          "route": "ids_only",
          "adapter": "belb",
          "splits": {
            "test": {
              "root": "ids_only/belb_entity_linking/test",
              "files": {
                "artifact.json": {"sha256": "...", "size": 1},
                "query_records.parquet": {"sha256": "...", "size": 1},
                "documents.parquet": {"sha256": "...", "size": 1}
              }
            }
          }
        }
      ]
    }

A part is one released dataset. Its splits (``train``, ``dev``, ``test``,
``test_haystack`` or variant names) are the units the tool downloads and writes
to ``<out>/<part>/<split>/``. ``route`` says how:

- ``data``: the files under ``root`` are the split itself. They are downloaded,
  checked against ``sha256`` and ``size``, and written to the output directory
  at their path relative to ``root``.
- ``ids_only``: the files under ``root`` are a reconstruction artifact
  (``artifact.json`` plus its two manifest tables, see ``manifest``). The
  part's ``adapter`` rebuilds the text from the upstream provider. A train
  split may also ship ``training_rows.parquet`` (the negatives each training
  row was trained on, ids only), which is copied into the rebuilt split.

``collection_version``, ``publishable`` (default true), ``notes`` and the
optional part fields ``description``, ``license`` and ``upstream`` are
informational. A location with only a reconstruction ``release.json``
(``manifest.ReleaseIndex``) is read as a release whose parts are its datasets,
whose splits are their variants, and whose route is ``ids_only``.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import PurePosixPath
from typing import Any, Mapping

from specter3.datasets.manifest import ARTIFACT_MANIFEST, ReleaseIndex

MANIFEST_SCHEMA = "specter3_release_manifest/v1"
RELEASE_MANIFEST = "release_manifest.json"
ROUTE_DATA = "data"
ROUTE_IDS_ONLY = "ids_only"
ROUTES = (ROUTE_DATA, ROUTE_IDS_ONLY)

_NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]*$")
_SHA256 = re.compile(r"^[0-9a-f]{64}$")


class ReleaseError(ValueError):
    """A release that cannot be opened or used."""


class SelectionError(ValueError):
    pass


def _check_name(kind: str, value: Any) -> str:
    if not isinstance(value, str) or not _NAME.match(value):
        raise ReleaseError(f"invalid {kind} name {value!r}")
    return value


def _check_relative(path: str, context: str) -> str:
    pure = PurePosixPath(path)
    if not path or pure.is_absolute() or ".." in pure.parts or "\\" in path:
        raise ReleaseError(f"{context}: path {path!r} must be relative and stay inside its root")
    return pure.as_posix()


@dataclass(frozen=True)
class Split:
    """One downloadable unit: a split (or variant) of a part."""

    part: str
    name: str
    route: str
    root: str
    files: dict[str, dict[str, Any]]
    adapter: str | None = None

    @property
    def target(self) -> str:
        return f"{self.part}:{self.name}"

    @property
    def hosted(self) -> bool:
        return self.route == ROUTE_DATA

    @property
    def size(self) -> int:
        return sum(int(info.get("size") or 0) for info in self.files.values())

    def repo_path(self, relative: str) -> str:
        """Path of one of this split's files from the release root."""
        return f"{self.root}/{relative}" if self.root else relative


@dataclass
class Part:
    name: str
    route: str
    splits: list[Split]
    adapter: str | None = None
    description: str = ""
    license: str = ""
    upstream: str = ""

    @property
    def hosted(self) -> bool:
        return self.route == ROUTE_DATA


@dataclass
class Release:
    version: str
    parts: list[Part]
    collection_version: str = ""
    publishable: bool = True
    notes: list[str] = field(default_factory=list)

    def part(self, name: str) -> Part | None:
        return next((part for part in self.parts if part.name == name), None)

    def splits(self) -> list[Split]:
        return [split for part in self.parts for split in part.splits]

    @classmethod
    def from_json(cls, payload: Mapping[str, Any]) -> Release:
        if payload.get("schema_version") != MANIFEST_SCHEMA:
            raise ReleaseError(
                f"unsupported release manifest schema {payload.get('schema_version')!r}; this "
                f"version of specter3-datasets reads {MANIFEST_SCHEMA!r} (try upgrading)"
            )
        parts = [_parse_part(raw) for raw in payload.get("parts") or []]
        names = [part.name for part in parts]
        if len(set(names)) != len(names):
            raise ReleaseError("the release manifest lists a part more than once")
        return cls(
            version=str(payload.get("version") or ""),
            parts=parts,
            collection_version=str(payload.get("collection_version") or ""),
            publishable=bool(payload.get("publishable", True)),
            notes=list(payload.get("notes") or []),
        )

    @classmethod
    def from_reconstruction_index(cls, index: ReleaseIndex) -> Release:
        """Read a reconstruction-only ``release.json``: datasets become ids-only parts."""
        parts: dict[str, Part] = {}
        for artifact in index.artifacts:
            name = _check_name("dataset", artifact.dataset)
            _check_name("variant", artifact.variant)
            part = parts.setdefault(
                name, Part(name=name, route=ROUTE_IDS_ONLY, splits=[], adapter=artifact.adapter)
            )
            if part.adapter != artifact.adapter:
                raise ReleaseError(f"{name}: variants use different adapters")
            files = {
                _check_relative(path, artifact.target): dict(info)
                for path, info in artifact.files.items()
            }
            part.splits.append(
                Split(
                    part=name,
                    name=artifact.variant,
                    route=ROUTE_IDS_ONLY,
                    root=_check_relative(artifact.path.rstrip("/"), artifact.target),
                    files=files,
                    adapter=artifact.adapter,
                )
            )
        return cls(
            version=index.release_version,
            parts=list(parts.values()),
            collection_version=index.collection_version,
            publishable=index.publishable,
            notes=list(index.notes),
        )


def _parse_part(raw: Mapping[str, Any]) -> Part:
    name = _check_name("part", raw.get("name"))
    route = raw.get("route")
    if route not in ROUTES:
        raise ReleaseError(f"part {name}: route must be one of {ROUTES}, got {route!r}")
    adapter = raw.get("adapter") if route == ROUTE_IDS_ONLY else None
    if route == ROUTE_IDS_ONLY and not adapter:
        raise ReleaseError(f"part {name}: an ids_only part needs an adapter")
    raw_splits = raw.get("splits")
    if not isinstance(raw_splits, Mapping) or not raw_splits:
        raise ReleaseError(f"part {name}: no splits")
    splits = []
    for split_name, raw_split in raw_splits.items():
        _check_name("split", split_name)
        context = f"{name}:{split_name}"
        root = str(raw_split.get("root") or "").rstrip("/")
        if root:
            root = _check_relative(root, context)
        files: dict[str, dict[str, Any]] = {}
        for path, info in (raw_split.get("files") or {}).items():
            sha256 = (info or {}).get("sha256")
            if not isinstance(sha256, str) or not _SHA256.match(sha256):
                raise ReleaseError(f"{context}: file {path!r} needs a sha256")
            files[_check_relative(path, context)] = {"sha256": sha256, "size": info.get("size")}
        if not files:
            raise ReleaseError(f"{context}: no files")
        if route == ROUTE_IDS_ONLY and ARTIFACT_MANIFEST not in files:
            raise ReleaseError(f"{context}: an ids_only split needs {ARTIFACT_MANIFEST}")
        splits.append(Split(name, split_name, route, root, files, adapter))
    return Part(
        name=name,
        route=route,
        splits=splits,
        adapter=adapter,
        description=str(raw.get("description") or ""),
        license=str(raw.get("license") or ""),
        upstream=str(raw.get("upstream") or ""),
    )


@dataclass(frozen=True)
class Selected:
    split: Split
    # True when the user named this part or split; False when it was selected by
    # pulling the whole release.
    explicit: bool


def select_splits(
    release: Release,
    targets: list[str],
    splits: list[str] | None = None,
    *,
    hosted_only: bool = False,
) -> list[Selected]:
    """Resolve ``part`` or ``part:split`` targets; no targets means every part.

    ``splits`` restricts bare part targets to those split names. With
    ``hosted_only``, ids-only parts are left out of a whole-release pull, and
    naming one is an error.
    """
    by_name = {part.name: part for part in release.parts}
    requested = targets or [part.name for part in release.parts]
    selected: list[Selected] = []
    seen: set[str] = set()
    for target in requested:
        part_name, _, split_name = target.partition(":")
        part = by_name.get(part_name)
        if part is None:
            available = ", ".join(sorted(by_name))
            raise SelectionError(f"unknown part {part_name!r}; available: {available}")
        if hosted_only and not part.hosted:
            if targets:
                raise SelectionError(
                    f"{part_name} is rebuilt from upstream sources, not hosted; drop --hosted-only"
                )
            continue
        candidates = part.splits
        if split_name:
            candidates = [split for split in candidates if split.name == split_name]
        elif splits:
            candidates = [split for split in candidates if split.name in splits]
        if not candidates:
            if not targets:
                continue
            available = ", ".join(split.name for split in part.splits)
            raise SelectionError(f"no matching split for {target!r}; {part_name} has: {available}")
        for split in candidates:
            if split.target not in seen:
                seen.add(split.target)
                selected.append(Selected(split, explicit=bool(targets)))
    if not selected:
        detail = " with --hosted-only" if hosted_only else ""
        raise SelectionError(f"nothing to pull: no split matches{detail}")
    return selected
