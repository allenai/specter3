"""Reconstruction release and manifest schema.

A release is a directory (or URL prefix) with a ``release.json`` index and one
directory per artifact::

    release.json
    artifacts/<dataset>/<variant>/artifact.json
    artifacts/<dataset>/<variant>/query_records.parquet
    artifacts/<dataset>/<variant>/documents.parquet

The two parquet files mirror the published formatted task dataset's
``query_records/`` and ``document_store.arrow`` tables. Each source column gets
one policy:

- ``copy``: shipped verbatim (identifiers, labels, splits, candidate order).
- ``sha256``: restricted text. Only the hash of the normalized text ships, in
  ``<column>__sha256``. The adapter recreates the text from upstream sources and
  the hash proves it matches.
- ``drop``: not shipped and absent from the reconstructed output.
- ``reference``: manifest-only helper column (for example upstream PMIDs) that
  adapters read but that is not part of the reconstructed output.

Parity is logical: equal rows, splits, candidate ids, order and labels, and
equal text hashes. Arrow/Parquet bytes are not compared.

An artifact's ``layout`` is ``formatted`` (the two tables above) or
``haystack``, for a test haystack (``queries/``, ``corpus/``, ``qrels/``,
``doc_aliases/`` and ``document_store.arrow``)::

    artifact.json
    queries.parquet       the haystack's queries, keyed by query_id (text hashed)
    documents.parquet     its document store (text hashed)
    anchors.parquet       optional: documents whose text is a query's text when
                          the adapter rebuilds a query from its anchor document
                          (the anchor lives in the test split, not the haystack)
    qrels.parquet, corpus.parquet, doc_aliases.parquet
                          identifier tables shipped as they are (``tables``)
"""

from __future__ import annotations

import hashlib
import json
import unicodedata
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Iterable, Mapping

RELEASE_SCHEMA = "specterv3_reconstruction_release/v1"
ARTIFACT_SCHEMA = "specterv3_reconstruction_manifest/v1"
TEXT_NORMALIZATION = "nfc_lf_v1"

BASE_VARIANT = "base"
RELEASE_INDEX = "release.json"
ARTIFACT_MANIFEST = "artifact.json"
QUERY_RECORDS_FILE = "query_records.parquet"
DOCUMENTS_FILE = "documents.parquet"

POLICY_COPY = "copy"
POLICY_SHA256 = "sha256"
POLICY_DROP = "drop"
POLICY_REFERENCE = "reference"
POLICIES = (POLICY_COPY, POLICY_SHA256, POLICY_DROP, POLICY_REFERENCE)
HASH_SUFFIX = "__sha256"

LAYOUT_FORMATTED = "formatted"
LAYOUT_HAYSTACK = "haystack"
LAYOUTS = (LAYOUT_FORMATTED, LAYOUT_HAYSTACK)
HAYSTACK_QUERY_KEY = "query_id"
HAYSTACK_QUERIES_DIR = "queries"
HAYSTACK_TABLES = ("corpus", "qrels", "doc_aliases")

PARTITION_COLUMNS = ("dataset_setting", "split")
QUERY_KEY = "row_id"
DOCUMENT_KEY = "doc_id"


def normalize_text(text: str) -> str:
    """Apply ``nfc_lf_v1``: Unicode NFC and LF line endings, nothing else."""
    return unicodedata.normalize("NFC", text.replace("\r\n", "\n").replace("\r", "\n"))


def text_sha256(text: str | None) -> str | None:
    if text is None:
        return None
    return hashlib.sha256(normalize_text(text).encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class ColumnSpec:
    name: str
    policy: str

    def __post_init__(self) -> None:
        if self.policy not in POLICIES:
            raise ValueError(f"column {self.name!r}: unknown policy {self.policy!r}")

    @property
    def manifest_column(self) -> str | None:
        """Column name inside the manifest parquet, or None when not shipped."""
        if self.policy == POLICY_SHA256:
            return self.name + HASH_SUFFIX
        if self.policy == POLICY_DROP:
            return None
        return self.name

    @property
    def in_output(self) -> bool:
        return self.policy in (POLICY_COPY, POLICY_SHA256)


@dataclass
class TableSpec:
    path: str
    rows: int
    columns: list[ColumnSpec]
    key: str

    def column(self, name: str) -> ColumnSpec | None:
        return next((column for column in self.columns if column.name == name), None)

    @property
    def output_columns(self) -> list[ColumnSpec]:
        return [column for column in self.columns if column.in_output]

    @property
    def text_columns(self) -> list[ColumnSpec]:
        return [column for column in self.columns if column.policy == POLICY_SHA256]

    def to_json(self) -> dict[str, Any]:
        return {
            "path": self.path,
            "rows": self.rows,
            "key": self.key,
            "columns": [asdict(column) for column in self.columns],
        }

    @classmethod
    def from_json(cls, payload: Mapping[str, Any]) -> TableSpec:
        return cls(
            path=payload["path"],
            rows=int(payload["rows"]),
            key=payload["key"],
            columns=[ColumnSpec(**column) for column in payload["columns"]],
        )


@dataclass
class ArtifactManifest:
    dataset: str
    variant: str
    adapter: str
    dataset_setting: str
    collection_version: str
    source_version: str
    query_records: TableSpec
    documents: TableSpec
    expected: dict[str, Any]
    upstream: list[dict[str, Any]] = field(default_factory=list)
    permissions: dict[str, Any] = field(default_factory=dict)
    notes: list[str] = field(default_factory=list)
    text_normalization: str = TEXT_NORMALIZATION
    schema_version: str = ARTIFACT_SCHEMA
    layout: str = LAYOUT_FORMATTED
    # Haystack only: documents whose text rebuilds a query's text (see the module docstring).
    anchors: TableSpec | None = None
    # Haystack only: identifier tables shipped as they are, {name: {"path": ..., "rows": n}}.
    tables: dict[str, dict[str, Any]] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.layout not in LAYOUTS:
            raise ValueError(f"unsupported artifact layout: {self.layout!r}")
        unknown = sorted(set(self.tables) - set(HAYSTACK_TABLES))
        if unknown:
            raise ValueError(f"unknown haystack table(s) {unknown}")

    @property
    def haystack(self) -> bool:
        return self.layout == LAYOUT_HAYSTACK

    def to_json(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["query_records"] = self.query_records.to_json()
        payload["documents"] = self.documents.to_json()
        payload["anchors"] = self.anchors.to_json() if self.anchors else None
        return payload

    @classmethod
    def from_json(cls, payload: Mapping[str, Any]) -> ArtifactManifest:
        if payload.get("schema_version") != ARTIFACT_SCHEMA:
            raise ValueError(
                f"unsupported artifact manifest schema: {payload.get('schema_version')!r}"
            )
        if payload.get("text_normalization") != TEXT_NORMALIZATION:
            raise ValueError(
                f"unsupported text normalization: {payload.get('text_normalization')!r}"
            )
        values = dict(payload)
        values["query_records"] = TableSpec.from_json(payload["query_records"])
        values["documents"] = TableSpec.from_json(payload["documents"])
        if payload.get("anchors"):
            values["anchors"] = TableSpec.from_json(payload["anchors"])
        return cls(**values)

    def write(self, directory: Path) -> Path:
        path = directory / ARTIFACT_MANIFEST
        path.write_text(json.dumps(self.to_json(), indent=2, sort_keys=True) + "\n")
        return path

    @classmethod
    def read(cls, path: Path) -> ArtifactManifest:
        return cls.from_json(json.loads(path.read_text()))


@dataclass
class ReleaseArtifact:
    dataset: str
    variant: str
    adapter: str
    path: str
    files: dict[str, dict[str, Any]]

    @property
    def target(self) -> str:
        return f"{self.dataset}:{self.variant}"


@dataclass
class ReleaseIndex:
    release_version: str
    collection_version: str
    publishable: bool
    artifacts: list[ReleaseArtifact]
    notes: list[str] = field(default_factory=list)
    text_normalization: str = TEXT_NORMALIZATION
    schema_version: str = RELEASE_SCHEMA

    def to_json(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_json(cls, payload: Mapping[str, Any]) -> ReleaseIndex:
        if payload.get("schema_version") != RELEASE_SCHEMA:
            raise ValueError(f"unsupported release schema: {payload.get('schema_version')!r}")
        values = dict(payload)
        values["artifacts"] = [ReleaseArtifact(**artifact) for artifact in payload["artifacts"]]
        return cls(**values)

    def write(self, directory: Path) -> Path:
        path = directory / RELEASE_INDEX
        path.write_text(json.dumps(self.to_json(), indent=2, sort_keys=True) + "\n")
        return path

    def datasets(self) -> list[str]:
        return sorted({artifact.dataset for artifact in self.artifacts})


def file_sha256(path: Path, chunk_size: int = 1 << 20) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def _json_value(value: Any) -> Any:
    if isinstance(value, (bytes, bytearray)):
        return value.hex()
    return value


def canonical_row(
    row: Mapping[str, Any], columns: Iterable[ColumnSpec], *, text_hashed: bool
) -> dict[str, Any]:
    """Comparable form of one row: copy values plus text hashes.

    ``text_hashed`` is True for manifest rows, which already hold
    ``<column>__sha256``, and False for rows that hold the text itself.
    """
    canonical: dict[str, Any] = {}
    for column in columns:
        if column.policy == POLICY_COPY:
            canonical[column.name] = _json_value(row.get(column.name))
        elif column.policy == POLICY_SHA256:
            if text_hashed:
                canonical[column.manifest_column] = row.get(column.manifest_column)
            else:
                canonical[column.manifest_column] = text_sha256(row.get(column.name))
    return canonical


def rows_digest(
    rows: Iterable[Mapping[str, Any]], columns: list[ColumnSpec], key: str, *, text_hashed: bool
) -> str:
    """Order-independent digest over canonical rows, sorted by key then content."""
    lines = []
    for row in rows:
        canonical = canonical_row(row, columns, text_hashed=text_hashed)
        lines.append(
            (
                str(row.get(key)),
                json.dumps(canonical, sort_keys=True, ensure_ascii=False, default=str),
            )
        )
    digest = hashlib.sha256()
    for _, line in sorted(lines):
        digest.update(line.encode("utf-8"))
        digest.update(b"\n")
    return digest.hexdigest()


def table_digest(rows: Iterable[Mapping[str, Any]], columns: list[str]) -> str:
    """Digest of a haystack identifier table: every column copied, rows in any order."""
    specs = [ColumnSpec(column, POLICY_COPY) for column in columns]
    return rows_digest(rows, specs, columns[0], text_hashed=False)


def query_stats(rows: Iterable[Mapping[str, Any]]) -> dict[str, Any]:
    splits: dict[str, dict[str, Any]] = {}
    total_rows = 0
    for row in rows:
        total_rows += 1
        split = str(row.get("split") or "")
        bucket = splits.setdefault(split, {"rows": 0, "queries": set()})
        bucket["rows"] += 1
        bucket["queries"].add(row.get("query_id"))
    return {
        "rows": total_rows,
        "splits": {
            split: {"rows": bucket["rows"], "queries": len(bucket["queries"])}
            for split, bucket in sorted(splits.items())
        },
    }
