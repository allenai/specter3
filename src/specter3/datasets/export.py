"""Export a published formatted task dataset into a reconstruction manifest.

Publishers run this against the original artifact, which holds the restricted
text. Every source column needs an explicit policy, so a new column fails
closed instead of shipping by default.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping

import pyarrow as pa
import pyarrow.parquet as pq

from specter3.datasets.formatted import (
    read_document_store,
    read_query_records,
    validate_contract,
    validate_haystack,
)
from specter3.datasets.manifest import (
    DOCUMENT_KEY,
    DOCUMENTS_FILE,
    HAYSTACK_QUERIES_DIR,
    HAYSTACK_QUERY_KEY,
    HAYSTACK_TABLES,
    LAYOUT_HAYSTACK,
    POLICY_COPY,
    POLICY_REFERENCE,
    POLICY_SHA256,
    QUERY_KEY,
    QUERY_RECORDS_FILE,
    ArtifactManifest,
    ColumnSpec,
    ReleaseArtifact,
    TableSpec,
    file_sha256,
    query_stats,
    rows_digest,
    table_digest,
    text_sha256,
)


class ExportError(ValueError):
    pass


def _column_specs(
    table_name: str,
    source_columns: list[str],
    policies: Mapping[str, str],
    references: Mapping[str, Mapping[str, Any]],
) -> list[ColumnSpec]:
    unknown = [column for column in source_columns if column not in policies]
    if unknown:
        raise ExportError(
            f"{table_name}: no policy for column(s) {unknown}; add them to the column policies"
        )
    specs = [ColumnSpec(column, policies[column]) for column in source_columns]
    for column in references:
        if column in source_columns:
            raise ExportError(
                f"{table_name}: reference column {column!r} collides with a source column"
            )
        specs.append(ColumnSpec(column, POLICY_REFERENCE))
    return specs


def _manifest_rows(
    rows: list[dict[str, Any]],
    specs: list[ColumnSpec],
    key: str,
    references: Mapping[str, Mapping[str, Any]],
) -> list[dict[str, Any]]:
    manifest_rows = []
    for row in rows:
        output: dict[str, Any] = {}
        for spec in specs:
            if spec.policy == POLICY_COPY:
                output[spec.name] = row.get(spec.name)
            elif spec.policy == POLICY_SHA256:
                output[spec.manifest_column] = text_sha256(row.get(spec.name))
            elif spec.policy == POLICY_REFERENCE:
                output[spec.name] = references[spec.name].get(row.get(key))
        manifest_rows.append(output)
    return manifest_rows


def _apply_overrides(
    rows: list[dict[str, Any]],
    key: str,
    overrides: Mapping[str, Mapping[str, Any]],
    specs: list[ColumnSpec],
) -> None:
    hashed = {spec.name for spec in specs if spec.policy == POLICY_SHA256}
    for column, values in overrides.items():
        if column not in hashed:
            raise ExportError(f"text override for {column!r}, which is not a sha256 column")
        missing = [row[key] for row in rows if row[key] not in values]
        if missing:
            raise ExportError(
                f"text override for {column!r} misses {len(missing)} rows, e.g. {missing[:3]}"
            )
        for row in rows:
            row[column] = values[row[key]]


def _rewrite_copied_values(
    rows: list[dict[str, Any]], specs: list[ColumnSpec], public_id: Callable[[str], str]
) -> None:
    copied = [spec.name for spec in specs if spec.policy == POLICY_COPY]
    for row in rows:
        for column in copied:
            value = row.get(column)
            if isinstance(value, str):
                row[column] = public_id(value)


def _rekey(
    references: Mapping[str, Mapping[str, Any]], public_id: Callable[[str], str]
) -> dict[str, dict[str, Any]]:
    rekeyed: dict[str, dict[str, Any]] = {}
    for column, values in references.items():
        rekeyed[column] = {public_id(key): value for key, value in values.items()}
        if len(rekeyed[column]) != len(values):
            raise ExportError(f"reference column {column!r}: rewritten ids collide")
    return rekeyed


def _check_unique(rows: list[dict[str, Any]], key: str, table_name: str) -> None:
    keys = [row.get(key) for row in rows]
    if len(set(keys)) != len(keys):
        raise ExportError(
            f"{table_name}: {len(keys) - len(set(keys))} duplicate {key!r} values after the id rewrite"
        )


def _check_candidate_keys(rows: list[dict[str, Any]], allowed: set[str]) -> None:
    for row in rows:
        for candidate in json.loads(row.get("candidates") or "[]"):
            extra = set(candidate) - allowed
            if extra:
                raise ExportError(
                    f"row {row.get(QUERY_KEY)!r}: candidate fields {sorted(extra)} are not allowed"
                )


def _write_parquet(path: Path, rows: list[dict[str, Any]], specs: list[ColumnSpec]) -> None:
    columns = [spec.manifest_column for spec in specs if spec.manifest_column]
    table = pa.Table.from_pylist([{column: row.get(column) for column in columns} for row in rows])
    if not rows:
        table = pa.table({column: pa.array([], pa.string()) for column in columns})
    pq.write_table(table, path, compression="zstd")


def export_artifact(
    source_root: Path,
    out_dir: Path,
    *,
    dataset: str,
    variant: str,
    adapter: str,
    collection_version: str,
    source_version: str,
    query_policies: Mapping[str, str],
    document_policies: Mapping[str, str],
    query_references: Mapping[str, Mapping[str, Any]] | None = None,
    document_references: Mapping[str, Mapping[str, Any]] | None = None,
    upstream: list[dict[str, Any]] | None = None,
    permissions: Mapping[str, Any] | None = None,
    notes: list[str] | None = None,
    candidate_keys: Iterable[str] | None = ("doc_id", "label"),
    text_overrides: Mapping[str, Mapping[str, Mapping[str, Any]]] | None = None,
    public_id: Callable[[str], str] | None = None,
) -> ArtifactManifest:
    """Write ``artifact.json`` and the two manifest tables into ``out_dir``.

    ``candidates`` is copied verbatim, so by default its objects may only hold
    ``doc_id`` and ``label``; pass ``candidate_keys=None`` to skip that check.
    ``text_overrides`` (``{table: {column: {key: text}}}``) replaces source text
    before hashing, for derived releases; it must cover every row.
    ``public_id`` rewrites every copied string value (ids, sources, candidate
    JSON) before export, after text overrides; the release and its digests then
    use the rewritten ids, and rewritten keys must stay unique.
    """
    query_references = query_references or {}
    document_references = document_references or {}
    queries = read_query_records(source_root)
    documents = read_document_store(source_root)
    query_specs = _column_specs(
        "query_records", queries.column_names, query_policies, query_references
    )
    document_specs = _column_specs(
        "documents", documents.column_names, document_policies, document_references
    )
    for key, specs, table_name in (
        (QUERY_KEY, query_specs, "query_records"),
        (DOCUMENT_KEY, document_specs, "documents"),
    ):
        if not any(spec.name == key and spec.policy == POLICY_COPY for spec in specs):
            raise ExportError(f"{table_name}: key column {key!r} must use the copy policy")

    query_rows = queries.to_pylist()
    document_rows = documents.to_pylist()
    overrides = text_overrides or {}
    _apply_overrides(query_rows, QUERY_KEY, overrides.get("query_records", {}), query_specs)
    _apply_overrides(document_rows, DOCUMENT_KEY, overrides.get("documents", {}), document_specs)
    if public_id is not None:
        _rewrite_copied_values(query_rows, query_specs, public_id)
        _rewrite_copied_values(document_rows, document_specs, public_id)
        _check_unique(query_rows, QUERY_KEY, "query_records")
        _check_unique(document_rows, DOCUMENT_KEY, "documents")
        query_references = _rekey(query_references, public_id)
        document_references = _rekey(document_references, public_id)
    if candidate_keys is not None:
        _check_candidate_keys(query_rows, set(candidate_keys))
    contract = validate_contract(query_rows, {row[DOCUMENT_KEY] for row in document_rows})
    if not contract["passed"]:
        raise ExportError(f"{dataset}:{variant}: source artifact fails the contract: {contract}")
    settings = {row.get("dataset_setting") for row in query_rows}
    if len(settings) != 1:
        raise ExportError(
            f"{dataset}:{variant}: expected one dataset_setting, found {sorted(map(str, settings))}"
        )

    manifest_queries = _manifest_rows(query_rows, query_specs, QUERY_KEY, query_references)
    manifest_documents = _manifest_rows(
        document_rows, document_specs, DOCUMENT_KEY, document_references
    )
    digests = {
        "query_records": rows_digest(query_rows, query_specs, QUERY_KEY, text_hashed=False),
        "documents": rows_digest(document_rows, document_specs, DOCUMENT_KEY, text_hashed=False),
    }
    roundtrip = {
        "query_records": rows_digest(manifest_queries, query_specs, QUERY_KEY, text_hashed=True),
        "documents": rows_digest(
            manifest_documents, document_specs, DOCUMENT_KEY, text_hashed=True
        ),
    }
    if roundtrip != digests:
        raise ExportError(
            f"{dataset}:{variant}: manifest rows do not round-trip to the source digests"
        )

    out_dir.mkdir(parents=True, exist_ok=True)
    _write_parquet(out_dir / QUERY_RECORDS_FILE, manifest_queries, query_specs)
    _write_parquet(out_dir / DOCUMENTS_FILE, manifest_documents, document_specs)
    manifest = ArtifactManifest(
        dataset=dataset,
        variant=variant,
        adapter=adapter,
        dataset_setting=str(settings.pop()),
        collection_version=collection_version,
        source_version=source_version,
        query_records=TableSpec(QUERY_RECORDS_FILE, len(manifest_queries), query_specs, QUERY_KEY),
        documents=TableSpec(DOCUMENTS_FILE, len(manifest_documents), document_specs, DOCUMENT_KEY),
        expected={
            "digests": digests,
            "query_records": query_stats(query_rows),
            "documents": {"rows": len(document_rows)},
        },
        upstream=list(upstream or []),
        permissions=dict(permissions or {}),
        notes=list(notes or []),
    )
    manifest.write(out_dir)
    return manifest


HAYSTACK_QUERIES_FILE = "queries.parquet"
ANCHORS_FILE = "anchors.parquet"


def _rewrite_all(rows: list[dict[str, Any]], public_id: Callable[[str], str]) -> None:
    for row in rows:
        for column, value in row.items():
            if isinstance(value, str):
                row[column] = public_id(value)
            elif isinstance(value, list):
                row[column] = [public_id(v) if isinstance(v, str) else v for v in value]


def export_haystack_artifact(
    source_root: Path,
    out_dir: Path,
    *,
    dataset: str,
    variant: str,
    adapter: str,
    collection_version: str,
    source_version: str,
    query_policies: Mapping[str, str],
    document_policies: Mapping[str, str],
    document_references: Mapping[str, Mapping[str, Any]] | None = None,
    anchors_root: Path | None = None,
    text_overrides: Mapping[str, Mapping[str, Mapping[str, Any]]] | None = None,
    public_id: Callable[[str], str] | None = None,
    upstream: list[dict[str, Any]] | None = None,
    permissions: Mapping[str, Any] | None = None,
    notes: list[str] | None = None,
) -> ArtifactManifest:
    """Write a haystack artifact (layout ``haystack``) for a test haystack root.

    ``source_root`` holds ``queries/``, ``document_store.arrow`` and the
    identifier tables (``corpus/``, ``qrels/``, ``doc_aliases/``). With
    ``anchors_root`` (a formatted root whose store holds the queries' anchor
    documents), the anchors ship as ``anchors.parquet`` so the tool can rebuild a
    query's text from its anchor; each such query's text must equal its anchor's.
    ``document_references`` cover documents and anchors by doc_id;
    ``text_overrides`` is ``{"queries" | "documents" | "anchors": {column: {key: text}}}``.
    """
    document_references = dict(document_references or {})
    overrides = text_overrides or {}
    query_rows = read_query_records(source_root, HAYSTACK_QUERIES_DIR).to_pylist()
    document_rows = read_document_store(source_root).to_pylist()
    tables = {
        name: read_query_records(source_root, name).to_pylist()
        for name in HAYSTACK_TABLES
        if (source_root / name).is_dir()
    }
    table_columns = {
        name: read_query_records(source_root, name).column_names
        for name in tables
    }
    anchor_rows: list[dict[str, Any]] = []
    if anchors_root is not None:
        wanted = {row["anchor_doc_id"] for row in query_rows if row.get("anchor_doc_id")}
        store = {row[DOCUMENT_KEY]: row for row in read_document_store(anchors_root).to_pylist()}
        missing = sorted(wanted - set(store))
        if missing:
            raise ExportError(f"{dataset}:{variant}: {len(missing)} anchors not in {anchors_root}, e.g. {missing[:3]}")
        anchor_rows = [store[doc_id] for doc_id in sorted(wanted)]
        differs = [row[HAYSTACK_QUERY_KEY] for row in query_rows
                   if row.get("anchor_doc_id") and row.get("query_text") != store[row["anchor_doc_id"]].get("text")]
        if differs:
            raise ExportError(f"{dataset}:{variant}: {len(differs)} query texts differ from their anchor's text, "
                              f"e.g. {differs[:3]}")

    query_specs = _column_specs("queries", list(query_rows[0]) if query_rows else [], query_policies, {})
    document_specs = _column_specs("documents", list(document_rows[0]), document_policies, document_references)
    anchor_specs = (_column_specs("anchors", list(anchor_rows[0]), document_policies, document_references)
                    if anchor_rows else None)
    for key, specs, table_name in ((HAYSTACK_QUERY_KEY, query_specs, "queries"),
                                   (DOCUMENT_KEY, document_specs, "documents")):
        if not any(spec.name == key and spec.policy == POLICY_COPY for spec in specs):
            raise ExportError(f"{table_name}: key column {key!r} must use the copy policy")
    _apply_overrides(query_rows, HAYSTACK_QUERY_KEY, overrides.get("queries", {}), query_specs)
    _apply_overrides(document_rows, DOCUMENT_KEY, overrides.get("documents", {}), document_specs)
    if anchor_specs:
        _apply_overrides(anchor_rows, DOCUMENT_KEY, overrides.get("anchors", {}), anchor_specs)
    if public_id is not None:
        _rewrite_copied_values(query_rows, query_specs, public_id)
        _rewrite_copied_values(document_rows, document_specs, public_id)
        if anchor_specs:
            _rewrite_copied_values(anchor_rows, anchor_specs, public_id)
        for rows in tables.values():
            _rewrite_all(rows, public_id)
        _check_unique(query_rows, HAYSTACK_QUERY_KEY, "queries")
        _check_unique(document_rows, DOCUMENT_KEY, "documents")
        document_references = _rekey(document_references, public_id)
    contract = validate_haystack(query_rows, {row[DOCUMENT_KEY] for row in document_rows}, tables)
    if not contract["passed"]:
        raise ExportError(f"{dataset}:{variant}: source haystack fails the contract: {contract}")

    manifest_queries = _manifest_rows(query_rows, query_specs, HAYSTACK_QUERY_KEY, {})
    manifest_documents = _manifest_rows(document_rows, document_specs, DOCUMENT_KEY, document_references)
    digests = {
        "query_records": rows_digest(query_rows, query_specs, HAYSTACK_QUERY_KEY, text_hashed=False),
        "documents": rows_digest(document_rows, document_specs, DOCUMENT_KEY, text_hashed=False),
        **{name: table_digest(rows, table_columns[name]) for name, rows in tables.items()},
    }
    roundtrip = {
        "query_records": rows_digest(manifest_queries, query_specs, HAYSTACK_QUERY_KEY, text_hashed=True),
        "documents": rows_digest(manifest_documents, document_specs, DOCUMENT_KEY, text_hashed=True),
    }
    if any(roundtrip[name] != digests[name] for name in roundtrip):
        raise ExportError(f"{dataset}:{variant}: manifest rows do not round-trip to the source digests")

    out_dir.mkdir(parents=True, exist_ok=True)
    _write_parquet(out_dir / HAYSTACK_QUERIES_FILE, manifest_queries, query_specs)
    _write_parquet(out_dir / DOCUMENTS_FILE, manifest_documents, document_specs)
    anchors = None
    if anchor_specs:
        manifest_anchors = _manifest_rows(anchor_rows, anchor_specs, DOCUMENT_KEY, document_references)
        _write_parquet(out_dir / ANCHORS_FILE, manifest_anchors, anchor_specs)
        anchors = TableSpec(ANCHORS_FILE, len(manifest_anchors), anchor_specs, DOCUMENT_KEY)
    table_specs = {}
    for name, rows in tables.items():
        path = f"{name}.parquet"
        table = pa.Table.from_pylist(rows) if rows else pa.table(
            {column: pa.array([], pa.string()) for column in table_columns[name]})
        pq.write_table(table.select(table_columns[name]), out_dir / path, compression="zstd")
        table_specs[name] = {"path": path, "rows": len(rows), "columns": table_columns[name]}
    settings = {row.get("dataset_setting") for row in document_rows} - {None}
    manifest = ArtifactManifest(
        dataset=dataset,
        variant=variant,
        adapter=adapter,
        dataset_setting=str(settings.pop()) if len(settings) == 1 else dataset,
        collection_version=collection_version,
        source_version=source_version,
        query_records=TableSpec(HAYSTACK_QUERIES_FILE, len(manifest_queries), query_specs, HAYSTACK_QUERY_KEY),
        documents=TableSpec(DOCUMENTS_FILE, len(manifest_documents), document_specs, DOCUMENT_KEY),
        expected={
            "digests": digests,
            "query_records": query_stats(query_rows),
            "documents": {"rows": len(document_rows)},
            "tables": {name: {"rows": len(rows)} for name, rows in tables.items()},
        },
        upstream=list(upstream or []),
        permissions=dict(permissions or {}),
        notes=list(notes or []),
        layout=LAYOUT_HAYSTACK,
        anchors=anchors,
        tables=table_specs,
    )
    manifest.write(out_dir)
    return manifest


def release_artifact(
    release_root: Path, artifact_dir: Path, manifest: ArtifactManifest
) -> ReleaseArtifact:
    files = {}
    for path in sorted(artifact_dir.iterdir()):
        if path.is_file():
            files[path.name] = {"sha256": file_sha256(path), "size": path.stat().st_size}
    return ReleaseArtifact(
        dataset=manifest.dataset,
        variant=manifest.variant,
        adapter=manifest.adapter,
        path=artifact_dir.relative_to(release_root).as_posix(),
        files=files,
    )


def split_files(directory: Path) -> dict[str, dict[str, Any]]:
    """sha256 and size of every file under ``directory``, by path relative to it.

    This is the ``files`` entry of one split in ``release_manifest.json`` (see
    ``specter3.datasets.release``), for hosted splits and ids-only artifacts alike.
    """
    return {
        path.relative_to(directory).as_posix(): {
            "sha256": file_sha256(path),
            "size": path.stat().st_size,
        }
        for path in sorted(directory.rglob("*"))
        if path.is_file()
    }
