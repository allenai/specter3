"""Rebuild a formatted task dataset (or a test haystack) from a manifest plus upstream text."""

from __future__ import annotations

import json
import shutil
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping

import pyarrow as pa
import pyarrow.parquet as pq

from specter3.datasets import __version__
from specter3.datasets.adapters import TextResolver
from specter3.datasets.formatted import (
    DOCUMENT_STORE,
    MANIFEST,
    QUERY_RECORDS_DIR,
    STATS,
    read_document_store,
    read_query_records,
    validate_contract,
    validate_haystack,
    write_document_store,
    write_json,
    write_query_records,
)
from specter3.datasets.manifest import (
    ARTIFACT_MANIFEST,
    HAYSTACK_QUERIES_DIR,
    PARTITION_COLUMNS,
    POLICY_COPY,
    POLICY_SHA256,
    ArtifactManifest,
    TableSpec,
    canonical_row,
    file_sha256,
    query_stats,
    rows_digest,
    table_digest,
    text_sha256,
)

PARITY_EXACT = "exact"
PARITY_PARTIAL = "partial"
PARITY_FAILED = "failed"
MAX_EXAMPLES = 20
OUTPUT_SCHEMA = "specter_formatted_task_dataset/reconstructed_v1"
# A train split's trained negatives (row, query and document ids only). An ids-only
# train split ships it next to its artifact; the rebuilt split gets a copy.
TRAINING_ROWS = "training_rows.parquet"


@dataclass
class DiscrepancyReport:
    counts: Counter = field(default_factory=Counter)
    examples: list[dict[str, Any]] = field(default_factory=list)

    def add(self, table: str, key: Any, column: str, kind: str, **details: Any) -> None:
        self.counts[f"{table}.{column}.{kind}"] += 1
        if len(self.examples) < MAX_EXAMPLES:
            self.examples.append(
                {"table": table, "key": key, "column": column, "kind": kind, **details}
            )

    @property
    def total(self) -> int:
        return sum(self.counts.values())

    def to_json(self) -> dict[str, Any]:
        return {
            "total": self.total,
            "counts": dict(sorted(self.counts.items())),
            "examples": self.examples,
        }


@dataclass
class ReconstructionResult:
    target: str
    output: Path | None
    parity: str
    discrepancies: DiscrepancyReport
    contract: dict[str, Any] | None = None
    dropped_rows: int = 0
    dropped_documents: int = 0


def load_artifact(
    directory: Path,
) -> tuple[ArtifactManifest, list[dict[str, Any]], list[dict[str, Any]]]:
    manifest = ArtifactManifest.read(directory / ARTIFACT_MANIFEST)
    query_rows = pq.read_table(directory / manifest.query_records.path).to_pylist()
    document_rows = pq.read_table(directory / manifest.documents.path).to_pylist()
    return manifest, query_rows, document_rows


def load_side(directory: Path, manifest: ArtifactManifest) -> dict[str, list[dict[str, Any]]]:
    """A haystack artifact's anchor documents (``anchors``) and identifier tables."""
    side = {
        name: pq.read_table(directory / spec["path"]).to_pylist()
        for name, spec in manifest.tables.items()
    }
    if manifest.anchors is not None:
        side["anchors"] = pq.read_table(directory / manifest.anchors.path).to_pylist()
    return side


def _rebuild_rows(
    table_name: str,
    spec: TableSpec,
    rows: list[dict[str, Any]],
    resolve,
    report: DiscrepancyReport,
) -> tuple[list[dict[str, Any]], set[str]]:
    """Return output rows and the keys of rows whose text did not match."""
    rebuilt = []
    bad_keys: set[str] = set()
    for row in rows:
        key = row.get(spec.key)
        output: dict[str, Any] = {}
        for column in spec.columns:
            if column.policy == POLICY_COPY:
                output[column.name] = row.get(column.name)
            elif column.policy == POLICY_SHA256:
                expected = row.get(column.manifest_column)
                text = resolve(column.name, row)
                if expected is None:
                    output[column.name] = None
                    if text is not None:
                        report.add(table_name, key, column.name, "unexpected_text")
                        bad_keys.add(key)
                    continue
                if text is None:
                    report.add(table_name, key, column.name, "missing")
                    bad_keys.add(key)
                elif text_sha256(text) != expected:
                    report.add(table_name, key, column.name, "changed", expected_sha256=expected)
                    bad_keys.add(key)
                output[column.name] = text
        rebuilt.append(output)
    return rebuilt, bad_keys


def check_resolver(
    manifest: ArtifactManifest,
    query_rows: list[dict[str, Any]],
    document_rows: list[dict[str, Any]],
    resolver: TextResolver,
) -> DiscrepancyReport:
    """Hash every restricted column the resolver recreates without writing output."""
    report = DiscrepancyReport()
    _rebuild_rows("documents", manifest.documents, document_rows, resolver.document_text, report)
    _rebuild_rows("query_records", manifest.query_records, query_rows, resolver.query_text, report)
    return report


def _referenced_doc_ids(row: Mapping[str, Any]) -> set[str]:
    referenced = set()
    if row.get("doc_id"):
        referenced.add(row["doc_id"])
    try:
        candidates = json.loads(row.get("candidates") or "[]")
    except ValueError:
        return referenced
    referenced.update(
        candidate.get("doc_id") for candidate in candidates if candidate.get("doc_id")
    )
    return referenced


def reconstruct(
    manifest: ArtifactManifest,
    query_rows: list[dict[str, Any]],
    document_rows: list[dict[str, Any]],
    resolver: TextResolver,
    output: Path,
    *,
    allow_partial: bool = False,
    provenance: Mapping[str, Any] | None = None,
    side: Mapping[str, list[dict[str, Any]]] | None = None,
) -> ReconstructionResult:
    if manifest.haystack:
        return _reconstruct_haystack(
            manifest, query_rows, document_rows, side or {}, resolver, output,
            allow_partial=allow_partial, provenance=provenance,
        )
    target = f"{manifest.dataset}:{manifest.variant}"
    report = DiscrepancyReport()
    documents, bad_docs = _rebuild_rows(
        "documents", manifest.documents, document_rows, resolver.document_text, report
    )
    queries, bad_rows = _rebuild_rows(
        "query_records", manifest.query_records, query_rows, resolver.query_text, report
    )

    if report.total and not allow_partial:
        return ReconstructionResult(
            target=target, output=None, parity=PARITY_FAILED, discrepancies=report
        )

    doc_key = manifest.documents.key
    row_key = manifest.query_records.key
    if report.total:
        documents = [document for document in documents if document.get(doc_key) not in bad_docs]
        queries = [
            row
            for row in queries
            if row.get(row_key) not in bad_rows and not (_referenced_doc_ids(row) & bad_docs)
        ]
    parity = PARITY_PARTIAL if report.total else PARITY_EXACT

    if output.exists():
        shutil.rmtree(output)
    output.mkdir(parents=True)
    query_columns = [column.name for column in manifest.query_records.output_columns]
    document_columns = [column.name for column in manifest.documents.output_columns]
    write_query_records(output, queries, query_columns)
    store = write_document_store(output, documents, document_columns)
    contract = validate_contract(queries, {document[doc_key] for document in documents})

    stats = {
        "parity": parity,
        "query_records": query_stats(queries),
        "documents": {"rows": len(documents)},
        "row_id_validation": {
            "missing_or_empty": contract["missing_or_empty_row_ids"],
            "duplicates": contract["duplicate_row_ids"],
        },
        "unresolved_doc_id_references": contract["unresolved_doc_id_references"],
        "single_positive_validation": {
            "zero_positive_rows": contract["zero_positive_rows"],
            "multiple_positive_rows": contract["multiple_positive_rows"],
        },
        "contract_passed": contract["passed"],
        "dropped": {
            "query_records": len(query_rows) - len(queries),
            "documents": len(document_rows) - len(documents),
        },
        "discrepancies": report.to_json(),
    }
    write_json(output / STATS, stats)
    write_json(
        output / MANIFEST,
        {
            "schema_version": OUTPUT_SCHEMA,
            "dataset_name": manifest.dataset,
            "dataset_setting": manifest.dataset_setting,
            "variant": manifest.variant,
            "parity": parity,
            "source": {
                "collection_version": manifest.collection_version,
                "source_version": manifest.source_version,
                "reconstruction_manifest_schema": manifest.schema_version,
                "text_normalization": manifest.text_normalization,
            },
            "upstream": manifest.upstream,
            "query_records_path": QUERY_RECORDS_DIR,
            "query_records_format": "parquet",
            "query_records_partitioning": [
                column for column in PARTITION_COLUMNS if column in query_columns
            ],
            "document_store": {
                "path": DOCUMENT_STORE,
                "format": "arrow_ipc_file",
                "rows": len(documents),
                "size_bytes": store.stat().st_size,
            },
            "generation": {
                "package": "specter3-datasets",
                "version": __version__,
                **(provenance or {}),
            },
        },
    )
    return ReconstructionResult(
        target=target,
        output=output,
        parity=parity,
        discrepancies=report,
        contract=contract,
        dropped_rows=len(query_rows) - len(queries),
        dropped_documents=len(document_rows) - len(documents),
    )


def _diff(spec: TableSpec, expected_rows, actual_rows) -> dict[str, Any]:
    expected = {
        row[spec.key]: canonical_row(row, spec.columns, text_hashed=True) for row in expected_rows
    }
    actual = {
        row.get(spec.key): canonical_row(row, spec.columns, text_hashed=False)
        for row in actual_rows
    }
    missing = [key for key in expected if key not in actual]
    extra = [key for key in actual if key not in expected]
    changed = [key for key in expected if key in actual and expected[key] != actual[key]]
    return {
        "missing": len(missing),
        "extra": len(extra),
        "changed": len(changed),
        "examples": {
            "missing": missing[:MAX_EXAMPLES],
            "extra": extra[:MAX_EXAMPLES],
            "changed": changed[:MAX_EXAMPLES],
        },
    }


def _is_subset(result: Mapping[str, Any], query_rows, document_rows) -> bool:
    """Whether a verified root holds only published rows (see ``verify``)."""
    if query_rows is None or document_rows is None or not result["contract"]["passed"]:
        return False
    diffs = [result[name] for name in ("query_records_diff", "documents_diff") if name in result]
    return all(diff["extra"] == 0 and diff["changed"] == 0 for diff in diffs)


def verify(
    root: Path, manifest: ArtifactManifest, query_rows=None, document_rows=None, side=None
) -> dict[str, Any]:
    """Compare a reconstructed root with its manifest's expected digests.

    With the manifest rows, mismatches also get a per-key diff, and ``subset``
    says whether the root is a consistent subset of the release: every row it
    holds matches its published row and hashes, nothing is extra, and the kept
    rows reference only kept documents. That is what a partial rebuild should
    be. A haystack also needs ``side`` (its identifier tables) for this check.
    """
    if manifest.haystack:
        return _verify_haystack(root, manifest, query_rows, document_rows, side)
    actual_queries = read_query_records(root).to_pylist()
    actual_documents = read_document_store(root).to_pylist()
    query_spec, document_spec = manifest.query_records, manifest.documents
    digests = {
        "query_records": rows_digest(
            actual_queries, query_spec.columns, query_spec.key, text_hashed=False
        ),
        "documents": rows_digest(
            actual_documents, document_spec.columns, document_spec.key, text_hashed=False
        ),
    }
    expected = manifest.expected.get("digests", {})
    result: dict[str, Any] = {
        "target": f"{manifest.dataset}:{manifest.variant}",
        "digests": digests,
        "expected_digests": expected,
        "matches": {name: digests[name] == expected.get(name) for name in digests},
        "contract": validate_contract(
            actual_queries, {row.get(document_spec.key) for row in actual_documents}
        ),
    }
    result["parity"] = all(result["matches"].values()) and result["contract"]["passed"]
    if query_rows is not None and not result["matches"]["query_records"]:
        result["query_records_diff"] = _diff(query_spec, query_rows, actual_queries)
    if document_rows is not None and not result["matches"]["documents"]:
        result["documents_diff"] = _diff(document_spec, document_rows, actual_documents)
    result["subset"] = _is_subset(result, query_rows, document_rows)
    return result


def _anchor_texts(
    manifest: ArtifactManifest,
    anchors: list[dict[str, Any]],
    resolver: TextResolver,
    report: DiscrepancyReport,
) -> dict[str, str]:
    if manifest.anchors is None:
        return {}
    rebuilt, bad = _rebuild_rows("anchors", manifest.anchors, anchors, resolver.document_text, report)
    key = manifest.anchors.key
    return {row[key]: row.get("text") for row in rebuilt if row.get(key) not in bad and row.get("text")}


def _haystack_tables(manifest: ArtifactManifest, side: Mapping[str, list[dict[str, Any]]]):
    return {name: list(side.get(name, [])) for name in manifest.tables}


def _reconstruct_haystack(
    manifest: ArtifactManifest,
    query_rows: list[dict[str, Any]],
    document_rows: list[dict[str, Any]],
    side: Mapping[str, list[dict[str, Any]]],
    resolver: TextResolver,
    output: Path,
    *,
    allow_partial: bool,
    provenance: Mapping[str, Any] | None,
) -> ReconstructionResult:
    """Rebuild a test haystack: its queries, document store and identifier tables.

    A query whose text the adapter does not rebuild from its id takes the text of its anchor
    document (``anchors``), which the query's hash then checks.
    """
    target = f"{manifest.dataset}:{manifest.variant}"
    report = DiscrepancyReport()
    anchor_texts = _anchor_texts(manifest, list(side.get("anchors", [])), resolver, report)

    def query_text(column: str, row: Mapping[str, Any]) -> str | None:
        text = resolver.query_text(column, row)
        if text is None and column == "query_text":
            text = anchor_texts.get(row.get("anchor_doc_id"))
        return text

    documents, bad_docs = _rebuild_rows(
        "documents", manifest.documents, document_rows, resolver.document_text, report
    )
    queries, bad_queries = _rebuild_rows(
        "queries", manifest.query_records, query_rows, query_text, report
    )
    if report.total and not allow_partial:
        return ReconstructionResult(
            target=target, output=None, parity=PARITY_FAILED, discrepancies=report
        )
    doc_key, query_key = manifest.documents.key, manifest.query_records.key
    tables = _haystack_tables(manifest, side)
    if report.total:
        documents = [row for row in documents if row.get(doc_key) not in bad_docs]
        queries = [row for row in queries if row.get(query_key) not in bad_queries]
        tables["qrels"] = [
            row for row in tables.get("qrels", [])
            if row.get("query_id") not in bad_queries and row.get("doc_id") not in bad_docs
        ]
        if "corpus" in tables:
            tables["corpus"] = [row for row in tables["corpus"] if row.get("doc_id") not in bad_docs]
        if "doc_aliases" in tables:
            tables["doc_aliases"] = [
                row for row in tables["doc_aliases"]
                if row.get("doc_id") not in bad_docs and row.get("canonical_doc_id") not in bad_docs
            ]
    parity = PARITY_PARTIAL if report.total else PARITY_EXACT

    if output.exists():
        shutil.rmtree(output)
    output.mkdir(parents=True)
    query_columns = [column.name for column in manifest.query_records.output_columns]
    write_query_records(output, queries, query_columns, HAYSTACK_QUERIES_DIR)
    for name, rows in tables.items():
        columns = list(rows[0]) if rows else _table_columns(manifest, name)
        write_query_records(output, rows, columns, name)
    document_columns = [column.name for column in manifest.documents.output_columns]
    store = write_document_store(output, documents, document_columns)
    contract = validate_haystack(queries, {row[doc_key] for row in documents}, tables)
    stats = {
        "parity": parity,
        "queries": query_stats(queries),
        "documents": {"rows": len(documents)},
        "tables": {name: {"rows": len(rows)} for name, rows in tables.items()},
        "contract_passed": contract["passed"],
        "dropped": {
            "queries": len(query_rows) - len(queries),
            "documents": len(document_rows) - len(documents),
        },
        "discrepancies": report.to_json(),
    }
    write_json(output / STATS, stats)
    write_json(
        output / MANIFEST,
        {
            "schema_version": OUTPUT_SCHEMA,
            "dataset_name": manifest.dataset,
            "dataset_setting": manifest.dataset_setting,
            "variant": manifest.variant,
            "layout": manifest.layout,
            "parity": parity,
            "source": {
                "collection_version": manifest.collection_version,
                "source_version": manifest.source_version,
                "reconstruction_manifest_schema": manifest.schema_version,
                "text_normalization": manifest.text_normalization,
            },
            "upstream": manifest.upstream,
            "tables": {
                HAYSTACK_QUERIES_DIR: {"path": HAYSTACK_QUERIES_DIR, "rows": len(queries)},
                **{name: {"path": name, "rows": len(rows)} for name, rows in tables.items()},
            },
            "document_store": {
                "path": DOCUMENT_STORE,
                "format": "arrow_ipc_file",
                "rows": len(documents),
                "size_bytes": store.stat().st_size,
            },
            "notes": manifest.notes,
            "generation": {
                "package": "specter3-datasets",
                "version": __version__,
                **(provenance or {}),
            },
        },
    )
    return ReconstructionResult(
        target=target,
        output=output,
        parity=parity,
        discrepancies=report,
        contract=contract,
        dropped_rows=len(query_rows) - len(queries),
        dropped_documents=len(document_rows) - len(documents),
    )


def _table_columns(manifest: ArtifactManifest, name: str) -> list[str]:
    return list(manifest.tables[name].get("columns") or [])


def _verify_haystack(
    root: Path, manifest: ArtifactManifest, query_rows=None, document_rows=None, side=None
) -> dict[str, Any]:
    actual_queries = read_query_records(root, HAYSTACK_QUERIES_DIR).to_pylist()
    actual_documents = read_document_store(root).to_pylist()
    query_spec, document_spec = manifest.query_records, manifest.documents
    tables = {
        name: read_query_records(root, name).to_pylist() if (root / name).is_dir() else []
        for name in manifest.tables
    }
    digests = {
        "query_records": rows_digest(
            actual_queries, query_spec.columns, query_spec.key, text_hashed=False
        ),
        "documents": rows_digest(
            actual_documents, document_spec.columns, document_spec.key, text_hashed=False
        ),
        **{
            name: table_digest(tables[name], _table_columns(manifest, name))
            for name in manifest.tables
        },
    }
    expected = manifest.expected.get("digests", {})
    result: dict[str, Any] = {
        "target": f"{manifest.dataset}:{manifest.variant}",
        "digests": digests,
        "expected_digests": expected,
        "matches": {name: digests[name] == expected.get(name) for name in digests},
        "contract": validate_haystack(
            actual_queries, {row.get(document_spec.key) for row in actual_documents}, tables
        ),
    }
    result["parity"] = all(result["matches"].values()) and result["contract"]["passed"]
    if query_rows is not None and not result["matches"]["query_records"]:
        result["query_records_diff"] = _diff(query_spec, query_rows, actual_queries)
    if document_rows is not None and not result["matches"]["documents"]:
        result["documents_diff"] = _diff(document_spec, document_rows, actual_documents)
    if side is not None:
        expected_tables = _haystack_tables(manifest, side)
        result["tables_subset"] = {
            name: result["matches"][name]
            or _rows_within(tables[name], expected_tables[name], _table_columns(manifest, name))
            for name in manifest.tables
        }
    result["subset"] = _is_subset(result, query_rows, document_rows) and (
        side is not None and all(result["tables_subset"].values())
    )
    return result


def _rows_within(actual, expected, columns: list[str]) -> bool:
    """Whether every actual identifier-table row is one of the expected rows."""

    def key(row):
        return tuple(json.dumps(row.get(column), sort_keys=True, default=str) for column in columns)

    allowed = {key(row) for row in expected}
    return all(key(row) in allowed for row in actual)


def install_training_rows(source: Path, output: Path) -> int:
    """Put a train split's training rows next to its rebuilt rows; returns how many.

    The file is copied unchanged when every training row was rebuilt. A partial
    rebuild keeps the training rows of the rows it wrote.
    """
    rebuilt = set(read_query_records(output).column("row_id").to_pylist())
    table = pq.read_table(source)
    kept = [row_id in rebuilt for row_id in table.column("row_id").to_pylist()]
    if all(kept):
        shutil.copyfile(source, output / TRAINING_ROWS)
        return table.num_rows
    table = table.filter(pa.array(kept))
    pq.write_table(table, output / TRAINING_ROWS)
    return table.num_rows


def verify_training_rows(root: Path, expected_sha256: str, partial: bool) -> str | None:
    """Problem with a rebuilt split's training rows, or None when they match the release."""
    path = root / TRAINING_ROWS
    if not path.is_file():
        return f"{TRAINING_ROWS} is missing"
    if partial:
        rebuilt = set(read_query_records(root).column("row_id").to_pylist())
        extra = set(pq.read_table(path, columns=["row_id"]).column("row_id").to_pylist()) - rebuilt
        return f"{TRAINING_ROWS} names {len(extra)} rows that are not in the split" if extra else None
    return None if file_sha256(path) == expected_sha256 else f"{TRAINING_ROWS} differs from the release"
