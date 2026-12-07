"""Rebuild a formatted task dataset from a manifest plus upstream text."""

from __future__ import annotations

import json
import shutil
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping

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
    write_document_store,
    write_json,
    write_query_records,
)
from specter3.datasets.manifest import (
    ARTIFACT_MANIFEST,
    PARTITION_COLUMNS,
    POLICY_COPY,
    POLICY_SHA256,
    ArtifactManifest,
    TableSpec,
    canonical_row,
    query_stats,
    rows_digest,
    text_sha256,
)

PARITY_EXACT = "exact"
PARITY_PARTIAL = "partial"
PARITY_FAILED = "failed"
MAX_EXAMPLES = 20
OUTPUT_SCHEMA = "specter_formatted_task_dataset/reconstructed_v1"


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
) -> ReconstructionResult:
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


def verify(
    root: Path, manifest: ArtifactManifest, query_rows=None, document_rows=None
) -> dict[str, Any]:
    """Compare a reconstructed root with its manifest's expected digests.

    With the manifest rows, mismatches also get a per-key diff.
    """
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
    return result
