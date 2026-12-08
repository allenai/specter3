"""Read, write and validate formatted task datasets.

A formatted task dataset is the layout every SPECTER3 dataset split uses:
``query_records/`` (Parquet) partitioned by ``dataset_setting`` and ``split``,
a ``document_store.arrow`` (Arrow IPC file) keyed by ``doc_id``, and
``manifest.json`` and ``stats.json``.
"""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable, Mapping

import pyarrow as pa
import pyarrow.dataset as ds
import pyarrow.ipc as ipc
import pyarrow.parquet as pq

from specter3.datasets.manifest import PARTITION_COLUMNS

QUERY_RECORDS_DIR = "query_records"
DOCUMENT_STORE = "document_store.arrow"
MANIFEST = "manifest.json"
STATS = "stats.json"


def _undictionary(table: pa.Table) -> pa.Table:
    for index, schema_field in enumerate(table.schema):
        if pa.types.is_dictionary(schema_field.type):
            table = table.set_column(
                index, schema_field.name, table.column(index).cast(schema_field.type.value_type)
            )
    return table


def read_query_records(root: Path, directory: str = QUERY_RECORDS_DIR) -> pa.Table:
    """A hive-partitioned table under ``root/directory`` (query records, or a haystack table)."""
    partitioning = ds.HivePartitioning.discover(infer_dictionary=True)
    dataset = ds.dataset(root / directory, format="parquet", partitioning=partitioning)
    return _undictionary(dataset.to_table())


def read_document_store(root: Path) -> pa.Table:
    with ipc.open_file(root / DOCUMENT_STORE) as reader:
        return _undictionary(reader.read_all())


def write_query_records(
    root: Path, rows: list[dict[str, Any]], columns: list[str], directory: str = QUERY_RECORDS_DIR
) -> list[Path]:
    """Write rows partitioned by the partition columns present in ``columns``."""
    partition_columns = [column for column in PARTITION_COLUMNS if column in columns]
    data_columns = [column for column in columns if column not in partition_columns]
    groups: dict[tuple[str, ...], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        groups[tuple(str(row[column]) for column in partition_columns)].append(row)
    if not groups and not partition_columns:
        groups[()] = []
    written = []
    for values, group in sorted(groups.items()):
        folder = root / directory
        for column, value in zip(partition_columns, values):
            folder = folder / f"{column}={value}"
        folder.mkdir(parents=True, exist_ok=True)
        table = pa.Table.from_pylist(
            [{column: row.get(column) for column in data_columns} for row in group]
        )
        if not group:
            table = pa.table({column: pa.array([], pa.string()) for column in data_columns})
        path = folder / "part-00000.parquet"
        pq.write_table(table, path)
        written.append(path)
    return written


def write_document_store(root: Path, rows: list[dict[str, Any]], columns: list[str]) -> Path:
    table = pa.Table.from_pylist([{column: row.get(column) for column in columns} for row in rows])
    path = root / DOCUMENT_STORE
    with ipc.new_file(path, table.schema) as writer:
        writer.write_table(table)
    return path


def write_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")


def validate_contract(rows: Iterable[Mapping[str, Any]], doc_ids: set[str]) -> dict[str, Any]:
    """Row id, document reference and single-positive checks from the contract."""
    seen: set[str] = set()
    missing_row_ids = duplicate_row_ids = unresolved = zero_positive = multi_positive = (
        bad_candidates
    ) = 0
    examples: dict[str, list[str]] = defaultdict(list)

    def note(kind: str, value: str) -> None:
        if len(examples[kind]) < 10:
            examples[kind].append(value)

    total = 0
    for row in rows:
        total += 1
        row_id = row.get("row_id")
        if not isinstance(row_id, str) or not row_id.strip():
            missing_row_ids += 1
            continue
        if row_id in seen:
            duplicate_row_ids += 1
            note("duplicate_row_id", row_id)
        seen.add(row_id)
        anchor = row.get("doc_id")
        if anchor and anchor not in doc_ids:
            unresolved += 1
            note("unresolved_doc_id", str(anchor))
        try:
            candidates = json.loads(row.get("candidates") or "")
        except (TypeError, ValueError):
            bad_candidates += 1
            note("bad_candidates", row_id)
            continue
        positives = 0
        for candidate in candidates:
            if candidate.get("doc_id") not in doc_ids:
                unresolved += 1
                note("unresolved_doc_id", str(candidate.get("doc_id")))
            if candidate.get("label") == 1:
                positives += 1
        if positives == 0:
            zero_positive += 1
            note("zero_positive", row_id)
        elif positives > 1:
            multi_positive += 1
            note("multiple_positive", row_id)
    failures = (
        missing_row_ids
        + duplicate_row_ids
        + unresolved
        + zero_positive
        + multi_positive
        + bad_candidates
    )
    return {
        "rows": total,
        "missing_or_empty_row_ids": missing_row_ids,
        "duplicate_row_ids": duplicate_row_ids,
        "unresolved_doc_id_references": unresolved,
        "zero_positive_rows": zero_positive,
        "multiple_positive_rows": multi_positive,
        "unparseable_candidates": bad_candidates,
        "examples": dict(examples),
        "passed": failures == 0,
    }


def validate_haystack(
    queries: Iterable[Mapping[str, Any]],
    doc_ids: set[str],
    tables: Mapping[str, list[Mapping[str, Any]]],
) -> dict[str, Any]:
    """Haystack contract: unique query ids; every qrels, corpus and alias document is in the
    document store and every qrels query is a query. (Anchors may live in the test split.)"""
    examples: dict[str, list[str]] = defaultdict(list)
    counts: dict[str, int] = defaultdict(int)

    def note(kind: str, value: Any) -> None:
        counts[kind] += 1
        if len(examples[kind]) < 10:
            examples[kind].append(str(value))

    query_ids: set[str] = set()
    for row in queries:
        query_id = row.get("query_id")
        if not isinstance(query_id, str) or not query_id:
            note("missing_query_id", query_id)
        elif query_id in query_ids:
            note("duplicate_query_id", query_id)
        query_ids.add(query_id)
    for row in tables.get("qrels", []):
        if row.get("query_id") not in query_ids:
            note("unresolved_qrels_query", row.get("query_id"))
        if row.get("doc_id") not in doc_ids:
            note("unresolved_doc_id", row.get("doc_id"))
    for row in tables.get("corpus", []):
        if row.get("doc_id") not in doc_ids:
            note("unresolved_doc_id", row.get("doc_id"))
    for row in tables.get("doc_aliases", []):
        if row.get("canonical_doc_id") not in doc_ids:
            note("unresolved_doc_id", row.get("canonical_doc_id"))
    return {
        "queries": len(query_ids),
        **{kind: counts[kind] for kind in ("missing_query_id", "duplicate_query_id",
                                           "unresolved_qrels_query", "unresolved_doc_id")},
        "examples": dict(examples),
        "passed": not any(counts.values()),
    }
