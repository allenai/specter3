"""I/O, caching, path resolution, and low-level table reading for dataset loaders.
"""
from __future__ import annotations
import json
import logging
import re
from pathlib import Path
import pyarrow as pa
import pyarrow.parquet as pq

from specter3.config import DatasetConfig
from specter3.paths import resolve

logger = logging.getLogger(__name__)


# Per-worker cache: docstore opened once per worker process.
_docstore_cache: dict[str, tuple[pa.Table, dict[str, int]]] = {}

# Columns read for each dataset format.
_QUERY_RECORDS_COLS = ["query_id", "query_text", "doc_id", "candidates"]


def _present_cols(wanted: list[str], available) -> list[str]:
    """Return the `wanted` columns that are actually present in `available`."""
    avail = set(available)
    return [c for c in wanted if c in avail]


def _parse_candidates(raw):
    """Normalize a candidates cell to a list (JSON-decoding string payloads)."""
    return json.loads(raw) if isinstance(raw, str) else raw


def _empty_output(num_neg: int) -> dict[str, list]:
    """Empty training-row accumulator: anchor, positive, negative_1..num_neg."""
    return {"anchor": [], "positive": [], **{f"negative_{i+1}": [] for i in range(num_neg)}}


def _get_docstore(docstore_path: str) -> tuple[pa.Table, dict[str, int]]:
    """Memory-map a document store (Arrow IPC file with doc_id/id and text columns); opened once per process."""
    if docstore_path in _docstore_cache:
        return _docstore_cache[docstore_path]
    table = pa.ipc.open_file(pa.memory_map(docstore_path, "r")).read_all()
    id_col = "doc_id" if "doc_id" in table.schema.names else "id"
    index = {doc_id: i for i, doc_id in enumerate(table.column(id_col).to_pylist())}
    _docstore_cache[docstore_path] = (table, index)
    return table, index


def _files_for_path(path: str) -> list[str]:
    """Parquet files under a path (a single file, or every *.parquet below a folder)."""
    p = Path(path)
    if p.is_file():
        return [str(p)]
    return [str(f) for f in sorted(p.glob("**/*.parquet"))]


def _read_concat_table(files: list[str], wanted: list[str]) -> pa.Table:
    """Read the `wanted` columns present in each parquet file and concat into one table."""
    tables = []
    for f in files:
        pf = pq.ParquetFile(f)
        cols = _present_cols(wanted, pf.schema_arrow.names)
        tables.append(pf.read(columns=cols))
    return pa.concat_tables(tables, promote_options="default")


def _resolve_text(doc_id: str, inline_text: str | None, text_col, doc_index) -> str | None:
    if inline_text:
        return inline_text
    if text_col is not None and doc_id in doc_index:
        return text_col[doc_index[doc_id]].as_py()
    return None


_ENTITY_MENTION_RE = re.compile(r"\[MS\]\s*(.*?)\s*\[ME\]", re.DOTALL)


def _apply_entity_marker_mode(text: str, mode: str | None) -> str:
    """Reformat a BELB-style anchor's [MS]/[ME] target-mention markers per `mode`.

    None/"wrapped" (default): leave text unchanged.
    "repeated_span": strip the [MS]/[ME] markers (the mention text itself stays
    in place in the context) and append the bare mention text once more at the
    end, for the marker-free/repeated-span ablation.
    Text without markers is returned unchanged in either mode.
    """
    if not mode or mode == "wrapped" or not text:
        return text
    match = _ENTITY_MENTION_RE.search(text)
    if not match:
        return text
    mention = match.group(1)
    stripped = _ENTITY_MENTION_RE.sub(mention, text, count=1)
    return f"{stripped} Entity: {mention}"


def _label_is_positive(label) -> bool:
    if isinstance(label, str):
        return label.lower() == "positive"
    return label > 0


def _infer_dataset_setting(root: str) -> str:
    """Infer dataset_setting from path — last non-version/revision segment."""
    parts = root.rstrip("/").split("/")
    for part in reversed(parts):
        if re.match(r'^v\d+', part) or re.match(r'^r\d+', part):
            continue
        return part
    raise ValueError(
        f"Cannot infer dataset_setting from path '{root}'. "
        "Set dataset_setting explicitly in DatasetConfig."
    )


def _resolve_dataset_paths(spec: DatasetConfig) -> tuple[str, str]:
    """Return (qr_path, docstore_path) for a dataset: <root>/query_records/dataset_setting=<s>/split=<s> and
    <root>/document_store.arrow, where <root> is the dataset's path under the data folder (specter3.paths)."""
    root = resolve(spec.path).rstrip("/")
    if "query_records" in root:
        docstore_root = root[:root.index("query_records")].rstrip("/")
        return root, f"{docstore_root}/document_store.arrow"
    setting = spec.dataset_setting or _infer_dataset_setting(root)
    qr_path = f"{root}/query_records/dataset_setting={setting}/split={spec.split}"
    return qr_path, f"{root}/document_store.arrow"


def _resolve_anchor_text(rows: dict, i: int, has_query_text: bool, has_doc_id: bool, text_col, doc_index,
                          entity_marker_mode: str | None = None) -> str | None:
    """Resolve the anchor/query text for row i of a query_records table.

    query_text is used when present; otherwise doc_id is resolved via the docstore.
    query_id is never used as the query text itself. entity_marker_mode controls
    how BELB-style [MS]/[ME] target-mention markers are formatted (see
    _apply_entity_marker_mode).
    """
    if has_query_text and rows["query_text"][i]:
        text = rows["query_text"][i]
    elif has_doc_id and rows["doc_id"][i]:
        text = _resolve_text(str(rows["doc_id"][i]), None, text_col, doc_index)
    else:
        return None
    return _apply_entity_marker_mode(text, entity_marker_mode) if text else text


def _open_query_records(spec: DatasetConfig) -> tuple:
    """Resolve query_records paths, load the docstore, and list parquet files.

    Returns (text_col, doc_index, files).
    """
    qr_path, docstore_path = _resolve_dataset_paths(spec)
    docstore, doc_index = _get_docstore(docstore_path)
    text_col = docstore.column("text")
    files = _files_for_path(qr_path)
    return text_col, doc_index, files
