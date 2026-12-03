"""I/O, caching, path resolution, and low-level table reading for dataset loaders.
"""
from __future__ import annotations
import datetime
import json
import logging
import re
import subprocess
from pathlib import Path
import pyarrow as pa
import pyarrow.parquet as pq

from specter3.config import DatasetConfig

logger = logging.getLogger(__name__)


# Per-worker cache: docstore opened once per worker process.
_docstore_cache: dict[str, tuple[pa.Table, dict[str, int]]] = {}

# Columns read for each dataset format.
_QUERY_RECORDS_COLS = ["query_id", "query_text", "doc_id", "candidates"]
_LONGFORM_COLS = ["group_id", "anchor_text", "query", "candidate_text", "label"]


def _present_cols(wanted: list[str], available) -> list[str]:
    """Return the `wanted` columns that are actually present in `available`."""
    avail = set(available)
    return [c for c in wanted if c in avail]


def _parse_candidates(raw):
    """Normalize a candidates cell to a list (JSON-decoding string payloads)."""
    return json.loads(raw) if isinstance(raw, str) else raw


def _empty_output(num_neg: int, group_by: bool = False) -> dict[str, list]:
    """Empty training-row accumulator: anchor, positive, negative_1..num_neg [, group_id]."""
    out = {"anchor": [], "positive": [], **{f"negative_{i+1}": [] for i in range(num_neg)}}
    if group_by:
        out["group_id"] = []
    return out


def _sync_s3_docstore(s3_path: str, local_cache_dir: str) -> str:
    """Download S3 docstore to local cache; re-download only if stale (ETag check).

    Local path mirrors the S3 key structure under local_cache_dir.
    """
    import s3fs
    from filelock import FileLock

    rel = s3_path.removeprefix("s3://")
    local_path = Path(local_cache_dir) / rel
    meta_path = local_path.with_suffix(".meta.json")
    lock_path = local_path.with_suffix(".lock")

    local_path.parent.mkdir(parents=True, exist_ok=True)

    with FileLock(str(lock_path)):
        fs = s3fs.S3FileSystem()
        remote_key = s3_path.removeprefix("s3://")
        remote_etag = fs.info(remote_key).get("ETag", "")
        cached_etag = json.loads(meta_path.read_text())["etag"] if meta_path.exists() else ""

        if not local_path.exists() or remote_etag != cached_etag:
            logger.info("downloading docstore: %s -> %s", s3_path, local_path)
            subprocess.run(
                ["aws", "s3", "cp", s3_path, str(local_path)],
                check=True,
            )
            meta_path.write_text(json.dumps({"etag": remote_etag, "s3_path": s3_path}))

    return str(local_path)


def _get_docstore(docstore_path: str, local_cache_dir: str | None = None) -> tuple[pa.Table, dict[str, int]]:
    if docstore_path in _docstore_cache:
        return _docstore_cache[docstore_path]

    if docstore_path.startswith("s3://"):
        if not local_cache_dir:
            raise ValueError(f"local_cache_dir required to download docstore from S3: {docstore_path}")
        local_path = _sync_s3_docstore(docstore_path, local_cache_dir)
    else:
        local_path = docstore_path

    table = pa.ipc.open_file(pa.memory_map(local_path, "r")).read_all()
    id_col = "doc_id" if "doc_id" in table.schema.names else "id"
    index = {doc_id: i for i, doc_id in enumerate(table.column(id_col).to_pylist())}
    _docstore_cache[docstore_path] = (table, index)
    return table, index


def _sync_s3_dataset(s3_path: str, local_cache_dir: str) -> str:
    """Sync an S3 prefix to a mirrored local directory via `aws s3 sync`.

    Local path mirrors the S3 key structure under local_cache_dir.
    """
    from filelock import FileLock

    rel = s3_path.removeprefix("s3://").rstrip("/")
    dest = Path(local_cache_dir) / rel
    sentinel = dest / ".sync_complete"
    lock_path = Path(local_cache_dir) / (rel.replace("/", "_") + ".lock")

    if sentinel.exists():
        return str(dest)

    lock_path.parent.mkdir(parents=True, exist_ok=True)
    with FileLock(str(lock_path)):
        if sentinel.exists():
            return str(dest)
        logger.info("syncing s3 dataset: %s -> %s", s3_path, dest)
        dest.mkdir(parents=True, exist_ok=True)
        subprocess.run(
            ["aws", "s3", "sync", s3_path, str(dest), "--quiet"],
            check=True,
        )
        logger.info("sync complete: %s", dest)
        (dest / "sync_info.txt").write_text(
            f"s3_path: {s3_path}\n"
            f"local_path: {dest}\n"
            f"last_synced: {datetime.datetime.now(datetime.timezone.utc).isoformat()}\n"
        )
        sentinel.touch()

    return str(dest)


def _files_for_path(path: str, local_cache_dir: str | None = None) -> list[str]:
    """Resolve parquet files for a path. Syncs S3 paths locally when local_cache_dir is set."""
    if path.startswith("s3://"):
        if local_cache_dir:
            local_path = _sync_s3_dataset(path, local_cache_dir)
            p = Path(local_path)
            files = sorted(p.glob("**/*.parquet"))
            return [str(f) for f in files]

        import s3fs
        fs = s3fs.S3FileSystem()
        key = path.removeprefix("s3://").rstrip("/")
        info = fs.info(key)
        if info["type"] == "file":
            return [path]
        files = [f"s3://{f}" for f in sorted(fs.glob(f"{key}/**/*.parquet") + fs.glob(f"{key}/*.parquet"))]
        return files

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
    """Return (qr_path, docstore_path) for a query_records format spec."""
    root = spec.path.rstrip("/")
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


def _open_query_records(spec: DatasetConfig, effective_cache_dir: str | None = None) -> tuple:
    """Resolve query_records paths, load the docstore, and list parquet files.

    Returns (text_col, doc_index, files).
    """
    cache = effective_cache_dir if effective_cache_dir is not None else spec.local_cache_dir
    qr_path, docstore_path = _resolve_dataset_paths(spec)
    docstore, doc_index = _get_docstore(docstore_path, cache)
    text_col = docstore.column("text")
    files = _files_for_path(qr_path, local_cache_dir=cache)
    return text_col, doc_index, files
