"""Eval-sample construction (per-query rerank, list-level, pooled-corpus IR).

Two source iterators back every eval builder:
  - `_iter_longform_groups`     : longform format, candidates pooled by group_id.
  - `_iter_query_records_rows`  : query_records format, one sample per row.
`iter_eval_groups` deliberately does NOT use `_iter_query_records_rows` — its
query_records branch pools by query_id (see note there).
"""
from __future__ import annotations
import logging
import random
import pyarrow.parquet as pq

from specter3.config import DatasetConfig
from specter3.data_io import (
    _QUERY_RECORDS_COLS,
    _LONGFORM_COLS,
    _files_for_path,
    _open_query_records,
    _read_concat_table,
    _resolve_text,
    _resolve_anchor_text,
    _label_is_positive,
    _parse_candidates,
    _present_cols,
)

logger = logging.getLogger(__name__)


def _iter_longform_groups(spec: DatasetConfig, effective_cache_dir: str | None = None):
    """Yield (group_id, query_text, [(candidate_text, raw_label), ...]) per group_id.

    The id is yielded so eval subsets defined by a dataset TAG can be joined on it
    after scoring (see DatasetConfig.tag_uri)."""
    files = _files_for_path(spec.path, local_cache_dir=effective_cache_dir)
    logger.info("[%s] reading %d parquet file(s) (longform)", spec.name, len(files))
    wanted = _LONGFORM_COLS
    groups: dict = {}
    order: list = []
    for f in files:
        pf = pq.ParquetFile(f)
        cols = _present_cols(wanted, pf.schema_arrow.names)
        for batch in pf.iter_batches(columns=cols):
            d = batch.to_pydict()
            n = len(d["group_id"])
            anchors = d.get("anchor_text") or [None] * n
            queries = d.get("query") or [None] * n
            for i in range(n):
                gid = d["group_id"][i]
                g = groups.get(gid)
                if g is None:
                    g = groups[gid] = {"q": "", "c": []}
                    order.append(gid)
                if not g["q"]:
                    g["q"] = (anchors[i] or "") or (queries[i] or "")
                text = d["candidate_text"][i]
                if text:
                    g["c"].append((text, d["label"][i]))
    logger.info("[%s] grouped into %d query groups", spec.name, len(order))
    for gid in order:
        g = groups[gid]
        if g["q"]:
            yield gid, g["q"], g["c"]


def _iter_query_records_rows(spec: DatasetConfig, effective_cache_dir: str | None = None):
    """Yield (query_id, query_text, [(candidate_text, raw_label), ...]) per query_records row.

    Per-row (NON-pooling): each row already carries its full candidate list, so one
    yield == one row. This is the query_records counterpart to `_iter_longform_groups`
    (which pools by group_id). Candidates whose text cannot be resolved are dropped.
    """
    text_col, doc_index, files = _open_query_records(spec, effective_cache_dir=effective_cache_dir)
    logger.info("[%s] reading %d parquet file(s) (query_records, per-row)", spec.name, len(files))
    table = _read_concat_table(files, _QUERY_RECORDS_COLS)
    rows = table.to_pydict()
    has_query_text = "query_text" in table.schema.names
    has_doc_id = "doc_id" in table.schema.names
    n = len(rows["query_id"])
    logger.info("[%s] loaded %d rows", spec.name, n)

    for i in range(n):
        qt = _resolve_anchor_text(rows, i, has_query_text, has_doc_id, text_col, doc_index,
                                   entity_marker_mode=spec.entity_marker_mode)
        if not qt:
            continue
        cands_raw = rows["candidates"][i]
        if cands_raw is None:
            continue
        cands = _parse_candidates(cands_raw)
        cands_out = []
        for c in cands:
            text = _resolve_text(str(c["doc_id"]), c.get("text"), text_col, doc_index)
            if text:
                cands_out.append((text, c.get("label", 0)))
        yield rows["query_id"][i], qt, cands_out


def _eval_group_iter(spec: DatasetConfig, effective_cache_dir: str | None = None):
    """Pick the source iterator for `spec`'s format (pooled longform / per-row qr)."""
    if spec.longform:
        return _iter_longform_groups(spec, effective_cache_dir)
    return _iter_query_records_rows(spec, effective_cache_dir)


def eval_samples_list_level(
    spec: DatasetConfig,
    max_groups: int | None = None,
    effective_cache_dir: str | None = None,
) -> list[dict]:
    """List-mode (reviewer-matching) samples that keep GRADED labels.

    Supports both longform (longform=True) and query_records (longform=False) formats.
    """
    logger.info("[%s] building list-level eval samples  max_groups=%s", spec.name, max_groups)
    samples: list[dict] = []
    # max_groups caps ANCHORS, not rows (see eval_samples_rerank): count distinct
    # query_ids and stop before admitting a new anchor past the cap.
    seen_anchors: set = set()
    for qid, query, candidates in _eval_group_iter(spec, effective_cache_dir):
        if max_groups and qid not in seen_anchors and len(seen_anchors) >= max_groups:
            break
        if query and len(candidates) >= 2:
            samples.append({"query_id": qid, "query": query, "candidates": list(candidates)})
            seen_anchors.add(qid)
    logger.info("[%s] list-level: %d samples across %d anchors", spec.name, len(samples), len(seen_anchors))
    return samples


def eval_samples_rerank(
    spec: DatasetConfig,
    max_groups: int | None = None,
    effective_cache_dir: str | None = None,
) -> list[dict]:
    """Per-query rerank samples [{query, positive[], negative[]}] from either format.

    longform (longform=True): rows are one-per-candidate, pooled by group_id.
    query_records (longform=False): one sample per row; an anchor (query_id) may span
    multiple rows. Positives are NOT pooled into one sample — instead max_groups caps
    distinct anchors and cap_pos (eval_num_positives) caps positives per anchor across
    its rows (see inline notes).
    """
    cap_neg = getattr(spec, "eval_max_negatives", None)
    # Seeded, deterministic per-query negative subsample so every eval pass (and every
    # run) reranks the same candidates. Reproducible across steps; representative
    # (not the scan-order-first N).
    rng = random.Random(spec.seed if spec.seed is not None else 42) if cap_neg else None
    cap_pos = spec.num_positives if isinstance(spec.num_positives, int) else None
    logger.info("[%s] building rerank eval samples  max_groups=%s  max_negatives=%s  max_positives=%s",
                spec.name, max_groups, cap_neg, cap_pos)
    samples: list[dict] = []
    # max_groups caps ANCHORS, not rows: query_records emits one sample per row and an
    # anchor (query_id) can span many rows, so counting samples would cut mid-anchor.
    # Count distinct query_ids; admit every row of an already-counted anchor, and stop
    # before admitting a NEW anchor once the cap is reached.
    seen_anchors: set = set()
    # cap_pos (eval_num_positives) bounds POSITIVES PER ANCHOR. We do not pool an anchor's
    # rows into one sample, so the cap is enforced across rows: positives are admitted in
    # scan order until an anchor has cap_pos of them, after which further positive rows for
    # that anchor are dropped (deterministic first-N, matching the training path).
    pos_per_anchor: dict = {}
    for qid, query, candidates in _eval_group_iter(spec, effective_cache_dir):
        if max_groups and qid not in seen_anchors and len(seen_anchors) >= max_groups:
            break
        pos = [t for t, lbl in candidates if (lbl or 0) > 0]
        neg = [t for t, lbl in candidates if not ((lbl or 0) > 0)]
        # Deterministic first-N truncation across this anchor's rows; if fewer positives
        # exist than the cap, keep them all (do not drop the anchor).
        if cap_pos:
            budget = cap_pos - pos_per_anchor.get(qid, 0)
            pos = pos[:budget] if budget > 0 else []
        if cap_neg and len(neg) > cap_neg:
            neg = rng.sample(neg, cap_neg)
        if pos and neg:
            pos_per_anchor[qid] = pos_per_anchor.get(qid, 0) + len(pos)
            # query_id rides along so a tag subset can be joined post-hoc; the ST
            # evaluator only reads query/positive/negative and ignores extra keys.
            samples.append({"query_id": qid, "query": query, "positive": pos, "negative": neg})
            seen_anchors.add(qid)
    logger.info("[%s] rerank: %d samples across %d anchors", spec.name, len(samples), len(seen_anchors))
    return samples


def load_tag_query_ids(spec: DatasetConfig, effective_cache_dir: str | None = None) -> set:
    """query_ids of `spec`'s TAG subset (see DatasetConfig.tag_uri).

    Reads `<tag_uri>/<tag_path>/dataset_setting=<setting>/split=<split>` and keeps rows
    whose `tag_column` equals `tag_include`. The join key is (dataset_setting, split,
    query_id); the first two are the partition path, so only query_id is read here.
    """
    from specter3.data_io import _infer_dataset_setting
    setting = spec.dataset_setting or _infer_dataset_setting(spec.path)
    prefix = f"{spec.tag_uri.rstrip('/')}/{spec.tag_path}/dataset_setting={setting}/split={spec.split}"
    files = _files_for_path(prefix, local_cache_dir=effective_cache_dir)
    if not files:
        raise FileNotFoundError(f"[{spec.name}] no tag parquet under {prefix}")
    keep: set = set()
    total = 0
    for f in files:
        pf = pq.ParquetFile(f)
        cols = _present_cols(["query_id", spec.tag_column], pf.schema_arrow.names)
        if spec.tag_column not in cols:
            raise ValueError(f"[{spec.name}] tag column {spec.tag_column!r} not in {f}")
        for batch in pf.iter_batches(columns=cols):
            d = batch.to_pydict()
            for qid, val in zip(d["query_id"], d[spec.tag_column]):
                total += 1
                if spec.tag_include is None or val == spec.tag_include:
                    keep.add(qid)
    logger.info("[%s] tag %s: %d/%d query_ids match %s==%r",
                spec.name, spec.tag_name, len(keep), total, spec.tag_column, spec.tag_include)
    return keep


def iter_eval_groups(spec: DatasetConfig, effective_cache_dir: str | None = None):
    """Yield (query_text, [(candidate_text, is_positive), ...]) per query group.

    Supports both formats:
      - longform: one row per group_id×candidate, grouped by group_id.
      - query_records: one row per query with a JSON candidates list, grouped by query_id,
        candidate doc_ids resolved via document_store.arrow.

    NOTE: unlike `eval_samples_rerank` / `eval_samples_list_level`, the query_records
    branch here POOLS candidates by query_id rather than treating each row as one
    sample. This is intentionally a separate code path — do not route it through
    `_iter_query_records_rows`.
    """
    if spec.longform:
        for _gid, query, candidates in _iter_longform_groups(spec, effective_cache_dir):
            yield query, [(text, (lbl or 0) > 0) for text, lbl in candidates]
        return

    # query_records + docstore
    text_col, doc_index, files = _open_query_records(spec, effective_cache_dir=effective_cache_dir)
    logger.info("[%s] reading %d parquet file(s) (query_records, pooled)", spec.name, len(files))
    table = _read_concat_table(files, _QUERY_RECORDS_COLS)

    if spec.max_anchors:
        # limit rows loaded; actual anchor count may still exceed max_anchors since
        # multiple rows share a query_id — truncate after grouping below
        pass

    rows = table.to_pydict()
    has_query_text = "query_text" in table.schema.names

    # Group by query_id to yield one group per anchor
    groups: dict[str, dict] = {}
    order: list[str] = []
    n = len(rows["query_id"])
    logger.info("[%s] loaded %d rows", spec.name, n)
    for i in range(n):
        qid = rows["query_id"][i]
        if qid not in groups:
            groups[qid] = {"anchor_src": None, "cands": []}
            order.append(qid)
        g = groups[qid]
        if g["anchor_src"] is None:
            if has_query_text:
                g["anchor_src"] = ("inline", rows["query_text"][i])
            elif "doc_id" in rows:
                g["anchor_src"] = ("docid", rows["doc_id"][i])
            else:
                g["anchor_src"] = ("docid", qid)
        cands = _parse_candidates(rows["candidates"][i])
        g["cands"].extend(cands)

    logger.info("[%s] grouped into %d query_id groups", spec.name, len(order))
    emitted = 0
    for qid in order:
        if spec.max_anchors and emitted >= spec.max_anchors:
            break
        g = groups[qid]
        src_type, src_val = g["anchor_src"]
        if src_type == "inline":
            qt = src_val
        else:
            qt = _resolve_text(str(src_val), None, text_col, doc_index)
        if not qt:
            continue
        cands_out = []
        for c in g["cands"]:
            doc_id = str(c["doc_id"])
            text = _resolve_text(doc_id, c.get("text"), text_col, doc_index)
            if text:
                cands_out.append((text, _label_is_positive(c.get("label", 0))))
        if cands_out:
            emitted += 1
            yield qt, cands_out


def eval_corpus_ir(
    spec: DatasetConfig,
    max_groups: int | None = None,
    effective_cache_dir: str | None = None,
) -> dict:
    """Pooled-corpus IR data {queries, corpus, relevant_docs} from either format."""
    logger.info("[%s] building corpus IR eval  max_groups=%s", spec.name, max_groups)
    queries: dict[str, str] = {}
    corpus: dict[str, str] = {}
    relevant: dict[str, set] = {}
    text2id: dict[str, str] = {}

    def doc_id(text: str) -> str:
        did = text2id.get(text)
        if did is None:
            did = text2id[text] = f"d{len(text2id)}"
            corpus[did] = text
        return did

    n = 0
    for query, candidates in iter_eval_groups(spec, effective_cache_dir):
        if max_groups and n >= max_groups:
            break
        if not candidates:
            continue
        qid = f"q{n}"
        n += 1
        queries[qid] = query
        relevant[qid] = set()
        for text, is_pos in candidates:
            did = doc_id(text)
            if is_pos:
                relevant[qid].add(did)
    queries = {q: t for q, t in queries.items() if relevant.get(q)}
    relevant = {q: relevant[q] for q in queries}
    logger.info("[%s] corpus IR: %d queries  %d corpus docs", spec.name, len(queries), len(corpus))
    return {"queries": queries, "corpus": corpus, "relevant_docs": relevant}
