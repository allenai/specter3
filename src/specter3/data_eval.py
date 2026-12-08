"""Eval-sample construction for in-training evaluation: per-query rerank and list-level samples."""
from __future__ import annotations
import logging
import random

from specter3.config import DatasetConfig
from specter3.data_io import (
    _QUERY_RECORDS_COLS,
    _open_query_records,
    _read_concat_table,
    _resolve_text,
    _resolve_anchor_text,
    _parse_candidates,
)

logger = logging.getLogger(__name__)


def _iter_query_records_rows(spec: DatasetConfig):
    """Yield (query_id, query_text, [(candidate_text, raw_label), ...]) per query_records row.

    Each row already carries its full candidate list, so one yield == one row. Candidates whose text cannot be
    resolved are dropped.
    """
    text_col, doc_index, files = _open_query_records(spec)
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


def eval_samples_list_level(
    spec: DatasetConfig,
    max_groups: int | None = None,
) -> list[dict]:
    """List-mode (reviewer-matching) samples that keep GRADED labels."""
    logger.info("[%s] building list-level eval samples  max_groups=%s", spec.name, max_groups)
    samples: list[dict] = []
    # max_groups caps ANCHORS, not rows (see eval_samples_rerank): count distinct
    # query_ids and stop before admitting a new anchor past the cap.
    seen_anchors: set = set()
    for qid, query, candidates in _iter_query_records_rows(spec):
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
) -> list[dict]:
    """Per-query rerank samples [{query, positive[], negative[]}].

    One sample per row; an anchor (query_id) may span multiple rows. Positives are NOT pooled into one
    sample: max_groups caps distinct anchors and cap_pos (eval_num_positives) caps positives per anchor
    across its rows (see inline notes).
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
    for qid, query, candidates in _iter_query_records_rows(spec):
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
