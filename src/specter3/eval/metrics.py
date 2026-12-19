"""Ranking and retrieval metrics, per query row."""
from __future__ import annotations

import math

import numpy as np


def ranking_metrics(scores: list[float], n_pos: int) -> dict:
    """Metrics for one row whose candidates are listed positives first. Ties are broken in favour of positives."""
    gains = [1.0] * n_pos + [0.0] * (len(scores) - n_pos)
    order = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)
    ranked = [gains[i] for i in order]
    first = next((r + 1 for r, g in enumerate(ranked) if g), len(ranked) + 1)
    out = {"mrr": 1.0 / first}
    for k in (1, 10, 100):
        dcg = sum(ranked[i] / math.log2(i + 2) for i in range(min(k, len(ranked))))
        idcg = sum(1.0 / math.log2(i + 2) for i in range(min(k, n_pos)))
        out[f"ndcg@{k}"] = dcg / idcg if idcg else 0.0
    return out


RECALL_AT = (10, 50, 100, 500, 1000)


def retrieval_metrics(scores: np.ndarray, rel: np.ndarray) -> dict:
    """Metrics for one query over its ranked corpus. Ties are broken against relevant documents."""
    order = np.lexsort((rel, -scores))
    r = rel[order]
    n_rel = int(rel.sum())
    hits = np.flatnonzero(r)
    gains = r[:10] / np.log2(np.arange(2, min(10, len(r)) + 2))
    ideal = (1.0 / np.log2(np.arange(2, min(n_rel, 10) + 2))).sum()
    out = {"ndcg@10": float(gains.sum() / ideal) if ideal > 0 else 0.0, "mrr": float(1.0 / (hits[0] + 1)) if len(hits) else 0.0}
    for k in RECALL_AT:
        out[f"recall@{k}"] = float(r[:k].sum() / n_rel) if n_rel else 0.0
    return out


def mean(rows: list[dict]) -> dict:
    keys = [k for k in rows[0] if k != "qid"]
    return {k: float(np.mean([r[k] for r in rows])) for k in keys}


def top3(sims: np.ndarray) -> float:
    """Set-to-set score: s1 + s2/2 + s3/3 over the three largest pairwise similarities."""
    top = np.sort(np.asarray(sims).ravel())[::-1][:3]
    return float(sum(v / (i + 1) for i, v in enumerate(top)))


AGGREGATIONS = ("top3", "p75", "max", "mean", "whole")


def aggregate(sims: np.ndarray, how: str = "top3") -> float:
    """Set-to-set score from the pairwise similarities of the two sets' items. top3 is the report's choice; p75 is the mean
    of the similarities at or above their 75th percentile. ("whole" embeds each set as one text: nothing to aggregate.)"""
    a = np.asarray(sims).ravel()
    if how == "top3":
        return top3(a)
    if how == "max":
        return float(a.max())
    if how == "mean":
        return float(a.mean())
    if how == "p75":
        return float(a[a >= np.percentile(a, 75)].mean())
    raise ValueError(f"unknown aggregation {how!r}")
