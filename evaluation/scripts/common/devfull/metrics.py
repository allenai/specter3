"""Metric surface, byte-for-byte the same definitions as
specter3.per_query_eval (mrr / mean_rank / graded ndcg@k / map@k / recall@k)
so headroom numbers drop straight into the SPECTER3 eval tables.
"""
from __future__ import annotations

import math

NDCG_AT_K = (1, 10, 100)
MAP_AT_K = (10, 100)
RECALL_AT_K = (1, 10)


def _first_relevant_rank(ranked: list[int]) -> int:
    for r, rel in enumerate(ranked):
        if rel:
            return r + 1
    return len(ranked) + 1


def instance_metrics(ranked: list[float], all_gains: list[float] | None = None) -> dict:
    """One instance's metrics from `ranked` = candidate gains in the model's ranked order.

    Binary labels reduce to standard nDCG; graded gains (>1) are used as-is.
    `all_gains` supplies the ideal DCG when it differs from `ranked` (it never does
    here -- we always rank the full candidate list -- but keeps parity with the
    list-mode evaluator).
    """
    gains = all_gains if all_gains is not None else ranked
    rel = [1 if g > 0 else 0 for g in ranked]
    n_rel = sum(1 for g in gains if g > 0)
    fr = _first_relevant_rank(rel)
    out = {"mrr": 1.0 / fr, "mean_rank": float(fr)}
    rl = len(ranked)
    ideal = sorted(gains, reverse=True)
    for k in NDCG_AT_K:
        dcg = sum(ranked[i] / math.log2(i + 2) for i in range(min(k, rl)))
        idcg = sum(ideal[i] / math.log2(i + 2) for i in range(min(k, len(ideal))))
        out[f"ndcg@{k}"] = dcg / idcg if idcg else 0.0
    for k in MAP_AT_K:
        correct = 0
        sum_p = 0.0
        for i in range(min(k, rl)):
            if rel[i]:
                correct += 1
                sum_p += correct / (i + 1)
        out[f"map@{k}"] = sum_p / min(k, n_rel) if n_rel else 0.0
    for k in RECALL_AT_K:
        out[f"recall@{k}"] = sum(rel[:k]) / n_rel if n_rel else 0.0
    return out


def aggregate(per_instance: list[dict]) -> dict:
    keys = ["mrr", "mean_rank"] + [f"ndcg@{k}" for k in NDCG_AT_K] \
        + [f"map@{k}" for k in MAP_AT_K] + [f"recall@{k}" for k in RECALL_AT_K]
    n = len(per_instance)
    return {k: sum(m[k] for m in per_instance) / n for k in keys}


def score_instance(scores: list[float], n_pos: int) -> dict:
    """Metrics for one instance whose candidates are [positives..., negatives...]."""
    gains = [1.0] * n_pos + [0.0] * (len(scores) - n_pos)
    order = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)
    return instance_metrics([gains[i] for i in order], all_gains=gains)
