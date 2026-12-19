"""Ranking (each query against its labelled candidates) and whole-corpus retrieval, with optional compressed variants."""
from __future__ import annotations

import numpy as np

from specter3.eval import metrics
from specter3.eval.data import MAX_PARTS, load_ranking, load_retrieval, split_parts
from specter3.eval.models import Embedder, Late, prefixes


def variants(spec: dict, compress: bool) -> list[str]:
    """'full', plus for each Matryoshka dimension d: float<d> (truncated), bin<d> (sign bits) and rescore<d> (float query, binary documents)."""
    if not compress or not spec.get("dims"):
        return ["full"]
    return ["full"] + [f"{kind}{d}" for d in spec["dims"] for kind in ("float", "bin", "rescore")]


def similarity(Q: np.ndarray, D: np.ndarray, variant: str = "full", l2: bool = False) -> np.ndarray:
    if variant == "full":
        if l2:
            return -np.sqrt(np.maximum((Q * Q).sum(1)[:, None] + (D * D).sum(1)[None, :] - 2 * Q @ D.T, 0.0))
        return Q @ D.T
    kind, d = variant.rstrip("0123456789"), int(variant[len(variant.rstrip("0123456789")):])
    q, c = Q[:, :d], D[:, :d]
    sign = lambda x: np.where(x >= 0, 1.0, -1.0).astype(np.float32)
    if kind == "bin":
        return sign(q) @ sign(c).T
    if kind == "rescore":
        return q @ sign(c).T
    if d < Q.shape[1]:
        q, c = q / np.linalg.norm(q, axis=1, keepdims=True), c / np.linalg.norm(c, axis=1, keepdims=True)
    return q @ c.T


def _embed(model: Embedder, texts: list[str], side: str, long: bool) -> tuple[np.ndarray, dict]:
    unique = list(dict.fromkeys(texts))
    return model.embed(unique, side, long), {t: i for i, t in enumerate(unique)}


def rank_set(model, s: dict, split: str, compress: bool = False, aggregation: str = "top3") -> dict:
    """-> {variant: {"metrics": means over rows, "rows": [per-row metrics]}}"""
    rows = load_ranking(s, split)
    qp, dp = prefixes(model.spec, s)
    is_list = bool(s.get("list")) and not model.spec.get("whole_lists") and aggregation != "whole"   # else a profile is read as one text
    parts = split_parts if is_list else (lambda t: [t])
    items = [([qp + a for a in parts(r["query"])], [[dp + p for p in parts(c)] for c in r["pos"] + r["neg"]]) for r in rows]
    if isinstance(model, Late):
        qi = {a: i for i, a in enumerate(dict.fromkeys(a for q, _ in items for a in q))}
        di = {p: i for i, p in enumerate(dict.fromkeys(p for _, cands in items for c in cands for p in c))}
        model.encode(list(qi), list(di))
        per = []
        for r, (q, cands) in zip(rows, items):
            if is_list:   # scores of different query parts are compared, so MaxSim is averaged over the query's tokens
                sim = np.stack([model.sim(qi[a], [di[p] for c in cands for p in c], mean=True) for a in q])
                ends = np.cumsum([len(c) for c in cands])
                scores = [metrics.top3(sim[:, e - len(c):e]) for c, e in zip(cands, ends)]
            else:
                scores = model.sim(qi[q[0]], [di[c[0]] for c in cands]).tolist()
            per.append({"qid": r["qid"], **metrics.ranking_metrics(scores, len(r["pos"]))})
        return {"full": {"metrics": metrics.mean(per), "rows": per}}
    if not isinstance(model, Embedder):
        pairs = list(dict.fromkeys((a, p) for q, cands in items for c in cands for a in q for p in c))
        score = dict(zip(pairs, model.score(pairs).tolist()))
        per, kept = [], []
        for r, (q, cands) in zip(rows, items):
            scores = [metrics.top3(np.array([score[a, p] for a in q for p in c])) if is_list else score[q[0], c[0]] for c in cands]
            per.append({"qid": r["qid"], **metrics.ranking_metrics(scores, len(r["pos"]))})
            kept.append({"n_pos": len(r["pos"]), "scores": [float(x) for x in scores]})
        # candidates: each row's scores, positives first; read by the ensembles (ensemble_set)
        return {"full": {"metrics": metrics.mean(per), "rows": per, "candidates": kept}}
    long = bool(s.get("whole_papers"))
    EQ, qi = _embed(model, [a for q, _ in items for a in q], "q", False)
    ED, di = _embed(model, [p for _, cands in items for c in cands for p in c], "d", long)
    out = {}
    for v in variants(model.spec, compress):
        per = []
        for r, (q, cands) in zip(rows, items):
            sim = similarity(EQ[[qi[a] for a in q]], ED[[di[p] for c in cands for p in c]], v, model.spec.get("score") == "l2")
            ends = np.cumsum([len(c) for c in cands])
            scores = [metrics.aggregate(sim[:, e - len(c):e], aggregation) for c, e in zip(cands, ends)] if is_list else sim[0].tolist()
            per.append({"qid": r["qid"], **metrics.ranking_metrics(scores, len(r["pos"]))})
        out[v] = {"metrics": metrics.mean(per), "rows": per}
    return out


def ensemble_set(members: list[dict]) -> dict:
    """Ensemble of rerankers from their saved results of one set: per row, the mean of the members' z-scored candidate scores."""
    def z(x):
        x = np.asarray(x, np.float64)
        return (x - x.mean()) / x.std() if x.std() > 0 else np.zeros_like(x)
    first = members[0]["full"]
    for m in members:
        if "candidates" not in m["full"]:
            raise KeyError(f"the saved results of {m['model']} hold no candidate scores: delete that file and score the model again")
        if [r["qid"] for r in m["full"]["rows"]] != [r["qid"] for r in first["rows"]]:
            raise ValueError("the members were scored on different rows")
    per = []
    for i, row in enumerate(first["rows"]):
        scores = np.mean([z(m["full"]["candidates"][i]["scores"]) for m in members], axis=0)
        per.append({"qid": row["qid"], **metrics.ranking_metrics(scores.tolist(), first["candidates"][i]["n_pos"])})
    return {"full": {"metrics": metrics.mean(per), "rows": per}}


def _top3_columns(sim: np.ndarray) -> np.ndarray:
    """top3 score of each document (column) over the query's parts (rows)."""
    top = -np.sort(-sim, axis=0)[:3]
    return (top / np.arange(1, len(top) + 1)[:, None]).sum(0)


def retrieve_set(model: Embedder, s: dict, compress: bool = False) -> dict:
    """Each query against its split's whole corpus -> {variant: {"metrics": means over queries, "rows": [...]}}"""
    r = s["retrieval"]
    qp, dp = prefixes(model.spec, s)
    is_list = r.get("scoring") == "list"
    split_docs = is_list and r.get("split_documents", True)
    out = {v: [] for v in variants(model.spec, compress)}
    for part in load_retrieval(s):
        keys = list(part["docs"])
        doc_parts = [[dp + p for p in (split_parts(part["docs"][k]) if split_docs else [part["docs"][k]])] for k in keys]
        ED, di = _embed(model, [p for ps in doc_parts for p in ps], "d", bool(s.get("whole_papers")))
        D = ED[[di[p] for ps in doc_parts for p in ps]]
        owner = np.repeat(np.arange(len(keys)), [len(ps) for ps in doc_parts])
        q_parts = [[qp + a for a in (split_parts(q["query"], r.get("max_parts", MAX_PARTS)) if is_list else [q["query"]])] for q in part["queries"]]
        EQ, qi = _embed(model, [a for q in q_parts for a in q], "q", False)
        pos = {k: i for i, k in enumerate(keys)}
        for q, qs in zip(part["queries"], q_parts):
            keep = np.ones(len(keys), bool)
            keep[[pos[k] for k in part["skip"].get(q["qid"], ())]] = False
            if r.get("scope") == "judged":   # S2AND: a query ranks only its own name block, which its qrels list in full
                block = np.zeros(len(keys), bool)
                block[[pos[k] for k in part["judged"].get(q["qid"], ())]] = True
                keep &= block
            rel = np.zeros(len(keys), np.int8)
            rel[[pos[k] for k in part["relevant"].get(q["qid"], ())]] = 1
            Q = EQ[[qi[a] for a in qs]]
            for v in out:
                sim = similarity(Q, D[keep[owner]], v, model.spec.get("score") == "l2")
                if not is_list:
                    scores = sim[0]
                elif not split_docs:
                    scores = _top3_columns(sim)
                else:
                    cuts = np.cumsum(np.bincount(owner[keep[owner]], minlength=len(keys))[keep])
                    scores = np.array([metrics.top3(sim[:, e - n:e]) for e, n in zip(cuts, np.diff(cuts, prepend=0))])
                out[v].append({"qid": q["qid"], **metrics.retrieval_metrics(scores, rel[keep])})
    return {v: {"metrics": metrics.mean(per), "rows": per} for v, per in out.items()}
