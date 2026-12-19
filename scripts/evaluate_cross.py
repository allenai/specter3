"""Cross-model ranking: queries embedded by one model, documents by another (the compatibility arm of the 4B-distillation
ablation: can an index built with SPECTER3-large be searched with a 0.6B model's queries?).

    python scripts/evaluate_cross.py --large specter3-large --student runs/ablation_compat/checkpoint-500 \
        --base specter3-base --sets dev

Every embedding is cut to its first --dims dimensions and renormalised. Printed per arm, mean nDCG@10 over the sets:
  L-L     the large model's queries and documents (upper reference)
  S-S     the student on its own
  Sq-Ld   student queries over the large model's documents
  Lq-Sd   the reverse
  Bq-Ld, Lq-Bd   the same with --base, a model that was not trained for compatibility, mapped onto the large model's space
          by an orthogonal Procrustes rotation with no training. The rotation is fitted on the two models' embeddings of
          the queries and documents of the 24 main development sets, leaving out the set it is applied to; these are
          embedded for the fit whatever --sets is.
With --student and --base, the student's cross-model scores are compared with the rotated base's by the paired
bootstrap of scripts/compare.py. Models are names from configs/eval/models.yaml or folders; a folder is scored like the
SPECTER3 models (task instruction on asymmetric queries only). Embeddings share the cache of scripts/evaluate.py.
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np

from specter3.eval import metrics, models, stats
from specter3.eval.data import load_ranking, select_sets, split_parts
from specter3.paths import set_data_root


# The rotation is fitted on the main development sets: all but the long-query, long-context and author-disambiguation sets.
NOT_FIT_SETS = ("quote_long_query", "paper_long_query", "quote_long_context", "s2and")


def unit(x: np.ndarray, dims: int) -> np.ndarray:
    x = x[:, :dims]
    return x / np.linalg.norm(x, axis=1, keepdims=True)


def embed(model: models.Embedder, s: dict, queries: list[str], docs: list[str], dims: int) -> tuple[np.ndarray, np.ndarray]:
    qp, dp = models.prefixes(model.spec, s)
    return (unit(model.embed([qp + t for t in queries], "q", False), dims),
            unit(model.embed([dp + t for t in docs], "d", bool(s.get("whole_papers"))), dims))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--large", required=True, help="the model whose space is shared (its documents are the index)")
    ap.add_argument("--student", help="model trained to be compatible with --large")
    ap.add_argument("--base", help="model mapped onto --large by a rotation with no training")
    ap.add_argument("--sets", default="dev")
    ap.add_argument("--dims", type=int, default=1024)
    ap.add_argument("--data", help="data folder (default: SPECTER3_DATA)")
    ap.add_argument("--out", default="results")
    ap.add_argument("--cache", help="embedding cache folder (default: <out>/embeddings)")
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    if not (a.student or a.base):
        raise SystemExit("give --student, --base or both")
    if a.data:
        set_data_root(a.data)
    known = models.select_models(",".join(x for x in (a.large, a.student, a.base) if x))
    role = {}
    for r, item in (("L", a.large), ("S", a.student), ("B", a.base)):
        if item:
            name = item if item in known else "__".join(item.rstrip("/").split("/")[-2:])
            spec = known[name] if item in known else {**known[name], "prompts": "asymmetric"}
            role[r] = models.Embedder(name, spec, a.cache or f"{a.out}/embeddings", a.device)
    def load(split: str, s: dict, roles) -> dict | None:
        try:
            rows = load_ranking(s, split)
        except FileNotFoundError as e:
            print(f"  {split}:{s['name']}: skipped, not found ({e})", flush=True)
            return None
        parts = split_parts if s.get("list") else (lambda t: [t])
        items = [(parts(r["query"]), [parts(c) for c in r["pos"] + r["neg"]]) for r in rows]
        queries = list(dict.fromkeys(a_ for q, _ in items for a_ in q))
        docs = list(dict.fromkeys(p for _, cands in items for c in cands for p in c))
        print(f"  {split}:{s['name']}: {len(rows)} rows", flush=True)
        return {"rows": rows, "items": items, "qi": {t: i for i, t in enumerate(queries)}, "di": {t: i for i, t in enumerate(docs)},
                "emb": {r: embed(role[r], s, queries, docs, a.dims) for r in roles}}

    sets, data = [], {}
    for split, s in select_sets(a.sets):
        if (d := load(split, s, list(role))) is not None:
            sets.append((f"{split}:{s['name']}", s))
            data[f"{split}:{s['name']}"] = d
    if "B" in role:
        # Cross-covariance of the two models' embeddings on each fit set, queries and documents weighing the same. The rotation
        # applied to a set is fitted on all the other fit sets.
        cov = {}
        for split, s in select_sets("dev"):
            key = f"{split}:{s['name']}"
            if s["name"] not in NOT_FIT_SETS and (d := data.get(key) or load(split, s, ["L", "B"])) is not None:
                cov[key] = sum(d["emb"]["B"][i].T @ d["emb"]["L"][i] / len(d["emb"]["B"][i]) for i in (0, 1))
        for k, d in data.items():
            others = [c for o, c in cov.items() if o != k]
            if not others:
                raise SystemExit(f"no development set to fit the rotation for {k} on: the data folder needs the main development sets")
            U, _, Vt = np.linalg.svd(sum(others))
            d["emb"]["B"] = tuple(unit(e @ (U @ Vt), a.dims) for e in d["emb"]["B"])
        print(f"  rotation of {a.base} fitted on {len(cov)} development sets (the scored set left out)", flush=True)
    arms = [("L-L", "L", "L")] + ([("S-S", "S", "S"), ("Sq-Ld", "S", "L"), ("Lq-Sd", "L", "S")] if "S" in role else []) \
        + ([("Bq-Ld", "B", "L"), ("Lq-Bd", "L", "B")] if "B" in role else [])
    per = {arm: {} for arm, _, _ in arms}
    for key, s in sets:
        d = data[key]
        for arm, qr, dr in arms:
            Q, D = d["emb"][qr][0], d["emb"][dr][1]
            out = []
            for r, (q, cands) in zip(d["rows"], d["items"]):
                sim = Q[[d["qi"][t] for t in q]] @ D[[d["di"][p] for c in cands for p in c]].T
                ends = np.cumsum([len(c) for c in cands])
                scores = [metrics.top3(sim[:, e - len(c):e]) for c, e in zip(cands, ends)] if s.get("list") else sim[0].tolist()
                out.append({"qid": r["qid"], **metrics.ranking_metrics(scores, len(r["pos"]))})
            per[arm][key] = out
    print(f"mean nDCG@10 over {len(sets)} sets, first {a.dims} dimensions")
    for arm, _, _ in arms:
        print(f"  {arm:6s} {np.mean([metrics.mean(rows)['ndcg@10'] for rows in per[arm].values()]):.4f}")
    result = {"dims": a.dims, "models": {r: m.spec["id"] for r, m in role.items()},
              "arms": {arm: {k: {"metrics": metrics.mean(rows), "rows": rows} for k, rows in v.items()} for arm, v in per.items()}}
    if "S" in role and "B" in role:
        result["bootstrap"] = {}
        for x, y in (("Sq-Ld", "Bq-Ld"), ("Lq-Sd", "Lq-Bd")):
            res = stats.paired({k: ([r["ndcg@10"] for r in per[x][k]], [r["ndcg@10"] for r in per[y][k]], [r["qid"] for r in per[x][k]]) for k, _ in sets},
                               {"all": [k for k, _ in sets]})["all"]
            result["bootstrap"][f"{x} - {y}"] = res
            print(f"  {x} - {y}: {res['diff']:+.4f}{'*' if res['significant'] else ''}  [{res['low']:+.4f}, {res['high']:+.4f}]")
    path = f"{a.out}/cross/{'__'.join(m.name for m in role.values())}.json"
    os.makedirs(os.path.dirname(path), exist_ok=True)
    json.dump(result, open(path, "w"))
    print(f"written to {path}")


if __name__ == "__main__":
    main()
