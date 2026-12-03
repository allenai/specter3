"""zerank-2 + pplx-decider 27B ensemble on the GPT-6.1 labels · 500q sets, as a results file per task (like any model's), so the headroom
page can carry it as a column. Ensemble = per-instance z-score average: each teacher's scores standardised over the instance's candidates,
summed (the formula the ensemble was chosen on: teacher_ensemble.py "z-avg"). Same ranking metric and tie rule (ties broken AGAINST the
positives) as teacher_ensemble.py; instance order and qids come from zerank-2's results file, checked against its saved scores.
-> scratch/cached500q/results/zr-dec-ens__<task>__gpt_sol_6_1_labels_cached_500q.json (metrics, per_instance with qid, tag_subsets for quote)
Usage: ens500.py"""
import json, sys
import numpy as np
sys.path.insert(0, "/root/specter3-reranker-baseline"); from devfull import metrics
sys.path.insert(0, "/root/specterv3_development/scratch/cached500q"); import c500

V = "gpt_sol_6_1_labels_cached_500q"; C = "/root/specterv3_development/scratch/cached500q"; DEC = "/weka/aps/specter3/jev_decider/c500_v0/v12-fp32/results"
KEEP = ("mrr", "mean_rank", "ndcg@1", "ndcg@10", "ndcg@100", "map@10", "map@100", "recall@1", "recall@10")


def ranked(s, n):
    gains = [1.0] * n + [0.0] * (len(s) - n); idx = list(range(n, len(s))) + list(range(n))
    return [gains[k] for k in sorted(idx, key=lambda k: s[k], reverse=True)], gains


z = lambda x: (x - x.mean()) / x.std() if x.std() > 0 else np.zeros_like(x)
for t in c500.TASKS500:
    Z = np.load(f"{C}/scores/zerank-2__{t}__{V}.npz"); X = np.load(f"{DEC}/pplx-decider-27b-v0__{t}__{V}_scores.npz")
    o = Z["offsets"]; assert np.array_equal(o, X["offsets"]), t
    zs, xs, npos = Z["scores"].astype(float), X["margin"].astype(float), Z["n_pos"]
    zr = json.load(open(f"{C}/results/zerank-2__{t}__{V}.json")); zpi = zr["per_instance"]; assert len(zpi) == len(npos), t
    pi, mism = [], 0
    for k in range(len(npos)):
        a, b = zs[o[k]:o[k + 1]], xs[o[k]:o[k + 1]]
        r, g = ranked(list(a), int(npos[k])); zm = metrics.instance_metrics(r, all_gains=g)["ndcg@10"]
        tied = any(abs(a[i] - a[j]) < 1e-9 for i in range(int(npos[k])) for j in range(int(npos[k]), len(a)))
        mism += (abs(zm - zpi[k]["ndcg@10"]) > 0.02) and not tied   # alignment check vs zerank's own results; positive-negative ties may rank either way
        r, g = ranked(list(z(a) + z(b)), int(npos[k])); m = metrics.instance_metrics(r, all_gains=g)
        pi.append({**{kk: m[kk] for kk in KEEP if kk in m}, "qid": zpi[k]["qid"]})
    assert mism == 0, (t, mism)                                 # instance order must match zerank's results file
    out = {"model": "zr-dec-ens", "task": t, "variant": V, "n_instances": len(pi), "ensemble": "per-instance z-avg of zerank-2 and pplx-decider-27b-v0 (noul margin)",
           "metrics": {kk: float(np.mean([p[kk] for p in pi])) for kk in KEEP if kk in pi[0]}, "per_instance": pi}
    if zr.get("tag_subsets"):                                   # quote no-span subset: the same instances as zerank's tag subset
        from devfull4.run import _tag_ids
        from devfull4 import materialize
        sp = materialize.load(t, V)["spec"]; ids = _tag_ids(sp["tag"], sp["setting"], sp["split"]); sub = [p for p in pi if p["qid"] in ids]
        name = next(iter(zr["tag_subsets"]))
        out["tag_subsets"] = {name: dict(n_instances=len(sub), n_queries=len({p["qid"] for p in sub}),
                                         metrics={kk: float(np.mean([p[kk] for p in sub])) for kk in ("ndcg@10", "mrr")})}
    json.dump(out, open(f"{C}/results/zr-dec-ens__{t}__{V}.json", "w"))
    print(f"{t:32s} n {len(pi):5d}  ens nDCG@10 {out['metrics']['ndcg@10']:.4f}  (zerank {zr['metrics']['ndcg@10']:.4f}; alignment mismatches {mism})", flush=True)
