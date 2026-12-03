"""(2026-11-24) ens_t500.py on the six v95 PatRepEval test sets (t500v95.JOBS_PRX): zerank-2 + pplx-decider 27B ensemble (per-instance z-score average; the headroom 'zr-dec-ens' column).
Same formula, ranking metric and tie rule as cached500q/ens500.py; instance order + qids from zerank-2's results file (checked).
-> /weka/aps/specter3/devtest_t500/results/zr-dec-ens__<task>__<V>.json"""
import json, sys
import numpy as np
sys.path.insert(0, "/root/specterv3_development/scratch/testlabels"); import ct500, t500v95
from devfull import metrics
V = ct500.V; C = ct500.OUT_ROOT; DEC = "/weka/aps/specter3/jev_decider/t500v95_v0/v12-fp32/results"
KEEP = ("mrr", "mean_rank", "ndcg@1", "ndcg@10", "ndcg@100", "map@10", "map@100", "recall@1", "recall@10")


def ranked(s, n):
    gains = [1.0] * n + [0.0] * (len(s) - n); idx = list(range(n, len(s))) + list(range(n))
    return [gains[k] for k in sorted(idx, key=lambda k: s[k], reverse=True)], gains


z = lambda x: (x - x.mean()) / x.std() if x.std() > 0 else np.zeros_like(x)
for t, _ in t500v95.JOBS_PRX:
    Z = np.load(f"{C}/scores/zerank-2__{t}__{V}.npz"); X = np.load(f"{DEC}/pplx-decider-27b-v0__{t}__{V}_scores.npz")
    o = Z["offsets"]; assert np.array_equal(o, X["offsets"]), t
    zs, xs, npos = Z["scores"].astype(float), X["margin"].astype(float), Z["n_pos"]
    zr = json.load(open(f"{C}/results/zerank-2__{t}__{V}.json")); zpi = zr["per_instance"]; assert len(zpi) == len(npos), t
    pi, mism = [], 0
    for k in range(len(npos)):
        a, b = zs[o[k]:o[k + 1]], xs[o[k]:o[k + 1]]
        r, g = ranked(list(a), int(npos[k])); zm = metrics.instance_metrics(r, all_gains=g)["ndcg@10"]
        tied = any(abs(a[i] - a[j]) < 1e-9 for i in range(int(npos[k])) for j in range(int(npos[k]), len(a)))
        mism += (abs(zm - zpi[k]["ndcg@10"]) > 0.02) and not tied
        r, g = ranked(list(z(a) + z(b)), int(npos[k])); m = metrics.instance_metrics(r, all_gains=g)
        pi.append({**{kk: m[kk] for kk in KEEP if kk in m}, "qid": zpi[k]["qid"]})
    assert mism == 0, (t, mism)
    out = {"model": "zr-dec-ens", "task": t, "variant": V, "n_instances": len(pi),
           "ensemble": "per-instance z-avg of zerank-2 and pplx-decider-27b-v0 (noul margin)",
           "metrics": {kk: float(np.mean([p[kk] for p in pi])) for kk in KEEP if kk in pi[0]}, "per_instance": pi}
    json.dump(out, open(f"{C}/results/zr-dec-ens__{t}__{V}.json", "w"))
    print(f"{t:28s} n {len(pi):6d}  ens nDCG@10 {out['metrics']['ndcg@10']:.4f}  (zerank {zr['metrics']['ndcg@10']:.4f})", flush=True)
