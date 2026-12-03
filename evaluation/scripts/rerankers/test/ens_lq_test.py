"""zerank-2 + pplx-decider 27B ensemble ('zr-dec-ens', each model's scores z-scored over an instance's candidates and summed; same ranking
metric and tie rule as ens_v81.py / cached500q/ens500.py) on the two long-query TEST sets (2026-12-01, user: they join the main test table).
zerank: scratch/newsets results/scores (run_lq.py); decider: jev_decider/lq500_v0 -> scratch/newsets/results. Instance order and qids from
zerank-2's results file (offsets checked against the decider's)."""
import json, os, sys
import numpy as np
sys.path.insert(0, "/root/specter3-reranker-baseline")
from devfull import metrics
J = "/weka/aps/specter3/jev_decider"; NW = "/root/specterv3_development/scratch/newsets"
KEEP = ("mrr", "mean_rank", "ndcg@1", "ndcg@10", "ndcg@100", "map@10", "map@100", "recall@1", "recall@10")
V = "pf_required_criteria_appended_v3_gpt_labels_500q"
JOBS = [(t, V, f"{NW}/results", f"{NW}/scores", f"{J}/lq500test_v0/v12-fp32/results") for t in ("lq_quote_test", "lq_paper_test")]


def ranked(s, n):
    gains = [1.0] * n + [0.0] * (len(s) - n); idx = list(range(n, len(s))) + list(range(n))
    return [gains[k] for k in sorted(idx, key=lambda k: s[k], reverse=True)], gains


z = lambda x: (x - x.mean()) / x.std() if x.std() > 0 else np.zeros_like(x)
for t, v, RES, SC, DEC in JOBS:
    Z = np.load(f"{SC}/zerank-2__{t}__{v}.npz"); X = np.load(f"{DEC}/pplx-decider-27b-v0__{t}__{v}_scores.npz")
    o = Z["offsets"]; assert np.array_equal(o, X["offsets"]), (t, v)
    zs, xs, npos = Z["scores"].astype(float), X["margin"].astype(float), Z["n_pos"]
    zr = json.load(open(f"{RES}/zerank-2__{t}__{v}.json")); zpi = zr["per_instance"]; assert len(zpi) == len(npos), (t, v)
    pi = []
    for k in range(len(npos)):
        a, b = zs[o[k]:o[k + 1]], xs[o[k]:o[k + 1]]
        r, g = ranked(list(z(a) + z(b)), int(npos[k])); m = metrics.instance_metrics(r, all_gains=g)
        pi.append({**{kk: m[kk] for kk in KEEP if kk in m}, "qid": zpi[k]["qid"]})
    strip = [{k: x[k] for k in x if k != "qid"} for x in pi]
    res = dict(config="zr-dec-ens", model="zerank-2 + pplx-decider-27b-v0 (z-scored per instance, summed)", task=t, variant=v,
               eval_type=zr.get("eval_type"), n_instances=len(pi), metrics=metrics.aggregate(strip), per_instance=pi)
    json.dump(res, open(f"{RES}/zr-dec-ens__{t}__{v}.json", "w"))
    print(f"{t:34} {v:50} n={len(pi):6} ens nDCG@10 {res['metrics']['ndcg@10']:.4f} (zerank {zr['metrics']['ndcg@10']:.4f})", flush=True)
