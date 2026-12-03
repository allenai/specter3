"""zerank-2 + pplx-decider 27B ensemble (the pages' 'zr-dec-ens': each model's scores z-scored over an instance's candidates and summed;
same ranking metric and tie rule as cached500q/ens500.py and testlabels/ens_t500.py) on collection v81's new sets (user, 2026-11-07):
  the 22 new test 500q sets          zerank: devtest_t500 results/scores; decider: jev_decider/t500v81_v0      -> devtest_t500/results
  s2and v2 dev / test, quote long context dev / test   zerank: scratch/newsets; decider: jev_decider/newsets_v0 (lc dev) or newsets_v81_v0
                                                                                                            -> scratch/newsets/results
Instance order and qids from zerank-2's results file (offsets checked against the decider's)."""
import json, os, sys
import numpy as np
sys.path.insert(0, "/root/specter3-reranker-baseline"); sys.path.insert(0, "/root/specterv3_development/scratch/testlabels")
from devfull import metrics
import t500v81
J = "/weka/aps/specter3/jev_decider"; T5 = "/weka/aps/specter3/devtest_t500"; NW = "/root/specterv3_development/scratch/newsets"
KEEP = ("mrr", "mean_rank", "ndcg@1", "ndcg@10", "ndcg@100", "map@10", "map@100", "recall@1", "recall@10")
JOBS = [(t, v, f"{T5}/results", f"{T5}/scores", f"{J}/t500v81_v0/v12-fp32/results") for t, v in t500v81.JOBS_NEW]
JOBS += [("quote_long_context", "gpt_sol_6_1_labels_cached_500q_long_context", f"{NW}/results", f"{NW}/scores", f"{J}/newsets_v0/v12-fp32/results")]
JOBS += [(t, v, f"{NW}/results", f"{NW}/scores", f"{J}/newsets_v81_v0/v12-fp32/results") for t, v in
         [("s2and_author_disambiguation_v2", "dev"), ("s2and_author_disambiguation_v2", "test"),
          ("quote_long_context", "gpt_sol_6_1_labels_cached_test_500q_long_context")]]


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
