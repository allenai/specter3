"""nDCG@10 with 95% CIs on the long-query dev sets (run_lq.py results; 2026-11-12), defined exactly as the headroom page's 500q
columns (scratch/headroom_page/patch_add_c500.py, patch_add_v81_rows.py): metric = mean per-instance nDCG@10 (instance = one
positive + its retained negatives); CI = 95% bootstrap over query clusters (qid), 1,000 draws, seed 13, ratio estimator
(sum of resampled instance values / resampled instance count). Paired delta (a - b) uses the same draws on per-instance differences.
Also prints the same models' quote / paper 500q numbers for reference. -> results/ci_lq.json
Usage: ci_lq.py [modelA modelB ...]   (delta reported for model1 - model3 = zerank-2 - citmix by default)"""
import json, sys
import numpy as np

NEW = "/root/specterv3_development/scratch/newsets/results"; OLD = "/root/specterv3_development/scratch/cached500q/results"
V = "pf_required_criteria_appended_v3_gpt_labels_500q"; V5 = "gpt_sol_6_1_labels_cached_500q"
MODELS = sys.argv[1:] or ["zerank-2", "harrier-0.6b", "mt-hyb-p85k5-citmix-s1606"]
SETS = [("lq_quote", NEW, V), ("lq_paper", NEW, V), ("quote", OLD, V5), ("paper", OLD, V5)]
r4 = lambda x: round(float(x), 4)


def load(m, t, d, v):
    j = json.load(open(f"{d}/{m}__{t}__{v}.json"))
    return np.array([x["ndcg@10"] for x in j["per_instance"]]), [x["qid"] for x in j["per_instance"]], j


out = {}
for t, d, v in SETS:
    L = {m: load(m, t, d, v) for m in MODELS}
    q = L[MODELS[0]][1]; U = sorted(set(q)); ui = {u: k for k, u in enumerate(U)}; g = np.array([ui[x] for x in q])
    W = np.random.default_rng(13).integers(0, len(U), (1000, len(U)))
    W = np.stack([np.bincount(r, minlength=len(U)) for r in W]).astype(float); cW = W @ np.bincount(g, minlength=len(U))
    bs = lambda x: (W @ np.bincount(g, weights=x, minlength=len(U))) / cW
    st = L[MODELS[0]][2]["data_stats"]
    row = dict(n_queries=len(U), n_instances=len(q), neg_per_instance=st["neg_per_instance"], models={})
    for m in MODELS:
        assert L[m][1] == q, (m, t)
        x = L[m][0]; lo, hi = np.percentile(bs(x), [2.5, 97.5])
        row["models"][m] = dict(ndcg10=r4(x.mean()), ci=[r4(lo), r4(hi)], file_metric=r4(L[m][2]["metrics"]["ndcg@10"]))
    a, b = MODELS[0], MODELS[-1]; dd = L[a][0] - L[b][0]; lo, hi = np.percentile(bs(dd), [2.5, 97.5])
    row["delta"] = {f"{a} - {b}": dict(delta=r4(dd.mean()), ci=[r4(lo), r4(hi)])}
    out[t] = row
    print(f"{t:9} q={len(U)} inst={len(q)} neg/inst={st['neg_per_instance']}")
    for m, r in row["models"].items():
        print(f"   {m:28} {r['ndcg10']:.4f} [{r['ci'][0]:.4f}, {r['ci'][1]:.4f}]")
    print(f"   delta {a} - {b}: {row['delta'][f'{a} - {b}']}")
json.dump(out, open(f"{NEW}/ci_lq.json", "w"), indent=1)
