"""Rule-3 qualify rate (>= K negatives scored below the positive) per task from existing zerank scores: K=5 and K=10 on rows as scored
(mostly 10+ negatives, 12 scored), and K=5 when a row only has n in 5..9 negatives (simulated: n random of its scored negatives)."""
import glob, os, random, numpy as np, pandas as pd, pyarrow.parquet as pq, json
Z = "/weka/aps/specter3/zr_all/scores"; rng = random.Random(7); out = {}
tasks = [t for t in sorted(os.listdir(Z)) if os.path.isdir(f"{Z}/{t}") and t != "quote_lc"] + ["quote_lc"]
for t in tasks:
    if t == "quote_lc": d = pd.read_parquet(f"{Z}/../scores/quote_lc_rows.parquet")[["row_id", "label", "zr"]]
    else: d = pd.concat([pq.read_table(f, columns=["row_id", "label", "zr"]).to_pandas() for f in glob.glob(f"{Z}/{t}/part_*.parquet")])
    d["label"] = d.label.astype(int)
    pos = d[d.label == 1].groupby("row_id").zr.max(); neg = d[d.label == 0].groupby("row_id").zr.apply(list)
    j = pd.concat([pos.rename("p"), neg.rename("n")], axis=1).dropna()
    below = [sum(z < p for z in n) for p, n in zip(j.p, j.n)]
    nn = np.array([len(n) for n in j.n]); b = np.array(below)
    sim = []
    for p, n in zip(j.p, j.n):
        if len(n) < 9: continue
        k = rng.randint(5, 9); s = rng.sample(n, k); sim.append(sum(z < p for z in s) >= 5)
    out[t] = dict(rows=len(j), rows_10plus=int((nn >= 10).sum()), k5=round(float((b >= 5).mean()), 3), k10_on10plus=round(float((b[nn >= 10] >= 10).mean()), 3) if (nn >= 10).any() else None,
                  k5_on10plus=round(float((b[nn >= 10] >= 5).mean()), 3) if (nn >= 10).any() else None, k5_sim_5to9=round(float(np.mean(sim)), 3) if sim else None)
    print(t, out[t], flush=True)
json.dump(out, open("r3_rates_est.json", "w"), indent=1)
