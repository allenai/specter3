"""Rule-3 distillation selections for the all-task zerank run (the KDd1 rule, extended to all 10 tasks): every scored row (part_* + top-up part_b*);
negatives zerank-2 scores at or above the row's positive are dropped; weak positives are kept; a row qualifies with >= K negatives left, and K of
them are drawn at random. Writes /weka/aps/specter3/zr_all/sel/<task>_r3_k<K>.parquet (row_id, query_id, neg_doc_ids[K], teacher_scores[1+K]);
training's max_rows (100k) then samples uniformly among a task's rows. Usage: make_r3.py <K> [task ...]"""
import glob, os, random, sys
import numpy as np, pandas as pd, pyarrow as pa, pyarrow.parquet as pq
K = int(sys.argv[1]); R = "/weka/aps/specter3/zr_all"; os.makedirs(f"{R}/sel", exist_ok=True)
for t in sys.argv[2:] or sorted(os.listdir(f"{R}/pairs")):
    n_sh = len(glob.glob(f"{R}/pairs/{t}/part_*.parquet")); fs = sorted(glob.glob(f"{R}/scores/{t}/part_*.parquet"))
    if len(fs) < n_sh: print(f"{t:28} not fully scored ({len(fs)}/{n_sh} shards)", flush=True); continue
    d = pd.concat([pq.read_table(f).to_pandas() for f in fs]); d["label"] = d["label"].astype(int)
    rng = random.Random(59); out = {k: [] for k in ("row_id", "query_id", "neg_doc_ids", "teacher_scores")}; st = dict(clean=0, dropped=0, short=0, bad=0)
    for rid, x in d.groupby("row_id", sort=False):
        p = x[x.label == 1]; n = x[x.label == 0]
        if len(p) != 1 or not len(n): st["bad"] += 1; continue
        pz = float(p.zr.iloc[0]); keep = n[n.zr < pz]
        if len(keep) < K: st["short"] += 1; continue
        st["clean" if len(keep) == len(n) else "dropped"] += 1
        pick = keep.sample(K, random_state=rng.randrange(1 << 30))
        out["row_id"].append(rid); out["query_id"].append(str(p.query_id.iloc[0])); out["neg_doc_ids"].append(list(pick.cand)); out["teacher_scores"].append([pz] + [float(z) for z in pick.zr])
    pq.write_table(pa.table(out), f"{R}/sel/{t}_r3_k{K}.parquet")
    tot = d.row_id.nunique(); kept = st["clean"] + st["dropped"]; ts = np.array(out["teacher_scores"])
    print(f"{t:28} rows scored {tot:7,} | kept {kept:7,} ({kept / tot:.0%}): no negative dropped {st['clean']:,}, conflicting negatives dropped {st['dropped']:,} | "
          f"left out: < {K} negatives below the positive {st['short']:,}, malformed {st['bad']:,} | positive logit > 0 in {np.mean(ts[:, 0] > 0):.0%}", flush=True)
