"""Per-task distillation selections for the all-task zerank run, same row rule as mt_all10_gist_synced_neg10_kd's citations task (sel_KDunion5):
  clean rows        : zerank-2 ranks the positive above EVERY scored negative and rates it relevant (positive logit > 0)
  weak-positive rows: positive logit <= 0; negatives zerank-2 scores at or above the positive are dropped
  (rows where the positive is relevant but some negative is at/above it are left out, as in KDunion5)
K random negatives per row (from those kept); rows with fewer than K kept negatives are dropped. Writes /weka/aps/specter3/zr_all/sel/<task>_k<K>.parquet
(row_id, query_id, neg_doc_ids[K], teacher_scores[1+K]) and prints per-task counts. Usage: make_kd_all.py <K> [task ...]"""
import glob, json, os, random, sys
import pandas as pd, pyarrow as pa, pyarrow.parquet as pq
K = int(sys.argv[1]); R = "/weka/aps/specter3/zr_all"; os.makedirs(f"{R}/sel", exist_ok=True)
tasks = sys.argv[2:] or sorted(os.listdir(f"{R}/pairs"))
for t in tasks:
    n_sh = len(glob.glob(f"{R}/pairs/{t}/part_*.parquet")); fs = sorted(glob.glob(f"{R}/scores/{t}/part_*.parquet"))
    if len(fs) < n_sh: print(f"{t:28} not fully scored ({len(fs)}/{n_sh} shards)"); continue
    d = pd.concat([pq.read_table(f).to_pandas() for f in fs]); d["label"] = d["label"].astype(int)
    rng = random.Random(53); out = {k: [] for k in ("row_id", "query_id", "neg_doc_ids", "teacher_scores")}; st = dict(clean=0, weak=0, conflict_relevant=0, short=0)
    for rid, x in d.groupby("row_id", sort=False):
        p = x[x.label == 1]; n = x[x.label == 0]
        if len(p) != 1 or not len(n): continue
        pz = float(p.zr.iloc[0])
        if pz > 0:
            if (n.zr >= pz).any(): st["conflict_relevant"] += 1; continue
            keep = n; kind = "clean"
        else:
            keep = n[n.zr < pz]; kind = "weak"
        if len(keep) < K: st["short"] += 1; continue
        pick = keep.sample(K, random_state=rng.randrange(1 << 30)); st[kind] += 1
        out["row_id"].append(rid); out["query_id"].append(str(p.query_id.iloc[0])); out["neg_doc_ids"].append(list(pick.cand)); out["teacher_scores"].append([pz] + [float(z) for z in pick.zr])
    pq.write_table(pa.table(out), f"{R}/sel/{t}_k{K}.parquet")
    tot = d.row_id.nunique(); kept = st["clean"] + st["weak"]
    print(f"{t:28} rows scored {tot:7,} | kept {kept:7,} ({kept / tot:.0%}) = clean {st['clean']:,} + weak-positive {st['weak']:,} | left out: positive relevant but a negative at/above it {st['conflict_relevant']:,}, fewer than {K} kept negatives {st['short']:,}", flush=True)
