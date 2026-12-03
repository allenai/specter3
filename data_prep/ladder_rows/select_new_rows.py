"""Rows to zerank-score for the 5-negative ladder pools and the B1 10-negative arm (sizes from pool_sizes.json): new59 rows drawn uniformly from
the filtered rows with 5-9 negatives not yet scored, new10_b1 from those with >= 10 not yet scored. Random(20261111).
Out: score_rows/<task>.parquet (row_id, kind)."""
import glob, json, random, pandas as pd, pyarrow.parquet as pq
S = json.load(open("pool_sizes.json")); Z = "/weka/aps/specter3/zr_all/pairs"
for t, s in S.items():
    if s["new59"] + s["new10_b1"] == 0: continue
    c = pd.read_parquet(f"negcounts/{t}.parquet"); sc = set()
    for f in glob.glob(f"{Z}/{t}/part_*.parquet"): sc.update(pq.read_table(f, columns=["row_id"]).column("row_id").to_pylist())
    rng = random.Random(20261111)
    a = sorted(c[(c.n_f >= 5) & (c.n_f < 10) & ~c.row_id.isin(sc)].row_id); b = sorted(c[(c.n_f >= 10) & ~c.row_id.isin(sc)].row_id)
    pa_ = rng.sample(a, s["new59"]); pb = rng.sample(b, s["new10_b1"])
    pd.DataFrame(dict(row_id=pa_ + pb, kind=["5to9"] * len(pa_) + ["10plus"] * len(pb))).to_parquet(f"score_rows/{t}.parquet", index=False)
    print(t, len(pa_), len(pb))
