"""Join whole-paper zerank scores (unique (query, paper) inputs, lc_000-122) back to every (row_id, candidate) pair of the Qi v2, Qdiv and
r5 (5-negative design) long-context rows. Score shard i is in the same row order as pairs shard i, which carries the dedup key.
Out: /weka/aps/specter3/zr_all/scores/quote_lc_rows.parquet (row_id, query_id, cand, label, key, zr, in_qi, in_qdiv)."""
import glob, os
import pandas as pd
Z = "/weka/aps/specter3/zr_all"
key2zr = {}
for p in sorted(glob.glob(f"{Z}/pairs/quote_lc/lc_*.parquet")):
    a = pd.read_parquet(p); b = pd.read_parquet(f"{Z}/scores/quote_lc/{os.path.basename(p)}")
    assert len(a) == len(b) and (a.row_id.values == b.row_id.values).all() and (a.cand.values == b.cand.values).all(), p
    for k, z in zip(a.key, b.zr):
        assert key2zr.setdefault(k, z) == z, k
print("unique keys scored", len(key2zr))
K = ["row_id", "query_id", "cand", "label", "key"]
qi = pd.read_parquet(f"{Z}/pairs/quote_lc/map_lc.parquet"); qd = pd.read_parquet(f"{Z}/pairs/quote_lc/map_lc_qdiv.parquet")
r5 = pd.read_parquet(f"{Z}/pairs/quote_lc/map_lc_r5.parquet")[K]   # 2026-11-11 5-negative design rows (lc_079-122)
qi["in_qi"] = True; qd["in_qdiv"] = True; r5["in_r5"] = True
m = qi.merge(qd, on=K, how="outer").merge(r5, on=K, how="outer")
for c in ("in_qi", "in_qdiv", "in_r5"): m[c] = m[c].fillna(False).astype(bool)
m["zr"] = m.key.map(key2zr)
assert m.zr.notna().all(), m.zr.isna().sum()
print("pairs: Qi", int(m.in_qi.sum()), "Qdiv", int(m.in_qdiv.sum()), "union", len(m), "| rows: Qi", m[m.in_qi].row_id.nunique(), "Qdiv", m[m.in_qdiv].row_id.nunique(), "r5", m[m.in_r5].row_id.nunique(), "all", m.row_id.nunique())
pos = m[m.label == 1].groupby("row_id").zr.max(); neg = m[m.label == 0].groupby("row_id").zr.max()
j = pd.concat([pos.rename("pos"), neg.rename("neg")], axis=1).dropna()
print("positive zr quantiles", pos.quantile([.1, .5, .9]).round(3).to_dict(), "| rows where hardest neg >= pos:", round(float((j.neg >= j.pos).mean()), 3))
m.to_parquet(f"{Z}/scores/quote_lc_rows.parquet", index=False); print("wrote", len(m))
