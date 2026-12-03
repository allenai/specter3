"""L9n10 long-query paper selection (user 2026-11-17: L9 = L8 + 10 negatives on every entry). L8 trains lq_paper_n20855_L5_v4 (teacher on).
Same scored rows / pool / rules / seeds as build_lq_variants.py (code copied; reproduces lq_paper_n21119_L5 exactly first), then
  keep : every lq_paper_n20855_L5_v4 row with >= 10 scored negatives (n_f >= 10) and >= 10 negatives in v4,
  fill : back to 20,855 with build_lq_variants.fill (pool v4 rows first, then other scored v4 rows; qualifying only), Random(20261117 + 5),
  negs : 10 scored negatives at random (Random(20261117 + 6)), teacher [pz] + 10 zr.
Out: sel/lq_paper_n<N>_L9n10_v4.parquet + lq_paper_L9n10_stats.json. Usage: build_lq_n10.py [--dry]"""
import glob, json, random, sys
import numpy as np, pandas as pd, pyarrow as pa, pyarrow.parquet as pq, pyarrow.compute as pc
from pyarrow import fs
DRY = "--dry" in sys.argv; K = 5
Z = "/weka/aps/specter3/zr_all"; L = "/root/specterv3_development/scratch/ladder"; OUT = "/weka/aps/specter3/ladder/sel"
B4 = "ai2-s2-analytics/danyh/data_share/experimental_datasets/pf_useful_queries/pf_required_criteria_appended_v4/"
s3 = fs.S3FileSystem(region="us-west-2")


def v4_rows(t):
    files = sorted(x.path for x in s3.get_file_info(fs.FileSelector(B4 + t, recursive=True)) if x.path.endswith(".parquet") and "split=train" in x.path)
    out = {}
    for fp in files:
        tb = pq.read_table(fp, columns=["row_id", "query_id", "candidates"], filesystem=s3).to_pydict()
        for r, q, c in zip(tb["row_id"], tb["query_id"], tb["candidates"]):
            c = json.loads(c) if isinstance(c, str) else c
            negs = {x["doc_id"] for x in c if not ((x.get("label") or 0) > 0)}
            if len(negs) >= 5 and any((x.get("label") or 0) > 0 for x in c): out[r] = (str(q), negs)
    return out


def task(T):
    rng = random.Random(20261112)
    sc = pd.concat([pq.read_table(f, columns=["row_id", "query_id", "cand", "label", "zr"]).to_pandas() for f in sorted(glob.glob(f"{Z}/scores/{T}/part_*.parquet"))])
    sc["label"] = sc["label"].astype(int)
    pos = sc[sc.label == 1].drop_duplicates("row_id").set_index("row_id"); neg = sc[sc.label == 0]
    negs = neg.groupby("row_id").agg(cand=("cand", list), zr=("zr", list))
    rows = pos[["query_id", "zr"]].rename(columns={"zr": "pz"}).join(negs, how="inner"); rows["ns"] = rows.cand.str.len()
    c = pd.read_parquet(f"{L}/negcounts/{T}.parquet").set_index("row_id"); rows = rows.join(c, how="inner")
    PS = json.load(open(f"{L}/pool_sizes.json"))[T]; f = PS["f"]; P10 = PS["pool10"]
    assert (rows.ns == rows.n_f.clip(upper=12)).all()
    pp = pa.concat_tables([pq.read_table(x, columns=["row_id", "label", "qtext", "dtext"]).filter(pc.equal(pc.field("label"), 1))
                           for x in sorted(glob.glob(f"{Z}/pairs/{T}/part_*.parquet"))]).to_pydict()
    unusable = {r for r, q, d in zip(pp["row_id"], pp["qtext"], pp["dtext"]) if not d or d == q}
    rows = rows[~rows.index.isin(unusable)]
    s59 = sorted(rows.index[(rows.n_f >= 5) & (rows.n_f < 10)]); s10 = sorted(rows.index[rows.n_f >= 10])
    pool10 = s10 if P10 is None or P10 >= len(s10) else rng.sample(s10, P10); pool = s59 + pool10
    N0 = PS["target"]; shared = rng.sample(pool, round((1 - f) * N0)); nd = N0 - len(shared)
    swap = rng.sample(sorted(set(pool) - set(shared)), nd)
    pick = lambda rid, r: (lambda x, i: ([x.cand[j] for j in i], [float(x.pz)] + [float(x.zr[j]) for j in i]))(rows.loc[rid], r.sample(range(len(rows.loc[rid].cand)), K))
    r45 = random.Random(20261112 + 45); ids = sorted(shared + swap); sel = {i: pick(i, r45) for i in ids}
    ref = pq.read_table(f"{OUT}/{T}_n{N0}_L5.parquet").to_pydict()
    assert ref["row_id"] == ids and all(list(a) == sel[r][0] and list(b) == sel[r][1] for r, a, b in zip(ref["row_id"], ref["neg_doc_ids"], ref["teacher_scores"])), f"{T}: does not reproduce {T}_n{N0}_L5"
    print(f"[{T}] pool {len(pool):,} (5-9 {len(s59):,} + >=10 {len(pool10):,}), scored usable {len(rows):,}; reproduces {T}_n{N0}_L5 exactly", flush=True)
    return rows, set(pool), set(s59), pick


def fill(rows, pool, s59, v4, exclude, n, seed):
    r = random.Random(seed)
    a = sorted(x for x in pool if x in v4 and x not in exclude); b = sorted(x for x in rows.index if x in v4 and x not in exclude and x not in pool)
    take = r.sample(a, min(n, len(a))); take += r.sample(b, n - len(take)) if n > len(take) else []
    return take, len(a), len(b)


def write(name, ids, sel, qid, teacher):
    t = dict(row_id=list(ids), query_id=[qid[r] for r in ids], neg_doc_ids=[list(sel[r][0]) for r in ids])
    if teacher: t["teacher_scores"] = [list(sel[r][1]) for r in ids]
    p = f"{OUT}/{name}"; import os; assert not os.path.exists(p), f"refusing to overwrite {p}"
    if not DRY: pq.write_table(pa.table(t), p)
    return p


def check(ids, sel, v4, teacher):
    assert len(ids) == len(set(ids))
    for r in ids:
        n, t = sel[r]; assert r in v4 and len(n) == K == len(set(n)) and set(n) <= v4[r][1] and (not teacher or len(t) == K + 1), r


import math
rows, pool, s59, pick5 = task("lq_paper"); v4 = v4_rows("paper"); K = 10
base = pq.read_table(f"{OUT}/lq_paper_n20855_L5_v4.parquet", columns=["row_id"]).column(0).to_pylist(); N = len(base)
q10 = lambda r: r in rows.index and rows.loc[r].ns >= K and len(v4[r][1]) >= K
keep = [r for r in base if q10(r)]
qual = {r for r in rows.index if r in v4 and rows.loc[r].ns >= K and len(v4[r][1]) >= K}
take, na, nb = fill(rows, pool & qual, s59, {r: v4[r] for r in qual}, set(keep), N - len(keep), 20261117 + 5)
r6 = random.Random(20261117 + 6)
pick = lambda rid, r: (lambda x, i: ([x.cand[j] for j in i], [float(x.pz)] + [float(x.zr[j]) for j in i]))(rows.loc[rid], r.sample(range(len(rows.loc[rid].cand)), K))
ids = sorted(keep + take); sel = {r: pick(r, r6) for r in ids}
check(ids, sel, v4, True)
assert all(len(sel[r][1]) == K + 1 and all(math.isfinite(z) for z in sel[r][1]) for r in ids) and len(ids) == N
qid = {r: v4[r][0] for r in ids}
st = dict(rows=len(ids), L5_v4_rows=N, kept=len(keep), fill=len(take), fill_from_pool=min(len(take), na), pool_v4_qualifying_left=na, outside_pool_qualifying_left=nb,
          anchors=len(set(qid.values())), file=write(f"lq_paper_n{len(ids)}_L9n10_v4.parquet", ids, sel, qid, True), dry=DRY)
print(json.dumps(st), flush=True)
if not DRY: json.dump(st, open(f"{OUT}/lq_paper_L9n10_stats.json", "w"), indent=1)
