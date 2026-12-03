"""Long-query selections for the L9-V siblings (user 2026-11-14), same scored rows / pool / rules / seeds as build_pools.py; NEW files only.
  check : rebuild each task's pool and reproduce lq_<t>_n<N>_L5.parquet (v3) exactly before selecting.
  Pii   : long-query paper 50,000 v4 rows with teacher scores = every row of lq_paper_n20855_L5_v4 (the Pi rows) + fill drawn uniformly
          (Random(20261114 + 5)) first from the pool's other v4 rows, then, if short, from the other scored usable v4 rows (all >= 10 negatives);
          fill negatives = 5 of the row's scored negatives at random (pick_scored, Random(20261114 + 6)) -> sel/lq_paper_n50000_L5pii_v4.parquet
  Qdiv  : long-query quote at L9V2's quota (2,897, teacher off): the lq_quote_n2897_L4_v4 rows whose row ID is neither a passage row
          (quote_n52091_L4) nor a Qdiv long-context row (quote_lc_n44999_L5qdiv) + replacements drawn uniformly (Random(20261114 + 7)) from the
          pool's other v4 rows with such fresh IDs (then other scored v4 rows if short), negatives pick_scored (Random(20261114 + 8))
          -> sel/lq_quote_n2897_L4qdiv_v4.parquet (no teacher_scores column = no KL, as L4)
v4 = rows of pf_required_criteria_appended_v4 with >= 5 negatives (v4 is a strict subset of v3 with identical candidates; checked here).
Usage: build_lq_variants.py [--dry]"""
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


st = {}
# ---- Pii
rows, pool, s59, pick = task("lq_paper"); v4 = v4_rows("paper")
base = pq.read_table(f"{OUT}/lq_paper_n20855_L5_v4.parquet").to_pydict()
sel = {r: (list(n), list(t)) for r, n, t in zip(base["row_id"], base["neg_doc_ids"], base["teacher_scores"])}
take, na, nb = fill(rows, pool, s59, v4, set(sel), 50000 - len(sel), 20261114 + 5); r6 = random.Random(20261114 + 6)
for r in sorted(take): sel[r] = pick(r, r6)
ids = sorted(sel); check(ids, sel, v4, True); qid = {r: v4[r][0] for r in ids}
mix = lambda xs: round(float(np.mean([5 <= rows.loc[x].n_f < 10 for x in xs])), 3)
st["pii"] = dict(rows=len(ids), kept_Pi=len(base["row_id"]), fill=len(take), fill_from_pool=min(len(take), na), fill_out_of_pool=max(0, len(take) - na),
                 pool_v4_left=na, outside_v4_left=nb, share59_selection=mix(ids), share59_pool=mix(sorted(pool)),
                 file=write("lq_paper_n50000_L5pii_v4.parquet", ids, sel, qid, True))
print("pii", json.dumps(st["pii"]), flush=True)
# ---- Qdiv long-query quote
rows, pool, s59, pick = task("lq_quote"); v4 = v4_rows("quote")
passage = set(pq.read_table(f"{OUT}/quote_n52091_L4.parquet", columns=["row_id"]).column(0).to_pylist())
lcq = set(pq.read_table(f"{OUT}/quote_lc_n44999_L5qdiv.parquet", columns=["row_id"]).column(0).to_pylist())
base = pq.read_table(f"{OUT}/lq_quote_n2897_L4_v4.parquet").to_pydict(); taken = passage | lcq
sel = {r: (list(n), None) for r, n in zip(base["row_id"], base["neg_doc_ids"]) if r not in taken}; kept = len(sel)
take, na, nb = fill(rows, pool, s59, v4, taken | set(base["row_id"]), len(base["row_id"]) - kept, 20261114 + 7); r8 = random.Random(20261114 + 8)
for r in sorted(take): sel[r] = pick(r, r8)
ids = sorted(sel); check(ids, sel, v4, False); qid = {r: v4[r][0] for r in ids}
assert not (set(ids) & taken) and len(ids) == len(base["row_id"])
st["qdiv_lq"] = dict(rows=len(ids), kept=kept, replaced=len(take), from_pool=min(len(take), na), pool_v4_left=na, outside_v4_left=nb,
                     file=write("lq_quote_n2897_L4qdiv_v4.parquet", ids, sel, qid, False))
print("qdiv_lq", json.dumps(st["qdiv_lq"]), flush=True)
st["lq_quote_v4_usable_rows"] = len(v4); st["dry"] = DRY
if not DRY: json.dump(st, open(f"{OUT}/lq_variants_stats.json", "w"), indent=1)
