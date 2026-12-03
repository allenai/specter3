"""New L8 (rule 3 on the teacher tasks, long-form ones included): rule-3 selection for long-query paper at 10 negatives.
Rule 3 = drop every negative zerank scores at or above the row's positive. As build_redo_r3.py, with lq_paper_n20855_L9n10_v4 (old L9's rows) in R10's place:
  qualifying rows = usable zerank-scored rows (zr_all/scores/lq_paper) with >= 10 scored negatives strictly below the positive, all among the row's v4 candidates;
  rows: every qualifying L9n10 row is kept; the rest is filled uniformly (seeded) from the other qualifying scored v4 rows, up to 20,855 (fewer if not enough);
  negatives: a kept row's L9n10 negatives that pass, then its other passing scored negatives at random; a filled row's passing scored negatives at random.
Out: sel/lq_paper_n<N>_L8r3_v4.parquet (teacher_scores = [zr positive, zr of the 10]) + lq_paper_L8r3_stats.json. Usage: build_l8_lq_r3.py [--dry]"""
import glob, json, math, random, sys
import pandas as pd, pyarrow as pa, pyarrow.parquet as pq, pyarrow.compute as pc
DRY = "--dry" in sys.argv; K = 10; T = "lq_paper"; seed = 20261120
Z = "/weka/aps/specter3/zr_all"; S = "/weka/aps/specter3/ladder/sel"
REL = "/weka/aps/specter3/job_cache/ai2-s2-analytics/danyh/data_share/experimental_datasets/pf_useful_queries/pf_required_criteria_appended_v4/paper"
r10 = pq.read_table(f"{S}/lq_paper_n20855_L9n10_v4.parquet", columns=["row_id", "neg_doc_ids"]).to_pydict(); r10 = dict(zip(r10["row_id"], r10["neg_doc_ids"])); N10 = len(r10)
sc = pd.concat([pq.read_table(f, columns=["row_id", "query_id", "cand", "label", "zr"]).to_pandas() for f in sorted(glob.glob(f"{Z}/scores/{T}/part_*.parquet"))])
sc["label"] = sc["label"].astype(int)
pos = sc[sc.label == 1].drop_duplicates("row_id").set_index("row_id"); neg = sc[sc.label == 0].drop_duplicates(["row_id", "cand"])
neg = neg.join(pos["zr"].rename("pz"), on="row_id", how="inner")
neg = neg[neg.zr.map(math.isfinite) & neg.pz.map(math.isfinite) & (neg.zr < neg.pz)]          # rule 3
negs = neg.groupby("row_id").agg(cand=("cand", list), zr=("zr", list))
rows = pos[["query_id", "zr"]].rename(columns={"zr": "pz"}).join(negs, how="inner"); rows["ns"] = rows.cand.str.len(); scored = len(pos)
pp = pa.concat_tables([pq.read_table(f, columns=["row_id", "label", "qtext", "dtext"]).filter(pc.equal(pc.field("label"), 1))
                       for f in sorted(glob.glob(f"{Z}/pairs/{T}/part_*.parquet"))]).to_pydict()
unusable = {r for r, q, d in zip(pp["row_id"], pp["qtext"], pp["dtext"]) if not d or d == q}
rows = rows[~rows.index.isin(unusable) & (rows.ns >= K)]
need = set(rows.index); cand = {}
files = [f for f in sorted(glob.glob(REL + "/query_records/**/*.parquet", recursive=True)) if "split=train" in f]; assert files
for f in files:
    tb = pq.read_table(f, columns=["row_id", "candidates"]); tb = tb.filter(pc.is_in(tb.column("row_id"), value_set=pa.array(list(need)))).to_pydict()
    for r, cs in zip(tb["row_id"], tb["candidates"]):
        cs = json.loads(cs) if isinstance(cs, str) else cs
        cand[r] = ({x["doc_id"] for x in cs if not ((x.get("label") or 0) > 0)}, {x["doc_id"] for x in cs if (x.get("label") or 0) > 0})
ok = [r for r in rows.index if r in cand and set(rows.cand[r]) <= cand[r][0] and not (set(rows.cand[r]) & cand[r][1])]
avail = sorted(ok); N = min(N10, len(avail)); rng = random.Random(seed)
keep = sorted(set(avail) & set(r10)); rest = sorted(set(avail) - set(r10)); ids = sorted(keep + rng.sample(rest, N - len(keep)))
rn = random.Random(seed + 1000); out = dict(row_id=[], query_id=[], neg_doc_ids=[], teacher_scores=[]); same = 0; swapped = 0
for r in ids:
    x = rows.loc[r]; z = dict(zip(x.cand, x.zr)); old = [d for d in r10.get(r, []) if d in z]; oth = [d for d in x.cand if d not in set(old)]; rn.shuffle(oth); pick = (old + oth)[:K]
    if r in r10: same += len(old) == K; swapped += K - len(old)
    out["row_id"].append(r); out["query_id"].append(str(x.query_id)); out["neg_doc_ids"].append(pick); out["teacher_scores"].append([float(x.pz)] + [float(z[d]) for d in pick])
assert len(out["row_id"]) == len(set(out["row_id"])) == N and all(len(v) == K == len(set(v)) for v in out["neg_doc_ids"])
assert all(len(s) == K + 1 and all(math.isfinite(v) for v in s) and max(s[1:]) < s[0] for s in out["teacher_scores"])
st = dict(rows=N, L9n10_rows=N10, scored_rows=scored, qualifying=len(avail), kept_from_L9n10=len(keep), L9n10_rows_dropped=N10 - len(keep), kept_rows_unchanged=same,
          negatives_swapped_in_kept_rows=swapped, filled=N - len(keep), anchors=len(set(out["query_id"])), seed=seed, file=f"{S}/lq_paper_n{N}_L8r3_v4.parquet")
print(json.dumps(st))
if not DRY:
    pq.write_table(pa.table(out), st["file"]); json.dump(st, open(f"{S}/lq_paper_L8r3_stats.json", "w"), indent=1)
