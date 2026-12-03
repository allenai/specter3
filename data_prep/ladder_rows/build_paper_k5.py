"""Final run (Amanpreet 2026-11-22): paper and long-query paper re-sampled for 5 negatives (all other tasks keep their 10-negative rows).
Rule 3 at K=5 (the teacher-task rule of L7-r3t at 5 instead of 10): qualifying rows = usable zerank-scored rows (zr_all/scores/<task>) with >= 5 scored
negatives strictly below the positive, all among the row's candidates in the training release; rows drawn UNIFORMLY (seeded) from all qualifying rows,
N = paper 100,000 / long-query paper 20,855 (the row counts L7-r3t / new L8 train), fewer if not enough qualify; negatives: 5 of the row's passing scored
negatives, hard tier first (build_redo_r3.hard), shuffled within tier; teacher_scores = [zr positive, zr of the 5] (teacher stays on, as in L7-r3t / L8).
Out: sel/paper_n<N>_K5r3t.parquet, sel/lq_paper_n<N>_K5r3t_v4.parquet, sel/paper_K5r3t_stats.json. Usage: build_paper_k5.py [--dry]"""
import glob, json, math, random, sys
import pandas as pd, pyarrow as pa, pyarrow.parquet as pq, pyarrow.compute as pc
DRY = "--dry" in sys.argv; K = 5; Z = "/weka/aps/specter3/zr_all"; S = "/weka/aps/specter3/ladder/sel"; J = "/weka/aps/specter3/job_cache/ai2-s2-analytics/danyh/"
TASKS = {"paper": (J + "data_share/specter_task_datasets/internal/paper/v6", 100000, f"{S}/paper_n100000_R10r3t.parquet", "paper_n{N}_K5r3t.parquet"),
         "lq_paper": (J + "data_share/experimental_datasets/pf_useful_queries/pf_required_criteria_appended_v4/paper", 20855,
                      f"{S}/lq_paper_n20855_L8r3_v4.parquet", "lq_paper_n{N}_K5r3t_v4.parquet")}
def hard(d, src):  # = build_redo_r3.hard
    s = src.get(d)
    return s.startswith(("synthetic_neg", "hard_neg")) if s else ("easy_neg" not in d)
stats = {}
for T, (REL, NT, k10file, outname) in TASKS.items():
    seed = 20261122 + (T == "lq_paper")
    sc = pd.concat([pq.read_table(f, columns=["row_id", "query_id", "cand", "label", "zr"]).to_pandas() for f in sorted(glob.glob(f"{Z}/scores/{T}/part_*.parquet"))])
    sc["label"] = sc["label"].astype(int)
    pos = sc[sc.label == 1].drop_duplicates("row_id").set_index("row_id"); neg = sc[sc.label == 0].drop_duplicates(["row_id", "cand"])
    neg = neg.join(pos["zr"].rename("pz"), on="row_id", how="inner")
    neg = neg[neg.zr.map(math.isfinite) & neg.pz.map(math.isfinite) & (neg.zr < neg.pz)]          # rule 3
    negs = neg.groupby("row_id").agg(cand=("cand", list), zr=("zr", list)); del sc, neg
    rows = pos[["query_id", "zr"]].rename(columns={"zr": "pz"}).join(negs, how="inner"); rows["ns"] = rows.cand.str.len()
    pp = pa.concat_tables([pq.read_table(f, columns=["row_id", "label", "qtext", "dtext"]).filter(pc.equal(pc.field("label"), 1))
                           for f in sorted(glob.glob(f"{Z}/pairs/{T}/part_*.parquet"))]).to_pydict()
    unusable = {r for r, q, d in zip(pp["row_id"], pp["qtext"], pp["dtext"]) if not d or d == q}; del pp
    rows = rows[~rows.index.isin(unusable) & (rows.ns >= K)]
    need = set(rows.index); cand = {}
    for f in [x for x in sorted(glob.glob(REL + "/query_records/**/*.parquet", recursive=True)) if "split=train" in x]:
        tb = pq.read_table(f, columns=["row_id", "candidates"]); tb = tb.filter(pc.is_in(tb.column("row_id"), value_set=pa.array(sorted(need)))).to_pydict()
        for r, cs in zip(tb["row_id"], tb["candidates"]):
            cs = json.loads(cs) if isinstance(cs, str) else cs
            cand[r] = ({x["doc_id"]: x.get("source") for x in cs if not ((x.get("label") or 0) > 0)}, {x["doc_id"] for x in cs if (x.get("label") or 0) > 0})
    ok = sorted(r for r in rows.index if r in cand and set(rows.cand[r]) <= set(cand[r][0]) and not (set(rows.cand[r]) & cand[r][1]))
    N = min(NT, len(ok)); ids = sorted(random.Random(seed).sample(ok, N)); rn = random.Random(seed + 1000)
    out = dict(row_id=[], query_id=[], neg_doc_ids=[], teacher_scores=[]); nh = 0
    for r in ids:
        x = rows.loc[r]; src = cand[r][0]; z = dict(zip(x.cand, x.zr)); h = [d for d in x.cand if hard(d, src)]; e = [d for d in x.cand if not hard(d, src)]
        rn.shuffle(h); rn.shuffle(e); pick = (h + e)[:K]; nh += sum(hard(d, src) for d in pick)
        out["row_id"].append(r); out["query_id"].append(str(x.query_id)); out["neg_doc_ids"].append(pick); out["teacher_scores"].append([float(x.pz)] + [float(z[d]) for d in pick])
    assert all(len(v) == K == len(set(v)) for v in out["neg_doc_ids"]) and all(max(s[1:]) < s[0] for s in out["teacher_scores"])
    k10 = set(pq.read_table(k10file, columns=["row_id"]).column(0).to_pylist())
    stats[T] = dict(rows=N, qualifying_k5=len(ok), qualifying_k10=int((rows.ns >= 10).sum()), overlap_with_k10_rows=len(set(ids) & k10),
                    anchors=len(set(out["query_id"])), hard_share=round(nh / (K * max(N, 1)), 4), seed=seed, file=outname.format(N=N))
    print(T, json.dumps(stats[T]), flush=True)
    if not DRY: pq.write_table(pa.table(out), f"{S}/{outname.format(N=N)}")
if not DRY: json.dump(stats, open(f"{S}/paper_K5r3t_stats.json", "w"), indent=1)
