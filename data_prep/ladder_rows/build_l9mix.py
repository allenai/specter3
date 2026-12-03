"""New L9 as decided by Amanpreet (2026-11-20): new L8 + hardest-first negatives for citations and patent citations + citmix's citations 50/50
mixture + citmix's paper 85/15 mixture, keeping as many of new L8's rows as possible and sampling new rows only to fill.
  citations_mix5 (100,000 = new L8's rows, split 50/50 by a seeded row shuffle):
    T half (50,000): sel/citations_mix5_n100000_R10r3hard rows as they are (rule 3, hardest first graph > BM25 > random, teacher scores) -> teacher on
    P half (50,000): the other new L8 rows, NO teacher and NO rule 3 (citmix's plain half: keeps the neighbours zerank rates >= the cited paper as
      negatives): 10 of the row's label-0 candidates in the training release, hardest first (graph > BM25 > random by true source,
      build_l9new_hard_r3.tier), shuffled within tier; no teacher_scores
  patent_citations: sel/patent_citations_n100000_R10r3hard as it is (the new L9 file)
  paper (citmix's 85/15: positive zerank logit <= 5.5 'lo' / > 5.5 'hi', 85,000 / 15,000):
    keep every new L8 lo row (47,059) + a uniform 15,000 of new L8's 52,941 hi rows (rest dropped), all with their new L8 negatives / teacher scores;
    fill lo first from rule-3 rows outside new L8 with >= 10 passing negatives (10 negatives), then from rule-3 rows with 5-9 passing negatives
    (5 negatives, citmix's own paper setting, rule 3 at K=5) as a SECOND entry paper_k5_train; negatives hard tier first (build_redo_r3.hard),
    shuffled within tier; teacher scores [zr positive, zr of the picked].
Out (sel/): citations_mix5_n50000_L9mixT.parquet, citations_mix5_n50000_L9mixP.parquet, paper_n<N10>_L9mix.parquet (10 negatives),
paper_n<N5>_L9mixk5.parquet (5 negatives), L9mix_stats.json.  Usage: build_l9mix.py [--dry]"""
import glob, json, math, random, sys
import pandas as pd, pyarrow as pa, pyarrow.parquet as pq, pyarrow.compute as pc
DRY = "--dry" in sys.argv; S = "/weka/aps/specter3/ladder/sel"; Z = "/weka/aps/specter3/zr_all"; J = "/weka/aps/specter3/job_cache/ai2-s2-analytics/danyh/"
CIT_REL = "/weka/aps/specter3/derived/citation_triplets_mix5_no_threshold_v6_src"; PAPER_REL = J + "data_share/specter_task_datasets/internal/paper/v6"
CUT, N_LO, N_HI = 5.5, 85000, 15000; stats = {}


def release_cands(rel, need):
    out = {}
    for f in [x for x in sorted(glob.glob(rel + "/query_records/**/*.parquet", recursive=True)) if "split=train" in x]:
        tb = pq.read_table(f, columns=["row_id", "candidates"]); tb = tb.filter(pc.is_in(tb.column("row_id"), value_set=pa.array(sorted(need)))).to_pydict()
        for r, cs in zip(tb["row_id"], tb["candidates"]):
            cs = json.loads(cs) if isinstance(cs, str) else cs
            out[r] = ({x["doc_id"]: x.get("source") for x in cs if not ((x.get("label") or 0) > 0)}, {x["doc_id"] for x in cs if (x.get("label") or 0) > 0})
    return out


def tier(d, s):   # = build_l9new_hard_r3.tier (= build_l8_hardfirst.tier): graph 0 > BM25 1 > random 2
    v = s.get(d) or ""
    return 0 if "hard_neg" in v.split("|")[0] or (s.get(d) is None and "hard_neg" in d) else 1 if "synthetic_neg" in v.split("|")[0] or (s.get(d) is None and "synthetic_neg" in d) else 2


def hard(d, src):  # = build_redo_r3.hard
    s = src.get(d)
    return s.startswith(("synthetic_neg", "hard_neg")) if s else ("easy_neg" not in d)


# ---------------- citations
h = pq.read_table(f"{S}/citations_mix5_n100000_R10r3hard.parquet").to_pydict(); n = len(h["row_id"]); assert n == 100000
order = list(range(n)); random.Random(20261120).shuffle(order); iT, iP = sorted(order[:50000]), sorted(order[50000:])
T = {k: [h[k][i] for i in iT] for k in h}
cc = release_cands(CIT_REL, {h["row_id"][i] for i in iP}); rn = random.Random(20261120 + 1); P = dict(row_id=[], query_id=[], neg_doc_ids=[]); tc = [0, 0, 0]; same_as_T = 0
for i in iP:
    r = h["row_id"][i]; src, posids = cc[r]; t = {0: [], 1: [], 2: []}
    for d in src:
        if d not in posids: t[tier(d, src)].append(d)
    for k in t: rn.shuffle(t[k])
    pick = (t[0] + t[1] + t[2])[:10]; assert len(pick) == 10 == len(set(pick)), (r, len(pick))
    for d in pick: tc[tier(d, src)] += 1
    same_as_T += set(pick) == set(h["neg_doc_ids"][i])
    P["row_id"].append(r); P["query_id"].append(h["query_id"][i]); P["neg_doc_ids"].append(pick)
stats["citations_mix5"] = dict(T_rows=len(T["row_id"]), P_rows=len(P["row_id"]), P_tier_share=dict(zip(("graph", "bm25", "random"), [round(x / 5e5, 4) for x in tc])),
                               P_rows_with_negatives_identical_to_rule3_file=same_as_T, split_seed=20261120)
print("citations", json.dumps(stats["citations_mix5"]), flush=True)

# ---------------- paper
l8 = pq.read_table(f"{S}/paper_n100000_R10r3t.parquet").to_pydict(); l8r = dict(zip(l8["row_id"], range(len(l8["row_id"]))))
lo8 = [r for r, s in zip(l8["row_id"], l8["teacher_scores"]) if s[0] <= CUT]; hi8 = [r for r, s in zip(l8["row_id"], l8["teacher_scores"]) if s[0] > CUT]
hi_keep = sorted(random.Random(20261120 + 2).sample(hi8, N_HI))
sc = pd.concat([pq.read_table(f, columns=["row_id", "query_id", "cand", "label", "zr"]).to_pandas() for f in sorted(glob.glob(f"{Z}/scores/paper/part_*.parquet"))])
sc["label"] = sc["label"].astype(int); pos = sc[sc.label == 1].drop_duplicates("row_id").set_index("row_id")
neg = sc[sc.label == 0].drop_duplicates(["row_id", "cand"]).join(pos["zr"].rename("pz"), on="row_id", how="inner")
neg = neg[neg.zr.map(math.isfinite) & neg.pz.map(math.isfinite) & (neg.zr < neg.pz)]                       # rule 3
negs = neg.groupby("row_id").agg(cand=("cand", list), zr=("zr", list)); del sc, neg
rows = pos[["query_id", "zr"]].rename(columns={"zr": "pz"}).join(negs, how="inner"); rows["ns"] = rows.cand.str.len()
pp = pa.concat_tables([pq.read_table(f, columns=["row_id", "label", "qtext", "dtext"]).filter(pc.equal(pc.field("label"), 1))
                       for f in sorted(glob.glob(f"{Z}/pairs/paper/part_*.parquet"))]).to_pydict()
unusable = {r for r, q, d in zip(pp["row_id"], pp["qtext"], pp["dtext"]) if not d or d == q}; del pp
cand_rows = rows[(~rows.index.isin(set(l8r))) & (~rows.index.isin(unusable)) & (rows.pz <= CUT) & (rows.ns >= 5)]
pc_ = release_cands(PAPER_REL, set(cand_rows.index))
ok = [r for r in cand_rows.index if r in pc_ and set(cand_rows.cand[r]) <= set(pc_[r][0]) and not (set(cand_rows.cand[r]) & pc_[r][1])]
ok10 = sorted(r for r in ok if cand_rows.ns[r] >= 10); ok5 = sorted(r for r in ok if cand_rows.ns[r] < 10)
need = N_LO - len(lo8); rf = random.Random(20261120 + 3)
f10 = sorted(rf.sample(ok10, min(need, len(ok10)))); need5 = need - len(f10); assert need5 <= len(ok5), (need5, len(ok5))
f5 = sorted(rf.sample(ok5, need5))
rn = random.Random(20261120 + 4)
def pick(r, k):
    x = cand_rows.loc[r]; src = pc_[r][0]; z = dict(zip(x.cand, x.zr)); hh = [d for d in x.cand if hard(d, src)]; ee = [d for d in x.cand if not hard(d, src)]
    rn.shuffle(hh); rn.shuffle(ee); p = (hh + ee)[:k]; assert len(p) == k == len(set(p))
    return str(x.query_id), p, [float(x.pz)] + [float(z[d]) for d in p]
P10 = dict(row_id=[], query_id=[], neg_doc_ids=[], teacher_scores=[])
for r in sorted(lo8 + hi_keep):
    i = l8r[r]
    for k in P10: P10[k].append(l8[k][i])
for r in f10:
    q, p, s = pick(r, 10); P10["row_id"].append(r); P10["query_id"].append(q); P10["neg_doc_ids"].append(p); P10["teacher_scores"].append(s)
P5 = dict(row_id=[], query_id=[], neg_doc_ids=[], teacher_scores=[])
for r in f5:
    q, p, s = pick(r, 5); P5["row_id"].append(r); P5["query_id"].append(q); P5["neg_doc_ids"].append(p); P5["teacher_scores"].append(s)
allp = P10["teacher_scores"] + P5["teacher_scores"]; nlo = sum(s[0] <= CUT for s in allp)
assert len(allp) == N_LO + N_HI and nlo == N_LO and len(set(P10["row_id"]) | set(P5["row_id"])) == N_LO + N_HI
assert all(max(s[1:]) < s[0] for s in allp)
stats["paper"] = dict(rows=len(allp), lo=nlo, hi=len(allp) - nlo, kept_from_newL8=len(lo8) + len(hi_keep), newL8_lo_kept=len(lo8), newL8_hi_kept=len(hi_keep),
                      newL8_hi_dropped=len(hi8) - len(hi_keep), fill_rule3_k10=len(f10), fill_rule3_k5=len(f5), available_lo_k10=len(ok10), available_lo_k5_only=len(ok5),
                      entry_10neg_rows=len(P10["row_id"]), entry_5neg_rows=len(P5["row_id"]))
print("paper", json.dumps(stats["paper"]), flush=True)
if not DRY:
    pq.write_table(pa.table(T), f"{S}/citations_mix5_n50000_L9mixT.parquet"); pq.write_table(pa.table(P), f"{S}/citations_mix5_n50000_L9mixP.parquet")
    pq.write_table(pa.table(P10), f"{S}/paper_n{len(P10['row_id'])}_L9mix.parquet"); pq.write_table(pa.table(P5), f"{S}/paper_n{len(P5['row_id'])}_L9mixk5.parquet")
    json.dump(stats, open(f"{S}/L9mix_stats.json", "w"), indent=1); print("written")
