"""Ladder redo, new L7-r3 (plan §1.2c): rule-3 row selections at 10 negatives. Rule 3 = drop every negative zerank scores at or
above the row's positive. User decision: keep 10 negatives per row and let the row set differ from new L7's (rows with < 10 surviving negatives go).
Per task (all 11, the gated ones too):
  qualifying rows = usable zerank-scored rows (as build_redo_n10.py / build_l9_neg10.py) with >= 10 scored negatives strictly below the positive, all
    among the row's candidates in the training release the config reads.
  rows: every qualifying row of the task's R10 selection (new L4-L7's rows) is kept; the rest is filled uniformly (seeded) from the other qualifying
    scored rows, up to the R10 row count (fewer if not enough qualify).
  negatives: for a kept R10 row, its R10 negatives that pass rule 3, then the row's other passing scored negatives; for a filled row, its passing scored
    negatives; in both cases hard tier first, shuffled within tier (citations: source startswith synthetic_neg / hard_neg; else 'easy_neg' not in doc_id).
Out in /weka/aps/specter3/ladder/sel: <task>_n<N>_R10r3t.parquet (teacher_scores = [zr positive, zr of the 10]) and <task>_n<N>_R10r3.parquet (no scores,
for the gated entries); R10r3_stats.json.  Usage: build_redo_r3.py [--dry] [task ...]"""
import glob, json, math, random, sys
import pandas as pd, pyarrow as pa, pyarrow.parquet as pq, pyarrow.compute as pc
DRY = "--dry" in sys.argv; K = 10
Z = "/weka/aps/specter3/zr_all"; S = "/weka/aps/specter3/ladder/sel"; J = "/weka/aps/specter3/job_cache/ai2-s2-analytics/danyh/"
REL = {"abstractive_descriptions": J + "specter_v3_filter_queue/output/abstractive_descriptions/v5", "search": J + "specter_v3_filter_queue/output/search/v3",
       "qasper_evidence_reranking": J + "data_share/external_formatted_task_datasets/qasper_evidence_reranking/v3",
       "patent_citations": J + "specter_v3_filter_queue/output/citation_triplets_patents_mix5_no_threshold/v6",
       "patentmatch": J + "specter_v3_filter_queue/output/patentmatch/v2", "paper": J + "data_share/specter_task_datasets/internal/paper/v6",
       "statement": J + "data_share/specter_task_datasets/internal/statement/v5", "citations_mix5": "/weka/aps/specter3/derived/citation_triplets_mix5_no_threshold_v6_src",
       "quote": J + "data_share/specter_task_datasets/internal/quote/v6",
       "belb_entity_linking": J + "data_share/external_formatted_task_datasets/belb_entity_linking/v8",
       "s2and_author_disambiguation": J + "data_share/specter_task_datasets/internal/s2and_author_disambiguation/v2"}
TASKS = [a for a in sys.argv[1:] if not a.startswith("--")] or sorted(REL)
stats = json.load(open(f"{S}/R10r3_stats.json")) if glob.glob(f"{S}/R10r3_stats.json") else {}
for T in TASKS:
    seed = 20261118 + sorted(REL).index(T)
    f10 = glob.glob(f"{S}/{T}_n*_R10t.parquet"); assert len(f10) == 1, f10
    r10 = pq.read_table(f10[0], columns=["row_id", "neg_doc_ids"]).to_pydict(); r10 = dict(zip(r10["row_id"], r10["neg_doc_ids"])); N10 = len(r10)
    sc = pd.concat([pq.read_table(f, columns=["row_id", "query_id", "cand", "label", "zr"]).to_pandas() for f in sorted(glob.glob(f"{Z}/scores/{T}/part_*.parquet"))])
    sc["label"] = sc["label"].astype(int)
    pos = sc[sc.label == 1].drop_duplicates("row_id").set_index("row_id"); neg = sc[sc.label == 0].drop_duplicates(["row_id", "cand"])
    neg = neg.join(pos["zr"].rename("pz"), on="row_id", how="inner"); nall = neg.groupby("row_id").size()
    neg = neg[neg.zr.map(math.isfinite) & neg.pz.map(math.isfinite) & (neg.zr < neg.pz)]          # rule 3
    negs = neg.groupby("row_id").agg(cand=("cand", list), zr=("zr", list)); del sc, neg
    rows = pos[["query_id", "zr"]].rename(columns={"zr": "pz"}).join(negs, how="inner"); rows["ns"] = rows.cand.str.len(); scored = len(pos)
    pp = pa.concat_tables([pq.read_table(f, columns=["row_id", "label", "qtext", "dtext"]).filter(pc.equal(pc.field("label"), 1))
                           for f in sorted(glob.glob(f"{Z}/pairs/{T}/part_*.parquet"))]).to_pydict()
    unusable = {r for r, q, d in zip(pp["row_id"], pp["qtext"], pp["dtext"]) if not d or d == q}; del pp
    ge10 = int((nall.reindex(pos.index).fillna(0) >= K).sum())
    rows = rows[~rows.index.isin(unusable) & (rows.ns >= K)]
    need = set(rows.index); cand = {}
    files = [f for f in sorted(glob.glob(REL[T] + "/query_records/**/*.parquet", recursive=True)) if "split=train" in f]; assert files, REL[T]
    for f in files:
        tb = pq.read_table(f, columns=["row_id", "candidates"]); tb = tb.filter(pc.is_in(tb.column("row_id"), value_set=pa.array(list(need)))).to_pydict()
        for r, cs in zip(tb["row_id"], tb["candidates"]):
            cs = json.loads(cs) if isinstance(cs, str) else cs
            cand[r] = ({x["doc_id"]: x.get("source") for x in cs if not ((x.get("label") or 0) > 0)}, {x["doc_id"] for x in cs if (x.get("label") or 0) > 0})
    ok = [r for r in rows.index if r in cand and set(rows.cand[r]) <= set(cand[r][0]) and not (set(rows.cand[r]) & cand[r][1])]
    avail = sorted(ok); N = min(N10, len(avail)); rng = random.Random(seed)
    keep = sorted(set(avail) & set(r10)); rest = sorted(set(avail) - set(r10)); assert len(keep) <= N
    ids = sorted(keep + rng.sample(rest, N - len(keep)))
    def hard(d, src):
        s = src.get(d)
        return s.startswith(("synthetic_neg", "hard_neg")) if s else ("easy_neg" not in d)
    rn = random.Random(seed + 1000); out = dict(row_id=[], query_id=[], neg_doc_ids=[], teacher_scores=[]); nh = 0; same = 0; swapped = 0
    for r in ids:
        x = rows.loc[r]; src = cand[r][0]; z = dict(zip(x.cand, x.zr)); old = [d for d in r10.get(r, []) if d in z]
        oth = [d for d in x.cand if d not in set(old)]; h = [d for d in oth if hard(d, src)]; e = [d for d in oth if not hard(d, src)]
        rn.shuffle(h); rn.shuffle(e); pick = (old + h + e)[:K]
        if r in r10: same += len(old) == K; swapped += K - len(old)
        nh += sum(1 for d in pick if hard(d, src))
        out["row_id"].append(r); out["query_id"].append(str(x.query_id)); out["neg_doc_ids"].append(pick); out["teacher_scores"].append([float(x.pz)] + [float(z[d]) for d in pick])
    assert len(out["row_id"]) == len(set(out["row_id"])) == N and all(len(v) == K == len(set(v)) for v in out["neg_doc_ids"])
    assert all(len(s) == K + 1 and all(math.isfinite(v) for v in s) and max(s[1:]) < s[0] for s in out["teacher_scores"])
    stats[T] = dict(rows=N, R10_rows=N10, scored_rows=scored, scored_rows_ge10_negs=ge10, qualifying=len(avail), kept_from_R10=len(keep), R10_rows_dropped=N10 - len(keep),
                    kept_rows_unchanged=same, negatives_swapped_in_kept_rows=swapped, filled=N - len(keep), anchors=len(set(out["query_id"])),
                    hard_share=round(nh / (K * max(N, 1)), 4), seed=seed, files=[f"{T}_n{N}_R10r3t.parquet", f"{T}_n{N}_R10r3.parquet"])
    print(T, json.dumps(stats[T]), flush=True)
    if not DRY:
        base = dict(row_id=out["row_id"], query_id=out["query_id"], neg_doc_ids=out["neg_doc_ids"])
        pq.write_table(pa.table({**base, "teacher_scores": out["teacher_scores"]}), f"{S}/{T}_n{N}_R10r3t.parquet"); pq.write_table(pa.table(base), f"{S}/{T}_n{N}_R10r3.parquet")
print(json.dumps({k: v["rows"] for k, v in stats.items()}), "total", sum(v["rows"] for v in stats.values()))
if not DRY: json.dump(stats, open(f"{S}/R10r3_stats.json", "w"), indent=1)
