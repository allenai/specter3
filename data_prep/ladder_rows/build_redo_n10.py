"""Ladder redo (plan §1.2c): row selections for new L3-L7. Rows are chosen once, for the 10-negative steps, and new L3 trains
the same rows with 5 of each row's 10 negatives.
Teacher tasks of the old ladder (8): the existing <task>_n<N>_L9neg10.parquet (rows + 10 zerank-scored negatives + teacher scores, as trained in
  ladder_L9n10 / the neg10 probes) is kept as it is.
quote, belb, s2and (teacher off in the old L9, so loader-drawn there): built here as build_l9_neg10.py builds paper: usable zerank-scored rows with
  >= 10 scored negatives; every qualifying row of the task's L5 selection (the rows the old ladder's teacher run L5 trained) is kept, the rest is
  filled uniformly from the other qualifying scored rows, up to 100k; 10 of the row's scored negatives, hard tier first ('easy_neg' not in doc_id),
  shuffled within tier; teacher scores = [zr positive, zr of the 10].
Out, per task (N = row count), in /weka/aps/specter3/ladder/sel:
  <task>_n<N>_R10t.parquet  10 negatives + teacher_scores (new L6 / L7 teacher-on entries)   [8 tasks: a copy of L9neg10]
  <task>_n<N>_R10.parquet   the same rows and negatives, no teacher_scores (new L4 / L5; gated entries of new L7)
  <task>_n<N>_R5.parquet    the same rows, 5 of the 10 negatives drawn at random (seeded), no teacher_scores (new L3)
Usage: build_redo_n10.py [--dry]"""
import glob, json, math, random, sys
import pandas as pd, pyarrow as pa, pyarrow.parquet as pq, pyarrow.compute as pc
DRY = "--dry" in sys.argv; K = 10; TARGET = 100000
Z = "/weka/aps/specter3/zr_all"; S = "/weka/aps/specter3/ladder/sel"; J = "/weka/aps/specter3/job_cache/ai2-s2-analytics/danyh/"
OLD = {"abstractive_descriptions": 100000, "citations_mix5": 100000, "search": 100000, "qasper_evidence_reranking": 2136,
       "patent_citations": 100000, "patentmatch": 79844, "paper": 100000, "statement": 100000}
NEW = {"quote": J + "data_share/specter_task_datasets/internal/quote/v6",
       "belb_entity_linking": J + "data_share/external_formatted_task_datasets/belb_entity_linking/v8",
       "s2and_author_disambiguation": J + "data_share/specter_task_datasets/internal/s2and_author_disambiguation/v2"}
stats = {}
def build(T, rel, seed):
    sc = pd.concat([pq.read_table(f, columns=["row_id", "query_id", "cand", "label", "zr"]).to_pandas() for f in sorted(glob.glob(f"{Z}/scores/{T}/part_*.parquet"))])
    sc["label"] = sc["label"].astype(int)
    pos = sc[sc.label == 1].drop_duplicates("row_id").set_index("row_id"); neg = sc[sc.label == 0].drop_duplicates(["row_id", "cand"])
    negs = neg.groupby("row_id").agg(cand=("cand", list), zr=("zr", list)); del sc, neg
    rows = pos[["query_id", "zr"]].rename(columns={"zr": "pz"}).join(negs, how="inner"); rows["ns"] = rows.cand.str.len(); scored = len(rows)
    pp = pa.concat_tables([pq.read_table(f, columns=["row_id", "label", "qtext", "dtext"]).filter(pc.equal(pc.field("label"), 1))
                           for f in sorted(glob.glob(f"{Z}/pairs/{T}/part_*.parquet"))]).to_pydict()
    unusable = {r for r, q, d in zip(pp["row_id"], pp["qtext"], pp["dtext"]) if not d or d == q}; del pp
    rows = rows[~rows.index.isin(unusable) & (rows.ns >= K) & rows.pz.map(math.isfinite)]
    need = set(rows.index); cand = {}
    files = sorted(glob.glob(rel + "/query_records/**/split=train/*.parquet", recursive=True)); assert files, rel
    for f in files:
        tb = pq.read_table(f, columns=["row_id", "candidates"]); tb = tb.filter(pc.is_in(tb.column("row_id"), value_set=pa.array(list(need)))).to_pydict()
        for r, cs in zip(tb["row_id"], tb["candidates"]):
            cs = json.loads(cs) if isinstance(cs, str) else cs
            cand[r] = ({x["doc_id"] for x in cs if not ((x.get("label") or 0) > 0)}, {x["doc_id"] for x in cs if (x.get("label") or 0) > 0})
    missing = need - set(cand)
    ok = [r for r in rows.index if r in cand and set(rows.cand[r]) <= cand[r][0] and not (set(rows.cand[r]) & cand[r][1]) and all(math.isfinite(z) for z in rows.zr[r])]
    l5f = glob.glob(f"{S}/{T}_n100000_L5.parquet"); assert len(l5f) == 1
    l5 = set(pq.read_table(l5f[0], columns=["row_id"]).column(0).to_pylist())
    avail = sorted(ok); N = min(TARGET, len(avail)); rng = random.Random(seed)
    keep = sorted(set(avail) & l5); rest = sorted(set(avail) - l5)
    ids = sorted(keep + rng.sample(rest, N - len(keep))) if len(keep) < N else sorted(rng.sample(keep, N))
    rn = random.Random(seed + 1000); out = dict(row_id=[], query_id=[], neg_doc_ids=[], teacher_scores=[]); nh = 0
    for r in ids:
        x = rows.loc[r]; h = [j for j, d in enumerate(x.cand) if "easy_neg" not in d]; e = [j for j, d in enumerate(x.cand) if "easy_neg" in d]
        rn.shuffle(h); rn.shuffle(e); pick = (h + e)[:K]; nh += sum(1 for j in pick if "easy_neg" not in x.cand[j])
        out["row_id"].append(r); out["query_id"].append(str(x.query_id)); out["neg_doc_ids"].append([x.cand[j] for j in pick])
        out["teacher_scores"].append([float(x.pz)] + [float(x.zr[j]) for j in pick])
    stats[T] = dict(rows=N, scored_rows=scored, qualifying=len(avail), rows_dropped_not_in_release_or_bad=len(rows) - len(avail), missing_from_release=len(missing),
                    L5_rows=len(l5), kept_from_L5=len(set(ids) & l5), filled=N - len(set(ids) & l5), anchors=len(set(out["query_id"])), hard_share=round(nh / (K * N), 4), seed=seed)
    print(T, json.dumps(stats[T]), flush=True)
    return out
for i, (T, n) in enumerate(sorted(OLD.items())):
    t = pq.read_table(f"{S}/{T}_n{n}_L9neg10.parquet").to_pydict(); assert len(t["row_id"]) == n
    stats[T] = dict(rows=n, source=f"{T}_n{n}_L9neg10.parquet")
    OLD[T] = t
ALL = dict(OLD)
for i, (T, rel) in enumerate(sorted(NEW.items())): ALL[T] = build(T, rel, 20261117 + i)
for i, T in enumerate(sorted(ALL)):
    t = ALL[T]; n = len(t["row_id"]); r = random.Random(20261117 + 500 + i)
    assert n == len(set(t["row_id"])) and all(len(v) == K == len(set(v)) for v in t["neg_doc_ids"])
    assert all(len(s) == K + 1 and all(math.isfinite(z) for z in s) for s in t["teacher_scores"])
    n5 = [[nd[j] for j in sorted(r.sample(range(K), 5))] for nd in t["neg_doc_ids"]]
    assert all(len(set(a)) == 5 and set(a) <= set(b) for a, b in zip(n5, t["neg_doc_ids"]))
    base = dict(row_id=t["row_id"], query_id=t["query_id"])
    stats[T]["files"] = [f"{T}_n{n}_R10t.parquet", f"{T}_n{n}_R10.parquet", f"{T}_n{n}_R5.parquet"]
    if not DRY:
        pq.write_table(pa.table({**base, "neg_doc_ids": t["neg_doc_ids"], "teacher_scores": t["teacher_scores"]}), f"{S}/{T}_n{n}_R10t.parquet")
        pq.write_table(pa.table({**base, "neg_doc_ids": t["neg_doc_ids"]}), f"{S}/{T}_n{n}_R10.parquet")
        pq.write_table(pa.table({**base, "neg_doc_ids": n5}), f"{S}/{T}_n{n}_R5.parquet")
print(json.dumps({k: v["rows"] for k, v in stats.items()}), "total", sum(v["rows"] for v in stats.values()))
if not DRY: json.dump(stats, open(f"{S}/R10_stats.json", "w"), indent=1)
