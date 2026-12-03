"""Long-context check run 2 (plan §1.2a): long-context quote rebuilt so that passage-length negatives are mixed in with the
whole-paper negatives. Rows, positives and negative documents are exactly those of quote_lc_n20000_L5mix.parquet (the long-context entry of
ladder_L7mix); the only change is the FORM of M = 2 of each row's 5 negatives: they are shown as the passage (the snippet text of the regular
quote release, as quote_train reads it) instead of the whole paper, and their teacher score is zerank's score of (query, passage) from
zr_all/scores/quote (same query_id, same doc_id). A negative is only switched when that passage score exists (19,612 rows have it for all 5).
Passage-form documents get the doc_id '<doc_id>#passage', so a document can be a whole paper in one row and a passage in another.
Out: local release /weka/aps/specter3/ladder/lc_rel_t8192_negmix/filtered (query_records with the 20,000 rows only: positive + the 5 chosen
negatives; document_store.arrow = whole papers copied from lc_rel_t8192/filtered + the passage texts) and sel/quote_lc_n20000_negmix.parquet
(+ quote_lc_negmix_stats.json). Usage: build_lc_negmix.py [--dry]"""
import glob, json, math, os, random, sys
import pandas as pd, pyarrow as pa, pyarrow.parquet as pq, pyarrow.ipc as ipc
DRY = "--dry" in sys.argv; M = 2; W = "/weka/aps/specter3/ladder"; S = f"{W}/sel"
FREL = "/weka/aps/specterv3_development/scratch/newsets/lc_train"; SRC = f"{W}/lc_rel_t8192/filtered"; D = f"{W}/lc_rel_t8192_negmix/filtered"
OUT = f"{S}/quote_lc_n20000_negmix.parquet"; assert not os.path.exists(OUT) and not os.path.exists(D), "refusing to overwrite"
sel = pq.read_table(f"{S}/quote_lc_n20000_L5mix.parquet").to_pydict(); ids = set(sel["row_id"]); assert len(ids) == 20000
sc = pd.concat([pq.read_table(x, columns=["query_id", "cand", "label", "zr"]).to_pandas() for x in sorted(glob.glob("/weka/aps/specter3/zr_all/scores/quote/part_*.parquet"))])
sc = sc[sc.label.astype(int) == 0]; pz = {(str(q), c): float(z) for q, c, z in zip(sc.query_id, sc.cand, sc.zr) if math.isfinite(z)}; del sc
rec = {}
for f in sorted(glob.glob(f"{FREL}/train/*.parquet")):
    t = pq.read_table(f, columns=["row_id", "query_id", "query_text", "candidates"]).to_pydict()
    for rid, q, qt, c in zip(t["row_id"], t["query_id"], t["query_text"], t["candidates"]):
        if rid in ids:
            c = json.loads(c) if isinstance(c, str) else c
            rec[rid] = (q, qt, [x["doc_id"] for x in c if (x.get("label") or 0) > 0], {x["doc_id"] for x in c})
assert len(rec) == 20000
rng = random.Random(20261117 + 77); out = dict(row_id=[], query_id=[], neg_doc_ids=[], teacher_scores=[]); qr = dict(row_id=[], query_id=[], query_text=[], candidates=[])
whole, passage = set(), set(); nsw = {}; 
for rid, q, nd, ts in zip(sel["row_id"], sel["query_id"], sel["neg_doc_ids"], sel["teacher_scores"]):
    rq, qt, pos, allc = rec[rid]; assert str(rq) == str(q) and len(pos) == 1 and set(nd) <= allc and pos[0] not in nd and len(nd) == 5 and len(ts) == 6
    can = [j for j, d in enumerate(nd) if (str(q), d) in pz]; sw = set(rng.sample(can, min(M, len(can)))); nsw[len(sw)] = nsw.get(len(sw), 0) + 1
    negs = [d + "#passage" if j in sw else d for j, d in enumerate(nd)]
    scores = [float(ts[0])] + [pz[(str(q), d)] if j in sw else float(ts[j + 1]) for j, d in enumerate(nd)]
    whole.add(pos[0]); whole.update(d for j, d in enumerate(nd) if j not in sw); passage.update(nd[j] for j in sw)
    out["row_id"].append(rid); out["query_id"].append(str(q)); out["neg_doc_ids"].append(negs); out["teacher_scores"].append(scores)
    qr["row_id"].append(rid); qr["query_id"].append(rq); qr["query_text"].append(qt)
    qr["candidates"].append(json.dumps([{"doc_id": pos[0], "label": 1}] + [{"doc_id": d, "label": 0} for d in negs]))
st = pa.ipc.open_file(pa.memory_map(f"{SRC}/document_store.arrow", "r")).read_all().to_pydict(); wtxt = dict(zip(st["doc_id"], st["text"])); del st
assert whole <= set(wtxt), "whole-paper docs missing from lc_rel_t8192"
fs = ipc.open_file(pa.memory_map(f"{FREL}/document_store.arrow", "r")).read_all().select(["doc_id", "text"]).to_pydict()
ptxt = {d: t for d, t in zip(fs["doc_id"], fs["text"]) if d in passage}; del fs
assert set(ptxt) == passage and all(ptxt.values()), "passage text missing"
import statistics
lw = statistics.median(len(wtxt[d]) for d in whole); lp = statistics.median(len(t) for t in ptxt.values())
same = sum(ptxt[d] == wtxt.get(d) for d in passage)
stats = dict(rows=20000, switched_per_row=dict(sorted(nsw.items())), passage_negatives=sum(k * v for k, v in nsw.items()), share_of_negatives=round(sum(k * v for k, v in nsw.items()) / 100000, 4),
             whole_paper_docs=len(whole), passage_docs=len(passage), median_chars_whole=lw, median_chars_passage=lp, passage_docs_identical_to_whole=same, selection=OUT, store=D, dry=DRY)
print(json.dumps(stats))
assert all(len(set(n)) == 5 for n in out["neg_doc_ids"]) and all(len(s) == 6 and all(math.isfinite(z) for z in s) for s in out["teacher_scores"])
if not DRY:
    q = f"{D}/query_records/dataset_setting=quote/split=train"; os.makedirs(q)
    src_schema = pq.read_schema(sorted(glob.glob(f"{FREL}/train/*.parquet"))[0])
    pq.write_table(pa.table(qr).cast(pa.schema([src_schema.field(n) for n in ["row_id", "query_id", "query_text", "candidates"]])), f"{q}/part-00000.parquet")
    ks = sorted(whole) + sorted(d + "#passage" for d in passage); tx = [wtxt[d] for d in sorted(whole)] + [ptxt[d] for d in sorted(passage)]
    tb = pa.table(dict(doc_id=pa.array(ks, pa.large_string()), text=pa.array(tx, pa.large_string())))
    with pa.OSFile(f"{D}/document_store.arrow.part", "wb") as fh, ipc.new_file(fh, tb.schema) as w: w.write_table(tb)
    os.replace(f"{D}/document_store.arrow.part", f"{D}/document_store.arrow")
    pq.write_table(pa.table(out), OUT); json.dump(stats, open(f"{S}/quote_lc_negmix_stats.json", "w"), indent=1)
