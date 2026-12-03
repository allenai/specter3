"""Ladder row selections (5-negative design, user decisions 2026-11-11) for one task, as row_selection_path files
(row_id, query_id, neg_doc_ids[K] [, teacher_scores[1+K]]). Out: /weka/aps/specter3/ladder/sel/<task>_n<N>_<arm>.parquet.

Scored pool: all scored filtered rows with 5-9 negatives + a uniform pool10-row sample of the scored rows with >= 10 (pool_sizes.json),
so the pool is a uniform draw over the filtered rows with >= 5 negatives. N = min(target, pool size).
  L13   (L1-L3): round((1-f) N) shared rows drawn uniformly from the pool + the rest drawn uniformly from the unfiltered rows the filter
        makes unusable (>= 5 unfiltered negatives, dropped or < 5 left). 5 negatives drawn at random from each row's UNFILTERED candidates.
        The task entry points at the unfiltered release.
  L4    shared rows + swap-ins drawn uniformly from the rest of the pool; 5 negatives drawn at random from the row's scored (filtered) ones.
  L5    L4's rows and negatives + teacher_scores [zr positive, zr negatives].
  L6    rule-3 (make_r3.py rule) over the whole pool: negatives with zr >= the positive's dropped, rows with >= 5 left qualify, 5 drawn at
        random; then N rows drawn uniformly if more qualify (stated in the output, never silently).
  B1k10 rule-3 K=10 over every scored row with >= 10 filtered negatives, N rows drawn uniformly.
  B1k5  the same rows as B1k10, with the first 5 of its 10 negatives (separates the negative count from the row set).
s2and has one release (no filter, labels from GPT): L13 = L4 (same rows, same scored negatives), as the plan says.
Zerank plays no part in choosing L13/L4/L5 rows. Seeds: Random(20261112).
Usage: build_pools.py <task> [N=100000] [--dry]"""
import glob, json, os, random, sys
import pandas as pd, pyarrow as pa, pyarrow.parquet as pq, pyarrow.compute as pc, pyarrow.ipc as ipc
from pyarrow import fs
T = sys.argv[1]; TARGET = int(sys.argv[2]) if len(sys.argv) > 2 and sys.argv[2].isdigit() else 100000; DRY = "--dry" in sys.argv
Z = "/weka/aps/specter3/zr_all"; L = "/root/specterv3_development/scratch/ladder"; OUT = "/weka/aps/specter3/ladder/sel"; K = 5
# unfiltered release paths (as count_negs.py)
U = {"quote": "internal_quote/v6/r1", "paper": "internal_paper/v6/r1", "statement": "internal_statement/v5/r1",
     "belb_entity_linking": "belb_entity_linking/v7/r1", "qasper_evidence_reranking": "qasper_evidence_reranking/v2/r1"}
UP = "ai2-s2-analytics/danyh/data_share/prefiltered_formatted_task_datasets/"
UQ = {"abstractive_descriptions": "abstractive_descriptions/v5/r1", "patentmatch": "patentmatch/v2/r1", "search": "search/v3/r1",
      "citations_mix5": "citation_triplets_mix5_no_threshold/v6/r1", "patent_citations": "citation_triplets_patents_mix5_no_threshold/v6/r1"}
UPQ = "ai2-s2-analytics/danyh/data_share/postaug_prefilter_formatted_task_datasets/"
# long queries (pf_required_criteria_appended v3, collection v92): unfiltered = v3_postaug (full S3 key, no prefix)
ULQ = {t: "ai2-s2-analytics/danyh/data_share/experimental_datasets/pf_useful_queries/pf_required_criteria_appended_v3_postaug/" + t[3:] for t in ("lq_quote", "lq_paper")}
rng = random.Random(20261112)
os.makedirs(OUT, exist_ok=True)

# ---- scores
sc = pd.concat([pq.read_table(f, columns=["row_id", "query_id", "cand", "label", "zr"]).to_pandas() for f in sorted(glob.glob(f"{Z}/scores/{T}/part_*.parquet"))])
sc["label"] = sc["label"].astype(int)
pos = sc[sc.label == 1].drop_duplicates("row_id").set_index("row_id"); neg = sc[sc.label == 0]
negs = neg.groupby("row_id").agg(cand=("cand", list), zr=("zr", list))
rows = pos[["query_id", "zr"]].rename(columns={"zr": "pz"}).join(negs, how="inner")
rows["ns"] = rows.cand.str.len()
S2AND = T == "s2and_author_disambiguation"
if S2AND:
    rows["n_f"] = rows.ns; f = 0.0; P10 = None
else:
    c = pd.read_parquet(f"{L}/negcounts/{T}.parquet").set_index("row_id"); rows = rows.join(c, how="inner")
    PS = json.load(open(f"{L}/pool_sizes.json"))[T]; f = PS["f"]; P10 = PS["pool10"]
    assert (rows.ns == rows.n_f.clip(upper=12)).all(), "scored negatives != min(n_f, 12)"
# loader rule (data_train.py build_rows): a row whose positive has no text or the same text as its anchor is dropped at load time. The pairs
# carry the anchor / positive texts exactly as the loader resolves them, so such rows leave the pool before sampling.
pp = pa.concat_tables([pq.read_table(f, columns=["row_id", "label", "qtext", "dtext"]).filter(pc.equal(pc.field("label"), 1))
                       for f in sorted(glob.glob(f"{Z}/pairs/{T}/part_*.parquet"))]).to_pydict()
unusable = {r for r, q, d in zip(pp["row_id"], pp["qtext"], pp["dtext"]) if not d or d == q}
print(f"[{T}] scored rows the loader would drop (positive text missing or == anchor): {len(unusable & set(rows.index)):,}", flush=True)
rows = rows[~rows.index.isin(unusable)]
s59 = sorted(rows.index[(rows.n_f >= 5) & (rows.n_f < 10)]); s10 = sorted(rows.index[rows.n_f >= 10])
pool10 = s10 if P10 is None or P10 >= len(s10) else rng.sample(s10, P10)
pool = s59 + pool10; N = min(TARGET, len(pool))
print(f"[{T}] scored rows {len(rows):,} (>=10: {len(s10):,}, 5-9: {len(s59):,}) | pool {len(pool):,} = 5-9 {len(s59):,} + >=10 {len(pool10):,}"
      f" | target {TARGET:,} -> N {N:,}" + ("" if N == TARGET else "  (CAPPED: pool smaller than target)"), flush=True)


def pick_scored(rid, k, r):
    x = rows.loc[rid]; i = r.sample(range(len(x.cand)), k)
    return [x.cand[j] for j in i], [float(x.pz)] + [float(x.zr[j]) for j in i]


def rule3(ids, k, r):
    out = {}
    for rid in ids:
        x = rows.loc[rid]; keep = [j for j, z in enumerate(x.zr) if z < x.pz]
        if len(keep) >= k:
            i = r.sample(keep, k); out[rid] = ([x.cand[j] for j in i], [float(x.pz)] + [float(x.zr[j]) for j in i])
    return out


def write(arm, ids, negmap, qid, teacher=None):
    t = dict(row_id=list(ids), query_id=[str(qid[r]) for r in ids], neg_doc_ids=[list(negmap[r]) for r in ids])
    if teacher is not None: t["teacher_scores"] = [list(teacher[r]) for r in ids]
    assert len(set(ids)) == len(ids) and all(len(v) == K or arm == "B1k10" for v in t["neg_doc_ids"])
    p = f"{OUT}/{T}_n{TARGET}_{arm}.parquet"
    if not DRY: pq.write_table(pa.table(t), p)
    return p


qid = rows.query_id.to_dict(); res = {}
# ---- L1-L3 / L4 / L5
shared = rng.sample(pool, round((1 - f) * N)); nd = N - len(shared)
rest = sorted(set(pool) - set(shared)); swap = rng.sample(rest, nd)
if S2AND:
    l13_ids, l13_neg = shared, None
else:
    D = sorted(c.index[(c.n_u >= 5) & (c.n_f < 5)]); assert len(D) >= nd, (len(D), nd)
    Dperm = rng.sample(D, len(D)); need = set(shared) | set(Dperm)
    rel = ULQ[T] if T in ULQ else (UP + U[T] if T in U else UPQ + UQ[T]); s3 = fs.S3FileSystem(region="us-west-2"); root = rel + "/query_records"
    files = sorted(x.path for x in s3.get_file_info(fs.FileSelector(root, recursive=True)) if x.path.endswith(".parquet") and "split=train" in x.path)
    uneg, uq, upos, uanc = {}, {}, {}, {}
    for fp in files:
        sch = pq.read_schema(fp, filesystem=s3).names; cols = ["row_id", "query_id", "candidates"] + [k for k in ("query_text", "doc_id") if k in sch]
        tb = pq.read_table(fp, columns=cols, filesystem=s3)
        tb = tb.filter(pc.is_in(tb.column("row_id"), value_set=pa.array(list(need)))).to_pydict()
        for i, rid in enumerate(tb["row_id"]):
            cs = tb["candidates"][i]; cs = json.loads(cs) if isinstance(cs, str) else cs
            uneg[rid] = [x["doc_id"] for x in cs if not ((x.get("label") or 0) > 0)]; uq[rid] = tb["query_id"][i]
            upos[rid] = next((x["doc_id"] for x in cs if (x.get("label") or 0) > 0), None)
            uanc[rid] = (tb.get("query_text") or [None] * len(tb["row_id"]))[i] or ("@doc:" + str((tb.get("doc_id") or [None] * len(tb["row_id"]))[i]))
    # same loader rule on the unfiltered release (its document store, the loader's cache copy if present)
    cache = f"/tmp/specter3_job_cache/{rel}/document_store.arrow"
    if not os.path.exists(cache):
        os.makedirs(os.path.dirname(cache), exist_ok=True); __import__("subprocess").run(["aws", "s3", "cp", "--only-show-errors", f"s3://{rel}/document_store.arrow", cache + ".part"], check=True); os.replace(cache + ".part", cache)
    ids = {upos[r] for r in upos if upos[r]} | {uanc[r][5:] for r in uanc if uanc[r].startswith("@doc:")}
    dst = ipc.open_file(pa.memory_map(cache, "r")).read_all().select(["doc_id", "text"])
    TX = {d: x for d, x in zip(dst.column("doc_id").to_pylist(), dst.column("text").to_pylist()) if d in ids}; del dst
    sys.path.insert(0, "/root/specterv3_development/components/specter3_training/src"); from specter3.data_io import _apply_entity_marker_mode
    EM = {"belb_entity_linking": "repeated_span"}.get(T)

    def ok(r):
        if r not in upos or not upos[r]: return False
        a = uanc[r]; a = TX.get(a[5:]) if a.startswith("@doc:") else a
        a = _apply_entity_marker_mode(a, EM) if a else a; p = TX.get(upos[r])
        return bool(p) and p != a
    bad_shared = [r for r in shared if not ok(r)]
    assert not bad_shared, f"{len(bad_shared)} shared rows unusable in the unfiltered release (e.g. {bad_shared[:3]})"
    drop = [r for r in Dperm if ok(r)][:nd]; assert len(drop) == nd, (len(drop), nd)
    print(f"[{T}] filter-dropped rows: {len(D):,} candidates, {sum(not ok(r) for r in Dperm):,} unusable for the loader; took {nd:,}", flush=True)
    l13_ids = shared + drop
    miss = set(l13_ids) - set(uneg); assert not miss, f"{len(miss)} rows missing from the unfiltered release"
    r13 = random.Random(20261112 + 13)
    l13_neg = {r: r13.sample(sorted(uneg[r]), K) for r in sorted(l13_ids)}
    l13_ids = sorted(l13_ids); l13_q = {r: uq[r] for r in l13_ids}
    # shared rows: the unfiltered release's query_id must match the filtered one
    bad = sum(str(uq[r]) != str(qid[r]) for r in shared); assert bad == 0, f"{bad} shared rows change query_id between releases"
r45 = random.Random(20261112 + 45); l45_ids = sorted(shared + swap); l45 = {r: pick_scored(r, K, r45) for r in l45_ids}
res["L4"] = write("L4", l45_ids, {r: v[0] for r, v in l45.items()}, qid)
res["L5"] = write("L5", l45_ids, {r: v[0] for r, v in l45.items()}, qid, {r: v[1] for r, v in l45.items()})
if S2AND: res["L13"] = res["L4"]
else: res["L13"] = write("L13", l13_ids, l13_neg, l13_q)
# ---- L6
q6 = rule3(sorted(pool), K, random.Random(20261112 + 6)); n6 = min(N, len(q6)); l6_ids = sorted(random.Random(20261112 + 61).sample(sorted(q6), n6))
res["L6"] = write("L6", l6_ids, {r: q6[r][0] for r in l6_ids}, qid, {r: q6[r][1] for r in l6_ids})
# ---- B1 (rows with >= 10 filtered negatives)
qb = rule3(s10, 10, random.Random(20261112 + 10)); nb = min(TARGET, len(qb)); b_ids = sorted(random.Random(20261112 + 101).sample(sorted(qb), nb))
res["B1k10"] = write("B1k10", b_ids, {r: qb[r][0] for r in b_ids}, qid, {r: qb[r][1] for r in b_ids})
res["B1k5"] = write("B1k5", b_ids, {r: qb[r][0][:5] for r in b_ids}, qid, {r: qb[r][1][:6] for r in b_ids})
st = dict(task=T, target=TARGET, f=f, scored=len(rows), pool=len(pool), pool59=len(s59), pool10=len(pool10), N=N, shared=len(shared), filter_dropped_in_L13=nd,
          swapped_in_L45=len(swap), L13=len(l13_ids), L45=len(l45_ids), L6_qualified=len(q6), L6=n6, L6_qualify_rate=round(len(q6) / len(pool), 3),
          B1_scored10=len(s10), B1_qualified=len(qb), B1=nb, B1_qualify_rate=round(len(qb) / max(1, len(s10)), 3), dry=DRY, files=res)
print(json.dumps(st), flush=True)
if not DRY: json.dump(st, open(f"{OUT}/{T}_n{TARGET}_stats.json", "w"), indent=1)
