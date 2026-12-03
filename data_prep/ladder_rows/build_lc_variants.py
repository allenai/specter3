"""Long-context quote selections + 8k stores for the L9-V siblings (user 2026-11-14: launch the post-L9 runs on the new L9 base).
Same population, pool, rules and seeds as build_lc_pools.py (code copied verbatim up to the pool); writes only NEW files.
  check  : rebuild the pool and reproduce quote_lc_n44999_L4/L5.parquet exactly (rows, negatives, teacher scores) before selecting.
  Qii    : the L4/L5 arm at N = 50,000 (build_lc_pools.py's L45 rule: (1-f)N shared + swap-ins from the pool, 5 scored one-per-paper negatives
           drawn with Random(20261112 + 45)) -> sel/quote_lc_n50000_L5qii.parquet (teacher scores) ; store lc_rel_t8192_qii/filtered
  Qdiv   : L9V2's long-context rows (quote_lc_n44999_L5) with every row whose row ID is also a passage row of quote_n52091_L4 replaced by a
           pool row whose row ID is not a passage row and that is not already selected (uniform, Random(20261114 + 3)); replacement negatives
           as pick_scored (Random(20261114 + 4)) -> sel/quote_lc_n44999_L5qdiv.parquet ; store lc_rel_t8192_qdiv/filtered
Stores: query_records symlinks to the filtered long_context release + document_store.arrow with the selection's documents only, whole-paper text
("\\n\\n".join(title, abstract, full_text), the passage alone when the paper is missing) cut after the 8,192nd harrier token (= recut_lc.py).
Usage: build_lc_variants.py [--dry]"""
import glob, json, os, random, sys, time
import pandas as pd, pyarrow as pa, pyarrow.parquet as pq, pyarrow.ipc as ipc
DRY = "--dry" in sys.argv; K = 5; CAP = 8192
FREL = "/root/specterv3_development/scratch/newsets/lc_train"
UREL = "/weka/aps/specter3/ladder/lc_src/unf"
SC = "/weka/aps/specter3/zr_all/scores/quote_lc_rows.parquet"; OUT = "/weka/aps/specter3/ladder/sel"; W = "/weka/aps/specter3/ladder"
t0 = time.time(); rng = random.Random(20261112)
log = lambda *a: print(f"[lcv {time.time() - t0:5.0f}s]", *a, flush=True)


def load(rel, qr_glob):
    ds = ipc.open_file(pa.memory_map(f"{rel}/document_store.arrow", "r")).read_all().select(["doc_id", "corpus_id"]).to_pydict()
    cid = {d: (c or d) for d, c in zip(ds["doc_id"], ds["corpus_id"])}
    rows = {}
    for f in sorted(glob.glob(qr_glob)):
        t = pq.read_table(f, columns=["row_id", "query_id", "query_text", "candidates"]).to_pydict()
        for rid, q, qt, c in zip(t["row_id"], t["query_id"], t["query_text"], t["candidates"]):
            c = json.loads(c) if isinstance(c, str) else c
            p = [x["doc_id"] for x in c if (x.get("label") or 0) > 0][0]; pp = cid.get(p, p); seen = {pp}; negs = []
            for x in c:
                if (x.get("label") or 0) > 0: continue
                k = cid.get(x["doc_id"], x["doc_id"])
                if k not in seen: seen.add(k); negs.append(x["doc_id"])
            rows[rid] = dict(q=str(q), qt=qt, pos=p, grp=f"{q}\x00{pp}", negs=negs, allc={x["doc_id"] for x in c})
    return rows, cid


F, fcid = load(FREL, f"{FREL}/train/*.parquet"); log(f"filtered rows {len(F):,}")
U, ucid = load(UREL, f"{UREL}/query_records/dataset_setting=quote/split=train/*.parquet"); log(f"unfiltered rows {len(U):,}")
s = pd.read_parquet(SC, columns=["row_id", "cand", "label", "zr"])
pz = s[s.label == 1].drop_duplicates("row_id").set_index("row_id").zr.to_dict()
S = {}
for rid, g in s[s.label == 0].groupby("row_id", sort=False):
    if rid not in pz: continue
    seen = {fcid.get(F[rid]["pos"], F[rid]["pos"])}; cand, zr = [], []
    for d, z in zip(g.cand, g.zr):
        k = fcid.get(d, d)
        if k not in seen: seen.add(k); cand.append(d); zr.append(float(z))
    S[rid] = dict(pz=float(pz[rid]), cand=cand, zr=zr)
grp_scored = {}
for r in S: grp_scored.setdefault(F[r]["grp"], []).append(r)
dup = [r for v in grp_scored.values() for r in sorted(v)[1:]]
for r in dup: del S[r]
grp_scored = {g: sorted(v)[:1] for g, v in grp_scored.items()}
groups = {}
for r, x in F.items(): groups.setdefault(x["grp"], []).append(r)
rep = {g: (grp_scored[g][0] if g in grp_scored else rng.choice(sorted(v))) for g, v in sorted(groups.items())}
nf = {g: len(F[r]["negs"]) for g, r in rep.items()}
g5 = sum(v >= 5 for v in nf.values()); g59 = sum(5 <= v < 10 for v in nf.values()); s59 = g59 / g5
usable = lambda r: len(F[r]["negs"]) >= 5 and len(S[r]["cand"]) >= 5
e59 = sorted(r for r in S if usable(r) and len(F[r]["negs"]) < 10); e10 = sorted(r for r in S if usable(r) and len(F[r]["negs"]) >= 10)
p10 = min(len(e10), round(len(e59) * (1 - s59) / s59)); pool10 = rng.sample(e10, p10); pool = e59 + pool10
STATE = rng.getstate()
fgood = {x["grp"] for x in F.values() if len(x["negs"]) >= 5}
ug = {}
for r, x in U.items():
    if len(x["negs"]) >= 5: ug.setdefault(x["grp"], []).append(r)
f = len(set(ug) - fgood) / len(ug)
log(f"pool {len(pool):,} = 5-9 {len(e59):,} + >=10 {p10:,} (s59 {s59:.4f}) | f {f:.4f}")


def pick_scored(rid, k, r):
    x = S[rid]; i = r.sample(range(len(x["cand"])), k); return [x["cand"][j] for j in i], [x["pz"]] + [x["zr"][j] for j in i]


def l45(N):
    r = random.Random(); r.setstate(STATE)
    shared = r.sample(pool, round((1 - f) * N)); nd = N - len(shared)
    rest = sorted(set(pool) - set(shared)); swap = r.sample(rest, nd)
    r45 = random.Random(20261112 + 45); ids = sorted(shared + swap)
    return ids, {i: pick_scored(i, K, r45) for i in ids}


# ---- check: reproduce the 44,999 L4/L5 files exactly
ids0, sel0 = l45(44999)
ref = pq.read_table(f"{OUT}/quote_lc_n44999_L5.parquet").to_pydict(); ref4 = pq.read_table(f"{OUT}/quote_lc_n44999_L4.parquet").to_pydict()
assert ref["row_id"] == ids0 and ref4["row_id"] == ids0, "pool / L45 rule does not reproduce quote_lc_n44999 rows"
assert all(list(a) == sel0[r][0] and list(b) == sel0[r][1] for r, a, b in zip(ref["row_id"], ref["neg_doc_ids"], ref["teacher_scores"])), "negatives / scores differ"
log("reproduces quote_lc_n44999_L4/L5 exactly")

# ---- Qii: N = 50,000
ids_qii, sel_qii = l45(50000)
# ---- Qdiv
passage = set(pq.read_table(f"{OUT}/quote_n52091_L4.parquet", columns=["row_id"]).column(0).to_pylist())
keep = [r for r in ids0 if r not in passage]; need = len(ids0) - len(keep)
cand = sorted(r for r in pool if r not in passage and r not in set(ids0))
new = random.Random(20261114 + 3).sample(cand, need); r4 = random.Random(20261114 + 4)
sel_qdiv = {r: sel0[r] for r in keep}; sel_qdiv.update({r: pick_scored(r, K, r4) for r in sorted(new)}); ids_qdiv = sorted(sel_qdiv)
grp_q = [F[r]["grp"] for r in ids_qdiv]
log(f"Qii {len(ids_qii):,} rows ({len(set(ids_qii) & set(ids0)):,} shared with the 44,999 set) | Qdiv: kept {len(keep):,}, replaced {need:,} "
    f"(candidates {len(cand):,}) -> {len(ids_qdiv):,}, passage-ID overlap {len(set(ids_qdiv) & passage)}, groups distinct {len(set(grp_q)) == len(grp_q)}")
assert not (set(ids_qdiv) & passage) and len(set(grp_q)) == len(grp_q) and len(ids_qdiv) == 44999 and len(ids_qii) == 50000


def verify(ids, sel):
    for r in ids:
        n, t = sel[r]; assert len(n) == K and len(t) == K + 1 and set(n) <= F[r]["allc"] and F[r]["pos"] not in n and len(set(n)) == K, r


verify(ids_qii, sel_qii); verify(ids_qdiv, sel_qdiv); log("negatives: 5 distinct, in the row's candidates, never the positive; teacher scores 1+5")


def paper_texts(rel, docs):
    ds = ipc.open_file(pa.memory_map(f"{rel}/document_store.arrow", "r")).read_all().select(["doc_id", "text", "corpus_id"]).to_pydict()
    doc = {d: (t, c) for d, t, c in zip(ds["doc_id"], ds["text"], ds["corpus_id"]) if d in docs}
    cids = sorted({c for _, c in doc.values() if c})
    pt = pq.read_table(f"{rel}/paper_store.parquet", columns=["corpus_id", "title", "abstract", "full_text"], filters=[("corpus_id", "in", cids)]).to_pydict()
    paper = {c: "\n\n".join(x for x in ((v or "").strip() for v in (t, a, ft)) if x) for c, t, a, ft in zip(pt["corpus_id"], pt["title"], pt["abstract"], pt["full_text"])}
    return {d: paper.get(c) if paper.get(c) is not None else t for d, (t, c) in doc.items()}


from transformers import AutoTokenizer
tok = AutoTokenizer.from_pretrained("microsoft/harrier-oss-v1-0.6b")


def build(name, ids, sel, out_sel):
    docs = {F[r]["pos"] for r in ids} | {d for r in ids for d in sel[r][0]}
    txt = paper_texts(FREL, docs); assert len(txt) == len(docs), (len(txt), len(docs))
    bad = [r for r in ids if not txt[F[r]["pos"]] or txt[F[r]["pos"]] == F[r]["qt"]]; assert not bad, f"{len(bad)} rows fail the loader rule"
    tab = dict(row_id=list(ids), query_id=[F[r]["q"] for r in ids], neg_doc_ids=[list(sel[r][0]) for r in ids], teacher_scores=[list(sel[r][1]) for r in ids])
    d = f"{W}/lc_rel_t{CAP}_{name}/filtered"; assert not os.path.exists(out_sel) and not os.path.exists(d), "refusing to overwrite"
    if DRY: log(f"{name}: dry, {len(ids):,} rows, {len(docs):,} docs"); return dict(rows=len(ids), docs=len(docs))
    pq.write_table(pa.table(tab), out_sel)
    q = f"{d}/query_records/dataset_setting=quote/split=train"; os.makedirs(q)
    for fp in sorted(glob.glob(f"{FREL}/train/*.parquet")): os.symlink(fp, f"{q}/{os.path.basename(fp)}")
    ks = sorted(txt); ncut = 0
    for i in range(0, len(ks), 256):
        b = ks[i:i + 256]; enc = tok([txt[k] for k in b], add_special_tokens=False, return_offsets_mapping=True)
        for k, off in zip(b, enc["offset_mapping"]):
            if len(off) > CAP: txt[k] = txt[k][:off[CAP - 1][1]]; ncut += 1
    tb = pa.table(dict(doc_id=pa.array(ks, pa.large_string()), text=pa.array([txt[k] for k in ks], pa.large_string())))
    with pa.OSFile(f"{d}/document_store.arrow.part", "wb") as fh, ipc.new_file(fh, tb.schema) as w: w.write_table(tb)
    os.replace(f"{d}/document_store.arrow.part", f"{d}/document_store.arrow")
    st = dict(rows=len(ids), docs=len(ks), cut_at_cap=ncut, selection=out_sel, store=d); log(f"{name}: {st}"); return st


st = dict(f=round(f, 6), pool=len(pool), pool59=len(e59), pool10=p10, s59=round(s59, 4),
          qii=build("qii", ids_qii, sel_qii, f"{OUT}/quote_lc_n50000_L5qii.parquet"),
          qdiv=dict(kept=len(keep), replaced=need, candidates=len(cand), **build("qdiv", ids_qdiv, sel_qdiv, f"{OUT}/quote_lc_n44999_L5qdiv.parquet")), dry=DRY)
print(json.dumps(st))
if not DRY: json.dump(st, open(f"{OUT}/quote_lc_variants_stats.json", "w"), indent=1)
