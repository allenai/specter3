"""Ladder row selections for the long-context quote entry (whole-paper candidates), the long-context twin of build_pools.py (same arms,
same rules, same seeds), plus the local releases the loader reads them from. User decisions 2026-11-11/12: quote sources are separate entries
(passage / long context / long query), long context gets its own row count N (share of usable rows, see make_ladder_config.py).

Long-context specifics:
  * One row per (query, positive paper) group: several passages of one paper are the same example in whole-paper form. The zerank-scored lc
    rows (Qi v2 + Qdiv + r5, zr_all/scores/quote_lc_rows.parquet) are one row per group.
  * Negatives are counted and drawn with ONE candidate per paper, never the positive's paper (whole papers would otherwise repeat the
    positive's or each other's text).
  * Pool: all scored groups with 5-9 such negatives + a uniform sample of the scored >= 10 groups sized so the pool keeps the release's
    5-9 / >= 10 mix (s59 over every group, its scored row or a random row per group as representative).
  * f (group level): groups with a >= 5-negative row in the unfiltered release (long_context postaug_prefilter v6/r1) but none in the
    filtered release, over the unfiltered >= 5 groups. L13 filter-dropped rows: one random >= 5 unfiltered row of such a group.
  * Arms as build_pools.py: L13 / L4 / L5 / L6 / B1k10 / B1k5, seeds Random(20261112 + same offsets).
Local releases (the loader reads a local root: query_records/dataset_setting=quote/split=train + document_store.arrow):
  /weka/aps/specter3/ladder/lc_rel/{filtered,unfiltered}/ : query_records = symlinks to the release files; document_store.arrow holds only the
  documents the selections use, text = the WHOLE PAPER exactly as zerank-2 scored it (prep_lc_pairs*.py: "\\n\\n".join(title, abstract,
  full_text) from the release's paper store, the passage alone when the paper is missing), cut after its MAXTOK-th token (harrier-oss-v1-0.6b
  tokenizer, no special tokens) since the recipe's max_seq_length (4096) truncates there anyway: lossless for training at <= MAXTOK tokens.
Usage: build_lc_pools.py <N> [--dry]   Out: /weka/aps/specter3/ladder/sel/quote_lc_n<N>_<arm>.parquet + _stats.json"""
import glob, json, os, random, sys, time
import pandas as pd, pyarrow as pa, pyarrow.parquet as pq, pyarrow.ipc as ipc
N_TARGET = int(sys.argv[1]); DRY = "--dry" in sys.argv; K = 5; MAXTOK = 4096; T = "quote_lc"
FREL = "/root/specterv3_development/scratch/newsets/lc_train"                 # long_context v6/r1 (filtered), train split + stores
UREL = "/weka/aps/specter3/ladder/lc_src/unf"                                  # long_context postaug_prefilter v6/r1 (unfiltered)
SC = "/weka/aps/specter3/zr_all/scores/quote_lc_rows.parquet"; OUT = "/weka/aps/specter3/ladder/sel"; REL = "/weka/aps/specter3/ladder/lc_rel"
t0 = time.time(); rng = random.Random(20261112); os.makedirs(OUT, exist_ok=True)
log = lambda *a: print(f"[lc {time.time() - t0:5.0f}s]", *a, flush=True)


def load(rel, qr_glob):
    ds = ipc.open_file(pa.memory_map(f"{rel}/document_store.arrow", "r")).read_all().select(["doc_id", "corpus_id"]).to_pydict()
    cid = {d: (c or d) for d, c in zip(ds["doc_id"], ds["corpus_id"])}      # paper key; a doc with no paper is its own key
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
            rows[rid] = dict(q=str(q), qt=qt, pos=p, grp=f"{q}\x00{pp}", negs=negs)
    return rows, cid


F, fcid = load(FREL, f"{FREL}/train/*.parquet"); log(f"filtered rows {len(F):,}")
U, ucid = load(UREL, f"{UREL}/query_records/dataset_setting=quote/split=train/*.parquet"); log(f"unfiltered rows {len(U):,}")

# ---- scored rows (one per group): positive zr + negatives in scored order, one per paper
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
dup = [r for v in grp_scored.values() for r in sorted(v)[1:]]   # 31 groups hold a Qi row and a Qdiv row (twin swap): keep the first row_id
for r in dup: del S[r]
grp_scored = {g: sorted(v)[:1] for g, v in grp_scored.items()}
log(f"scored rows {len(S):,} (groups {len(grp_scored):,}; {len(dup)} second rows of a group dropped)")

# ---- population mix over groups (representative row: the scored one, else a random one)
groups = {}
for r, x in F.items(): groups.setdefault(x["grp"], []).append(r)
rep = {g: (grp_scored[g][0] if g in grp_scored else rng.choice(sorted(v))) for g, v in sorted(groups.items())}
nf = {g: len(F[r]["negs"]) for g, r in rep.items()}
g5 = sum(v >= 5 for v in nf.values()); g59 = sum(5 <= v < 10 for v in nf.values()); s59 = g59 / g5
usable = lambda r: len(F[r]["negs"]) >= 5 and len(S[r]["cand"]) >= 5
e59 = sorted(r for r in S if usable(r) and len(F[r]["negs"]) < 10); e10 = sorted(r for r in S if usable(r) and len(F[r]["negs"]) >= 10)
p10 = min(len(e10), round(len(e59) * (1 - s59) / s59)); pool10 = rng.sample(e10, p10); pool = e59 + pool10
N = min(N_TARGET, len(pool))
log(f"groups {len(groups):,}, with >= 5 one-per-paper negatives {g5:,} (5-9 share {s59:.3f}) | scored usable 5-9 {len(e59):,}, >= 10 {len(e10):,}"
    f" | pool {len(pool):,} = {len(e59):,} + {p10:,} | target {N_TARGET:,} -> N {N:,}" + ("" if N == N_TARGET else "  (CAPPED: pool smaller than target)"))

# ---- f at group level
fgood = {x["grp"] for x in F.values() if len(x["negs"]) >= 5}
ug = {}
for r, x in U.items():
    if len(x["negs"]) >= 5: ug.setdefault(x["grp"], []).append(r)
Dg = sorted(set(ug) - fgood); f = len(Dg) / len(ug)
log(f"unfiltered groups with a >= 5 row {len(ug):,}; filtered usable groups {len(fgood):,} (in unfiltered: {len(fgood & set(ug)):,}); filter-dropped groups {len(Dg):,} -> f {f:.4f}")


def rule3(ids, k, r):
    out = {}
    for rid in ids:
        x = S[rid]; keep = [j for j, z in enumerate(x["zr"]) if z < x["pz"]]
        if len(keep) >= k:
            i = r.sample(keep, k); out[rid] = ([x["cand"][j] for j in i], [x["pz"]] + [x["zr"][j] for j in i])
    return out


def pick_scored(rid, k, r):
    x = S[rid]; i = r.sample(range(len(x["cand"])), k); return [x["cand"][j] for j in i], [x["pz"]] + [x["zr"][j] for j in i]


def write(arm, ids, negmap, qid, teacher=None):
    t = dict(row_id=list(ids), query_id=[qid[r] for r in ids], neg_doc_ids=[list(negmap[r]) for r in ids])
    if teacher is not None: t["teacher_scores"] = [list(teacher[r]) for r in ids]
    assert len(set(ids)) == len(ids) and all(len(v) == K or arm == "B1k10" for v in t["neg_doc_ids"])
    p = f"{OUT}/{T}_n{N_TARGET}_{arm}.parquet"
    if not DRY: pq.write_table(pa.table(t), p)
    return p


qid = {r: F[r]["q"] for r in F}; res = {}; sel = {}
shared = rng.sample(pool, round((1 - f) * N)); nd = N - len(shared)
rest = sorted(set(pool) - set(shared)); swap = rng.sample(rest, nd)
# L13 rows: shared rows (must exist in the unfiltered release with the same query) + one random >= 5 row per filter-dropped group, in a random group order
miss = [r for r in shared if r not in U]; assert not miss, f"{len(miss)} shared rows missing from the unfiltered release"
badq = sum(U[r]["q"] != F[r]["q"] for r in shared); assert badq == 0, f"{badq} shared rows change query_id"
rD = random.Random(20261112 + 7); Dperm = rD.sample(Dg, len(Dg)); drop = [rD.choice(sorted(ug[g])) for g in Dperm]
# ---- whole-paper texts (needed now for the loader rule: positive text present and != anchor)


def paper_texts(rel, cid, docs):
    ds = ipc.open_file(pa.memory_map(f"{rel}/document_store.arrow", "r")).read_all().select(["doc_id", "text", "corpus_id"]).to_pydict()
    doc = {d: (t, c) for d, t, c in zip(ds["doc_id"], ds["text"], ds["corpus_id"]) if d in docs}
    cids = sorted({c for _, c in doc.values() if c})
    pt = pq.read_table(f"{rel}/paper_store.parquet", columns=["corpus_id", "title", "abstract", "full_text"], filters=[("corpus_id", "in", cids)]).to_pydict()
    paper = {c: "\n\n".join(x for x in ((v or "").strip() for v in (t, a, ft)) if x) for c, t, a, ft in zip(pt["corpus_id"], pt["title"], pt["abstract"], pt["full_text"])}
    out, nop = {}, 0
    for d, (t, c) in doc.items():
        x = paper.get(c)
        if x is None: x = t; nop += 1
        out[d] = x
    return out, nop


ok_u_docs = {U[r]["pos"] for r in shared + drop}
UT, _ = paper_texts(UREL, ucid, ok_u_docs)
okU = lambda r: bool(UT.get(U[r]["pos"])) and UT[U[r]["pos"]] != U[r]["qt"]
bad = [r for r in shared if not okU(r)]; assert not bad, f"{len(bad)} shared rows unusable in the unfiltered release"
dropok = [r for r in drop if okU(r)][:nd]; assert len(dropok) == nd, (len(dropok), nd)
log(f"filter-dropped: {len(Dg):,} groups, {sum(not okU(r) for r in drop):,} unusable; took {nd:,}")
l13_ids = sorted(shared + dropok); r13 = random.Random(20261112 + 13)
l13_neg = {r: r13.sample(sorted(U[r]["negs"]), K) for r in l13_ids}
res["L13"] = write("L13", l13_ids, l13_neg, {r: U[r]["q"] for r in l13_ids}); sel["L13"] = (l13_ids, l13_neg)
r45 = random.Random(20261112 + 45); l45_ids = sorted(shared + swap); l45 = {r: pick_scored(r, K, r45) for r in l45_ids}
res["L4"] = write("L4", l45_ids, {r: v[0] for r, v in l45.items()}, qid)
res["L5"] = write("L5", l45_ids, {r: v[0] for r, v in l45.items()}, qid, {r: v[1] for r, v in l45.items()})
q6 = rule3(sorted(pool), K, random.Random(20261112 + 6)); n6 = min(N, len(q6)); l6_ids = sorted(random.Random(20261112 + 61).sample(sorted(q6), n6))
res["L6"] = write("L6", l6_ids, {r: q6[r][0] for r in l6_ids}, qid, {r: q6[r][1] for r in l6_ids})
s10 = sorted(r for r in S if len(S[r]["cand"]) >= 10)
qb = rule3(s10, 10, random.Random(20261112 + 10)); nb = min(N_TARGET, len(qb)); b_ids = sorted(random.Random(20261112 + 101).sample(sorted(qb), nb))
res["B1k10"] = write("B1k10", b_ids, {r: qb[r][0] for r in b_ids}, qid, {r: qb[r][1] for r in b_ids})
res["B1k5"] = write("B1k5", b_ids, {r: qb[r][0][:5] for r in b_ids}, qid, {r: qb[r][1][:6] for r in b_ids})
log(f"L13 {len(l13_ids):,} (shared {len(shared):,} + dropped {nd:,}) | L4/L5 {len(l45_ids):,} | L6 {n6:,} of {len(q6):,} qualified | B1 {nb:,} of {len(qb):,} qualified (of {len(s10):,} scored >= 10)")

# ---- local releases: query_records symlinks + whole-paper document stores (only the documents the selections use)
fdocs = {F[r]["pos"] for r in set(l45_ids) | set(l6_ids) | set(b_ids)} | {d for v in l45.values() for d in v[0]} | {d for r in l6_ids for d in q6[r][0]} | {d for r in b_ids for d in qb[r][0]}
udocs = {U[r]["pos"] for r in l13_ids} | {d for v in l13_neg.values() for d in v}
FT, fnop = paper_texts(FREL, fcid, fdocs); UT2, unop = paper_texts(UREL, ucid, udocs)
log(f"texts: filtered docs {len(FT):,} of {len(fdocs):,} (passage only {fnop:,}) | unfiltered docs {len(UT2):,} of {len(udocs):,} (passage only {unop:,})")
assert len(FT) == len(fdocs) and len(UT2) == len(udocs)
both = sorted(set(FT) & set(UT2)); same = sum(FT[d] == UT2[d] for d in both)
log(f"documents in both stores {len(both):,}, identical whole-paper text {same:,}")
bad = [r for r in set(l45_ids) | set(l6_ids) | set(b_ids) if not FT[F[r]["pos"]] or FT[F[r]["pos"]] == F[r]["qt"]]; assert not bad, f"{len(bad)} filtered rows fail the loader rule"
from transformers import AutoTokenizer
tok = AutoTokenizer.from_pretrained("microsoft/harrier-oss-v1-0.6b")


def cut(texts):
    ids = sorted(texts); out, ntok, ncut = {}, [], 0
    for i in range(0, len(ids), 256):
        b = ids[i:i + 256]; enc = tok([texts[d] for d in b], add_special_tokens=False, return_offsets_mapping=True)
        for d, off in zip(b, enc["offset_mapping"]):
            ntok.append(len(off))
            if len(off) > MAXTOK: out[d] = texts[d][:off[MAXTOK - 1][1]]; ncut += 1
            else: out[d] = texts[d]
    return out, ntok, ncut


def write_rel(name, texts, qr_files):
    d = f"{REL}/{name}"; q = f"{d}/query_records/dataset_setting=quote/split=train"; os.makedirs(q, exist_ok=True)
    for f in qr_files:
        dst = f"{q}/{os.path.basename(f)}"
        if not os.path.lexists(dst): os.symlink(f, dst)
    ct, ntok, ncut = cut(texts)
    tb = pa.table(dict(doc_id=pa.array(sorted(ct), pa.large_string()), text=pa.array([ct[k] for k in sorted(ct)], pa.large_string())))
    tmp = f"{d}/document_store.arrow.part"
    with pa.OSFile(tmp, "wb") as fh, ipc.new_file(fh, tb.schema) as w: w.write_table(tb)
    os.replace(tmp, f"{d}/document_store.arrow")
    s = pd.Series(ntok); st = dict(docs=len(ct), cut_at_maxtok=ncut, tokens_mean=round(float(s.mean())), tokens_median=int(s.median()),
                                   tokens_p90=int(s.quantile(.9)), mean_tokens_after_cut=round(float(s.clip(upper=MAXTOK).mean())))
    log(f"{name}: {st}"); return st


if not DRY:
    rel_stats = dict(filtered=write_rel("filtered", FT, sorted(glob.glob(f"{FREL}/train/*.parquet"))),
                     unfiltered=write_rel("unfiltered", UT2, sorted(glob.glob(f"{UREL}/query_records/dataset_setting=quote/split=train/*.parquet"))))
else: rel_stats = None
st = dict(task=T, target=N_TARGET, f=round(f, 4), groups=len(groups), groups5=g5, s59=round(s59, 4), scored=len(S), pool=len(pool), pool59=len(e59), pool10=p10,
          N=N, shared=len(shared), filter_dropped_in_L13=nd, swapped_in_L45=len(swap), L13=len(l13_ids), L45=len(l45_ids), L6_qualified=len(q6), L6=n6,
          L6_qualify_rate=round(len(q6) / len(pool), 3), B1_scored10=len(s10), B1_qualified=len(qb), B1=nb, B1_qualify_rate=round(len(qb) / max(1, len(s10)), 3),
          maxtok=MAXTOK, releases=rel_stats, release_root=REL, dry=DRY, files=res)
print(json.dumps(st), flush=True)
if not DRY: json.dump(st, open(f"{OUT}/{T}_n{N_TARGET}_stats.json", "w"), indent=1)
