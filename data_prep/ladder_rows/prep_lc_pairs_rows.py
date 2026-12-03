"""EXTRA shards for an explicit long-context row list (argv[2], parquet with row_id; tag argv[3]), appended after the existing lc_* shards with
their own map (map_lc_<tag>.parquet); 2026-11-11: the 5-negative ladder pools and the B1 10-negative arm (lc_rows_5neg.parquet).
Originally for Qdiv (prep_lc_pairs_qdiv.py); unique pairs already in the Qi shards are not written again (scores are looked up by key). Otherwise as prep_lc_pairs.py:
zerank-2 scoring inputs for the long-context quote rows of the Qi pool (scratch/ladder/pools/qi_v1.parquet, source == "lc").
Same row/negative choice as scratch/zr_all/prep_pairs.py (positive + up to MAXNEG=12 negatives, shuffled with Random(41)); the candidate
text is the WHOLE PAPER, built exactly like the long-context dev/test eval sets (newsets/build_sets_v81.py: "\n\n".join(title, abstract,
full_text), the passage alone when the paper is not in the store). Query = raw query_text (as zr_all). Writes shards of PER pairs to
/weka/aps/specter3/zr_all/pairs/quote_lc/lc_NNN.parquet (named lc_* so the default part_* scoring workers never pick them up)."""
import glob, json, os, random, sys, time
import pyarrow as pa, pyarrow.parquet as pq, pyarrow.ipc as ipc
D = "/root/specterv3_development/scratch/newsets/lc_train"; OUT = "/weka/aps/specter3/zr_all/pairs/quote_lc"; MAXNEG = 12; PER = int(sys.argv[1]) if len(sys.argv) > 1 else 2000
t0 = time.time(); os.makedirs(OUT, exist_ok=True)
TAG = sys.argv[3]
want = set(pq.read_table(sys.argv[2]).column("row_id").to_pylist())
have = {k for f in glob.glob(f"{OUT}/lc_*.parquet") for k in pq.read_table(f, columns=["key"]).column("key").to_pylist()}
START = len(glob.glob(f"{OUT}/lc_*.parquet"))
qr = pa.concat_tables([pq.read_table(f) for f in sorted(glob.glob(f"{D}/train/*.parquet"))]).to_pydict()
rows = []
for k, rid in enumerate(qr["row_id"]):
    if rid not in want: continue
    c = json.loads(qr["candidates"][k]) if isinstance(qr["candidates"][k], str) else qr["candidates"][k]
    pos = [x["doc_id"] for x in c if (x.get("label") or 0) > 0]; neg = [x["doc_id"] for x in c if not ((x.get("label") or 0) > 0)]
    rows.append((k, pos[0], neg))
rng = random.Random(41)
rows = [(k, p, (rng.shuffle(n) or n)[:MAXNEG]) for k, p, n in sorted(rows, key=lambda x: qr["row_id"][x[0]])]
need = {d for _, p, ns in rows for d in [p] + ns}
ds = ipc.open_file(pa.memory_map(f"{D}/document_store.arrow", "r")).read_all().select(["doc_id", "text", "corpus_id"]).to_pydict()
doc = {d: (t, c) for d, t, c in zip(ds["doc_id"], ds["text"], ds["corpus_id"]) if d in need}
cids = {c for _, c in doc.values() if c}
pt = pq.read_table(f"{D}/paper_store.parquet", columns=["corpus_id", "title", "abstract", "full_text"], filters=[("corpus_id", "in", list(cids))]).to_pydict()
paper = {c: "\n\n".join(x for x in ((v or "").strip() for v in (t, a, f)) if x) for c, t, a, f in zip(pt["corpus_id"], pt["title"], pt["abstract"], pt["full_text"])}
print(f"[lc] pool rows {len(want):,} found {len(rows):,} | docs {len(doc):,} | papers {len(paper):,} of {len(cids):,} ({time.time() - t0:.0f}s)", flush=True)
out = {k: [] for k in ("row_id", "query_id", "cand", "label", "qtext", "dtext")}; nopaper = 0; skipped = 0; samepaper = 0
for k, p, ns in rows:
    if p not in doc: skipped += 1; continue
    pc = doc[p][1]; samepaper += sum(1 for d in ns if d in doc and pc and doc[d][1] == pc)
    for cand, lab in [(p, 1)] + [(d, 0) for d in ns if d in doc and not (pc and doc[d][1] == pc)]:   # v2: same-paper negatives = the positive's text
        t, c = doc[cand]; txt = paper.get(c)
        if txt is None: txt = t; nopaper += 1
        for key, val in zip(out, (qr["row_id"][k], str(qr["query_id"][k]), cand, lab, qr["query_text"][k], txt)): out[key].append(val)
# Whole papers make many pairs identical (several passages of one paper -> one text; a query's rows share negatives): score each unique
# (query text, document text) once. Shards hold the unique pairs (first occurrence's ids); map_lc.parquet maps every (row_id, cand) to its key.
import hashlib
h = lambda q, d: hashlib.blake2b((q + "\x00" + d).encode(), digest_size=16).hexdigest()
keys = [h(q, d) for q, d in zip(out["qtext"], out["dtext"])]; first = {}
for i, k in enumerate(keys):
    if k not in have: first.setdefault(k, i)
uidx = sorted(first.values()); n = len(out["row_id"]); nu = len(uidx); nsh = (nu + PER - 1) // PER
pq.write_table(pa.table(dict(row_id=out["row_id"], query_id=out["query_id"], cand=out["cand"], label=out["label"], key=keys)), f"{OUT}/map_lc_{TAG}.parquet")
uniq = {key: [v[i] for i in uidx] for key, v in out.items()}; uniq["key"] = [keys[i] for i in uidx]
for s in range(nsh): pq.write_table(pa.table({key: v[s * PER:(s + 1) * PER] for key, v in uniq.items()}), f"{OUT}/lc_{START + s:03d}.parquet")
json.dump(dict(task="quote_lc", rows=len(rows), rows_skipped=skipped, pairs=n, unique_pairs=nu, shards=nsh, per_shard=PER, maxneg=MAXNEG, passage_only_no_paper=nopaper, same_paper_negatives_dropped=samepaper,
               doc_text="title + abstract + full text (whole paper); passage alone if no paper", pool=sys.argv[2], first_shard=START, seconds=round(time.time() - t0)),
          open(f"{OUT}/info_{TAG}.json", "w"))
print(f"[lc] pairs {n:,} -> unique {nu:,} in {nsh} shards (passage-only {nopaper:,}, same-paper negatives dropped {samepaper:,}, rows skipped {skipped}) | {time.time() - t0:.0f}s", flush=True)
