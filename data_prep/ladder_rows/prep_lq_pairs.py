"""zerank-2 inputs for the long-queries (pf_required_criteria_appended v2) rows in the ladder pools, as prep_pairs.py does for the other tasks:
each sampled row's positive + up to MAXNEG=12 random negatives (Random(41)) as (row_id, query_id, cand, label, qtext, dtext) pairs.
qtext = the row's query_text (original query + required criteria); dtext = the document store text (passage for quote, title+abstract for paper).
Rows: quote = source 'pf' rows of the Qi pool + the Qdiv pool; paper = source 'pf' rows of the Pi pool. Only sampled rows are scored.
Usage: prep_lq_pairs.py <quote|paper> <release dir with query_records/ or dataset_setting=*/split=train/ + document_store.arrow> [--write]
Without --write: counts only. With --write: shards to /weka/aps/specter3/zr_all/pairs/lq_<setting>/lq_NNN.parquet (5,000 pairs each);
score with local_score.py (ZR_GLOB='lq_*', default 2048-token cap) or the Beaker helper."""
import glob, json, os, random, sys
import pyarrow as pa, pyarrow.parquet as pq, pyarrow.ipc as ipc
S, REL = sys.argv[1], sys.argv[2].rstrip("/"); WRITE = "--write" in sys.argv; MAXNEG, PER = 12, 5000
P = "/root/specterv3_development/scratch/ladder/pools"
pools = {"quote": [f"{P}/qi_v2.parquet", f"{P}/qdiv_v1.parquet"], "paper": [f"{P}/pi_v1.parquet"]}[S]
want = set()
for f in pools:
    t = pq.read_table(f).to_pydict(); want |= {r for s, r in zip(t["source"], t["row_id"]) if s == "pf"}
files = sorted(glob.glob(f"{REL}/**/split=train/*.parquet", recursive=True))
qr = pa.concat_tables([pq.read_table(f, columns=["row_id", "query_id", "query_text", "candidates"]) for f in files]).to_pydict()
rng = random.Random(41); rows, missing = [], set(want)
for rid, q, qt, c in zip(qr["row_id"], qr["query_id"], qr["query_text"], qr["candidates"]):
    if rid not in want: continue
    missing.discard(rid); c = json.loads(c) if isinstance(c, str) else c
    pos = [x["doc_id"] for x in c if (x.get("label") or 0) > 0]; neg = [x["doc_id"] for x in c if not ((x.get("label") or 0) > 0)]
    if not pos or not neg: continue
    rng.shuffle(neg); rows.append((rid, str(q), qt, pos[0], neg[:MAXNEG]))
assert not missing, f"{len(missing)} pool rows not in the release (pool built from a different release?)"
need = {d for r in rows for d in [r[3]] + r[4]}
ds = ipc.open_file(pa.memory_map(f"{REL}/document_store.arrow", "r")).read_all().select(["doc_id", "text"])
TX = {d: t for d, t in zip(ds.column("doc_id").to_pylist(), ds.column("text").to_pylist()) if d in need}
out = {k: [] for k in ("row_id", "query_id", "cand", "label", "qtext", "dtext")}; skipped = 0
for rid, q, qt, p, ns in rows:
    if p not in TX: skipped += 1; continue
    for cand, lab in [(p, 1)] + [(d, 0) for d in ns if d in TX]:
        for k, v in zip(out, (rid, q, cand, lab, qt, TX[cand])): out[k].append(v)
n = len(out["row_id"]); nsh = max(1, (n + PER - 1) // PER)
qc = sorted(len(x) for x in out["qtext"]); dc = sorted(len(x) for x in out["dtext"])
print(f"[lq_{S}] pool rows {len(want):,} | rows with pos+neg {len(rows):,} (skipped, no positive text {skipped}) | pairs {n:,} ({n / max(1, len(rows)):.1f}/row)"
      f" | median chars query {qc[n // 2]} doc {dc[n // 2]} | {nsh} shards" + ("" if WRITE else " (dry run)"))
if WRITE:
    O = f"/weka/aps/specter3/zr_all/pairs/lq_{S}"; os.makedirs(O, exist_ok=True)
    for s in range(nsh): pq.write_table(pa.table({k: v[s * PER:(s + 1) * PER] for k, v in out.items()}), f"{O}/lq_{s:03d}.parquet")
    json.dump(dict(setting=S, release=REL, pool_rows=len(want), rows=len(rows), skipped=skipped, pairs=n, shards=nsh, maxneg=MAXNEG), open(f"{O}/info.json", "w"))
    print("wrote", O)
