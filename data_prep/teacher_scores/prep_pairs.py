"""zerank-2 scoring inputs for one multitask training task (KDd1 recipe extended to every task). Downloads the task's train query_records +
document store from S3 (once), samples 100k train rows (seeded; all rows if fewer) that have a positive and >= 1 negative, and for each row writes
its positive + up to MAXNEG random negatives as (row_id, query_id, cand, label, qtext, dtext) pairs, sharded, to /weka/aps/specter3/zr_all/pairs/<task>/.
Anchor text and entity markers are resolved exactly like the training loader (query_text, else the anchor doc; _apply_entity_marker_mode).
Rows with >= MINPRIO negatives are taken first (random order within each group), so a task only falls back to shorter rows if it has fewer
than NROWS full rows. Local (non-S3) dataset paths are read in place.
Usage: prep_pairs.py <dataset name in the neg10 recipe> [nrows=100000] [maxneg=12] [pairs_per_shard=40000] [minprio=10]"""
import json, os, random, subprocess, sys, time
import pyarrow as pa, pyarrow.parquet as pq, pyarrow.ipc as ipc
sys.path.insert(0, "/root/specterv3_development/components/specter3_training/src")
import yaml
from specter3.data_train import _apply_entity_marker_mode
NAME = sys.argv[1]; NROWS = int(sys.argv[2]) if len(sys.argv) > 2 else 100000; MAXNEG = int(sys.argv[3]) if len(sys.argv) > 3 else 12; PER = int(sys.argv[4]) if len(sys.argv) > 4 else 40000; MINPRIO = int(sys.argv[5]) if len(sys.argv) > 5 else 10
spec = [d for d in yaml.safe_load(open(os.environ.get("ZR_RECIPE", "/root/specterv3_development/components/specter3_training/configs/recipe_mt_all10_gist_synced_neg10.yaml")))["data"]["datasets"] if d["name"] == NAME][0]
T = NAME.replace("_train", ""); LOC = f"/root/specterv3_development/scratch/zr_all/data/{T}"; OUT = f"/weka/aps/specter3/zr_all/pairs/{T}"; os.makedirs(LOC, exist_ok=True); os.makedirs(OUT, exist_ok=True)
t0 = time.time(); src = spec["path"].rstrip("/")
if not src.startswith("s3://"): LOC = src   # e.g. citations: source-annotated v6 on weka, read in place
elif not os.path.exists(f"{LOC}/document_store.arrow"):
    subprocess.run(["aws", "s3", "cp", "--only-show-errors", f"{src}/document_store.arrow", f"{LOC}/document_store.arrow"], check=True)
    subprocess.run(["aws", "s3", "cp", "--only-show-errors", "--recursive", f"{src}/query_records/", f"{LOC}/query_records/", "--exclude", "*", "--include", "*split=train*"], check=True)
files = [os.path.join(r, f) for r, _, fs in os.walk(f"{LOC}/query_records") for f in fs if f.endswith(".parquet") and "split=train" in r]
qr = pa.concat_tables([pq.read_table(f) for f in files]).to_pydict(); n_all = len(qr["row_id"])
print(f"[{T}] {n_all:,} train rows from {len(files)} files ({time.time() - t0:.0f}s)", flush=True)
ROWS = set(pq.read_table(os.environ["ZR_ROWS"]).column("row_id").to_pylist()) if os.environ.get("ZR_ROWS") else None   # explicit rows (ladder 5-neg pools)
TAG = os.environ.get("ZR_TAG", "part")
rng = random.Random(41); idx = list(range(n_all)) if ROWS is None else [k for k in range(n_all) if qr["row_id"][k] in ROWS]; rng.shuffle(idx); full, short = [], []
if ROWS is not None: NROWS = len(idx); print(f"[{T}] explicit rows: {len(idx):,} of {len(ROWS):,} found", flush=True)
for k in idx:
    c = json.loads(qr["candidates"][k]) if isinstance(qr["candidates"][k], str) else qr["candidates"][k]
    pos = [x["doc_id"] for x in c if (x.get("label") or 0) > 0]; neg = [x["doc_id"] for x in c if not ((x.get("label") or 0) > 0)]
    if not pos or not neg: continue
    rng.shuffle(neg); (full if len(neg) >= MINPRIO else short).append((k, pos[0], neg[:MAXNEG]))
    if len(full) >= NROWS: break
rows = (full + short)[:NROWS]; n_full = min(len(full), NROWS)
print(f"[{T}] rows with >= {MINPRIO} negatives: {len(full):,}{'+' if len(full) >= NROWS else ''} | taken {n_full:,} full + {len(rows) - n_full:,} shorter", flush=True)
ds = ipc.open_file(pa.memory_map(f"{LOC}/document_store.arrow", "r")).read_all(); idc = "doc_id" if "doc_id" in ds.schema.names else "id"
need = {d for _, p, ns in rows for d in [p] + ns} | ({qr["doc_id"][k] for k, _, _ in rows if qr.get("doc_id") and qr["doc_id"][k]} if "doc_id" in qr else set())
ids = ds.column(idc).to_pylist(); txt = ds.column("text"); TX = {d: txt[i].as_py() for i, d in enumerate(ids) if d in need}
has_qt = "query_text" in qr; out = {k: [] for k in ("row_id", "query_id", "cand", "label", "qtext", "dtext")}; skipped = 0
for k, p, ns in rows:
    a = (qr["query_text"][k] or None) if has_qt else None
    if not a and "doc_id" in qr and qr["doc_id"][k]: a = TX.get(qr["doc_id"][k])
    if not a or p not in TX: skipped += 1; continue
    a = _apply_entity_marker_mode(a, spec.get("entity_marker_mode"))
    for cand, lab in [(p, 1)] + [(d, 0) for d in ns if d in TX]:
        for key, val in zip(out, (qr["row_id"][k], str(qr["query_id"][k]), cand, lab, a, TX[cand])): out[key].append(val)
n = len(out["row_id"]); nsh = max(1, (n + PER - 1) // PER)
for s in range(nsh):
    pq.write_table(pa.table({key: v[s * PER:(s + 1) * PER] for key, v in out.items()}), f"{OUT}/{TAG}_{s:03d}.parquet")
json.dump(dict(task=T, rows_sampled=len(rows), rows_full=n_full, minprio=MINPRIO, rows_skipped=skipped, pairs=n, shards=nsh, maxneg=MAXNEG, train_rows=n_all, seconds=round(time.time() - t0)), open(f"{OUT}/info.json" if TAG == "part" else f"{OUT}/info_{TAG}.json", "w"))
print(f"[{T}] rows {len(rows):,} (skipped {skipped}) | pairs {n:,} in {nsh} shards | {time.time() - t0:.0f}s", flush=True)
