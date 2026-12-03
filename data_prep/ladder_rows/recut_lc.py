"""Long-context token-limit study (user, 2026-11-12: single-task long-context runs at 4096 / 8192 / 16384 / 32768 tokens). Re-cuts the
whole-paper texts at <cap> tokens for the documents of the L4 long-context selection (quote_lc_n44999_L4) and for the long-context 500q dev
set, as build_lc_pools.py / build_lc_dev.py do at 4096 (same text: "\\n\\n".join(title, abstract, full_text), the passage alone when the paper
is missing; cut after the cap-th harrier-oss-v1-0.6b token). 4096 = the existing /weka/aps/specter3/ladder/lc_rel stores.
Out: /weka/aps/specter3/ladder/lc_rel_t<cap>/{filtered (query_records symlinks + document_store.arrow), dev500q}.  Usage: recut_lc.py <cap>"""
import glob, os, shutil, sys, time
import pyarrow as pa, pyarrow.parquet as pq, pyarrow.ipc as ipc
CAP = int(sys.argv[1]); t0 = time.time()
FREL = "/root/specterv3_development/scratch/newsets/lc_train"; DEV = "/root/specterv3_development/scratch/newsets/lc500"
SEL = "/weka/aps/specter3/ladder/sel/quote_lc_n44999_L4.parquet"; OUT = f"/weka/aps/specter3/ladder/lc_rel_t{CAP}"
from transformers import AutoTokenizer
tok = AutoTokenizer.from_pretrained("microsoft/harrier-oss-v1-0.6b")


def texts(rel, docs, paper_path):
    ds = ipc.open_file(pa.memory_map(f"{rel}/document_store.arrow", "r")).read_all().select(["doc_id", "text", "corpus_id"]).to_pydict()
    doc = {d: (t, c) for d, t, c in zip(ds["doc_id"], ds["text"], ds["corpus_id"]) if docs is None or d in docs}
    cids = sorted({c for _, c in doc.values() if c})
    pt = pq.read_table(paper_path, columns=["corpus_id", "title", "abstract", "full_text"], filters=[("corpus_id", "in", cids)]).to_pydict()
    paper = {c: "\n\n".join(x for x in ((v or "").strip() for v in (t, a, f)) if x) for c, t, a, f in zip(pt["corpus_id"], pt["title"], pt["abstract"], pt["full_text"])}
    return {d: (paper[c] if c in paper else t) for d, (t, c) in doc.items()}


def cut_write(txt, d):
    ids = sorted(txt); ncut = 0
    for i in range(0, len(ids), 256):
        b = ids[i:i + 256]; enc = tok([txt[k] for k in b], add_special_tokens=False, return_offsets_mapping=True)
        for k, off in zip(b, enc["offset_mapping"]):
            if len(off) > CAP: txt[k] = txt[k][:off[CAP - 1][1]]; ncut += 1
    os.makedirs(d, exist_ok=True)
    tb = pa.table(dict(doc_id=pa.array(ids, pa.large_string()), text=pa.array([txt[k] for k in ids], pa.large_string())))
    with pa.OSFile(f"{d}/document_store.arrow.part", "wb") as fh, ipc.new_file(fh, tb.schema) as w: w.write_table(tb)
    os.replace(f"{d}/document_store.arrow.part", f"{d}/document_store.arrow")
    print(f"[t{CAP} {time.time() - t0:.0f}s] {d}: {len(ids):,} docs, {ncut:,} cut at {CAP}", flush=True)


s = pq.read_table(SEL).to_pydict()
qr = pa.concat_tables([pq.read_table(f, columns=["row_id", "candidates"]) for f in sorted(glob.glob(f"{FREL}/train/*.parquet"))]).to_pydict()
pos = {}
import json
want = set(s["row_id"])
for r, c in zip(qr["row_id"], qr["candidates"]):
    if r in want: c = json.loads(c) if isinstance(c, str) else c; pos[r] = [x["doc_id"] for x in c if (x.get("label") or 0) > 0][0]
docs = set(pos.values()) | {d for v in s["neg_doc_ids"] for d in v}
q = f"{OUT}/filtered/query_records/dataset_setting=quote/split=train"; os.makedirs(q, exist_ok=True)
for f in sorted(glob.glob(f"{FREL}/train/*.parquet")):
    if not os.path.lexists(f"{q}/{os.path.basename(f)}"): os.symlink(f, f"{q}/{os.path.basename(f)}")
cut_write(texts(FREL, docs, f"{FREL}/paper_store.parquet"), f"{OUT}/filtered")
dq = f"{OUT}/dev500q/query_records/dataset_setting=quote/split=dev"; os.makedirs(dq, exist_ok=True); shutil.copyfile(f"{DEV}/qr.parquet", f"{dq}/part-00000.parquet")
cut_write(texts(DEV, None, f"{DEV}/paper_store.parquet"), f"{OUT}/dev500q")
