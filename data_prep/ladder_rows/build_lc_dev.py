"""Whole-paper long-context quote 500q DEV set for the ladder's in-training eval (the loader reads document_store `text`, which in the
release is the passage). Source: scratch/newsets/lc500 (gpt_sol_6_1_labels_cached_500q_long_context, internal_quote v1/r1, dev, 7,234 rows),
candidate text = "\\n\\n".join(title, abstract, full_text) from its paper store, the passage alone when the paper is missing (as the
headroom set, newsets/build_sets.py), cut after the 4096th harrier-oss-v1-0.6b token (the recipe's max_seq_length truncates there).
Out: /weka/aps/specter3/ladder/lc_rel/dev500q/{query_records/dataset_setting=quote/split=dev/part-00000.parquet, document_store.arrow}."""
import os, shutil, pyarrow as pa, pyarrow.parquet as pq, pyarrow.ipc as ipc
S = "/root/specterv3_development/scratch/newsets/lc500"; D = "/weka/aps/specter3/ladder/lc_rel/dev500q"; MAXTOK = 4096
q = f"{D}/query_records/dataset_setting=quote/split=dev"; os.makedirs(q, exist_ok=True); shutil.copyfile(f"{S}/qr.parquet", f"{q}/part-00000.parquet")
ds = ipc.open_file(pa.memory_map(f"{S}/document_store.arrow", "r")).read_all().select(["doc_id", "text", "corpus_id"]).to_pydict()
pt = pq.read_table(f"{S}/paper_store.parquet", columns=["corpus_id", "title", "abstract", "full_text"]).to_pydict()
paper = {c: "\n\n".join(x for x in ((v or "").strip() for v in (t, a, f)) if x) for c, t, a, f in zip(pt["corpus_id"], pt["title"], pt["abstract"], pt["full_text"])}
txt = {d: (paper.get(c) if c in paper else t) for d, t, c in zip(ds["doc_id"], ds["text"], ds["corpus_id"])}
nop = sum(c not in paper for c in ds["corpus_id"])
from transformers import AutoTokenizer
tok = AutoTokenizer.from_pretrained("microsoft/harrier-oss-v1-0.6b"); ids = sorted(txt); ncut = 0
for i in range(0, len(ids), 256):
    b = ids[i:i + 256]; enc = tok([txt[d] for d in b], add_special_tokens=False, return_offsets_mapping=True)
    for d, off in zip(b, enc["offset_mapping"]):
        if len(off) > MAXTOK: txt[d] = txt[d][:off[MAXTOK - 1][1]]; ncut += 1
tb = pa.table(dict(doc_id=pa.array(ids, pa.large_string()), text=pa.array([txt[d] for d in ids], pa.large_string())))
with pa.OSFile(f"{D}/document_store.arrow.part", "wb") as fh, ipc.new_file(fh, tb.schema) as w: w.write_table(tb)
os.replace(f"{D}/document_store.arrow.part", f"{D}/document_store.arrow")
print(f"docs {len(ids):,} (passage only {nop:,}, cut at {MAXTOK} tokens {ncut:,}) -> {D}")
