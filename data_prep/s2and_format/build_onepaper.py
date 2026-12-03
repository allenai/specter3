"""s2and v2 'one paper' variant (user 2026-11-13: test whether the s2and anchor should be ONE random profile paper instead of the whole
profile as one text, before L9-V). Copies the v2 train split and rewrites every train anchor's text to one paper drawn at random
(seeded per anchor doc_id) from its profile (papers joined by REVIEWER_PAPER_SEP). Candidates, row ids and dev/test are unchanged.
Out: /weka/aps/specter3/derived/s2and_v2_onepaper/{query_records/dataset_setting=author_disambiguation/split=train, document_store.arrow}"""
import hashlib, json, os, shutil
import pyarrow as pa, pyarrow.ipc as ipc, pyarrow.parquet as pq
SRC = "/root/specterv3_development/scratch/newsets/s2and_v2"          # = s3 .../s2and_author_disambiguation/v2 (same 1,113,778,026-byte store)
OUT = "/weka/aps/specter3/derived/s2and_v2_onepaper"; SEP = "\n\n---\n\n"
QR = f"{OUT}/query_records/dataset_setting=author_disambiguation/split=train"; os.makedirs(QR, exist_ok=True)
tr = pq.read_table(f"{SRC}/train.parquet"); pq.write_table(tr, f"{QR}/part-00000.parquet")
anchors = set(tr.column("doc_id").to_pylist())
st = ipc.open_file(f"{SRC}/document_store.arrow").read_all()
ids = st.column("doc_id").to_pylist(); text = st.column("text").to_pylist()
n_prof, sizes, changed = 0, [], 0
for i, d in enumerate(ids):
    if d in anchors:
        parts = [p for p in (text[i] or "").split(SEP) if p.strip()]
        sizes.append(len(parts)); n_prof += 1
        if len(parts) > 1:
            k = int(hashlib.md5(f"20261113:{d}".encode()).hexdigest(), 16) % len(parts)
            text[i] = parts[k]; changed += 1
assert n_prof == len(anchors), (n_prof, len(anchors))
st = st.set_column(st.schema.get_field_index("text"), "text", pa.array(text, type=pa.string()))
with ipc.new_file(f"{OUT}/document_store.arrow", st.schema) as w: w.write_table(st)
json.dump({"derived_from": "s3://ai2-s2-analytics/danyh/data_share/specter_task_datasets/internal/s2and_author_disambiguation/v2",
           "rule": "train anchors -> one profile paper, md5('20261113:'+doc_id) % n_papers", "train_rows": tr.num_rows,
           "anchors": n_prof, "anchors_rewritten": changed, "single_paper_profiles": n_prof - changed,
           "mean_profile_papers": sum(sizes) / len(sizes)}, open(f"{OUT}/source_info.json", "w"), indent=1)
print(open(f"{OUT}/source_info.json").read())
