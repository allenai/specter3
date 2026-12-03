"""Long-context quote v6 (filtered): per row, negatives after dropping those from the positive's own paper, and the (query, positive paper) group.
Out: negcounts/quote_lc.parquet (row_id, query_id, group, n_f)."""
import glob, json, pyarrow as pa, pyarrow.parquet as pq, pyarrow.ipc as ipc
N = "/root/specterv3_development/scratch/newsets"
ds = ipc.open_file(pa.memory_map(f"{N}/lc_train/document_store.arrow", "r")).read_all().select(["doc_id", "corpus_id"]).to_pydict()
cid = dict(zip(ds["doc_id"], ds["corpus_id"])); out = {k: [] for k in ("row_id", "query_id", "group", "n_f")}
for f in sorted(glob.glob(f"{N}/lc_train/train/*.parquet")):
    t = pq.read_table(f, columns=["row_id", "query_id", "candidates"]).to_pydict()
    for rid, q, c in zip(t["row_id"], t["query_id"], t["candidates"]):
        c = json.loads(c) if isinstance(c, str) else c
        p = [x["doc_id"] for x in c if (x.get("label") or 0) > 0][0]; pp = cid.get(p) or p
        n = sum(1 for x in c if not ((x.get("label") or 0) > 0) and (cid.get(x["doc_id"]) or x["doc_id"]) != pp)
        out["row_id"].append(rid); out["query_id"].append(str(q)); out["group"].append(f"{q}\x00{pp}"); out["n_f"].append(n)
pq.write_table(pa.table(out), "negcounts/quote_lc.parquet")
import pandas as pd
d = pd.DataFrame(out); g = d.groupby("group").n_f.max()
print("rows", len(d), "| rows >=5", int((d.n_f >= 5).sum()), ">=10", int((d.n_f >= 10).sum()), "| groups", len(g), "groups with a >=5 row", int((g >= 5).sum()), "with a >=10 row", int((g >= 10).sum()))
