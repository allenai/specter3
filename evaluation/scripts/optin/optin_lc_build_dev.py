"""(2026-12-01) DEV version of optin_lc_build.py (verbatim logic). Materialize the opt-in long-context quote DEV copy (collection v108/v112,
gpt_sol_6_1_labels_cached_500q_long_context_opt_in v4, downloaded to /weka/aps/specter3/optin/lc_optin_dev) in the SAME document format
as our long-context quote dev set (newsets/build_sets.py, same logic): each candidate passage replaced by its whole paper
(title + abstract + full text joined by blank lines, from the copy's paper_store), the passage alone when its paper is not in the store.
Writes the devfull4 payload to /weka/aps/specter3/optin/cache/quote_long_context__<variant>.pkl, which optin_dev.py then reads."""
import json, os, pickle, sys
import pyarrow as pa, pyarrow.ipc as ipc, pyarrow.parquet as pq
L = "/weka/aps/specter3/optin/lc_optin_dev"; OPT_CACHE = "/weka/aps/specter3/optin/cache"
V = "gpt_sol_6_1_labels_cached_500q_long_context"; VO = V + "_opt_in"
full = pickle.load(open(f"/weka/aps/specter3/devfull4/cache/quote_long_context__{V}.pkl", "rb"))
qr = pq.read_table(f"{L}/query_records/dataset_setting=quote/split=dev/part-00000.parquet").to_pylist()
doc = {d["doc_id"]: d for d in ipc.open_file(pa.memory_map(f"{L}/document_store.arrow", "r")).read_all().select(["doc_id", "text", "corpus_id"]).to_pylist()}
papers = {p["corpus_id"]: p for p in pq.read_table(f"{L}/paper_store.parquet", columns=["corpus_id", "title", "abstract", "full_text"]).to_pylist()}
nopaper = set()
cands = lambda r: json.loads(r["candidates"]) if isinstance(r["candidates"], str) else r["candidates"]


def paper_text(d):
    p = papers.get(d["corpus_id"])
    if p is None:
        nopaper.add(d["doc_id"]); return d["text"]
    return "\n\n".join(x for x in ((p.get(k) or "").strip() for k in ("title", "abstract", "full_text")) if x)


texts, idx = [], {}
def tid(t):
    i = idx.get(t)
    if i is None:
        i = idx[t] = len(texts); texts.append(t)
    return i


inst, miss = [], 0
for r in qr:
    c = cands(r); pos = [x["doc_id"] for x in c if x["label"] > 0]; neg = [x["doc_id"] for x in c if x["label"] <= 0]
    if not pos or not neg or not all(x in doc for x in pos + neg):
        miss += 1; continue
    inst.append({"q": tid(r["query_text"]), "pos": [tid(paper_text(doc[x])) for x in pos], "neg": [tid(paper_text(doc[x])) for x in neg], "qid": r["query_id"]})
spec = {**full["spec"], "variant": VO, "root": "ai2-s2-analytics/danyh/data_share/opt_in_filtered/" + VO + "/internal_quote/v4", "split": "dev"}
stats = dict(rows=len(qr), unresolved_skipped=miss, passage_only_no_paper=len(nopaper), n_instances=len(inst), unique_texts=len(texts),
             doc_text="title + abstract + full text (whole paper); passage alone if no paper")
os.makedirs(OPT_CACHE, exist_ok=True)
out = f"{OPT_CACHE}/quote_long_context__{VO}.pkl"
pickle.dump({"spec": spec, "stats": stats, "texts": texts, "instances": inst}, open(out + ".tmp", "wb"), protocol=4); os.replace(out + ".tmp", out)
print(json.dumps(stats), "->", out)
