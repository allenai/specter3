"""Headroom-harness payloads for collection v81 (user, 2026-11-07): written where devfull4.materialize.load reads them (devfull4 cache dir).
  s2and_author_disambiguation_v2 / dev and / test   internal_s2and_author_disambiguation v2 (retrieval format, scored like GSRM): the
      query is an author profile (up to 20 of the author's papers, newest first, joined with GSRM's profile separator), candidates = 1
      same-author paper + 20 papers by other authors of the same name block. eval_type "list" (as gsrm): embedders and zerank-2 score each
      profile paper and aggregate the top 3; the deciders read the whole profile. Prompt (none in the registry):
      "Given a scientific paper title and abstract by an author, find other papers written by the same author."
  quote_long_context / gpt_sol_6_1_labels_cached_test_500q_long_context   the test twin of build_sets.py's dev long-context set: each
      candidate = its whole paper (title, abstract, full text), the passage alone when the paper is not in the store.
Usage: build_sets_v81.py (needs the downloaded stores in scratch/newsets/s2and_v2 and lc500test)."""
import json, os, pickle, sys
import pyarrow as pa, pyarrow.ipc as ipc, pyarrow.parquet as pq
sys.path.insert(0, "/root/specter3-reranker-baseline")
sys.path.insert(0, "/root/specterv3_development/scratch/cached500q")
import c500  # noqa: F401
from devfull4 import materialize

D = "/root/specterv3_development/scratch/newsets"
S2AND_ROOT = "ai2-s2-analytics/danyh/data_share/specter_task_datasets/internal/s2and_author_disambiguation/v2"
LCT_ROOT = "ai2-s2-analytics/danyh/data_share/long_context_formatted_task_datasets/gpt_sol_6_1_labels_cached_test_500q/internal_quote/v1/r1"
S2AND_PROMPT = "Given a scientific paper title and abstract by an author, find other papers written by the same author."


def write(task, variant, spec, texts, instances, stats):
    npos = [len(x["pos"]) for x in instances]; nneg = [len(x["neg"]) for x in instances]
    stats.update(n_instances=len(instances), unique_texts=len(texts), unique_queries=len({x["q"] for x in instances}),
                 unique_qids=len({x["qid"] for x in instances}), pos_per_instance=round(sum(npos) / len(npos), 2),
                 neg_per_instance=round(sum(nneg) / len(nneg), 2), candidate_scorings=sum(npos) + sum(nneg))
    out = materialize.cache_path(task, variant)
    with open(out + ".tmp", "wb") as f:
        pickle.dump({"spec": spec, "stats": stats, "texts": texts, "instances": instances}, f, protocol=4)
    os.replace(out + ".tmp", out); print(task, variant, json.dumps(stats), "->", out, flush=True)


def interner():
    texts, idx = [], {}
    def tid(t):
        i = idx.get(t)
        if i is None:
            i = idx[t] = len(texts); texts.append(t)
        return i
    return texts, tid


cands = lambda r: json.loads(r["candidates"]) if isinstance(r["candidates"], str) else r["candidates"]

# ---- s2and v2, dev + test
ds = ipc.open_file(pa.memory_map(f"{D}/s2and_v2/document_store.arrow", "r")).read_all().select(["doc_id", "text"])
for split in ("dev", "test"):
    qr = pq.read_table(f"{D}/s2and_v2/{split}.parquet").to_pylist()
    need = {r["doc_id"] for r in qr} | {c["doc_id"] for r in qr for c in cands(r)}
    store = {d: t for d, t in zip(ds.column("doc_id").to_pylist(), ds.column("text").to_pylist()) if d in need}
    texts, tid = interner(); inst = []; miss = 0
    for r in qr:
        c = cands(r); pos = [x["doc_id"] for x in c if x["label"] > 0]; neg = [x["doc_id"] for x in c if x["label"] <= 0]
        if r["doc_id"] not in store or not pos or not neg or not all(x in store for x in pos + neg):
            miss += 1; continue
        inst.append({"q": tid(store[r["doc_id"]]), "pos": [tid(store[x]) for x in pos], "neg": [tid(store[x]) for x in neg], "qid": r["query_id"]})
    spec = dict(task="s2and_author_disambiguation_v2", variant=split, fmt="query_records", root=S2AND_ROOT, setting="author_disambiguation",
                split=split, eval_type="list", entity_marker_mode=None, prompt=S2AND_PROMPT, prompt_from=None, tag=None)
    write("s2and_author_disambiguation_v2", split, spec, texts, inst, dict(rows=len(qr), unresolved_skipped=miss))

# ---- quote long context, test, whole paper
dev_spec = materialize.load("quote_long_context", "gpt_sol_6_1_labels_cached_500q_long_context")["spec"]
qr = pq.read_table(f"{D}/lc500test/qr.parquet").to_pylist()
doc = {d["doc_id"]: d for d in ipc.open_file(pa.memory_map(f"{D}/lc500test/document_store.arrow", "r")).read_all()
       .select(["doc_id", "text", "corpus_id"]).to_pylist()}
papers = {p["corpus_id"]: p for p in pq.read_table(f"{D}/lc500test/paper_store.parquet", columns=["corpus_id", "title", "abstract", "full_text"]).to_pylist()}
nopaper = set()


def paper_text(d):
    p = papers.get(d["corpus_id"])
    if p is None:
        nopaper.add(d["doc_id"]); return d["text"]
    return "\n\n".join(x for x in ((p.get(k) or "").strip() for k in ("title", "abstract", "full_text")) if x)


texts, tid = interner(); inst = []; miss = 0
for r in qr:
    c = cands(r); pos = [x["doc_id"] for x in c if x["label"] > 0]; neg = [x["doc_id"] for x in c if x["label"] <= 0]
    if not pos or not neg or not all(x in doc for x in pos + neg):
        miss += 1; continue
    inst.append({"q": tid(r["query_text"]), "pos": [tid(paper_text(doc[x])) for x in pos], "neg": [tid(paper_text(doc[x])) for x in neg], "qid": r["query_id"]})
spec = {**dev_spec, "variant": "gpt_sol_6_1_labels_cached_test_500q_long_context", "root": LCT_ROOT, "split": "test"}
write("quote_long_context", "gpt_sol_6_1_labels_cached_test_500q_long_context", spec, texts, inst,
      dict(rows=len(qr), unresolved_skipped=miss, passage_only_no_paper=len(nopaper), doc_text="title + abstract + full text (whole paper); passage alone if no paper"))
