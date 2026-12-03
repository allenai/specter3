"""Headroom-harness payloads for the two dev sets added in collection v78 (user, 2026-11-05), written where devfull4.materialize.load
reads them, so every baseline scores them through the normal fill / eval path:
  s2and_author_disambiguation / dev   internal_s2and_author_disambiguation default release, dev split (45,983 triplet rows: anchor
      paper, a same-author paper, a different-author paper from the same name block; texts = title + abstract). No 500q variant.
      Metric of record: triplet accuracy = recall@1 (positive scored above the negative).
  quote_long_context / gpt_sol_6_1_labels_cached_500q_long_context   the 500q quote rows (GPT-6.1 labels) with each candidate
      replaced by its WHOLE PAPER: title, abstract and full text joined by blank lines (the store's full text leaves the abstract out
      for ~90% of papers, and a third of the positives are abstract passages), the same for every candidate whose paper is in the
      store (including the 206 whose passage span was not located in it); the passage alone when the paper is not in the store. Models read up to 32,768 tokens (user: "whole paper, no
      truncation").
Prompts: quote's own registry prompt; s2and has none in the registry, so "Given a scientific paper title and abstract, find other
papers written by the same author." Usage: build_sets.py (needs the downloaded stores in scratch/newsets)."""
import json, os, pickle, sys
import pyarrow as pa, pyarrow.ipc as ipc, pyarrow.parquet as pq
sys.path.insert(0, "/root/specter3-reranker-baseline")
sys.path.insert(0, "/root/specterv3_development/scratch/cached500q")
import c500  # noqa: F401
from devfull4 import materialize, specs

D = "/root/specterv3_development/scratch/newsets"
S2AND_ROOT = "ai2-s2-analytics/danyh/data_share/specter_task_datasets/internal/s2and_author_disambiguation/v1"
LC_ROOT = "ai2-s2-analytics/danyh/data_share/long_context_formatted_task_datasets/gpt_sol_6_1_labels_cached_500q/internal_quote/v1/r1"
S2AND_PROMPT = "Given a scientific paper title and abstract, find other papers written by the same author."


def write(task, variant, spec, texts, instances, stats):
    npos = [len(x["pos"]) for x in instances]; nneg = [len(x["neg"]) for x in instances]
    stats.update(n_instances=len(instances), unique_texts=len(texts), unique_queries=len({x["q"] for x in instances}),
                 unique_qids=len({x["qid"] for x in instances}), pos_per_instance=round(sum(npos) / len(npos), 2),
                 neg_per_instance=round(sum(nneg) / len(nneg), 2), candidate_scorings=sum(npos) + sum(nneg))
    out = materialize.cache_path(task, variant); os.makedirs(os.path.dirname(out), exist_ok=True)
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


# ---- s2and
qr = pq.read_table(f"{D}/s2and/dev.parquet").to_pylist()
need = {r["doc_id"] for r in qr} | {c["doc_id"] for r in qr for c in (json.loads(r["candidates"]) if isinstance(r["candidates"], str) else r["candidates"])}
ds = ipc.open_file(pa.memory_map(f"{D}/s2and/document_store.arrow", "r")).read_all().select(["doc_id", "text"])
store = {d: t for d, t in zip(ds.column("doc_id").to_pylist(), ds.column("text").to_pylist()) if d in need}
texts, tid = interner(); inst = []; miss = 0
for r in qr:
    c = json.loads(r["candidates"]) if isinstance(r["candidates"], str) else r["candidates"]
    pos = [x["doc_id"] for x in c if x["label"] > 0]; neg = [x["doc_id"] for x in c if x["label"] <= 0]
    if r["doc_id"] not in store or not all(x in store for x in pos + neg) or not pos or not neg:
        miss += 1; continue
    inst.append({"q": tid(store[r["doc_id"]]), "pos": [tid(store[x]) for x in pos], "neg": [tid(store[x]) for x in neg], "qid": r["query_id"]})
spec = dict(task="s2and_author_disambiguation", variant="dev", fmt="query_records", root=S2AND_ROOT, setting="author_disambiguation",
            split="dev", eval_type="per_query", entity_marker_mode=None, prompt=S2AND_PROMPT, prompt_from=None, tag=None)
write("s2and_author_disambiguation", "dev", spec, texts, inst, dict(rows=len(qr), unresolved_skipped=miss))

# ---- quote long context, whole paper
qspec = materialize.load("quote", c500.V)["spec"]                      # the quote 500q spec: prompt and tag subset
qr = pq.read_table(f"{D}/lc500/qr.parquet").to_pylist()
ds = ipc.open_file(pa.memory_map(f"{D}/lc500/document_store.arrow", "r")).read_all().select(["doc_id", "text", "corpus_id"]).to_pylist()
doc = {d["doc_id"]: d for d in ds}
papers = {p["corpus_id"]: p for p in pq.read_table(f"{D}/lc500/paper_store.parquet", columns=["corpus_id", "title", "abstract", "full_text"]).to_pylist()}
ds = {d["doc_id"]: d for d in ipc.open_file(pa.memory_map(f"{D}/lc500/document_store.arrow", "r")).read_all()
      .select(["doc_id", "text", "corpus_id", "span_field"]).to_pylist()}
fallback, appended = set(), set()


def paper_text(d):
    p = papers.get(d["corpus_id"])
    if p is None:
        fallback.add(d["doc_id"]); return d["text"]
    parts = [(p.get(k) or "").strip() for k in ("title", "abstract", "full_text")]
    if not ds[d["doc_id"]]["span_field"]:                         # passage not located in this paper's text: counted, document unchanged
        appended.add(d["doc_id"])                                   # (user: same whole-paper text as every other candidate)
    return "\n\n".join(x for x in parts if x)


texts, tid = interner(); inst = []; miss = 0
for r in qr:
    c = json.loads(r["candidates"]) if isinstance(r["candidates"], str) else r["candidates"]
    pos = [x["doc_id"] for x in c if x["label"] > 0]; neg = [x["doc_id"] for x in c if x["label"] <= 0]
    if not pos or not neg or not all(x in doc for x in pos + neg):
        miss += 1; continue
    inst.append({"q": tid(r["query_text"]), "pos": [tid(paper_text(doc[x])) for x in pos], "neg": [tid(paper_text(doc[x])) for x in neg],
                 "qid": r["query_id"]})
spec = {**qspec, "task": "quote_long_context", "variant": "gpt_sol_6_1_labels_cached_500q_long_context", "root": LC_ROOT}
write("quote_long_context", "gpt_sol_6_1_labels_cached_500q_long_context", spec, texts, inst,
      dict(rows=len(qr), unresolved_skipped=miss, passage_only_no_paper=len(fallback), unlocated_passage_whole_paper=len(appended),
           doc_text="title + abstract + full text (whole paper); passage alone if no paper"))
