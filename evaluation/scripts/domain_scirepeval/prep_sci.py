"""Build the SciRepEval PRX task tables (10 tasks) exactly as SciRepEval's evaluation code sees them.

Mirrors allenai/scirepeval (commit e04594e, evaluation/eval_datasets.py + scirepeval_tasks.jsonl):
  * SimpleDataset (SciDocs Cite/CoCite/CoRead/CoView share config scidocs_view_cite_read): one text per doc_id.
  * IRDataset (all other tasks): queries first, then candidates, with a shared `seen_ids` set, so the first-seen
    text of a doc_id wins; a string query becomes {"title": query, "doc_id": doc_id}.
  * text = f" {sep} ".join(str(d[f]) for f in fields if d.get(f)).strip(); fields = [title, abstract] except Search
    (title, abstract, venue, year).
We store the field VALUES per (group, doc_id) so the separator can be filled per model, plus title/abstract for the
instruction-model format. Output: data/sci_tasks.pkl
"""
import os, pickle, datasets

os.environ.setdefault("HF_HOME", "/weka/aps/.cache/huggingface")
OUT = "/root/specterv3_development/scratch/prx_repro/data/sci_tasks.pkl"

# name -> (meta config, test config, fields, simple_format, metric reported in the paper)
TASKS = {
    "Highly Influential Citations": ("high_influence_cite", "high_influence_cite", None, False, "map"),
    "Same Author Detection": ("same_author", "same_author", None, False, "map"),
    "SciDocs Cite": ("scidocs_view_cite_read", "scidocs_cite", None, True, "ndcg"),
    "SciDocs CoCite": ("scidocs_view_cite_read", "scidocs_cocite", None, True, "ndcg"),
    "SciDocs CoRead": ("scidocs_view_cite_read", "scidocs_read", None, True, "ndcg"),
    "SciDocs CoView": ("scidocs_view_cite_read", "scidocs_view", None, True, "ndcg"),
    "NFCorpus": ("nfcorpus", "nfcorpus", None, False, "ndcg"),
    "RELISH": ("relish", "relish", None, False, "ndcg"),
    "Search": ("search", "search", ["title", "abstract", "venue", "year"], False, "ndcg"),
    "TREC-CoVID": ("trec_covid", "trec_covid", None, False, "ndcg"),
}


def fields_of(d, fields):
    """The SciRepEval field values that make it into the text (in order), as strings."""
    return [str(d[f]) for f in fields if d.get(f)]


def main():
    groups = {}   # meta config -> {doc_id: dict(parts=[...], title=, abstract=, is_query_string=bool)}
    tasks = {}
    for name, (meta_cfg, test_cfg, fields, simple, metric) in TASKS.items():
        fields = fields or ["title", "abstract"]
        if meta_cfg not in groups:
            data = datasets.load_dataset("allenai/scirepeval", meta_cfg, split="evaluation")
            docs = {}
            if simple:
                for d in data:
                    if "doc_id" in d and d["doc_id"] not in docs:
                        docs[d["doc_id"]] = dict(parts=fields_of(d, fields), title=d.get("title") or "",
                                                 abstract=d.get("abstract") or "", qstr=False)
            else:
                queries, cands = [], []
                for d in data:
                    queries.append({"title": d["query"], "doc_id": d["doc_id"], "_qstr": True}
                                   if isinstance(d["query"], str) else d["query"])
                    cands += d["candidates"]
                for d in queries + cands:      # shared seen_ids, queries first
                    if "doc_id" in d and d["doc_id"] not in docs:
                        docs[d["doc_id"]] = dict(parts=fields_of(d, fields), title=d.get("title") or "",
                                                 abstract=d.get("abstract") or "", qstr=bool(d.get("_qstr")))
            groups[meta_cfg] = docs
        test = datasets.load_dataset("allenai/scirepeval_test", test_cfg, split="test")
        qrels = {}
        for r in test:   # get_qc_pairs: first score seen for a (q, c) pair wins
            qrels.setdefault(str(r["query_id"]), {}).setdefault(str(r["cand_id"]), int(r["score"]))
        tasks[name] = dict(group=meta_cfg, qrels=qrels, metric=metric, fields=fields)
        docs = groups[meta_cfg]
        nq = len(qrels); nq_in = sum(q in docs for q in qrels)
        nc = sum(len(v) for v in qrels.values()); nc_in = sum(c in docs for v in qrels.values() for c in v)
        print(f"{name:30s} group={meta_cfg:24s} queries={nq} (with emb {nq_in}) pairs={nc} (with emb {nc_in})", flush=True)
    for g, docs in groups.items():
        print(g, "docs", len(docs), "query-strings", sum(d["qstr"] for d in docs.values()))
    pickle.dump(dict(groups=groups, tasks=tasks), open(OUT, "wb"))


if __name__ == "__main__":
    main()
