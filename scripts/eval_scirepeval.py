"""SciRepEval's ten proximity and ad-hoc search tasks, scored as its own evaluation code scores them.

    pip install -e ".[scirepeval]"
    python scripts/eval_scirepeval.py --model specter3-base

Data comes from the Hub (allenai/scirepeval, allenai/scirepeval_test). Each test query re-ranks the candidates listed in its
qrels by cosine similarity; metrics are pytrec_eval MAP and full-list nDCG. The report's SciRepEval column is the mean over the
ten tasks of MAP on the first six and nDCG on the last four.
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np

from specter3.eval import models

# name: (config of allenai/scirepeval, config of allenai/scirepeval_test, text fields, metric, query instruction)
TASKS = {
    "Highly Influential Citations": ("high_influence_cite", "high_influence_cite", ["title", "abstract"], "map",
                                     "Given a scientific paper title and abstract, find the papers it cites that most influenced it."),
    "Same Author Detection": ("same_author", "same_author", ["title", "abstract"], "map",
                              "Given a scientific paper title and abstract, find other papers written by the same author."),
    "SciDocs Cite": ("scidocs_view_cite_read", "scidocs_cite", ["title", "abstract"], "map",
                     "Given a scientific paper title and abstract, find papers it cites."),
    "SciDocs CoCite": ("scidocs_view_cite_read", "scidocs_cocite", ["title", "abstract"], "map",
                       "Given a scientific paper title and abstract, find papers that are frequently cited together with it."),
    "SciDocs CoRead": ("scidocs_view_cite_read", "scidocs_read", ["title", "abstract"], "map",
                       "Given a scientific paper title and abstract, find papers that readers of this paper also read."),
    "SciDocs CoView": ("scidocs_view_cite_read", "scidocs_view", ["title", "abstract"], "map",
                       "Given a scientific paper title and abstract, find papers that are frequently viewed together with it."),
    "NFCorpus": ("nfcorpus", "nfcorpus", ["title", "abstract"], "ndcg",
                 "Given a nutrition or health question, retrieve medical research papers relevant to it."),
    "RELISH": ("relish", "relish", ["title", "abstract"], "ndcg",
               "Given a biomedical paper title and abstract, find papers that are relevant to it."),
    "Search": ("search", "search", ["title", "abstract", "venue", "year"], "ndcg",
               "Given a search query from an academic search engine, retrieve relevant scientific papers."),
    "TREC-CoVID": ("trec_covid", "trec_covid", ["title", "abstract"], "ndcg",
                   "Given a question about COVID-19, retrieve scientific papers that answer it."),
}
AD_HOC = ("NFCorpus", "Search", "TREC-CoVID")   # query is a search string; the other tasks compare two papers


def load_task(name: str, corpora: dict) -> tuple[dict, dict]:
    """-> ({doc_id: {parts, title, abstract, is_query_string}}, {query_id: {candidate_id: relevance}})"""
    import datasets
    config, test_config, fields, _, _ = TASKS[name]
    if config not in corpora:
        docs, queries, candidates = {}, [], []
        for d in datasets.load_dataset("allenai/scirepeval", config, split="evaluation"):
            if "query" not in d:
                candidates.append(d)
                continue
            queries.append({"title": d["query"], "doc_id": d["doc_id"], "query_string": True} if isinstance(d["query"], str) else d["query"])
            candidates += d["candidates"]
        for d in queries + candidates:   # as SciRepEval: the first text seen for an id is kept, queries first
            if "doc_id" in d and d["doc_id"] not in docs:
                docs[d["doc_id"]] = {"parts": [str(d[f]) for f in fields if d.get(f)], "title": d.get("title") or "",
                                     "abstract": d.get("abstract") or "", "query_string": bool(d.get("query_string"))}
        corpora[config] = docs
    qrels = {}
    for r in datasets.load_dataset("allenai/scirepeval_test", test_config, split="test"):
        qrels.setdefault(str(r["query_id"]), {}).setdefault(str(r["cand_id"]), int(r["score"]))
    return corpora[config], qrels


def texts_for(spec: dict, name: str, docs: dict, ids: list[str], as_query: bool, sep: str | None) -> tuple[list[str], str]:
    """Texts of `ids` for the model, and the side ('q' or 'd') they are encoded as."""
    if sep is not None:   # encoder-only models: SciRepEval's own text, on both sides
        return [f" {sep} ".join(docs[i]["parts"]).strip() for i in ids], "d"

    def body(d):
        if d["query_string"]:
            return d["title"].replace(" [SEP] ", "\n")
        return f"Title: {d['title'].strip()}\n\nAbstract: {d['abstract'].strip()}" if d["abstract"].strip() else f"Title: {d['title'].strip()}"

    use = spec.get("prompts", "all")
    prompted = as_query and (use == "all" or (use == "asymmetric" and name in AD_HOC))
    query_prefix = (spec.get("query_prefix") or (f"Instruct: {TASKS[name][4]}\nQuery: " if prompted else "")) if as_query else ""
    if query_prefix:
        return [query_prefix + body(docs[i]) for i in ids], "q"
    prefix = spec.get("scirepeval_doc_prefix", spec.get("doc_prefix", ""))
    return [prefix + body(docs[i]) for i in ids], "d"


def score_task(model, name: str, docs: dict, qrels: dict, sep: str | None) -> dict:
    import pytrec_eval
    unit = lambda x: x / np.linalg.norm(x, axis=1, keepdims=True).clip(1e-12)
    qids = [q for q in qrels if q in docs]
    cids = list(dict.fromkeys(c for q in qids for c in qrels[q] if c in docs))
    q_texts, side = texts_for(model.spec, name, docs, qids, True, sep)
    Q = unit(model.embed(q_texts, side))
    D = unit(model.embed(texts_for(model.spec, name, docs, cids, False, sep)[0], "d"))
    row = {c: i for i, c in enumerate(cids)}
    run = {}
    for q, qv in zip(qids, Q):
        cands = [c for c in qrels[q] if c in row]
        run[q] = dict(zip(cands, (D[[row[c] for c in cands]] @ qv).tolist()))
    res = pytrec_eval.RelevanceEvaluator(qrels, {"map", "ndcg"}).evaluate(run)
    return {m: float(np.mean([r[m] for r in res.values()])) for m in ("map", "ndcg")} | {"queries": len(res)}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, help="name, group or model id, as for scripts/evaluate.py")
    ap.add_argument("--tasks", help="comma-separated subset of the ten tasks (results are then not saved)")
    ap.add_argument("--out", default="results")
    ap.add_argument("--cache", help="embedding cache folder (default: <out>/embeddings)")
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    corpora, tasks = {}, {}
    for name, spec in models.select_models(a.model).items():
        path = f"{a.out}/{name}/scirepeval.json"
        if not os.path.exists(path):
            model = models.build(f"{name}__scirepeval", spec, a.cache or f"{a.out}/embeddings", a.device)
            sep = None
            if spec.get("loader") == "hf":
                from transformers import AutoTokenizer
                sep = AutoTokenizer.from_pretrained(spec["id"]).sep_token
            res = {}
            for task in (a.tasks.split(",") if a.tasks else TASKS):
                if task not in tasks:
                    tasks[task] = load_task(task, corpora)
                res[task] = score_task(model, task, *tasks[task], sep)
                print(f"  {task:30s} map {res[task]['map']:.4f}  ndcg {res[task]['ndcg']:.4f}  ({res[task]['queries']} queries)", flush=True)
            if a.tasks:
                continue
            os.makedirs(os.path.dirname(path), exist_ok=True)
            json.dump({"model": spec["id"], "tasks": res}, open(path, "w"), indent=1)
        res = json.load(open(path))["tasks"]
        print(f"[{name}] SciRepEval mean {np.mean([res[t][TASKS[t][3]] for t in TASKS]):.4f}", flush=True)


if __name__ == "__main__":
    main()
