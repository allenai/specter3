"""Data files for the SPECTER3 test-split dashboard (devtest harness results, filtered variants).
Writes scratch/devtest_page/data/{test_sets,progress}.json.

test_sets : one row per (set, model) with nDCG@10 (+MRR, Recall@1) and a 95% query-cluster bootstrap CI (1,000 draws),
            the set's group (mirror = headroom task on its test split, test_only = test registry set not on the headroom
            page) and its status (trained / held-out / other, as on the dev headroom page; every test_only set is held-out).
progress  : per model, (model, shard) units done / total and whether its eval finished.
"""
import json, os, sys
import numpy as np

sys.path.insert(0, "/root/specter3-reranker-baseline")
D = "/weka/aps/specter3/devtest"
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
TRAINED = {"abstractive_descriptions", "citations_mix5_dev_in", "citations_mix5_dev_out", "search_dev_in", "search_dev_out",
           "qasper_evidence_reranking", "patent_citations_mix5_dev_in", "patent_citations_mix5_dev_out", "patentmatch",
           "quote", "belb_entity_linking", "paper", "statement"}
MODELS = {   # id -> (label, family)
    "zerank-2": ("zerank-2 (cross-encoder)", "reranker"),
    "qwen3-emb-4b": ("Qwen3-Emb 4B", "baseline"), "harrier-0.6b": ("harrier-0.6b (base)", "baseline"),
    "specter3-alltask": ("SPECTER3 all-task", "baseline"), "qwen3-emb-0.6b": ("Qwen3-Emb 0.6B", "baseline"),
    "harrier-270m": ("harrier-270m", "baseline"), "specter2-prx": ("SPECTER2 prx", "baseline"),
    "specter2-prx-qry": ("SPECTER2 prx-qry", "baseline"),
    "mt-synced-neg10-s1692": ("MT all-10 synced neg10 s1692 (undistilled)", "multitask"),
    "mt-hyb-gate-s1000": ("MT hyb-gate s1000 (zerank distill except quote/belb)", "multitask"),
    "mt-hyb-p85k5-sqmask-s1250": ("MT hyb-gate + paper 85/15 + same-query mask s1250", "multitask"),
    "mt-hyb-p85k5-citmix-s1606": ("MT p85k5 + citations 50/50 mix s1606", "multitask"),
}
SET_LABEL = {"abstractive_descriptions": "abstractive", "citations_mix5_test_in": "citations test in",
             "citations_mix5_test_out": "citations test out", "search_test_in": "search test in",
             "search_test_out": "search test out", "qasper_evidence_reranking": "qasper",
             "patent_citations_mix5_test_in": "patent cit. test in", "patent_citations_mix5_test_out": "patent cit. test out",
             "mesh_filtered_test_in": "mesh test in", "mesh_filtered_test_out": "mesh test out",
             "bioasq_task_b_answer": "bioasq answer", "bioasq_synergy_paper": "bioasq synergy paper",
             "bioasq_synergy_snippet": "bioasq synergy snippet", "belb_entity_linking": "belb",
             "claim_evidence": "claim evidence", "patenteb_retrieval_mixed": "patenteb retrieval mixed",
             "patenteb_retrieval_out": "patenteb retrieval out", "patenteb_effect2full": "patenteb effect→full",
             "patenteb_effect2substance": "patenteb effect→substance", "lrbench_pc": "lrbench pc", "lrbench_rc": "lrbench rc",
             "trec_biogen": "trec biogen", "trec_covid": "trec-covid"}


def boot(vals, qids, n=1000, seed=13):
    v = np.asarray(vals, dtype=np.float64)
    _, inv = np.unique(qids, return_inverse=True)
    sums, cnt = np.bincount(inv, weights=v), np.bincount(inv)
    s = np.random.default_rng(seed).integers(0, len(sums), size=(n, len(sums)))
    est = sums[s].sum(1) / cnt[s].sum(1)
    return float(np.percentile(est, 2.5)), float(np.percentile(est, 97.5))


def main():
    from devtest import specs
    os.makedirs(OUT, exist_ok=True)
    rows, progress = [], []
    for t, d in specs.TASKS.items():
        status = ("trained" if d["dev_task"] in TRAINED else "other" if d["dev_task"] == "claim_evidence" else "held-out") \
            if d["group"] == "mirror" else "held-out"
        for m, (label, fam) in MODELS.items():
            p = f"{D}/results/{m}__{t}__filtered.json"
            if not os.path.exists(p):
                continue
            r = json.load(open(p)); pi = r["per_instance"]; qids = [x["qid"] for x in pi]
            lo, hi = boot([x["ndcg@10"] for x in pi], qids)
            rows.append(dict(set=t, set_label=SET_LABEL.get(t, t.replace("_", " ")), group=d["group"], status=status,
                             split=d["split"], model=m, model_label=label, family=fam,
                             ndcg10=round(r["metrics"]["ndcg@10"], 4), mrr=round(r["metrics"]["mrr"], 4),
                             recall1=round(r["metrics"]["recall@1"], 4), ci_lo=round(lo, 4), ci_hi=round(hi, 4),
                             n_instances=len(pi), n_queries=len(set(qids))))
    for line in open(f"{D}/queue.txt"):
        if not line.strip():
            continue
        n, _, ns = line.split()
        done = sum(os.path.exists(f"{D}/q/done/{n}_{i}") for i in range(int(ns)))
        progress.append(dict(model=n, model_label=MODELS[n][0], shards_done=done, shards=int(ns),
                             evaluated=os.path.exists(f"{D}/DONE_{n}")))
    for name, data in (("test_sets", rows), ("progress", progress)):
        json.dump(data, open(f"{OUT}/{name}.json", "w"))
        print(name, len(data), f"{os.path.getsize(f'{OUT}/{name}.json') / 1e3:.0f} KB")


if __name__ == "__main__":
    main()
