"""Dashboard data for the GPT-6.1 cached-label TEST sets (gpt_sol_6_1_labels_cached_test_500q, collection v74): the headroom baselines on
17 sets (adhteb's 4 cohort splits pooled into one set, query ids kept apart by cohort).
  data/test500q.json      : one row per (set, model): nDCG@10 / MRR / Recall@1 + 95% query-cluster bootstrap CI (1,000 draws, seed 13),
                            subgroup "shared" (also on the filtered test page) or "new", n instances / queries.
  data/t500_progress.json : per model, sets finished of 17.
Usage: build_t500.py"""
import json, os, sys
import numpy as np
sys.path.insert(0, "/root/specterv3_development/scratch/testlabels"); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ct500
from build_data import boot, SET_LABEL
V = ct500.V; R = f"{ct500.OUT_ROOT}/results"; J = "/weka/aps/specter3/jev_decider/t500_v0"
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
MODELS = {   # id -> (label, family, result path for task t)
    "zerank-2": ("zerank-2 (cross-encoder)", "reranker", lambda t: f"{R}/zerank-2__{t}__{V}.json"),
    "pplx-decider-27b-v0": ("pplx-decider 27B (no prompt, pointwise)", "reranker", lambda t: f"{J}/v12-fp32/results/pplx-decider-27b-v0-margin__{t}__{V}.json"),
    "zr-dec-ens": ("zerank + decider (ensemble)", "reranker", lambda t: f"{R}/zr-dec-ens__{t}__{V}.json"),
    "pplx-decider-flash-v0": ("pplx-decider-flash 4B (no prompt, pointwise)", "reranker", lambda t: f"{J}/flash12-fp32/results/pplx-decider-flash-v0-margin__{t}__{V}.json"),
    "octen-4b": ("Octen-Emb 4B", "embedder", None), "qwen3-emb-4b": ("Qwen3-Emb 4B", "embedder", None),
    "specter3-alltask": ("SPECTER3 all-task", "embedder", None), "harrier-0.6b": ("harrier-0.6b (base)", "embedder", None),
    "octen-0.6b": ("Octen-Emb 0.6B", "embedder", None), "qwen3-emb-0.6b": ("Qwen3-Emb 0.6B", "embedder", None),
    "harrier-270m": ("harrier-270m", "embedder", None),
    "specter2-prx-l2": ("SPECTER2 prx (raw L2)", "embedder", None), "specter2-prx-qry-l2": ("SPECTER2 prx-qry (raw L2)", "embedder", None),
    # trained checkpoints (user, 2026-10-28: the 4 already on the filtered test page; other checkpoints stay dev-only)
    "mt-hyb-p85k5-citmix-s1606": ("MT p85k5 + citations 50/50 mix s1606", "multitask", None),
    "mt-hyb-p85k5-sqmask-s1250": ("MT hyb-gate + paper 85/15 + same-query mask s1250", "multitask", None),
    "mt-hyb-gate-s1000": ("MT hyb-gate s1000 (zerank distill except quote/belb)", "multitask", None),
    "mt-synced-neg10-s1692": ("MT all-10 synced neg10 s1692 (undistilled)", "multitask", None),
    # Octen-4B students, final checkpoints (user, 2026-10-29)
    "octen-4b-citmix-s1606": ("MT Octen-4B citmix s1606 (zerank teacher)", "multitask", None),
    "octen-4b-v2t-s1596": ("MT Octen-4B citmix + v2 teachers s1596", "multitask", None),
}
SHARED = {"scidocs", "trec_biogen", "nfcorpus", "trec_covid", "relish", "patenteb_retrieval_mixed", "patenteb_retrieval_out", "lrbench_pc",
          "lrbench_rc", "patenteb_effect2full", "patenteb_effect2substance"}
SETS = {t: [t] for t in ct500.TASKS if not t.startswith("adhteb_")}; SETS["adhteb"] = [t for t in ct500.TASKS if t.startswith("adhteb_")]
LABEL = {**SET_LABEL, "litsearch": "litsearch", "patenteb_retrieval_in": "patenteb retrieval in", "patenteb_problem2full": "patenteb problem→full",
         "patenteb_problem2solution": "patenteb problem→solution", "patenteb_title2full": "patenteb title→full", "adhteb": "adhteb (4 cohorts)",
         "scidocs": "scidocs", "nfcorpus": "nfcorpus", "relish": "relish"}


def main():
    os.makedirs(OUT, exist_ok=True); rows, prog = [], []
    for m, (label, fam, path) in MODELS.items():
        path = path or (lambda t, m=m: f"{R}/{m}__{t}__{V}.json"); done = 0
        for s, tasks in SETS.items():
            if not all(os.path.exists(path(t)) for t in tasks): continue
            pi = []
            for t in tasks:
                for x in json.load(open(path(t)))["per_instance"]: pi.append({**x, "qid": f"{t}|{x['qid']}"})
            qids = [x["qid"] for x in pi]; lo, hi = boot([x["ndcg@10"] for x in pi], qids); done += 1
            mean = lambda k: round(float(np.mean([x[k] for x in pi])), 4)
            rows.append(dict(set=s, set_label=LABEL.get(s, s.replace("_", " ")), subgroup="shared" if s in SHARED else "new", model=m,
                             model_label=label, family=fam, ndcg10=mean("ndcg@10"), mrr=mean("mrr"), recall1=mean("recall@1"),
                             ci_lo=round(lo, 4), ci_hi=round(hi, 4), n_instances=len(pi), n_queries=len(set(qids))))
        prog.append(dict(model=m, model_label=label, sets_done=done, sets=len(SETS)))
    for name, data in (("test500q", rows), ("t500_progress", prog)):
        json.dump(data, open(f"{OUT}/{name}.json", "w")); print(name, len(data), f"{os.path.getsize(f'{OUT}/{name}.json') / 1e3:.0f} KB")


if __name__ == "__main__":
    main()
