"""Test 500q dashboard data for collection v95 (user, 2026-11-16: the new PatRepEval patent test sets, baselines only). Extends
build_t500v81.py with the six PatRepEval PRX sets (t500v95.JOBS_PRX) as a separate subgroup "patrepeval"; every other set, model and row is
unchanged. Training checkpoints are not scored on the new sets (user), so their rows simply lack them.
NOTE for the page: its means fn counts rows (overall = exactly 41); the new subgroup must be excluded from "overall" and given its own mean
(see index_t500v95.html), or every baseline's overall mean goes empty. Writes data_v95/test500q.json and data_v95/t500_progress.json."""
import json, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import build_t500v81 as b                      # registers ct500 + v81 first (so the PRX tasks stay out of the original 17)
sys.path.insert(0, "/root/specterv3_development/scratch/testlabels")
import t500v95
from build_data import boot
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data_v95")
PRX = [t for t, _ in t500v95.JOBS_PRX]
SETS = dict(b.SETS); SETS.update({t: [(t, b.V)] for t in PRX})
LABEL = dict(b.LABEL); LABEL.update({"patrepeval_patent_cite": "PatRepEval patent cite (patent→patent)",
    "patrepeval_patent_paper_citation": "PatRepEval patent→paper citation", "patrepeval_paper_patent_retrieval": "PatRepEval paper→patent retrieval",
    "patrepeval_ppp_paper_patent": "PatRepEval PPP paper→patent", "patrepeval_pqr_patent_paper": "PatRepEval PQR patent→paper",
    "patrepeval_pqr_paper_patent": "PatRepEval PQR paper→patent",
    # 2026-11-25: collection v101 structural sets
    "patrepeval_same_inventor": "PatRepEval same inventor (patent→patent)", "patrepeval_same_initial_assignee": "PatRepEval same initial assignee (patent→patent)",
    "patrepeval_patent_cocite": "PatRepEval patent co-citation (patent→patent)", "patrepeval_papers_cocite": "PatRepEval paper co-citation (paper→paper)"})
# 2026-12-01 (user: "ideally we should have 54 tasks"): collection v110 Assignee Patent Match 500q (list-scored, top-3), 11th PRX set
LABEL["patrepeval_assignee_patent_match"] = "PatRepEval Assignee Patent Match (assignee→patent)"
# 2026-12-01 (user: "add both sets to the main test table, making it 53 sets with 17 trained"): long-query quote / paper TEST (collection
# pf_required_criteria_appended_gpt_sol_6_1_labels_cached, newsets/run_lq_test.py + run_lq_test_extra.py; deciders decider_lq_test.py), subgroup
# extra (= trained, as long-context quote): the dev ladder's 17 trained sets include them.
LQV = "pf_required_criteria_appended_v3_gpt_labels_500q"; LQ = ["lq_quote_test", "lq_paper_test"]
SETS.update({t: [(t, LQV)] for t in LQ})
LABEL.update({"lq_quote_test": "long-query quote", "lq_paper_test": "long-query paper"})
def subgroup(s): return "patrepeval" if s in PRX else ("extra" if s in LQ else b.subgroup(s))
# 2026-11-24 (user): patent embedders, TEST only (scratch/testlabels/patent_models.py, run_patent_baselines.py)
b.MODELS["paecter"] = ("PaECTER (patents)", "embedder", None)
b.MODELS["patembed-large-allprompt"] = ("PatenTEB patembed-large (prompts on every set)", "embedder", None)   # replaces the no-prompt-outside-PatenTEB run (user)
b.MODELS["patembed-large-noprompt"] = ("PatenTEB patembed-large_no_prompts", "embedder", None)
b.MODELS["mxbai-large"] = ("mxbai-embed-large-v1 (S2 production)", "embedder", None)   # 2026-11-24 (user): production baseline everywhere
b.MODELS["denseon"] = ("DenseOn (LightOn, 149M)", "embedder", None)   # 2026-11-28 (user): best small dense retriever (scratch/denseon), TEST only
# our FINAL checkpoints (L6 recipe + MRL), ladder prompt format (scratch/finalpage/test_eval_ckpt.py); only the final models are tested
b.MODELS["ladder-newL7r3t-mrl270-s1756"] = ("SPECTER3-small (270M)", "multitask", None)
b.MODELS["ladder-newL7r3t-mrl06-s1756"] = ("SPECTER3-base (0.6B)", "multitask", None)
b.MODELS["ladder-newL7r3t-mrl4b-s1756"] = ("SPECTER3-large (4B)", "multitask", None)   # 2026-11-25 (user)
DEC95 = "/weka/aps/specter3/jev_decider/t500v95_v0/v12-fp32/results"   # pplx-decider 27B (v0 framing, noul margin) on the PRX sets (dec_t500v95.py)


def path(m, t, v):
    if t in LQ:
        if m in b.DEC:
            tag, name = b.DEC[m]; flash = "_flash" if "flash" in m else ""
            return f"/weka/aps/specter3/jev_decider/lq500test{flash}_v0/{tag}/results/{name}-margin__{t}__{v}.json"
        return f"/root/specterv3_development/scratch/newsets/results/{m}__{t}__{v}.json"
    if t in PRX:
        if m == "pplx-decider-27b-v0": return f"{DEC95}/pplx-decider-27b-v0-margin__{t}__{v}.json"
        if m in b.DEC: return f"/weka/aps/specter3/jev_decider/t500v95_flash_v0/flash12-fp32/results/pplx-decider-flash-v0-margin__{t}__{v}.json"   # 2026-11-24 (dec_t500v95_flash.py)
    return b.path(m, t, v)


def main():
    os.makedirs(OUT, exist_ok=True); rows, prog = [], []
    for m, (label, fam, _) in b.MODELS.items():
        done = 0; done_prx = 0
        for s, jobs in SETS.items():
            if not all(os.path.exists(path(m, t, v)) for t, v in jobs): continue
            pi = []
            for t, v in jobs:
                for x in json.load(open(path(m, t, v)))["per_instance"]: pi.append({**x, "qid": f"{t}|{x['qid']}"})
            qids = [x["qid"] for x in pi]; lo, hi = boot([x["ndcg@10"] for x in pi], qids)
            done += s not in PRX; done_prx += s in PRX
            mean = lambda k: round(float(np.mean([x[k] for x in pi])), 4)
            rows.append(dict(set=s, set_label=LABEL.get(s, s.replace("_", " ")), subgroup=subgroup(s), model=m, model_label=label, family=fam,
                             ndcg10=mean("ndcg@10"), mrr=mean("mrr"), recall1=mean("recall@1"), ci_lo=round(lo, 4), ci_hi=round(hi, 4),
                             n_instances=len(pi), n_queries=len(set(qids))))
        prog.append(dict(model=m, model_label=label, sets_done=done, sets=len(SETS) - len(PRX), prx_done=done_prx, prx_sets=len(PRX)))
    for name, data in (("test500q", rows), ("t500_progress", prog)):
        json.dump(data, open(f"{OUT}/{name}.json", "w")); print(name, len(data), f"{os.path.getsize(f'{OUT}/{name}.json') / 1e3:.0f} KB")


if __name__ == "__main__":
    main()
