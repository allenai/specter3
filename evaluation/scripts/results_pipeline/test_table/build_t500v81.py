"""Test 500q dashboard data for collection v81 (user, 2026-11-07: "evaluate the models (incl. the MRL checkpoints and the 4b no teacher
checkpoint) on the remaining test sets and fill whatever cell remains"). Extends build_t500.py:
  sets   : the original 17 (subgroups shared 11 / new 6) + the 22 test-split mirrors of the dev 500q tasks (subgroups trained 13 / held-out 9)
           + 2 extra sets (subgroup extra: quote long context, each candidate its whole paper; s2and v2 author profiles, list mode like gsrm)
  models : build_t500's 19 + the 0.6B / 270M / 4B citmix MRL checkpoints and the 4B no-teacher run (octen-4b-syn10-s1500)
Writes data/test500q.json and data/t500_progress.json (same row schema as build_t500.py). Usage: build_t500v81.py"""
import json, os, sys
import numpy as np
sys.path.insert(0, "/root/specterv3_development/scratch/testlabels"); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import t500v81
from build_data import boot, SET_LABEL
import build_t500 as b5
V = t500v81.V; R = f"{t500v81.ct500.OUT_ROOT}/results"; J = "/weka/aps/specter3/jev_decider"; NW = "/root/specterv3_development/scratch/newsets/results"
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
HELD = {"mdcr", "healthver", "mesh_filtered_test_in", "mesh_filtered_test_out", "bioasq_synergy_paper", "bioasq_synergy_snippet",
        "bioasq_task_b_answer", "cure", "mir"}
LC, S2 = ("quote_long_context", "gpt_sol_6_1_labels_cached_test_500q_long_context"), ("s2and_author_disambiguation_v2", "test")
MODELS = dict(b5.MODELS)
MODELS.update({
    "mt-citmix-mrl06-s1000": ("MT citmix + Matryoshka 0.6B s1000", "multitask", None),
    "mt-citmix-mrl270-s1000": ("MT citmix + Matryoshka 270M s1000", "multitask", None),
    "octen-4b-mrl-s1500": ("MT Octen-4B citmix + Matryoshka s1500", "multitask", None),
    "octen-4b-syn10-s1500": ("MT Octen-4B no teacher s1500", "multitask", None),
    # 2026-11-10 (tech-report plan §2): the remaining science-embedding baselines
    "scincl-l2": ("SciNCL (raw L2)", "embedder", None),
    "scitbert-ci": ("SciTBERT-2025-CI", "embedder", None),
})
DEC = {"pplx-decider-27b-v0": ("v12-fp32", "pplx-decider-27b-v0"), "pplx-decider-flash-v0": ("flash12-fp32", "pplx-decider-flash-v0")}


def path(m, t, v):
    """result file of model m on (t, v): devtest_t500 for test 500q sets, scratch/newsets for the 2 extra sets; deciders in their bundles"""
    extra = (t, v) in (LC, S2)
    if m in DEC:
        tag, name = DEC[m]; flash = "_flash" if "flash" in m else ""
        if (t, v) in t500v81.JOBS_OLD or t.startswith("adhteb_"):
            return f"{J}/t500_v0/{tag}/results/{name}-margin__{t}__{v}.json"      # v74 runs: both deciders under t500_v0 (as build_t500)
        return f"{J}/{'newsets_v81' if extra else 't500v81'}{flash}_v0/{tag}/results/{name}-margin__{t}__{v}.json"
    return f"{NW if extra else R}/{m}__{t}__{v}.json"


ORIG = {t for t, _ in t500v81.JOBS_OLD}                                # build_t500.SETS is built after t500v81 registered the mirrors
SETS = {s: [(t, V) for t in ts] for s, ts in b5.SETS.items() if all(t in ORIG for t in ts)}   # original 17 (adhteb's 4 cohorts pooled)
SETS.update({t: [(t, V)] for t, _ in t500v81.JOBS_NEW}); SETS["quote_long_context"] = [LC]; SETS["s2and_v2"] = [S2]
LABEL = {**b5.LABEL, **SET_LABEL, "quote_long_context": "quote long context (whole papers)", "s2and_v2": "s2and author profiles (v2)"}


def subgroup(s):
    if s in b5.SETS and all(t in ORIG for t in b5.SETS[s]):
        return "shared" if s in b5.SHARED else "new"
    if s in ("quote_long_context", "s2and_v2"):
        return "extra"
    return "held-out" if s in HELD else "trained"


def main():
    os.makedirs(OUT, exist_ok=True); rows, prog = [], []
    for m, (label, fam, _) in MODELS.items():
        done = 0
        for s, jobs in SETS.items():
            if not all(os.path.exists(path(m, t, v)) for t, v in jobs):
                continue
            pi = []
            for t, v in jobs:
                for x in json.load(open(path(m, t, v)))["per_instance"]:
                    pi.append({**x, "qid": f"{t}|{x['qid']}"})
            qids = [x["qid"] for x in pi]; lo, hi = boot([x["ndcg@10"] for x in pi], qids); done += 1
            mean = lambda k: round(float(np.mean([x[k] for x in pi])), 4)
            rows.append(dict(set=s, set_label=LABEL.get(s, s.replace("_", " ")), subgroup=subgroup(s), model=m, model_label=label,
                             family=fam, ndcg10=mean("ndcg@10"), mrr=mean("mrr"), recall1=mean("recall@1"), ci_lo=round(lo, 4),
                             ci_hi=round(hi, 4), n_instances=len(pi), n_queries=len(set(qids))))
        prog.append(dict(model=m, model_label=label, sets_done=done, sets=len(SETS)))
    for name, data in (("test500q", rows), ("t500_progress", prog)):
        json.dump(data, open(f"{OUT}/{name}.json", "w")); print(name, len(data), f"{os.path.getsize(f'{OUT}/{name}.json') / 1e3:.0f} KB")
    for p in prog:
        if p["sets_done"] < p["sets"]:
            print("  missing:", p["model"], p["sets_done"], "/", p["sets"])


if __name__ == "__main__":
    main()
