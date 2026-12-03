"""Decider runs vs headroom-page models on the page's GPT sets: nDCG@10 per set, group means, and paired
query-cluster bootstrap CIs (instances paired by position, clustered by qid) for decider - reference.
Usage: python compare.py DECIDER_RESULT_DIR NAME [NAME ...] [--ref zerank-2] [--others m1,m2]"""
import argparse, glob, json, os, sys
import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
TRAIN = ["abstractive_descriptions", "citations_mix5_dev_in", "citations_mix5_dev_out", "search_dev_in", "search_dev_out",
         "qasper_evidence_reranking", "patent_citations_mix5_dev_in", "patent_citations_mix5_dev_out", "patentmatch",
         "quote", "belb_entity_linking", "paper", "statement"]
HELD = ["mdcr", "healthver", "mesh_filtered_dev_in", "mesh_filtered_dev_out", "bioasq_task_b_answer",
        "bioasq_synergy_paper", "bioasq_synergy_snippet", "cure", "gsrm", "mir", "scifact"]
GPT56 = {"mdcr", "healthver", "mesh_filtered_dev_in", "mesh_filtered_dev_out"}
HR = "/weka/aps/specter3/devfull4/results"
HR_GSRM_R2 = "/root/specterv3_development/scratch/v67/results"   # the page's gsrm GPT set is v67 r2


def variant(t):
    if t == "gsrm":
        return "gpt_sol_6_1_high_filtered_r2"
    return "gpt_sol_5_6_filtered" if t in GPT56 else "gpt_sol_6_1_high_filtered"


def ref_dir(t):
    return HR_GSRM_R2 if t == "gsrm" else HR


def load(path):
    if not os.path.exists(path):
        return None
    r = json.load(open(path))
    return r


def boot(a, b, qids, n=1000, seed=0):
    """paired cluster bootstrap of mean(a - b) over qid clusters."""
    d = np.asarray(a) - np.asarray(b)
    _, inv = np.unique(qids, return_inverse=True)
    sums = np.bincount(inv, weights=d); cnt = np.bincount(inv)
    rng = np.random.default_rng(seed); k = len(sums)
    s = rng.integers(0, k, size=(n, k))
    est = sums[s].sum(1) / cnt[s].sum(1)
    return d.mean(), np.percentile(est, 2.5), np.percentile(est, 97.5)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("rdir"); ap.add_argument("names", nargs="+")
    ap.add_argument("--ref", default="zerank-2")
    ap.add_argument("--others", default="harrier-0.6b,mt-hyb-p85k5-citmix-s1606")
    a = ap.parse_args()
    others = [o for o in a.others.split(",") if o]
    cols = a.names + [a.ref] + others
    print(f"{'set':32}" + "".join(f"{c[:22]:>24}" for c in cols) + "   " +
          "".join(f"{(n[:14] + '-' + a.ref[:8]):>34}" for n in a.names))
    means = {c: {"train": [], "held": []} for c in cols}
    for grp, sets in (("train", TRAIN), ("held", HELD)):
        for t in sets:
            v = variant(t)
            res = {n: load(f"{a.rdir}/{n}__{t}__{v}.json") for n in a.names}
            res.update({m: load(f"{ref_dir(t)}/{m}__{t}__{v}.json") for m in [a.ref] + others})
            line = f"{t:32}"
            for c in cols:
                r = res[c]
                x = r["metrics"]["ndcg@10"] if r else np.nan
                means[c][grp].append(x)
                line += f"{x:24.4f}"
            line += "   "
            ref = res[a.ref]
            for n in a.names:
                r = res[n]
                if r and ref and r["n_instances"] == ref["n_instances"]:
                    d, lo, hi = boot([p["ndcg@10"] for p in r["per_instance"]],
                                     [p["ndcg@10"] for p in ref["per_instance"]],
                                     [p["qid"] for p in r["per_instance"]])
                    line += f"{d:+12.4f} [{lo:+.4f},{hi:+.4f}]"
                else:
                    line += f"{'n/a':>34}"
            print(line)
        print(f"{'MEAN ' + grp:32}" + "".join(f"{np.mean(means[c][grp]):24.4f}" for c in cols)
              + "   (nan = set missing)")


if __name__ == "__main__":
    main()
