"""(2026-12-01) Opt-in version of finalpage/abs_slices.py (abstraction-query slices of the quote test set, abstractive descriptions, the
L7-r3t with/without-abstractions ablation, and the same slices in the haystack setting), computed by abs_slices.main() itself on opt-in inputs:
  ranking  : per-row opt-in metrics (optin_rank.py restriction; results_rank_rows/<model>__<set>.json) written as result files in
             optin/abs_rank_fmt/<model>__<set>__<V>.json (per_instance with qid, metrics = their mean); the two ablation checkpoints
             (ladder-newL7r3t-s1500, ladder-newL7r3t-noAbs-s1250) restricted here with optin_rank's own code (out: optin/abl_tmp/)
  haystack : haystack/results_optin (the opt-in pool50 copies) instead of haystack/results
Out: finalpage/results/abs_slices_optin.json (same layout as abs_slices.json)."""
import json, os, sys
import numpy as np
S = "/root/specterv3_development/scratch"; OUT = f"{S}/optin"; FMT = f"{OUT}/abs_rank_fmt"
V = "gpt_sol_6_1_labels_cached_test_500q"
sys.path.insert(0, OUT); sys.path.insert(0, f"{S}/finalpage")
ABL = ["ladder-newL7r3t-s1500", "ladder-newL7r3t-noAbs-s1250"]


def ablation_rows():
    import optin_rank as O
    O.MODELS = ABL; O.SETS = {k: O.SETS[k] for k in ("quote", "abstractive_descriptions")}; O.OUT = f"{OUT}/abl_tmp"
    os.makedirs(O.OUT, exist_ok=True); O.main()


def write_fmt():
    os.makedirs(FMT, exist_ok=True); n = 0
    for d in (f"{OUT}/results_rank_rows", f"{OUT}/abl_tmp/results_rank_rows"):
        for f in os.listdir(d):
            m, t = f[:-5].split("__")
            if t not in ("quote", "abstractive_descriptions"): continue
            pi = json.load(open(f"{d}/{f}"))
            json.dump(dict(per_instance=pi, metrics={"ndcg@10": float(np.mean([x["ndcg@10"] for x in pi]))}), open(f"{FMT}/{m}__{t}__{V}.json", "w")); n += 1
    print(f"[abs opt-in] {n} per-row files -> {FMT}", flush=True)


if __name__ == "__main__":
    ablation_rows(); write_fmt()
    import build_data as B
    B.HAY = f"{S}/haystack/results_optin"
    import abs_slices as A
    A.R = FMT; A.OUT = f"{S}/finalpage/results/abs_slices_optin.json"
    A.main()
