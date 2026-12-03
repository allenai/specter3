"""(2026-12-01) Long-context quote TEST, opt-in copy: the two pplx-deciders re-scored with the decider's own tie rule.
optin_rank_ns.py ranks with the embedder rule (score ties broken in favour of the positive); decider_eval._ranked breaks ties AGAINST
positives, which is what every other decider number uses (the deciders emit many exact ties on whole-paper duplicates). This runs
optin_rank_ns.py unchanged for the two deciders on quote_long_context only, with rank_metrics forced to the ensemble/decider tie rule.
Check printed: the full-set restriction reproduces the stored full nDCG@10 (pplx-decider-27b-v0 .90175, flash .88806).
Out: scratch/optin/dec_tie_tmp/results_rank_ns.json (+ results_rank_rows/); build_data.optin_switch reads it as DEC_TIE.
Run: CUDA_VISIBLE_DEVICES="" /weka/aps/specter3-training-env/bin/python optin_lc_decider_tie.py"""
import json, sys
sys.path.insert(0, "/root/specterv3_development/scratch/optin")
import optin_rank_ns as O

O.OUT = "/root/specterv3_development/scratch/optin/dec_tie_tmp"
O.MODELS = ["pplx-decider-27b-v0", "pplx-decider-flash-v0"]
O.SETS = {k: O.SETS[k] for k in ("quote_long_context",)}
_rm = O.rank_metrics
O.rank_metrics = lambda sc, n, ens=False: _rm(sc, n, True)   # decider_eval._ranked: ties AGAINST positives
O.main()
b = json.load(open(f"{O.OUT}/results_rank_ns.json"))["quote_long_context"]
for m in O.MODELS:
    print(m, "opt-in nDCG@10", round(b[m]["opt_in"]["ndcg@10"], 4), "| full recomputed", round(b[m]["full"]["ndcg@10"], 5),
          "stored", round(b[m]["stored_full_ndcg10"], 5))
