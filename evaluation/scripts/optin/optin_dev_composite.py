"""(2026-12-01) Opt-in dev files for the composite column ladder-newL7r3tp-s1250-index (its stored results are
composite:(ladder-newL7r3tp-s1250 asym, ladder-newL7r3tp-s1250-xnone sym), no per-candidate scores of its own): copy the component's
optin_dev.py file per set (statement = symmetric -> -xnone; the six asymmetric Asta sets -> ladder-newL7r3tp-s1250). Checked: on the FULL sets
the stored -index per-instance nDCG@10 equals the component's on every one of the seven sets."""
import json, os
D = "/root/specterv3_development/scratch/optin/results_dev"
V5 = "gpt_sol_6_1_labels_cached_500q"
SETS = {"quote": V5, "paper": V5, "statement": V5, "abstractive_descriptions": V5, "quote_long_context": V5 + "_long_context",
        "lq_quote": "pf_required_criteria_appended_v3_gpt_labels_500q", "lq_paper": "pf_required_criteria_appended_v3_gpt_labels_500q"}
summ = json.load(open(f"{D}.json"))
for t, v in SETS.items():
    comp = "ladder-newL7r3tp-s1250-xnone" if t == "statement" else "ladder-newL7r3tp-s1250"
    r = json.load(open(f"{D}/{comp}__{t}__{v}.json")); r["composite_of"] = comp
    json.dump(r, open(f"{D}/ladder-newL7r3tp-s1250-index__{t}__{v}.json", "w"))
    summ[t]["ladder-newL7r3tp-s1250-index"] = dict(summ[t][comp], composite_of=comp)
    print(t, comp, round(r["metrics"]["ndcg@10"], 4))
json.dump(summ, open(f"{D}.json", "w"), indent=1)
