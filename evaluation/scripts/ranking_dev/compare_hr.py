"""Rung comparison on the HEADROOM harness (hr_eval.py results): every row of the 24 500q sets + long-query quote/paper + s2and v2 dev
+ quote long context. Verifies before comparing: same instance count and same qid sequence as the base column on every set (paired),
result config = the named checkpoint. Paired query-clustered bootstrap (1,000 draws, seed 13, as the page). Base = harrier-0.6b as the
page scores it (prompted on every set; our checkpoints: no prompt on the symmetric sets).
Usage: compare_hr.py <col> <col> ... [--pairs a:b,c:d]   (col 'base' = harrier-0.6b)"""
import json, os, sys
import numpy as np
C5 = "/root/specterv3_development/scratch/cached500q/results"; NS = "/root/specterv3_development/scratch/newsets/results"
V5 = "gpt_sol_6_1_labels_cached_500q"
OWN5 = ["abstractive_descriptions", "belb_entity_linking", "citations_mix5_dev_in", "citations_mix5_dev_out", "paper", "patent_citations_mix5_dev_in",
        "patent_citations_mix5_dev_out", "patentmatch", "qasper_evidence_reranking", "quote", "search_dev_in", "search_dev_out", "statement"]
HO5 = ["bioasq_synergy_paper", "bioasq_synergy_snippet", "bioasq_task_b_answer", "cure", "gsrm", "healthver", "mdcr", "mesh_filtered_dev_in",
       "mesh_filtered_dev_out", "mir", "scifact"]
EXTRA = {"lq_quote": f"{NS}/{{m}}__lq_quote__pf_required_criteria_appended_v3_gpt_labels_500q.json",
         "lq_paper": f"{NS}/{{m}}__lq_paper__pf_required_criteria_appended_v3_gpt_labels_500q.json",
         "s2and_v2": f"{NS}/{{m}}__s2and_author_disambiguation_v2__dev.json",
         "quote_long_context": f"{NS}/{{m}}__quote_long_context__{V5}_long_context.json"}
def path(m, s): return EXTRA[s].format(m=m) if s in EXTRA else f"{C5}/{m}__{s}__{V5}.json"
args = [a for a in sys.argv[1:] if not a.startswith("--")]
cols = ["harrier-0.6b" if a == "base" else a for a in args]
pairs = next((a.split("=", 1)[1] for a in sys.argv[1:] if a.startswith("--pairs=")), None)
pairs = [tuple("harrier-0.6b" if x == "base" else x for x in p.split(":")) for p in pairs.split(",")] if pairs else [(cols[i], cols[i - 1]) for i in range(1, len(cols))]
OWN = OWN5 + ["lq_quote", "lq_paper", "s2and_v2", "quote_long_context"]; HO = HO5
D, problems = {}, []
for s in OWN + HO:
    for m in cols:
        p = path(m, s)
        if not os.path.exists(p): problems.append(f"missing {m} {s}"); continue
        d = json.load(open(p)); D[(m, s)] = d
        if m != "harrier-0.6b" and "=" in d["config_arg"] and m not in d["config_arg"]: problems.append(f"config mismatch {m} {s}: {d['config_arg']}")
    ref = D.get((cols[0], s))
    for m in cols[1:]:
        d = D.get((m, s))
        if ref and d and (len(d["per_instance"]) != len(ref["per_instance"]) or [x["qid"] for x in d["per_instance"]] != [x["qid"] for x in ref["per_instance"]]):
            problems.append(f"NOT PAIRED {m} vs {cols[0]} on {s}: n {len(d['per_instance'])} vs {len(ref['per_instance'])}")
if problems:
    print("VERIFY FAILED:\n  " + "\n  ".join(problems)); sets_ok = [s for s in OWN + HO if all((m, s) in D for m in cols)]
else:
    print("verified: every set present for every column, same instance count and qid order as", cols[0]); sets_ok = OWN + HO
rng = np.random.default_rng(13); B = 1000; idx = {}
def v(m, s): return np.array([x["ndcg@10"] for x in D[(m, s)]["per_instance"]])
for s in sets_ok:
    q = np.array([x["qid"] for x in D[(cols[0], s)]["per_instance"]]); u, inv = np.unique(q, return_inverse=True)
    idx[s] = ([np.where(inv == c)[0] for c in range(len(u))], rng.integers(0, len(u), (B, len(u))))
def boot(s, x):
    mem, dr = idx[s]; cs = np.array([x[i].sum() for i in mem]); cc = np.array([len(i) for i in mem]); return cs[dr].sum(1) / cc[dr].sum(1)
short = {c: c.replace("ladder-", "").replace("harrier-0.6b", "base") for c in cols}
print(f"{'set (rows)':40s}" + "".join(f"{short[m]:>10s}" for m in cols) + "".join(f"  {short[a]}-{short[b]:<8s}" for a, b in pairs))
for grp, ss in (("OWN", [s for s in OWN if s in sets_ok]), ("HELD-OUT", [s for s in HO if s in sets_ok])):
    for s in ss:
        line = f"{s+' ('+str(len(v(cols[0], s)))+')':40s}" + "".join(f"{v(m, s).mean():10.3f}" for m in cols)
        for a, b in pairs:
            d = v(a, s) - v(b, s); lo, hi = np.percentile(boot(s, d), [2.5, 97.5]); line += f"  {d.mean():+.3f}{'*' if lo > 0 or hi < 0 else ' '}       "
        print(line)
    for nm, s2 in ((f"MEAN {grp} ({len(ss)})", ss),) + (((f"MEAN ALL ({len(sets_ok)})", sets_ok),) if grp == "HELD-OUT" else ()):
        line = f"{nm:40s}" + "".join(f"{np.mean([v(m, s).mean() for s in s2]):10.3f}" for m in cols)
        for a, b in pairs:
            bd = np.mean([boot(s, v(a, s) - v(b, s)) for s in s2], 0); dm = np.mean([(v(a, s) - v(b, s)).mean() for s in s2])
            lo, hi = np.percentile(bd, [2.5, 97.5]); line += f"  {dm:+.3f}[{lo:+.3f},{hi:+.3f}]"
        print(line)
    print()
print("* per-set 95% CI excludes 0; macro = mean of per-set means (each set resampled by query).")
