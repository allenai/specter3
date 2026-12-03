"""(2026-12-01) Checks + summary for the opt-in compression outputs.
Checks: full-size float on the opt-in copies == the opt-in ranking (test: results_rank*.json; dev: results_dev.json) / haystack (results_optin)
numbers. Summary: per model and variant, the mean over the sets each table averages with the Asta sets swapped for their opt-in copies
(test: nDCG@10 over every set in finalpage/results/compress; dev: 28 dev sets; haystack: Recall@10 over every haystack set), full vs opt-in.
Out: scratch/optin/results_compress_summary.json"""
import glob, json, os
import numpy as np
S = "/root/specterv3_development/scratch"; F = f"{S}/finalpage/results"; H = f"{S}/haystack"
ASTA_T = {"quote", "paper", "statement", "abstractive_descriptions", "quote_long_context", "lq_quote_test", "lq_paper_test"}
ASTA_D = {"quote", "paper", "statement", "abstractive_descriptions", "quote_long_context", "lq_quote", "lq_paper"}
FULLDIM = {"harrier-270m": 640, "ladder-newL7r3t-mrl270-s1756": 640, "harrier-0.6b": 1024, "ladder-newL7r3t-mrl06-s1756": 1024, "octen-4b": 2560,
           "ladder-newL7r3t-mrl4b-s1756": 2560, "mxbai-large": 1024, "ladder-newL7r3t-s1500": 1024, "ladder-newL7r3t-mrl-gor-s1000": 1024,
           "ladder-newL7r3t-mrl-quarto-s1000": 1024, "ladder-newL7r3t-mrl-bq-s1000": 1024}
RR = {}
for f in ("results_rank.json", "results_rank_ns.json"): RR.update(json.load(open(f"{S}/optin/{f}")))
RD = json.load(open(f"{S}/optin/results_dev.json"))
out = {"checks": [], "test": {}, "dev": {}, "hay": {}}
def nd(f): r = json.load(open(f)); return float(np.mean([x["ndcg@10"] for x in r["per_instance"]]))
def r10(f): r = json.load(open(f)); return float(np.mean([x["recall@10"] for x in r["per_query"]]))
bad = 0
for f in sorted(glob.glob(f"{F}/compress_optin/*__float*__*.json")):
    m, v, t = os.path.basename(f)[:-5].split("__")
    if v != f"float{FULLDIM[m]}": continue
    ref = RR[t][m]["opt_in"]["ndcg@10"]; ok = abs(nd(f) - ref) < 1e-6; bad += not ok; out["checks"].append(("test", m, t, nd(f), ref, ok))
for f in sorted(glob.glob(f"{F}/compress_dev_optin/*__float1024__*.json")):
    m, v, t = os.path.basename(f)[:-5].split("__")
    ref = RD[t][m]["opt_in"]["ndcg@10"]; ok = abs(nd(f) - ref) < 1e-6; bad += not ok; out["checks"].append(("dev", m, t, nd(f), ref, ok))
for f in sorted(glob.glob(f"{H}/results_compress_optin/*__float*__*.json")):
    m, v, t = os.path.basename(f)[:-5].split("__")
    if v != f"float{FULLDIM[m]}": continue
    ref = r10(f"{H}/results_optin/{m}__{t}.json"); ok = abs(r10(f) - ref) < 1e-6; bad += not ok; out["checks"].append(("hay", m, t, r10(f), ref, ok))
print(f"checks: {len(out['checks'])} files, {bad} mismatches")
def table(kind, full_dir, opt_dir, asta, metric, models, sets_of):
    res = {}
    for m in models:
        for f in glob.glob(f"{full_dir}/{m}__*__*.json"):
            _, v, t = os.path.basename(f)[:-5].split("__"); res.setdefault((m, v), {})[t] = f
    summ = {}
    for (m, v), per in sorted(res.items()):
        sets = sets_of(per)
        if sets is None: continue
        miss = [t for t in sets if t in asta and not os.path.exists(f"{opt_dir}/{m}__{v}__{t}.json")]
        if miss: summ[f"{m}|{v}"] = dict(missing_opt=miss); continue
        fv = {}; ov = {}
        for t in sets:
            fv[t] = metric(per[t]); ov[t] = metric(f"{opt_dir}/{m}__{v}__{t}.json") if t in asta else fv[t]
        summ[f"{m}|{v}"] = dict(n_sets=len(sets), full=float(np.mean(list(fv.values()))), opt=float(np.mean(list(ov.values()))))
    return summ
# test: every set the model has in compress (ADHTEB cohorts pooled as build_data.compress does: per-instance pooled) -> simple per-file mean here except adhteb pooled
def tmetric(f): return nd(f)
def test_sets(per): return sorted(per)
TM = ["harrier-270m", "ladder-newL7r3t-mrl270-s1756", "harrier-0.6b", "ladder-newL7r3t-mrl06-s1756", "octen-4b", "ladder-newL7r3t-mrl4b-s1756", "mxbai-large"]
def test_table():
    res = {}
    for m in TM:
        for f in glob.glob(f"{F}/compress/{m}__*__*.json"):
            _, v, t = os.path.basename(f)[:-5].split("__"); res.setdefault((m, v), {})[t] = f
    summ = {}
    for (m, v), per in sorted(res.items()):
        pooled_f, pooled_o = {}, {}
        for t, f in per.items():
            k = "adhteb" if t.startswith("adhteb_") else t
            xs = [x["ndcg@10"] for x in json.load(open(f))["per_instance"]]
            pooled_f.setdefault(k, []).extend(xs)
            of = f"{F}/compress_optin/{m}__{v}__{t}.json"
            pooled_o.setdefault(k, []).extend([x["ndcg@10"] for x in json.load(open(of))["per_instance"]] if t in ASTA_T else xs)
        miss = [t for t in per if t in ASTA_T and not os.path.exists(f"{F}/compress_optin/{m}__{v}__{t}.json")]
        summ[f"{m}|{v}"] = dict(n_sets=len(pooled_f), full=float(np.mean([np.mean(x) for x in pooled_f.values()])),
                                opt=float(np.mean([np.mean(x) for x in pooled_o.values()])), missing_opt=miss)
    return summ
out["test"] = test_table()
DM = ["ladder-newL7r3t-s1500", "ladder-newL7r3t-mrl06-s1756", "ladder-newL7r3t-mrl-gor-s1000", "ladder-newL7r3t-mrl-quarto-s1000", "ladder-newL7r3t-mrl-bq-s1000"]
out["dev"] = table("dev", f"{F}/compress_dev", f"{F}/compress_dev_optin", ASTA_D, nd, DM, lambda per: sorted(per) if len(per) == 28 else None)
def hmetric(f):
    r = json.load(open(f)); return float(np.mean([x["recall@10"] for x in r["per_query"]]))
def hay_table():
    res = {}
    for m in TM:
        for f in glob.glob(f"{H}/results_compress/{m}__*__*.json"):
            _, v, t = os.path.basename(f)[:-5].split("__"); res.setdefault((m, v), {})[t] = f
    summ = {}
    HA = {"quote", "paper", "statement", "abstractive_descriptions", "quote_long_context"}
    for (m, v), per in sorted(res.items()):
        pf, po = {}, {}
        for t, f in per.items():
            k = "adhteb" if t.startswith("adhteb_") else t
            xs = [x["recall@10"] for x in json.load(open(f))["per_query"]]; pf.setdefault(k, []).extend(xs)
            of = f"{H}/results_compress_optin/{m}__{v}__{t}.json"
            po.setdefault(k, []).extend([x["recall@10"] for x in json.load(open(of))["per_query"]] if t in HA else xs)
        summ[f"{m}|{v}"] = dict(n_sets=len(pf), full=float(np.mean([np.mean(x) for x in pf.values()])), opt=float(np.mean([np.mean(x) for x in po.values()])),
                                note="lq_quote_test / lq_paper_test haystacks (v112) have no opt-in copy: kept full" if any(t.startswith("lq_") for t in per) else "")
    return summ
out["hay"] = hay_table()
json.dump(out, open(f"{S}/optin/results_compress_summary.json", "w"), indent=1)
for k in ("test", "dev", "hay"):
    for key, r in out[k].items():
        if any(x in key for x in ("float", "bin", "rescore")) and ("|float1024" in key or "|bin1024" in key or "|float640" in key or "|bin640" in key or "|float2560" in key or "|bin2560" in key or "|float256" in key or "|bin256" in key):
            if "full" in r: print(f"{k:4s} {key:45s} n={r['n_sets']} full {r['full']:.4f} opt {r['opt']:.4f}")
