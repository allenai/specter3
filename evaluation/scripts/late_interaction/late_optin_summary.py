"""(2026-12-01) Late-interaction opt-in summary: per model, opt-in vs stored full nDCG@10 (and MRR) on quote / paper / statement / abstractive
descriptions and their 4-set mean; reproduction check (pplx-late re-run on the FULL quote test set vs the stored late number); dump check (each
scores/<set>.npz's per-sample harness metrics average to the CSV value); restriction check (the full-quote run's stored per-candidate scores,
restricted to the opt-in rows by query id + texts, vs the opt-in run's per-sample nDCG@10).
Out: scratch/late/late_optin_sets.json {model: {set: {full: {ndcg, mrr, n}, opt: {ndcg, mrr, n}}, mean4: {full, opt}}, checks: {...}}"""
import csv, glob, json, os
import numpy as np
H = "/root/specterv3_development/scratch/late"
SETS = ["quote", "paper", "statement", "abstractive_descriptions"]
MODELS = {   # name: (stored full run dir, opt-in run dir glob)
    "pplx-late": (f"{H}/results/perplexity-ai__pplx-embed-v2-late-0.6b__maxsim__custom__q512__test500q",
                  f"{H}/results_optin/perplexity-ai__pplx-embed-v2-late-0.6b__maxsim__custom__q512__optin_test500q"),
    "lateon": (f"{H}/results/lightonai__LateOn__maxsim__custom__q512__test500q", f"{H}/results_optin/lightonai__LateOn__maxsim__custom__q512__optin_test500q"),
    "colbert-L8_mean_t02": (glob.glob(f"{H}/colbert_l8/results/*L8_mean_t02_s1600_test500q")[0], f"{H}/results_optin/*L8_mean_t02_s1600_optin_test500q"),
    "colbert-L8_sum_t05": (glob.glob(f"{H}/colbert_l8/results/*L8_sum_t05_s1855_test500q")[0], f"{H}/results_optin/*L8_sum_t05_s1855_optin_test500q"),
}


def csvm(d, name):
    f = f"{d}/PerQueryReranking_{name}_results.csv"
    if not os.path.exists(f): return None
    m = list(csv.DictReader(open(f)))[-1]; n = json.load(open(f"{d}/stats/{name}.json"))["n_samples"]
    return dict(ndcg=float(m["maxsim_ndcg@10"]), mrr=float(m["maxsim_mrr"]), n=n)


out = {"models": {}, "checks": {}}
for mname, (fd, og) in MODELS.items():
    od = (glob.glob(og) or [None])[0]; row = {}
    for s in SETS:
        f = csvm(fd, f"{s}_test500q"); o = csvm(od, f"{s}_optin_test500q") if od else None
        row[s] = dict(full=f, opt=o)
        if od and o:   # dump check
            z = np.load(f"{od}/scores/{s}_optin_test500q.npz"); out["checks"][f"dump {mname} {s}"] = abs(float(z["m_ndcg@10"].mean()) - o["ndcg"]) < 1e-9
    ok = all(row[s]["opt"] for s in SETS)
    row["mean4"] = dict(full=float(np.mean([row[s]["full"]["ndcg"] for s in SETS])), opt=float(np.mean([row[s]["opt"]["ndcg"] for s in SETS])) if ok else None)
    out["models"][mname] = row
# reproduction: pplx-late full quote re-run vs stored
rd = f"{H}/results_repro/perplexity-ai__pplx-embed-v2-late-0.6b__maxsim__custom__q512__test500q"
r = csvm(rd, "quote_test500q"); st = csvm(MODELS["pplx-late"][0], "quote_test500q")
out["checks"]["repro pplx-late full quote"] = dict(rerun=r, stored=st, equal_ndcg=(r is not None and abs(r["ndcg"] - st["ndcg"]) < 1e-6))
# restriction check: full-quote scores restricted to the opt-in rows vs the opt-in run
od = (glob.glob(MODELS["pplx-late"][1]) or [None])[0]
if r and od and os.path.exists(f"{od}/scores/quote_optin_test500q.npz"):
    F = np.load(f"{rd}/scores/quote_test500q.npz"); O = np.load(f"{od}/scores/quote_optin_test500q.npz")
    def rows(Z):
        o, c = Z["offsets"], Z["cand_sha1"]
        return [(str(Z["query_id"][i]), str(Z["query_sha1"][i]), list(c[o[i]:o[i + 1]]), int(Z["n_pos"][i]), Z["scores"][o[i]:o[i + 1]]) for i in range(len(o) - 1)]
    fr, orr = rows(F), rows(O); idx = {}
    for i, (q, qh, c, npos, _) in enumerate(fr): idx.setdefault((q, qh, tuple(sorted(c[:npos]))), []).append(i)
    def ndcg10(sc, npos):
        order = np.argsort(-sc, kind="stable"); rel = (order < npos).astype(float)[:10]
        dcg = float((rel / np.log2(np.arange(2, len(rel) + 2))).sum()); idcg = float((1 / np.log2(np.arange(2, min(npos, 10) + 2))).sum())
        return dcg / idcg
    diffs, unmatched, ties = [], 0, 0
    for k, (q, qh, c, npos, sc) in enumerate(orr):
        cand = idx.get((q, qh, tuple(sorted(c[:npos]))))
        if not cand: unmatched += 1; continue
        sel = None
        for fi in cand:   # duplicate (qid, query, positives) rows: the full row holding every opt-in candidate
            fpos = {h: j for j, h in enumerate(fr[fi][2])}; s_ = [fpos.get(h) for h in c]
            if all(j is not None for j in s_): sel = s_; break
        if sel is None: unmatched += 1; continue
        rs = fr[fi][4][sel]; diffs.append(abs(ndcg10(rs, npos) - float(O["m_ndcg@10"][k])))
        ties += int(len(np.unique(rs)) < len(rs))
    out["checks"]["restriction pplx-late quote"] = dict(opt_rows=len(orr), matched=len(diffs), unmatched=unmatched, rows_with_ties=ties,
                                                       max_abs_diff=float(max(diffs)) if diffs else None, rows_differing=int(sum(d > 1e-9 for d in diffs)),
                                                       score_max_abs_diff_note="per-sample nDCG@10, restricted full-run scores vs the opt-in run")
json.dump(out, open(f"{H}/late_optin_sets.json", "w"), indent=1)
for m, row in out["models"].items():
    print(f"{m:22s} " + "  ".join(f"{s[:8]} {row[s]['full']['ndcg']:.4f}->{(row[s]['opt'] or {}).get('ndcg', float('nan')):.4f}" for s in SETS)
          + f"  mean4 {row['mean4']['full']:.4f}->{row['mean4']['opt'] if row['mean4']['opt'] is None else round(row['mean4']['opt'], 4)}")
print(json.dumps(out["checks"], indent=1, default=str))
