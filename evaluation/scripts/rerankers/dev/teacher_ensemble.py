"""Offline teacher comparison: zerank-2 vs pplx-decider-27b-v0 (no prompt, noul margin) vs two per-query ensembles of their saved
per-candidate scores, on the GPT-6.1 labels 500q sets and the page's GPT-label sets (GPT-6.1 high; GPT-5.6 for mdcr / healthver / mesh;
gsrm r2). Ensembles: rank average (each teacher's within-query rank, averaged) and z-score average (each teacher's scores standardised
within the query, averaged). Every column uses the same metric with ties broken AGAINST the positives (decider_eval._ranked), so the
single-teacher rows reproduce their published values up to ties. -> meta/teacher_ensemble.json"""
import json, sys
import numpy as np
from scipy.stats import rankdata
sys.path.insert(0, "/root/specter3-reranker-baseline")
from devfull import metrics

V = "gpt_sol_6_1_labels_cached_500q"
GPT56 = {"mdcr", "healthver", "mesh_filtered_dev_in", "mesh_filtered_dev_out"}
D = "/weka/aps/specter3/jev_decider"
page = open("/root/specterv3_development/scratch/headroom_page/specter3_variant_headroom_v71a.html").read()
i = page.index("const D = "); j = page.index("\n", i); PD = json.loads(page[i + 10:j].rstrip(";"))
status = {r["task"]: r["status"] for r in PD["rows"] if r["variant"] == "filtered"}
pub = {(r["task"], r["variant"]): r["m"] for r in PD["rows"]}


def ranked(s, n):
    gains = [1.0] * n + [0.0] * (len(s) - n)
    idx = list(range(n, len(s))) + list(range(n))
    return [gains[k] for k in sorted(idx, key=lambda k: s[k], reverse=True)], gains


def z(x):
    sd = x.std(); return (x - x.mean()) / sd if sd > 0 else np.zeros_like(x)


def run(set_name, tasks):
    out = {}
    for t, zpath, dpath, pubkey in tasks:
        Z = np.load(zpath); X = np.load(dpath)
        zo, xo = Z["offsets"], X["offsets"]; assert np.array_equal(zo, xo), (set_name, t)
        zs, xs, npos = Z["scores"].astype(np.float64), X["margin"].astype(np.float64), Z["n_pos"]
        cols = {"zerank-2": [], "decider": [], "rank-avg": [], "z-avg": []}
        for k in range(len(npos)):
            a, b = zs[zo[k]:zo[k + 1]], xs[xo[k]:xo[k + 1]]
            for name, sc in (("zerank-2", a), ("decider", b), ("rank-avg", rankdata(a) + rankdata(b)), ("z-avg", z(a) + z(b))):
                r, g = ranked(list(sc), int(npos[k])); cols[name].append(metrics.instance_metrics(r, all_gains=g)["ndcg@10"])
        out[t] = {c: float(np.mean(v)) for c, v in cols.items()}
        if pubkey in pub:
            out[t]["published_zerank"] = pub[pubkey]["zerank-2"]["ndcg@10"]
            out[t]["published_decider"] = (pub[pubkey].get("pplx-decider-27b-v0") or {}).get("ndcg@10")
        print(f"[{set_name}] {t:30s} " + " ".join(f"{c} {v:.4f}" for c, v in out[t].items() if v is not None), flush=True)
    return out


c500 = [(t, f"/root/specterv3_development/scratch/cached500q/scores/zerank-2__{t}__{V}.npz",
         f"{D}/c500_v0/v12-fp32/results/pplx-decider-27b-v0__{t}__{V}_scores.npz", (t, V)) for t in sorted(status) if t != "claim_evidence"]
gpt = []
for t in sorted(status):
    if t == "claim_evidence": continue
    v = "gpt_sol_5_6_filtered" if t in GPT56 else "gpt_sol_6_1_high_filtered"
    rv = "gpt_sol_6_1_high_filtered_r2" if t == "gsrm" else v
    zp = (f"/root/specterv3_development/scratch/v67/scores/zerank-2__gsrm__{rv}.npz" if t == "gsrm"
          else f"/weka/aps/specter3/devfull4/scores/zerank-2__{t}__{v}.npz")
    gpt.append((t, zp, f"{D}/page_gpt_v0/v12-fp32/results/v12-fp32-noul__{t}__{rv}_scores.npz", (t, v)))
R = {"500q": run("500q", c500), "gpt_labels": run("gpt_labels", gpt)}
json.dump(R, open("/root/specterv3_development/scratch/cached500q/meta/teacher_ensemble.json", "w"), indent=1)
for s, res in R.items():
    print(f"\n== {s}")
    for grp, f in (("trained", lambda t: status[t] == "trained"), ("held out", lambda t: status[t] != "trained"), ("all", lambda t: True)):
        ts = [t for t in res if f(t)]
        print(f"  {grp:9s} ({len(ts):2d}) " + "  ".join(f"{c} {np.mean([res[t][c] for t in ts]):.4f}" for c in ("zerank-2", "decider", "rank-avg", "z-avg"))
              + f"  | per-task best teacher {np.mean([max(res[t]['zerank-2'], res[t]['decider']) for t in ts]):.4f}")
