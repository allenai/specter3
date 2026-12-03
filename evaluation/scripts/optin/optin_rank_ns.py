"""(2026-11-30, user "do 4") Opt-in copies (collection v108, v4) of the long-context quote TEST set and the two long-query TEST sets, scored
exactly as optin_rank.py does (per-candidate scores of the full-set run restricted to the opt-in rows' candidates; ensemble = z-scored sum).
  quote_long_context / gpt_sol_6_1_labels_cached_test_500q_long_context  -> ..._test_500q_long_context_opt_in (license-gated: CC-BY / CC0 papers)
  lq_quote_test, lq_paper_test / pf_required_criteria_appended_v3_gpt_labels_500q (= collection `pf_required_criteria_appended_gpt_sol_6_1_labels_cached`)
      -> pf_required_criteria_appended_gpt_sol_6_1_labels_cached_opt_in, split test
The opt-in spec is the full set's own stored spec (pickled with its materialized payload) with the root swapped, so prompts, split and
eval mode are unchanged. Out: scratch/optin/results_rank_ns.json (same layout as results_rank.json)."""
import json, os, sys
import numpy as np
sys.path.insert(0, "/root/specter3-reranker-baseline")
from devfull import metrics
from devfull4 import materialize, specs
J = "/weka/aps/specter3/jev_decider"; NS = "/root/specterv3_development/scratch/newsets"
OUT = "/root/specterv3_development/scratch/optin"; OPT_CACHE = "/weka/aps/specter3/optin/cache"; FULL_CACHE = "/weka/aps/specter3/devfull4/cache"
O = "s3://ai2-s2-analytics/danyh/data_share/opt_in_filtered"
VLC = "gpt_sol_6_1_labels_cached_test_500q_long_context"; VLQ = "pf_required_criteria_appended_v3_gpt_labels_500q"
SETS = {   # task: (full variant, opt-in root, decider bundle or None)
    "quote_long_context": (VLC, f"{O}/{VLC}_opt_in/internal_quote/v4", "newsets_v81"),
    "lq_quote_test": (VLQ, f"{O}/pf_required_criteria_appended_gpt_sol_6_1_labels_cached_opt_in/internal_quote/v4", "lq500test"),   # 2026-12-01: deciders run (decider_lq_test.py)
    "lq_paper_test": (VLQ, f"{O}/pf_required_criteria_appended_gpt_sol_6_1_labels_cached_opt_in/internal_paper/v4", "lq500test"),
}
MODELS = ["zerank-2", "pplx-decider-27b-v0", "zr-dec-ens", "pplx-decider-flash-v0", "octen-4b", "qwen3-emb-4b", "harrier-0.6b", "qwen3-emb-0.6b",
          "octen-0.6b", "harrier-270m", "specter2-prx-l2", "specter2-prx-qry-l2", "scincl-l2", "scitbert-ci", "mxbai-large", "paecter",
          "patembed-large-allprompt", "patembed-large-noprompt", "denseon",
          "ladder-newL7r3t-mrl270-s1756", "ladder-newL7r3t-mrl06-s1756", "ladder-newL7r3t-mrl4b-s1756"]
FULL_SPEC = {}
_spec = specs.spec
specs.spec = lambda t, v: (dict(FULL_SPEC[t], variant=v, root=SETS[t][1].replace("s3://", ""), setting=None) if v.endswith("_opt_in") else _spec(t, v))


def dec_base(m, t):
    b = SETS[t][2]
    if not b: return None
    return (f"{J}/{b}_v0/v12-fp32/results/pplx-decider-27b-v0" if m == "pplx-decider-27b-v0"
            else f"{J}/{b}_flash_v0/flash12-fp32/results/pplx-decider-flash-v0")


def scores_of(m, t, v, n):
    if m == "zr-dec-ens":
        a, b = scores_of("zerank-2", t, v, n), scores_of("pplx-decider-27b-v0", t, v, n)
        z = lambda x: (x - x.mean()) / x.std() if x.std() > 0 else np.zeros_like(x)
        return [z(x.astype(float)) + z(y.astype(float)) for x, y in zip(a, b)]
    if m.startswith("pplx-decider"):
        base = dec_base(m, t)
        if base is None: raise FileNotFoundError(2, "no decider run", f"{m}/{t}")
        X = np.load(f"{base}__{t}__{v}_scores.npz"); s, o = X["margin"], X["offsets"]
    else:
        X = np.load(f"{NS}/scores/{m}__{t}__{v}.npz"); s, o = X["scores"], X["offsets"]
    assert len(o) == n + 1, (m, t, len(o), n)
    return [s[o[i]:o[i + 1]] for i in range(n)]


def stored(m, t, v):
    p = (f"{dec_base(m, t).replace(m, m + '-margin')}__{t}__{v}.json" if m.startswith("pplx-decider") and dec_base(m, t) else f"{NS}/results/{m}__{t}__{v}.json")
    return json.load(open(p))["metrics"]["ndcg@10"] if os.path.exists(p) else None


def rank_metrics(sc, n_pos, ens=False):
    if ens:
        gains = [1.0] * n_pos + [0.0] * (len(sc) - n_pos); idx = list(range(n_pos, len(sc))) + list(range(n_pos))
        return metrics.instance_metrics([gains[k] for k in sorted(idx, key=lambda k: sc[k], reverse=True)], all_gains=gains)
    return metrics.score_instance(list(map(float, sc)), n_pos)


def main():
    out = {}; os.makedirs(f"{OUT}/results_rank_rows", exist_ok=True)
    for t, (v, root, _) in SETS.items():
        materialize.CACHE_DIR = FULL_CACHE; full = materialize.load(t, v); FULL_SPEC[t] = full["spec"]
        vo = v + "_opt_in"; materialize.CACHE_DIR = OPT_CACHE; materialize.build(t, vo); opt = materialize.load(t, vo)
        ft, ot = full["texts"], opt["texts"]
        key = lambda inst, tx: (str(inst["qid"]), tx[inst["q"]], tuple(sorted(tx[p] for p in inst["pos"])))
        fidx = {}
        for i, inst in enumerate(full["instances"]):
            fidx.setdefault(key(inst, ft), []).append(i)
        match, unmatched = [], 0
        for inst in opt["instances"]:
            c = fidx.get(key(inst, ot))
            if not c: unmatched += 1; match.append(None); continue
            pos_t = [ot[p] for p in inst["pos"]]; neg_t = [ot[n] for n in inst["neg"]]; best = None
            for i in c:
                fi = full["instances"][i]; fc = {ft[x]: j for j, x in enumerate(fi["pos"] + fi["neg"])}
                sel = [fc.get(x) for x in pos_t + neg_t]
                if best is None or sum(j is None for j in sel) < sum(j is None for j in best[1]):
                    best = (i, sel, len(pos_t))
            match.append(best)
        miss = sum(1 for x in match if x and any(j is None for j in x[1]))
        info = dict(full_rows=len(full["instances"]), opt_rows=len(opt["instances"]), opt_queries=len({str(x["qid"]) for x in opt["instances"]}),
                    full_queries=len({str(x["qid"]) for x in full["instances"]}), unmatched_rows=unmatched, rows_with_unscored_candidates=miss,
                    opt_candidates=sum(len(x["pos"]) + len(x["neg"]) for x in opt["instances"]), split=opt["spec"].get("split"))
        print(f"[{t}] {info}", flush=True)
        out[t] = {"_info": info}
        for m in MODELS:
            try:
                S = scores_of(m, t, v, len(full["instances"]))
            except FileNotFoundError as e:
                print(f"  {m}: no scores ({e.filename})", flush=True); continue
            ens = m == "zr-dec-ens"
            fper = [rank_metrics(S[i], len(fi["pos"]), ens) for i, fi in enumerate(full["instances"])]
            okk = [k for k, x in enumerate(match) if x and all(j is not None for j in x[1])]
            oper = [rank_metrics(S[match[k][0]][match[k][1]], match[k][2], ens) for k in okk]
            st = stored(m, t, v)
            agg = lambda per: {k: float(np.mean([p[k] for p in per])) for k in ("ndcg@10", "mrr", "recall@1")}
            out[t][m] = dict(full=agg(fper), opt_in=agg(oper), n_full=len(fper), n_opt=len(oper), stored_full_ndcg10=st)
            ok = st is None or abs(st - out[t][m]["full"]["ndcg@10"]) < 1e-6
            print(f"  {m:30s} full {out[t][m]['full']['ndcg@10']:.4f} (stored {st if st is None else round(st, 4)}{'' if ok else ' MISMATCH'}) "
                  f"opt-in {out[t][m]['opt_in']['ndcg@10']:.4f}  n={len(oper)}", flush=True)
            json.dump([dict(qid=str(opt["instances"][k]["qid"]), **p) for k, p in zip(okk, oper)], open(f"{OUT}/results_rank_rows/{m}__{t}.json", "w"))
    json.dump(out, open(f"{OUT}/results_rank_ns.json", "w"), indent=1)


if __name__ == "__main__":
    main()
