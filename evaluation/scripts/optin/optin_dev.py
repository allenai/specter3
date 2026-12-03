"""(2026-12-01, user: "do we have the required eval results on the opt in variants to replace everywhere as the main results?")
Opt-in copies (collection v108/v112, `*_opt_in` v4) of the seven Asta-derived DEV sets, scored for every dev-side column of the results page
(dev baselines, final models, ladder steps, every DECISIONS a/b column) exactly as optin_rank.py / optin_rank_ns.py score the test sets:
the full-set run's stored per-candidate scores restricted to the candidates each opt-in row keeps (rows matched by qid + query text +
positive texts; ensemble = per-instance z-scored sum, as cached500q/ens500.py), ranked with the harness's own metric. CPU only.
  quote, paper, statement, abstractive_descriptions / gpt_sol_6_1_labels_cached_500q -> gpt_sol_6_1_labels_cached_500q_opt_in
  quote_long_context / gpt_sol_6_1_labels_cached_500q_long_context -> ..._long_context_opt_in (licence-gated: CC-BY / CC0 papers)
  lq_quote, lq_paper / pf_required_criteria_appended_v3_gpt_labels_500q -> pf_required_criteria_appended_gpt_sol_6_1_labels_cached_opt_in (split dev)
Opt-in spec = the full set's stored spec with the root swapped (prompts, split, eval mode unchanged; tag lookup off: the quote tag slices
are carried over from the matched full rows). Check: the same code on the full rows must reproduce every stored full-set nDCG@10.
Out: scratch/optin/results_dev/<model>__<task>__<full variant>.json  (same layout as the dev result files: metrics, per_instance with qid,
     tag_subsets for quote / LC quote, plus n_full, full_recomputed_ndcg10, stored_full_ndcg10) -> point build_data.dev_path here for the
     seven sets to get every dev table / decision on the opt-in copies.
     scratch/optin/results_dev.json  {task: {_info, model: {full, opt_in, n_full, n_opt, stored_full_ndcg10}}}
Usage: optin_dev.py [model ...]   (default: every dev-side column in finalpage/data.json)"""
import json, os, sys
import numpy as np
sys.path.insert(0, "/root/specter3-reranker-baseline")
from devfull import metrics
from devfull4 import materialize, specs
S = "/root/specterv3_development/scratch"; C5 = f"{S}/cached500q"; NS = f"{S}/newsets"; J = "/weka/aps/specter3/jev_decider"
OUT = f"{S}/optin"; OPT_CACHE = "/weka/aps/specter3/optin/cache"; FULL_CACHE = "/weka/aps/specter3/devfull4/cache"
O = "s3://ai2-s2-analytics/danyh/data_share/opt_in_filtered"
V5 = "gpt_sol_6_1_labels_cached_500q"; VLC = f"{V5}_long_context"; VLQ = "pf_required_criteria_appended_v3_gpt_labels_500q"
OLQ = f"{O}/pf_required_criteria_appended_gpt_sol_6_1_labels_cached_opt_in"
SETS = {   # task: (full variant, opt-in root, store: c5|ns, decider bundle)
    "quote": (V5, f"{O}/{V5}_opt_in/internal_quote/v4", "c5", "c500"),
    "paper": (V5, f"{O}/{V5}_opt_in/internal_paper/v4", "c5", "c500"),
    "statement": (V5, f"{O}/{V5}_opt_in/internal_statement/v4", "c5", "c500"),
    "abstractive_descriptions": (V5, f"{O}/{V5}_opt_in/filtering_queue_abstractive_descriptions_v1/v4", "c5", "c500"),
    "quote_long_context": (VLC, f"{O}/{VLC}_opt_in/internal_quote/v4", "ns", "newsets"),
    "lq_quote": (VLQ, f"{OLQ}/internal_quote/v4", "ns", "lq500"),
    "lq_paper": (VLQ, f"{OLQ}/internal_paper/v4", "ns", "lq500"),
}
DEC = {"pplx-decider-27b-v0": ("", "v12-fp32"), "pplx-decider-flash-v0": ("_flash", "flash12-fp32")}
FULL_SPEC = {}; TAGIDS = {}
_spec = specs.spec
specs.spec = lambda t, v: (dict(FULL_SPEC[t], variant=v, root=SETS[t][1].replace("s3://", ""), setting=None, tag=None) if v.endswith("_opt_in") else _spec(t, v))
z = lambda x: (x - x.mean()) / x.std() if x.std() > 0 else np.zeros_like(x)


def models_default():
    d = json.load(open(f"{S}/finalpage/data.json"))
    ms = [r["col"] for r in d["dev"]] + [r["col"] for r in d["dev_final"]] + [r["col"] for r in d["ladder"]]
    for r in d["decisions"]: ms += [r["a"], r["b"]]
    return list(dict.fromkeys(ms))


def dec_base(m, t):
    fl, tag = DEC[m]; return f"{J}/{SETS[t][3]}{fl}_v0/{tag}/results/{m}"


def score_path(m, t):
    v, _, st, _ = SETS[t]
    if m in DEC: return f"{dec_base(m, t)}__{t}__{v}_scores.npz"
    return f"{C5 if st == 'c5' else NS}/scores/{m}__{t}__{v}.npz"


def result_path(m, t):
    v, _, st, _ = SETS[t]
    if m in DEC: return f"{dec_base(m, t).replace(m, m + '-margin')}__{t}__{v}.json"
    return f"{C5 if st == 'c5' else NS}/results/{m}__{t}__{v}.json"


def scores_of(m, t, n):
    if m == "zr-dec-ens":
        a, b = scores_of("zerank-2", t, n), scores_of("pplx-decider-27b-v0", t, n)
        return [z(x.astype(float)) + z(y.astype(float)) for x, y in zip(a, b)]
    X = np.load(score_path(m, t)); s, o = (X["margin"] if m in DEC else X["scores"]), X["offsets"]
    assert len(o) == n + 1, (m, t, len(o), n)
    return [s[o[i]:o[i + 1]] for i in range(n)]


def rank_metrics(sc, n_pos, ens=False):
    if ens:   # ens500.py: ties against positives, instance_metrics over the gains
        gains = [1.0] * n_pos + [0.0] * (len(sc) - n_pos); idx = list(range(n_pos, len(sc))) + list(range(n_pos))
        return metrics.instance_metrics([gains[k] for k in sorted(idx, key=lambda k: sc[k], reverse=True)], all_gains=gains)
    return metrics.score_instance(list(map(float, sc)), n_pos)


def match_rows(full, opt):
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
        for i in c:   # duplicate (qid, query, positives) rows: the full row that holds every opt-in candidate
            fi = full["instances"][i]; fc = {ft[x]: j for j, x in enumerate(fi["pos"] + fi["neg"])}
            sel = [fc.get(x) for x in pos_t + neg_t]
            if best is None or sum(j is None for j in sel) < sum(j is None for j in best[1]):
                best = (i, sel, len(pos_t))
        match.append(best)
    return match, unmatched


def main(models):
    os.makedirs(f"{OUT}/results_dev", exist_ok=True)
    summ = json.load(open(f"{OUT}/results_dev.json")) if os.path.exists(f"{OUT}/results_dev.json") else {}
    for t, (v, root, st, _) in SETS.items():
        materialize.CACHE_DIR = FULL_CACHE; full = materialize.load(t, v); FULL_SPEC[t] = full["spec"]
        vo = v + "_opt_in"; materialize.CACHE_DIR = OPT_CACHE
        if t != "quote_long_context":   # long-context: whole-paper payload from optin_lc_build_dev.py (as the full set), not the passage records
            materialize.build(t, vo)
        opt = materialize.load(t, vo)
        assert opt["spec"]["split"] == full["spec"]["split"] == "dev", (t, opt["spec"]["split"])
        match, unmatched = match_rows(full, opt)
        fs_ = full["spec"]
        if fs_.get("tag"):
            from devfull4 import run as _run
            TAGIDS[t] = (fs_["tag"]["name"], set(map(str, _run._tag_ids(fs_["tag"], fs_["setting"], fs_["split"]))))
        okk = [k for k, x in enumerate(match) if x and all(j is not None for j in x[1])]
        info = dict(full_rows=len(full["instances"]), opt_rows=len(opt["instances"]), full_queries=len({str(x["qid"]) for x in full["instances"]}),
                    opt_queries=len({str(x["qid"]) for x in opt["instances"]}), unmatched_rows=unmatched, rows_with_unscored_candidates=len(match) - unmatched - len(okk),
                    opt_candidates=sum(len(x["pos"]) + len(x["neg"]) for x in opt["instances"]),
                    full_candidates_of_matched_rows=sum(len(full["instances"][x[0]]["pos"]) + len(full["instances"][x[0]]["neg"]) for x in match if x),
                    split="dev", opt_root=root)
        print(f"[{t}] {info}", flush=True)
        summ.setdefault(t, {})["_info"] = info
        for m in models:
            if not os.path.exists(result_path(m, t)):
                print(f"  {m:40s} no full-set result", flush=True); continue
            try:
                Sc = scores_of(m, t, len(full["instances"]))
            except FileNotFoundError as e:
                print(f"  {m:40s} NO SCORES ({e.filename})", flush=True); summ[t][m] = dict(missing="no per-candidate scores"); continue
            ens = m == "zr-dec-ens" or m in DEC; R = json.load(open(result_path(m, t)))   # deciders + ensemble: ties AGAINST positives (decider_eval._ranked)
            fper = [rank_metrics(Sc[i], len(fi["pos"]), ens) for i, fi in enumerate(full["instances"])]
            # instance order / qids of the stored file must be the materialized order
            assert [str(x["qid"]) for x in R["per_instance"]] == [str(x["qid"]) for x in full["instances"]], (m, t, "qid order")
            stored = R["metrics"]["ndcg@10"]; fre = float(np.mean([p["ndcg@10"] for p in fper]))
            oper = [dict(rank_metrics(Sc[match[k][0]][match[k][1]], match[k][2], ens), qid=str(opt["instances"][k]["qid"]), full_row=int(match[k][0]))
                    for k in okk]
            keys = [k for k in oper[0] if k not in ("qid", "full_row")]
            res = {kk: vv for kk, vv in R.items() if kk not in ("per_instance", "metrics", "tag_subsets", "n_instances", "data_stats")}
            res.update(variant_full=v, variant=vo, source=root.replace("s3://", ""), n_instances=len(oper), n_full=len(fper),
                       full_recomputed_ndcg10=fre, stored_full_ndcg10=stored, opt_info=info,
                       metrics={kk: float(np.mean([p[kk] for p in oper])) for kk in keys}, per_instance=oper)
            if TAGIDS.get(t) is not None:   # quote tag slice (devfull4.run tag_subsets), same tag ids as the full run
                name, ids = TAGIDS[t]; pp = [p for p in oper if p["qid"] in ids]
                res["tag_subsets"] = {name: dict(n_instances=len(pp), n_queries=len({p["qid"] for p in pp}),
                                                 metrics={kk: float(np.mean([p[kk] for p in pp])) for kk in keys} if pp else None)}
            json.dump(res, open(f"{OUT}/results_dev/{m}__{t}__{v}.json", "w"))
            ok = abs(stored - fre) < 1e-6
            summ[t][m] = dict(full={kk: float(np.mean([p[kk] for p in fper])) for kk in ("ndcg@10", "mrr", "recall@1")},
                              opt_in={kk: res["metrics"][kk] for kk in ("ndcg@10", "mrr", "recall@1")}, n_full=len(fper), n_opt=len(oper),
                              stored_full_ndcg10=stored, reproduced=ok)
            print(f"  {m:40s} full {fre:.4f} (stored {stored:.4f}{'' if ok else ' MISMATCH'}) opt-in {res['metrics']['ndcg@10']:.4f} n={len(oper)}", flush=True)
        json.dump(summ, open(f"{OUT}/results_dev.json", "w"), indent=1)


if __name__ == "__main__":
    main(sys.argv[1:] or models_default())
