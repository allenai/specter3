"""(2026-11-30, user "do 4": report scores on the opt-in release copies too, so readers can reproduce them from the released data.)
Ranking (500q TEST) scores of every test-table model on the opt-in copies (collection v108, `gpt_sol_6_1_labels_cached_test_500q_opt_in`
v4) of the Asta-derived test sets: quote, paper, statement, abstractive descriptions.
An opt-in copy keeps a subset of the rows (opted-in users, PII screen, shareability gate) and drops gated candidates inside kept rows;
nothing else changes. So each model's opt-in score is computed EXACTLY from its per-candidate scores on the full set (devfull4 SCORES npz;
deciders' *_scores.npz margins; the zerank + decider ensemble recomputed as z-scored sum, newsets/ens_v81.py): each opt-in row is matched
to its full-set row (qid + query text + positive texts) and ranked over the candidates the opt-in row keeps (matched by text), with the
harness's own metric (devfull.metrics.score_instance, ties against positives). Check: the same code on the full rows reproduces every
model's stored full-set nDCG@10. Any opt-in candidate without a full-set score is counted and reported (none expected).
Out: scratch/optin/results_rank.json  {set: {model: {full: {...}, opt_in: {...}}}} + per-row metrics in results_rank_rows/"""
import json, os, sys
import numpy as np
sys.path.insert(0, "/root/specter3-reranker-baseline"); sys.path.insert(0, "/root/specterv3_development/scratch/testlabels")
sys.path.insert(0, "/root/specterv3_development/scratch/cached500q")
import t500v81  # noqa: F401  (registers the test 500q tasks, incl. the Asta mirrors, in devfull4.specs)
from devfull import metrics
from devfull4 import materialize, specs
V = "gpt_sol_6_1_labels_cached_test_500q"; VO = V + "_opt_in"
OPT = "s3://ai2-s2-analytics/danyh/data_share/opt_in_filtered/gpt_sol_6_1_labels_cached_test_500q_opt_in"
SETS = {"quote": f"{OPT}/internal_quote/v4", "paper": f"{OPT}/internal_paper/v4", "statement": f"{OPT}/internal_statement/v4",
        "abstractive_descriptions": f"{OPT}/filtering_queue_abstractive_descriptions_v1/v4"}
T5 = "/weka/aps/specter3/devtest_t500"; J = "/weka/aps/specter3/jev_decider"
OUT = "/root/specterv3_development/scratch/optin"; OPT_CACHE = "/weka/aps/specter3/optin/cache"
MODELS = ["zerank-2", "pplx-decider-27b-v0", "zr-dec-ens", "pplx-decider-flash-v0", "octen-4b", "qwen3-emb-4b", "harrier-0.6b", "qwen3-emb-0.6b",
          "octen-0.6b", "harrier-270m", "specter2-prx-l2", "specter2-prx-qry-l2", "scincl-l2", "scitbert-ci", "mxbai-large", "paecter",
          "patembed-large-allprompt", "patembed-large-noprompt", "denseon",
          "ladder-newL7r3t-mrl270-s1756", "ladder-newL7r3t-mrl06-s1756", "ladder-newL7r3t-mrl4b-s1756"]
DEC = {"pplx-decider-27b-v0": f"{J}/t500v81_v0/v12-fp32/results/pplx-decider-27b-v0", "pplx-decider-flash-v0": f"{J}/t500v81_flash_v0/flash12-fp32/results/pplx-decider-flash-v0"}

_spec = specs.spec
specs.spec = lambda t, v: (dict(_spec(t, V), variant=VO, root=SETS[t].replace("s3://", "")) if v == VO else _spec(t, v))


def scores_of(m, t, n_inst):
    """-> list over full-set instances of np.array candidate scores (materialized order: positives first, then negatives)"""
    if m == "zr-dec-ens":
        a, b = scores_of("zerank-2", t, n_inst), scores_of("pplx-decider-27b-v0", t, n_inst)
        z = lambda x: (x - x.mean()) / x.std() if x.std() > 0 else np.zeros_like(x)
        return [z(x.astype(float)) + z(y.astype(float)) for x, y in zip(a, b)]
    if m in DEC:
        X = np.load(f"{DEC[m]}__{t}__{V}_scores.npz"); s, o = X["margin"], X["offsets"]
    else:
        X = np.load(f"{T5}/scores/{m}__{t}__{V}.npz"); s, o = X["scores"], X["offsets"]
    assert len(o) == n_inst + 1, (m, t, len(o), n_inst)
    return [s[o[i]:o[i + 1]] for i in range(n_inst)]


def rank_metrics(sc, n_pos, ens=False):
    if ens:   # newsets/ens_v81.py: ties against positives, instance_metrics over the gains
        gains = [1.0] * n_pos + [0.0] * (len(sc) - n_pos); idx = list(range(n_pos, len(sc))) + list(range(n_pos))
        return metrics.instance_metrics([gains[k] for k in sorted(idx, key=lambda k: sc[k], reverse=True)], all_gains=gains)
    return metrics.score_instance(list(map(float, sc)), n_pos)


def main():
    out = {}; os.makedirs(f"{OUT}/results_rank_rows", exist_ok=True)
    for t in SETS:
        materialize.CACHE_DIR = f"{T5}/cache"; full = materialize.load(t, V)
        materialize.CACHE_DIR = OPT_CACHE; materialize.build(t, VO); opt = materialize.load(t, VO)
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
            for i in c:   # duplicate (qid, query, positives) rows: take the full row that holds every opt-in candidate
                fi = full["instances"][i]; fc = {ft[x]: j for j, x in enumerate(fi["pos"] + fi["neg"])}
                sel = [fc.get(x) for x in pos_t + neg_t]
                if best is None or sum(j is None for j in sel) < sum(j is None for j in best[1]):
                    best = (i, sel, len(pos_t))
            match.append(best)
        miss = sum(1 for x in match if x and any(j is None for j in x[1]))
        info = dict(full_rows=len(full["instances"]), opt_rows=len(opt["instances"]), opt_queries=len({str(x["qid"]) for x in opt["instances"]}),
                    full_queries=len({str(x["qid"]) for x in full["instances"]}), unmatched_rows=unmatched, rows_with_unscored_candidates=miss,
                    opt_candidates=sum(len(x["pos"]) + len(x["neg"]) for x in opt["instances"]),
                    full_candidates_of_matched_rows=sum(len(full["instances"][x[0]]["pos"]) + len(full["instances"][x[0]]["neg"]) for x in match if x))
        print(f"[{t}] {info}", flush=True)
        out[t] = {"_info": info}
        for m in MODELS:
            try:
                S = scores_of(m, t, len(full["instances"]))
            except FileNotFoundError as e:
                print(f"  {m}: no scores ({e.filename})", flush=True); continue
            ens = m == "zr-dec-ens"
            fper = [rank_metrics(S[i], len(fi["pos"]), ens) for i, fi in enumerate(full["instances"])]
            okk = [k for k, x in enumerate(match) if x and all(j is not None for j in x[1])]
            oper = [rank_metrics(S[match[k][0]][match[k][1]], match[k][2], ens) for k in okk]
            stored = None
            rp = f"{T5}/results/{m}__{t}__{V}.json" if m not in DEC else f"{DEC[m].replace(m, m + '-margin')}__{t}__{V}.json"
            if os.path.exists(rp):
                stored = json.load(open(rp))["metrics"]["ndcg@10"]
            agg = lambda per: {k: float(np.mean([p[k] for p in per])) for k in ("ndcg@10", "mrr", "recall@1")}
            out[t][m] = dict(full=agg(fper), opt_in=agg(oper), n_full=len(fper), n_opt=len(oper), stored_full_ndcg10=stored)
            ok = stored is None or abs(stored - out[t][m]["full"]["ndcg@10"]) < 1e-6
            print(f"  {m:30s} full {out[t][m]['full']['ndcg@10']:.4f} (stored {stored if stored is None else round(stored, 4)}{'' if ok else ' MISMATCH'}) "
                  f"opt-in {out[t][m]['opt_in']['ndcg@10']:.4f}  n={len(oper)}", flush=True)
            json.dump([dict(qid=str(opt["instances"][k]["qid"]), **p) for k, p in zip(okk, oper)], open(f"{OUT}/results_rank_rows/{m}__{t}.json", "w"))
    json.dump(out, open(f"{OUT}/results_rank.json", "w"), indent=1)


if __name__ == "__main__":
    main()
