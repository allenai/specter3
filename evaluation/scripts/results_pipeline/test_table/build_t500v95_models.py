"""(2026-11-26) Incremental update of data_v95/test500q.json + t500_progress.json for the given model columns only (the full
build_t500v95.py rereads every model's results from weka, ~1 h on a slow day). Same rows / CIs as main() in build_t500v95.py.
Usage: build_t500v95_models.py <model column> [<model column> ...]"""
import json, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import build_t500v95 as v


def rows_for(m):
    label, fam, _ = v.b.MODELS[m]; rows = []; done = done_prx = 0
    for s, jobs in v.SETS.items():
        if not all(os.path.exists(v.path(m, t, vv)) for t, vv in jobs): continue
        pi = []
        for t, vv in jobs:
            for x in json.load(open(v.path(m, t, vv)))["per_instance"]: pi.append({**x, "qid": f"{t}|{x['qid']}"})
        qids = [x["qid"] for x in pi]; lo, hi = v.boot([x["ndcg@10"] for x in pi], qids)
        done += s not in v.PRX; done_prx += s in v.PRX
        mean = lambda k: round(float(np.mean([x[k] for x in pi])), 4)
        rows.append(dict(set=s, set_label=v.LABEL.get(s, s.replace("_", " ")), subgroup=v.subgroup(s), model=m, model_label=label, family=fam,
                         ndcg10=mean("ndcg@10"), mrr=mean("mrr"), recall1=mean("recall@1"), ci_lo=round(lo, 4), ci_hi=round(hi, 4),
                         n_instances=len(pi), n_queries=len(set(qids))))
    prog = dict(model=m, model_label=label, sets_done=done, sets=len(v.SETS) - len(v.PRX), prx_done=done_prx, prx_sets=len(v.PRX))
    return rows, prog


if __name__ == "__main__":
    ms = sys.argv[1:]; R = json.load(open(f"{v.OUT}/test500q.json")); P = json.load(open(f"{v.OUT}/t500_progress.json"))
    for m in ms:
        rows, prog = rows_for(m)
        R = [r for r in R if r["model"] != m] + rows; P = [p for p in P if p["model"] != m] + [prog]
        print(m, len(rows), "sets", prog, flush=True)
    for name, data in (("test500q", R), ("t500_progress", P)):
        json.dump(data, open(f"{v.OUT}/{name}.json.tmp", "w")); os.replace(f"{v.OUT}/{name}.json.tmp", f"{v.OUT}/{name}.json")
