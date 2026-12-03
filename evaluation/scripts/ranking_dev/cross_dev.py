"""(2026-11-27) Cross-model (compatibility) DEV eval for the compatible-0.6B arm (ladder_newL7r3t_compat): queries from one model, documents
from the other, scored from the checkpoints' dev embedding caches (hr_eval.py setup: ladder prompt format, st-symnone; no re-encoding).
Rows per set (nDCG@10, every row, as the dev harness):
  T-T      SPECTER3-large queries vs SPECTER3-large documents, both cut to the first 1,024 dims and renormalised (upper reference)
  S-S      the compatible 0.6B on its own (= its dev harness score)
  Sq-Td    compatible-0.6B queries vs SPECTER3-large documents (first 1,024 dims)   <- the use case: a 4B index searched with 0.6B queries
  Tq-Sd    SPECTER3-large queries (first 1,024 dims) vs compatible-0.6B documents (the reverse)
  Bq-Td / Tq-Bd   the same with SPECTER3-base mapped onto SPECTER3-large's first 1,024 dims by an orthogonal Procrustes rotation, the
           zero-training baseline (keeps SPECTER3-base's own cosines). The rotation is fitted on the (SPECTER3-base, SPECTER3-large) embeddings
           of the queries and documents of the 24 main dev sets, leaving out the set being scored (sets outside those 24: all 24).
Usage: cross_dev.py   -> results/cross_dev/cross_dev.json"""
import json, os, sys
import numpy as np
sys.path.insert(0, "/root/specter3-reranker-baseline"); sys.path.insert(0, "/root/specterv3_development/scratch/cached500q")
sys.path.insert(0, "/root/specterv3_development/scratch/newsets")
import c500, octen  # noqa: F401
from devfull import metrics
from devfull.run import _agg_top3
from devfull4 import cache, run, materialize
C500_ROOT = cache.ROOT          # the main sets' cache; importing run_lq / run_new below moves cache.ROOT
import run_lq, run_new  # noqa: F401
SYM = {"citations_mix5_dev_in", "citations_mix5_dev_out", "patent_citations_mix5_dev_in", "patent_citations_mix5_dev_out", "statement",
       "mdcr", "mesh_filtered_dev_in", "mesh_filtered_dev_out", "gsrm", "s2and_author_disambiguation_v2"}   # = hr_eval.SYM
_prefixes, _resolve = run._prefixes, run.resolve
run._prefixes = lambda spec, mspec: ("", "") if mspec.get("symnone") and spec["task"] in SYM else _prefixes(spec, mspec)
def _res(c):
    if c.startswith("st-symnone:"):
        short, m = _resolve("st:" + c[len("st-symnone:"):]); return short, {**m, "symnone": True}
    return _resolve(c)
run.resolve = _res
R = "/weka/aps/specter3/ladder/runs"
MODELS = {"T": f"st-symnone:ladder-newL7r3t-mrl4b-s1756={R}/ladder_newL7r3t_mrl_4b/checkpoint-1756",
          "S": f"st-symnone:ladder-newL7r3t-compat-s500={R}/ladder_newL7r3t_compat/checkpoint-500",
          "B": f"st-symnone:ladder-newL7r3t-mrl06-s1756={R}/ladder_newL7r3t_mrl/checkpoint-1756"}
D = 1024
GROUPS = [("c500", None, c500.JOBS),
          ("lq", "/weka/aps/specter3/devfull4/scorecache_lq500", run_lq.JOBS["lq"]),
          ("s2and", "/weka/aps/specter3/devfull4/scorecache_v78new", run_new.JOBS["s2and2"]),
          ("lc", "/weka/aps/specter3/devfull4/scorecache_v78new", run_new.JOBS["lc"])]
OUT = "/root/specterv3_development/scratch/finalpage/results/cross_dev"; os.makedirs(OUT, exist_ok=True)
nz = lambda x: x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-12)
DEFAULT_ROOT = C500_ROOT


def load_group(root, jobs):
    """{task: (is_list, [instance dicts with q/docs per model, first D dims, renormalised])}"""
    cache.ROOT = root
    specs = {k: run.resolve(c) for k, c in MODELS.items()}
    stores = {k: cache.Store(s[0]) for k, s in specs.items()}
    out = {}
    for t, v in jobs:
        data = materialize.load(t, v); is_list = data["spec"]["eval_type"] == "list"
        lays = {k: run._inputs(data, specs[k][1], is_list, False)[1] for k in MODELS}
        inst = []
        for j, i in enumerate(data["instances"]):
            e = dict(qid=i["qid"], n_pos=len(i["pos"]))
            for k in MODELS:
                lay = lays[k][j]; st = stores[k]
                q = np.asarray(st.get(lay[1]), np.float32)[:, :D]; rows = [nz(np.asarray(st.get(r), np.float32)[:, :D]) for r in lay[2]]
                e[k] = (nz(q), rows)
            inst.append(e)
        out[t] = (is_list, inst); print(f"loaded {t} ({len(inst)} rows)", flush=True)
    cache.ROOT = DEFAULT_ROOT
    return out


def score(is_list, q, rows):
    Dm = np.concatenate(rows); sim = q @ Dm.T; ends = np.cumsum([len(r) for r in rows])
    return [_agg_top3(sim[:, e - len(r):e]) for r, e in zip(rows, ends)] if is_list else sim[0].tolist()


def main():
    sets = {}
    for g, root, jobs in GROUPS:
        for t, x in load_group(root if g != "c500" else DEFAULT_ROOT, jobs).items(): sets[t] = (g, *x)
    # Procrustes statistics per main set: M_t = sum over queries and documents of B^T T (queries and documents weighted equally)
    M = {}
    for t, (g, _, inst) in sets.items():
        if g != "c500": continue
        Bq = np.concatenate([i["B"][0] for i in inst]); Tq = np.concatenate([i["T"][0] for i in inst])
        Bd = np.concatenate([d for i in inst for d in i["B"][1]]); Td = np.concatenate([d for i in inst for d in i["T"][1]])
        M[t] = Bq.T.astype(np.float64) @ Tq / len(Bq) + Bd.T.astype(np.float64) @ Td / len(Bd)
    res = {}
    for t, (g, is_list, inst) in sets.items():
        U, _, Vt = np.linalg.svd(sum(m for k, m in M.items() if k != t)); Rp = (U @ Vt).astype(np.float32)
        rows = {k: [] for k in ("T-T", "S-S", "Sq-Td", "Tq-Sd", "Bq-Td", "Tq-Bd")}
        for i in inst:
            (tq, td), (sq, sd), (bq, bd) = i["T"], i["S"], i["B"]
            bq_r = nz(bq @ Rp); bd_r = [nz(d @ Rp) for d in bd]
            for k, (q, docs) in (("T-T", (tq, td)), ("S-S", (sq, sd)), ("Sq-Td", (sq, td)), ("Tq-Sd", (tq, sd)), ("Bq-Td", (bq_r, td)), ("Tq-Bd", (tq, bd_r))):
                m = metrics.score_instance(score(is_list, q, docs), i["n_pos"]); rows[k].append((i["qid"], m["ndcg@10"]))
        res[t] = {k: dict(ndcg=float(np.mean([x[1] for x in v])), qid=[x[0] for x in v], per=[x[1] for x in v]) for k, v in rows.items()}
        print(f"{t}: " + " ".join(f"{k} {res[t][k]['ndcg']:.4f}" for k in rows), flush=True)
    json.dump(res, open(f"{OUT}/cross_dev.json", "w"))
    print("MEAN " + " ".join(f"{k} {np.mean([res[t][k]['ndcg'] for t in res]):.4f}" for k in res[next(iter(res))]) + f"  ({len(res)} sets)", flush=True)


main()
