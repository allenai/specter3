"""(2026-11-25, user) Compression results on the TEST sets (no design decision: test only). From each model's cached float test embeddings
(no re-encoding; same content keys as its test eval), for every MRL size d of the model:
  float  : first d dims, renormalised, cosine (as dims500.py)
  bin    : sign of the first d dims (+1 / -1, 0 -> +1), ranked by Hamming distance (as binary500.py)
  rescore: float query (first d dims) . document bits as +1 / -1 (as prod500.py --rescore): binary index, full-precision query
Same instances / metrics / tie rule as the float eval (devfull metrics.score_instance; list sets: top-3 aggregation, the dev-chosen one).
Our checkpoints in the ladder format (no prompt on symmetric sets, test_eval_ckpt.SYM_TEST), baselines as on the page.
Usage: compress_test.py <v81|prx|extra|lq> <name> <dims csv> [<ckpt dir>]   -> results/compress/<name>__<variant>__<task>.json + a summary line"""
import json, os, sys
import numpy as np
GROUP, NAME, DIMS = sys.argv[1], sys.argv[2], [int(x) for x in sys.argv[3].split(",")]
CKPT = sys.argv[4] if len(sys.argv) > 4 else None
sys.argv = [sys.argv[0]]
sys.path.insert(0, "/root/specterv3_development/scratch/testlabels"); sys.path.insert(0, "/root/specterv3_development/scratch/cached500q")
sys.path.insert(0, "/root/specterv3_development/scratch/newsets"); sys.path.insert(0, "/root/specterv3_development/scratch/mxbai")
if GROUP == "v81":
    import run_t500v81, t500v81  # noqa: F401
    JOBS = t500v81.JOBS; CONF = run_t500v81.config
elif GROUP == "prx":
    import run_t500v95, t500v95, run_t500v81  # noqa: F401
    JOBS = t500v95.JOBS_PRX; CONF = run_t500v81.config
elif GROUP == "lq":   # 2026-12-01 (user): long-query quote / paper join the main test table; as newsets/run_lq_test.py (cache scorecache_lq500)
    import c500, octen  # noqa: F401
    import build_sets_lq_test
    from devfull4 import cache as _c
    build_sets_lq_test.register(); _c.ROOT = "/weka/aps/specter3/devfull4/scorecache_lq500"
    JOBS = [("lq_quote_test", build_sets_lq_test.V), ("lq_paper_test", build_sets_lq_test.V)]
    from run500 import config as _cfg5
    def CONF(m):
        q5 = f"/root/specterv3_development/scratch/cached500q/results/{m}__quote__gpt_sol_6_1_labels_cached_500q.json"
        return json.load(open(q5))["config_arg"] if os.path.exists(q5) else _cfg5(m)
else:
    import run_new  # noqa: F401
    JOBS = run_new.JOBS["s2and2test"] + run_new.JOBS["lctest"]
    from run500 import config as CONF
from devfull import models, metrics
from devfull.run import _agg_top3
from devfull4 import run, cache, materialize
if GROUP not in ("extra", "lq"):
    import patent_models  # noqa: F401
if NAME == "mxbai-large":
    import mxbai_reg  # noqa: F401

SYM_TEST = {"citations_mix5_test_in", "citations_mix5_test_out", "patent_citations_mix5_test_in", "patent_citations_mix5_test_out", "statement",
            "s2and_author_disambiguation_v2", "mdcr", "mesh_filtered_test_in", "mesh_filtered_test_out",
            "scidocs", "relish", "lrbench_pc", "lrbench_rc", "patenteb_retrieval_in", "patenteb_retrieval_out", "patenteb_retrieval_mixed",
            "patrepeval_patent_cite", "patrepeval_patent_paper_citation", "patrepeval_paper_patent_retrieval", "patrepeval_ppp_paper_patent",
            "patrepeval_pqr_patent_paper", "patrepeval_pqr_paper_patent",
            "patrepeval_same_inventor", "patrepeval_same_initial_assignee", "patrepeval_patent_cocite", "patrepeval_papers_cocite",
            "patrepeval_assignee_patent_match"}   # 2026-12-01: v110 Assignee 500q (list-scored)
_prefixes, _resolve = run._prefixes, run.resolve
run._prefixes = lambda spec, mspec: ("", "") if mspec.get("symnone") and spec["task"] in SYM_TEST else _prefixes(spec, mspec)


def _res(c):
    if c.startswith("st-symnone:"):
        short, m = _resolve("st:" + c[len("st-symnone:"):]); return short, {**m, "symnone": True}
    return _resolve(c)


run.resolve = _res
if CKPT:
    CFG = f"st-symnone:{NAME}={CKPT}" if GROUP != "extra" else f"st:{NAME}={CKPT}"   # extra (s2and v2 / LC quote) ran as test_eval_ckpt's extra group
    if GROUP == "extra":   # test_eval_ckpt: s2and v2 is symmetric there too (no prompt) -> st-symnone keys
        CFG = f"st-symnone:{NAME}={CKPT}"
    if GROUP == "lq":      # run_lq_test.py: st:<name>=<ckpt> (both sets asymmetric: the task prompt)
        CFG = f"st:{NAME}={CKPT}"
elif NAME == "mxbai-large":
    CFG = "mxbai-large"
else:
    CFG = CONF(NAME)
OUT = "/root/specterv3_development/scratch/finalpage/results/compress"; os.makedirs(OUT, exist_ok=True)


def variants(Qf, D):
    """Qf: [nq, full] float query rows; D: [nd, full] float docs -> {variant: [nq, nd] scores}"""
    out = {}
    nz = lambda x: x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)
    for d in DIMS:
        q, x = Qf[:, :d], D[:, :d]
        full = d >= Qf.shape[1]
        if full:   # full size: exactly the harness's float scoring (raw dot product of the stored vectors, or cosine if the model scores by cosine)
            out[f"float{d}"] = (nz(q) @ nz(x).T) if ms.get("score") == "cos" else q @ x.T
        else:      # truncated: renormalise (as dims500.py)
            out[f"float{d}"] = nz(q) @ nz(x).T
        sq, sx = np.where(q >= 0, 1.0, -1.0), np.where(x >= 0, 1.0, -1.0)
        out[f"bin{d}"] = sq @ sx.T                       # = d - 2 * hamming: same order as Hamming distance
        out[f"rescore{d}"] = q @ sx.T                    # float query . binary document
    return out


short, ms = run.resolve(CFG); store = cache.Store(short)
# 2026-11-25: the baselines' original 17 test sets were embedded into the shared page cache (devfull2/scorecache), not the group cache:
# missing keys are pulled from there by a targeted key scan (only the needed vectors are loaded), as haystack/hay_eval.reuse_targeted.
EXTRA_VEC = {}
def _fallback(want):
    import glob as _g
    dd = os.path.join("/weka/aps/specter3/devfull2/scorecache", short.replace("/", "_")); found = {}
    for f in sorted(_g.glob(f"{dd}/*.npz")):
        if len(found) == len(want): break
        z = np.load(f); ks = z["keys"]; rows = [i for i, k in enumerate(ks) if (b_ := k.tobytes()) in want and b_ not in found]
        if rows:
            v = z["vals"]
            for i in rows: found[ks[i].tobytes()] = np.asarray(v[i], np.float32)
    return found
_get = store.get
def _get_any(keys):
    miss = [k for k in keys if k not in store.index]
    if not miss: return _get(keys)
    return np.stack([EXTRA_VEC[k] if k in EXTRA_VEC else _get([k])[0] for k in keys])
acc = {}
for t, v in JOBS:
    data = materialize.load(t, v); is_list = data["spec"]["eval_type"] == "list"
    items, layout = run._inputs(data, ms, is_list, False)
    miss = [k for k in store.missing(items) if k not in EXTRA_VEC]
    if miss:
        EXTRA_VEC.update(_fallback(set(miss))); miss = [k for k in miss if k not in EXTRA_VEC]
        print(f"[compress {NAME}] {t}: pulled missing vectors from the shared page cache; still missing {len(miss)}", flush=True)
    if miss:
        raise RuntimeError(f"{short} {t}: {len(miss)} embeddings missing from every cache (run its test eval first)")
    per = {}
    for inst, lay in zip(data["instances"], layout):
        rows = lay[2]; flat = [k for r in rows for k in r]; ends = np.cumsum([len(r) for r in rows])
        Q = np.asarray(_get_any(lay[1]), np.float32); D = np.asarray(_get_any(flat), np.float32)
        for name, S in variants(Q, D).items():
            sc = [_agg_top3(S[:, e - len(r):e]) for r, e in zip(rows, ends)] if is_list else S[0].tolist()
            m = metrics.score_instance(sc, len(inst["pos"])); m["qid"] = inst["qid"]; per.setdefault(name, []).append(m)
    for name, pi in per.items():
        strip = [{k: x for k, x in r.items() if k != "qid"} for r in pi]
        res = dict(model=short, config_arg=CFG, variant_scoring=name, task=t, data_variant=v, n_instances=len(pi), metrics=metrics.aggregate(strip), per_instance=pi)
        json.dump(res, open(f"{OUT}/{NAME}__{name}__{t}.json", "w")); acc.setdefault(name, []).append(res["metrics"]["ndcg@10"])
    print(f"[compress {NAME} {GROUP}] {t}: " + " ".join(f"{k}={per_[-1] if False else np.mean([r['ndcg@10'] for r in per[k]]):.4f}" for k, per_ in [(k, None) for k in per]), flush=True)
print(f"[compress {NAME} {GROUP}] MEANS " + " ".join(f"{k}={np.mean(v):.4f}" for k, v in sorted(acc.items())), flush=True)
