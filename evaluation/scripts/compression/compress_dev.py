"""(2026-11-26) DEV version of compress_test.py, for the MRL and compression-arm DESIGN DECISIONS (L7-r3t vs SPECTER3-base vs GOR / QUARTO /
binary QAT): float (truncated, renormalised; full size = the dev harness exactly), binary (sign, Hamming) and rescoring (float query . binary
documents) at each size, from the checkpoint's dev embedding caches (scratch/ladder/hr/hr_eval.py setup: ladder prompt format, st-symnone).
Usage: compress_dev.py <c500|lq|s2and|lc> <name> <dims csv> <ckpt dir>   -> results/compress_dev/<name>__<variant>__<task>.json"""
import json, os, sys
import numpy as np
GROUP, NAME, DIMS, CKPT = sys.argv[1], sys.argv[2], [int(x) for x in sys.argv[3].split(",")], sys.argv[4]
sys.argv = [sys.argv[0]]
sys.path.insert(0, "/root/specter3-reranker-baseline"); sys.path.insert(0, "/root/specterv3_development/scratch/cached500q")
sys.path.insert(0, "/root/specterv3_development/scratch/newsets")
import c500, octen  # noqa: F401
from devfull import models, metrics
from devfull.run import _agg_top3
from devfull4 import cache, run, materialize
if GROUP == "c500":
    JOBS = c500.JOBS
else:
    import run_lq, run_new  # noqa: F401
    if GROUP == "lq": cache.ROOT = "/weka/aps/specter3/devfull4/scorecache_lq500"; JOBS = run_lq.JOBS["lq"]
    elif GROUP == "s2and": cache.ROOT = "/weka/aps/specter3/devfull4/scorecache_v78new"; JOBS = run_new.JOBS["s2and2"]
    else: cache.ROOT = "/weka/aps/specter3/devfull4/scorecache_v78new"; JOBS = run_new.JOBS["lc"]
SYM = {"citations_mix5_dev_in", "citations_mix5_dev_out", "patent_citations_mix5_dev_in", "patent_citations_mix5_dev_out", "statement",
       "mdcr", "mesh_filtered_dev_in", "mesh_filtered_dev_out", "gsrm", "s2and_author_disambiguation_v2"}   # = hr_eval.SYM
_prefixes, _resolve = run._prefixes, run.resolve
run._prefixes = lambda spec, mspec: ("", "") if mspec.get("symnone") and spec["task"] in SYM else _prefixes(spec, mspec)
def _res(c):
    if c.startswith("st-symnone:"):
        short, m = _resolve("st:" + c[len("st-symnone:"):]); return short, {**m, "symnone": True}
    return _resolve(c)
run.resolve = _res
CFG = f"st-symnone:{NAME}={CKPT}"
OUT = "/root/specterv3_development/scratch/finalpage/results/compress_dev"; os.makedirs(OUT, exist_ok=True)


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
# (dev: our checkpoints only; the fallback below is unused unless a key is missing)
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
