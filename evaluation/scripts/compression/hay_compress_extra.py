"""(2026-12-01, user: "yes please, go ahead" -- close the 50-vs-52 gap of the haystack compression table) Compression in the haystack
setting for the two haystack sets hay_compress.py does not cover, each scored exactly as its own script scores it:
  quote_long_context            hay_lc.py     (v98 whole-paper haystack; one vector per paper, single-vector scoring)
  s2and_author_disambiguation_v2 hay_s2and.py (v101 name-block haystack; profile papers x candidates, top-3 aggregation, per-group corpus)
Variants as hay_compress.variants: per MRL dim d, float = first d dims renormalised (full size = the script's own scoring: cosine if the model
scores by cosine, else the raw dot product), bin = sign(q) . sign(x) (Hamming order), rescore = float query . sign(documents). CPU only: reads
the embeddings the scripts cached. Out: results_compress/<name>__<variant>__<task>.json (as hay_compress.py).
Usage: hay_compress_extra.py <model> <dims csv> [<ckpt dir>]"""
import json, os, sys
import numpy as np
ARGV = sys.argv[1:]
sys.path.insert(0, "/root/specterv3_development/scratch/haystack")
import hay_lc as LC          # (each resets sys.argv on import)
import hay_s2and as S2
import hay_eval as H
from devfull4 import cache, run
OUT = os.environ.get("HAY_OUTC", "/root/specterv3_development/scratch/haystack/results_compress")   # 2026-12-01: HAY_OUTC for dedup runs
nz = lambda x: x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-12)
sgn = lambda x: np.where(x >= 0, 1.0, -1.0).astype(np.float32)


def variants(Q, D, full, score, dims):
    out = {}
    for d in dims:
        q, x = Q[..., :d], D[:, :d]
        out[f"float{d}"] = (nz(q), nz(x)) if (d < full or score == "cos") else (q, x)
        out[f"bin{d}"] = (sgn(q), sgn(x))
        out[f"rescore{d}"] = (q, sgn(x))
    return out


def summary(per):
    return dict(n_queries=len(per), ndcg10=float(np.mean([p["ndcg10"] for p in per])), mrr=float(np.mean([p["mrr"] for p in per])),
                **{f"recall@{k}": float(np.mean([p[f"recall@{k}"] for p in per])) for k in (10, 20, 50)})


def write(name, cfg, v, task, corpus, per):
    json.dump(dict(model=name, config_arg=cfg, variant_scoring=v, task=task, corpus=corpus, **summary(per), per_query=per),
              open(f"{OUT}/{name}__{v}__{task}.json", "w"))
    print(f"[hay compress {name}] {task} {v}: R@10={np.mean([p['recall@10'] for p in per]):.4f}", flush=True)


def lc(name, dims, ckpt):
    cfg = LC.config(name, ckpt); short, mspec = run.resolve(cfg); store = cache.Store(short); score = mspec.get("score")
    items, q, keys, qk, dk, rel_of, skip_of, st = LC.inputs(mspec)
    if store.missing(items): raise RuntimeError(f"{short}: {len(store.missing(items))} LC keys missing -- run hay_lc fill first")
    Dm = store.get(dk).astype(np.float32); Qm = store.get(qk).astype(np.float32); full = Dm.shape[1]
    ix = {k: i for i, k in enumerate(keys)}; cz = H._canon(list(dk)) if H.DEDUP else None   # 2026-12-01 HAY_DEDUP
    for v, (Qv, Dv) in variants(Qm, Dm, full, score, dims).items():
        per = []
        for qid, Q in zip(q.query_id, Qv):
            s = Dv @ Q; keep = np.ones(len(keys), bool); rel = np.zeros(len(keys), np.int8)
            for k in skip_of.get(qid, ()): keep[ix[k]] = False
            for k in rel_of.get(qid, ()): rel[ix[k]] = 1
            kp, rl = H._dedup(keep, rel, cz)
            per.append(dict(qid=qid, n_rel=int(rl[kp].sum()), n_ranked=int(kp.sum()), **H._metrics(s[kp], rl[kp])))
        write(name, cfg, v, LC.TASK, len(keys), per)


def s2and(name, dims, ckpt):
    cfg = S2.config(name, ckpt); short, mspec = run.resolve(cfg); store = cache.Store(short); score = mspec.get("score")
    items, q, c, qr, qk, dkey = S2.inputs(mspec, ckpt)
    if store.missing(items): raise RuntimeError(f"{short}: {len(store.missing(items))} S2AND keys missing -- run hay_s2and fill first")
    docs_of = c.groupby("group").doc_id.apply(list).to_dict(); rel_of, skip_of = {}, {}
    for qid, did, lab, sk in zip(qr.query_id, qr.doc_id, qr.label, qr["skip"]):
        if sk: skip_of.setdefault(qid, set()).add(did)
        elif lab == 1: rel_of.setdefault(qid, set()).add(did)
    full = store.get([next(iter(dkey.values()))]).shape[1]
    per = {}
    for qid, grp, ks in zip(q.query_id, q.group, qk):
        sk = skip_of.get(qid, set()); docs = [d for d in docs_of[grp] if d not in sk]
        Q = store.get(ks).astype(np.float32); Dm = store.get([dkey[d] for d in docs]).astype(np.float32)
        rs = rel_of.get(qid, set()); rel = np.array([d in rs for d in docs], np.int8)
        czq = H._canon([dkey[d] for d in docs]) if H.DEDUP else None   # 2026-12-01 HAY_DEDUP
        for v, (Qv, Dv) in variants(Q, Dm, full, score, dims).items():
            sim = Qv @ Dv.T; top = -np.sort(-sim, axis=0)[:3]
            s = sum(top[i] / (i + 1) for i in range(top.shape[0]))     # = devfull.run._agg_top3 per candidate
            kp, rl = H._dedup(np.ones(len(docs), bool), rel, czq)
            per.setdefault(v, []).append(dict(qid=qid, group=grp, n_rel=int(rl[kp].sum()), n_ranked=int(kp.sum()), **H._metrics(s[kp], rl[kp])))
    for v, p in per.items():
        write(name, cfg, v, S2.TASK, int(c.doc_id.nunique()), p)


if __name__ == "__main__":
    name, dims = ARGV[0], [int(x) for x in ARGV[1].split(",")]; ck = ARGV[2] if len(ARGV) > 2 else None
    lc(name, dims, ck)
    s2and(name, dims, ck)
