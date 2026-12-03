"""(2026-11-26, user) Compression in the HAYSTACK setting: every SPECTER3 size and its untrained base (+ mxbai-large at 1024) at each MRL
dimension as float (first d dims, renormalised; full size = exactly hay_eval's scoring), binary (sign, Hamming order) and rescoring (float
query . binary documents), each test query ranked against its split's WHOLE corpus (hay_eval protocol: skip documents removed, ties against
relevant, LR-Bench list scoring s1 + s2/2 + s3/3). CPU only: reads the embeddings hay_eval cached (fill must have run for the model).
Usage: hay_compress.py <model | name=ckpt> <dims csv>  -> scratch/haystack/results_compress/<name>__<variant>__<task>.json"""
import json, os, sys
import numpy as np
M, DIMS = sys.argv[1], [int(x) for x in sys.argv[2].split(",")]
sys.argv = [sys.argv[0]]
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import hay_eval as H
from devfull import models
from devfull4 import cache, run
OUT = os.environ.get("HAY_OUTC", "/root/specterv3_development/scratch/haystack/results_compress"); os.makedirs(OUT, exist_ok=True)   # 2026-12-01: HAY_OUTC for dedup runs
if "=" in M:   # our checkpoints: the ladder prompt format exactly as test_eval_ckpt.py (no prompt on symmetric test sets)
    NAME = M.split("=", 1)[0]; CFG = f"st-symnone:{M}"
    SYM_TEST = {"citations_mix5_test_in", "citations_mix5_test_out", "patent_citations_mix5_test_in", "patent_citations_mix5_test_out", "statement",
                "s2and_author_disambiguation_v2", "mdcr", "mesh_filtered_test_in", "mesh_filtered_test_out",
                "scidocs", "relish", "lrbench_pc", "lrbench_rc", "patenteb_retrieval_in", "patenteb_retrieval_out", "patenteb_retrieval_mixed",
                "patrepeval_patent_cite", "patrepeval_patent_paper_citation", "patrepeval_paper_patent_retrieval", "patrepeval_ppp_paper_patent",
                "patrepeval_pqr_patent_paper", "patrepeval_pqr_paper_patent",
                "patrepeval_same_inventor", "patrepeval_same_initial_assignee", "patrepeval_patent_cocite", "patrepeval_papers_cocite"}
    _prefixes, _resolve, _build = run._prefixes, run.resolve, models.build
    run._prefixes = lambda spec, mspec: ("", "") if mspec.get("symnone") and spec["task"] in SYM_TEST else _prefixes(spec, mspec)

    def _res(c):
        if c.startswith("st-symnone:"):
            short, m = _resolve("st:" + c[len("st-symnone:"):]); return short, {**m, "symnone": True}
        return _resolve(c)
    run.resolve = _res
    models.build = lambda c, **kw: _build(c.replace("st-symnone:", "st:", 1), **kw)
    H.config_of = lambda m: CFG
elif M == "mxbai-large":   # registered like hay_s2and.py does (scratch/mxbai/mxbai_reg.py)
    sys.path.insert(0, "/root/specterv3_development/scratch/mxbai"); import mxbai_reg  # noqa: F401
    NAME, CFG = M, "mxbai-large"
else:
    NAME, CFG = M, H.config_of(M)
nz = lambda x: x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)
sgn = lambda x: np.where(x >= 0, 1.0, -1.0).astype(np.float32)


def variants(Q, D, full, score):
    """Q [nq, full], D [nd, full] raw cached vectors -> {variant: (Qv, Dv)} whose dot product is that variant's score"""
    out = {}
    for d in DIMS:
        q, x = Q[:, :d], D[:, :d]
        if d >= full:   # full size: hay_eval's own scoring (cosine if the model scores by cosine, else the raw dot product)
            out[f"float{d}"] = (nz(q), nz(x)) if score == "cos" else (q, x)
        else:
            out[f"float{d}"] = (nz(q), nz(x))
        out[f"bin{d}"] = (sgn(q), sgn(x))            # = d - 2 * Hamming distance: same order
        out[f"rescore{d}"] = (q, sgn(x))             # float query . binary documents
    return out


def main():
    short, mspec = run.resolve(CFG); store = cache.Store(short); score = mspec.get("score")
    if score == "l2": sys.exit(f"{short}: l2 scoring not supported here")
    for task, d, sp, is_list in H.splits():
        todo = [f"{v}{x}" for x in DIMS for v in ("float", "bin", "rescore")]
        if all(os.path.exists(f"{OUT}/{NAME}__{v}__{task}.json") for v in todo): continue
        items, qk, docs, ck = H.inputs(task, d, sp, is_list, mspec)
        miss = store.missing(items)
        if miss: raise RuntimeError(f"{short} {task}: {len(miss)} keys not in the haystack cache -- run hay_eval fill first")
        q, c, qr = H.load_split(d, sp)
        D = store.get([k for ks in ck for k in ks]).astype(np.float32); full = D.shape[1]
        dends = np.cumsum([len(ks) for ks in ck]); dix = {did: i for i, did in enumerate(docs)}
        cz = H._canon([tuple(ks) for ks in ck]) if H.DEDUP else None   # 2026-12-01 HAY_DEDUP
        rel_of, skip_of = {}, {}
        for qid, did, lab, sk in zip(qr.query_id, qr.doc_id, qr.label, qr["skip"]):
            (skip_of if sk else rel_of).setdefault(qid, set()).add(did) if (sk or lab == 1) else None
        qrows = [store.get(ks).astype(np.float32) for ks in qk]; qlen = [len(x) for x in qrows]; Qall = np.concatenate(qrows)
        per = {v: [] for v in todo}
        for v, (Qv, Dv) in variants(Qall, D, full, score).items():
            off = 0
            for qid, n in zip(q.query_id, qlen):
                sim = Qv[off:off + n] @ Dv.T; off += n
                s = np.array([H._agg_top3(sim[:, e - len(k):e]) for k, e in zip(ck, dends)]) if is_list else sim[0]
                keep = np.ones(len(docs), bool)
                for did in skip_of.get(qid, ()): keep[dix[did]] = False
                rel = np.zeros(len(docs), np.int8)
                for did in rel_of.get(qid, ()): rel[dix[did]] = 1
                keep, rel = H._dedup(keep, rel, cz)
                per[v].append(dict(qid=qid, **H._metrics(s[keep], rel[keep])))
        for v, p in per.items():
            json.dump(dict(model=NAME, config_arg=CFG, variant_scoring=v, task=task, n_queries=len(p), corpus=len(docs),
                           ndcg10=float(np.mean([x["ndcg10"] for x in p])),
                           **{f"recall@{k}": float(np.mean([x[f"recall@{k}"] for x in p])) for k in (10, 20, 50)}, per_query=p),
                      open(f"{OUT}/{NAME}__{v}__{task}.json", "w"))
        print(f"[hay compress {NAME}] {task}: corpus={len(docs)} " + " ".join(
            f"{v}={np.mean([x['recall@10'] for x in p]):.3f}" for v, p in per.items() if v.startswith(("float", "bin"))), flush=True)


if __name__ == "__main__":
    main()
