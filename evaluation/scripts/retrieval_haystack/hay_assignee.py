"""Haystack evaluation of PatRepEval Assignee Patent Match (collection v104: patrepeval_assignee_patent_match / profile_haystack v1;
user 2026-11-30 "do 2": add it as a retrieval-only test set). Contract haystack_task_dataset/v1 with eval.scoring = "mean": each query is
an assignee's profile (6 to 2,950 of its patents, titles + abstracts joined by '\n\n---\n\n'); every profile patent is embedded as a QUERY
text, L2-normalised, and the embeddings averaged; every corpus document (100k patents) is ranked by cosine with that mean, skipping the
query's skips (19 documents with a profile patent's exact text). Relevance from the complete qrels; unjudged = 0. Metrics as hay_eval.py
(nDCG@10, MRR, recall@10/20/50; ties against relevant). The manifest defines the score as cosine, so every model is scored by cosine here.
Prefixes: baselines get the Same Initial Assignee instruction on the query (profile) side, documents raw (patembed: its PatenTEB-style
setup, as on the other PatRepEval sets); our checkpoints none (patent <-> patent, symmetric, as test_eval_ckpt.SYM_TEST).
Compression (phase `compress`, CPU, as hay_compress.py): per MRL dim, float = first d dims of each profile embedding, renormalised, averaged
(and renormalised) . truncated renormalised documents; bin = sign(that mean query) . sign(documents) (Hamming order); rescore = that mean
float query . sign(documents).
Usage: hay_assignee.py probe|fill|eval <model> [<ckpt dir>] | compress <model> <dims csv> [<ckpt dir>]"""
import json, os, sys, time
import numpy as np
import pyarrow.ipc as ipc
sys.argv, ARGS = [sys.argv[0]], sys.argv[1:]
sys.path.insert(0, "/root/specterv3_development/scratch/haystack"); sys.path.insert(0, "/root/specterv3_development/scratch/mxbai")
import hay_eval as H
from devfull import models
from devfull4 import cache, run

D = "/weka/aps/specter3/haystack/v104/patrepeval_assignee_patent_match"
TASK = "patrepeval_assignee_patent_match"; OUT = H.OUT; OUTC = os.environ.get("HAY_OUTC", "/root/specterv3_development/scratch/haystack/results_compress")
SEP = "\n\n---\n\n"
PROMPT = "Given a patent title and abstract, find other patents originally assigned to the same organization, using their title and abstract."  # = Same Initial Assignee test spec
H.REUSE_ALL = H.REUSE_ALL + ["/weka/aps/specter3/haystack/scorecache"]   # (reuse_targeted also reads the haystack cache: v103 patents)


def config(model, ckpt=None):
    if ckpt:
        return f"st:{model}={ckpt}"
    if model == "mxbai-large":
        import mxbai_reg  # noqa: F401
        return "mxbai-large"
    return H.config_of(model)


def prefixes(mspec, ckpt):
    return ("", "") if ckpt else run._prefixes({"task": TASK, "prompt": PROMPT, "prompt_from": None}, mspec)


def inputs(mspec, ckpt):
    q, c, qr = H.load_split(D, "test")
    tb = ipc.open_file(f"{D}/document_store.arrow").read_all().select(["doc_id", "text"])
    text = dict(zip(tb.column("doc_id").to_pylist(), tb.column("text").to_pylist()))
    qpre, dpre = prefixes(mspec, ckpt)
    items, qk = {}, []
    for t in q.query_text:
        ks = []
        for p in t.split(SEP):
            k = cache.emb_key("q", qpre + p); items[k] = ("q", qpre + p); ks.append(k)
        qk.append(ks)
    docs = list(c.doc_id); dk = []
    for did in docs:
        k = cache.emb_key("d", dpre + text[did]); items[k] = ("d", dpre + text[did]); dk.append(k)
    return items, q, qr, qk, docs, dk


def fill(model, ckpt, probe=False):
    cfg = config(model, ckpt); short, mspec = run.resolve(cfg); store = cache.Store(short)
    items, *_ = inputs(mspec, ckpt); store.refresh()
    want = set(store.missing(items)); hit = H.reuse_targeted(short, want)
    print(f"[assignee {short}] {len(items)} keys, {len(want)} missing, {len(hit)} reusable, {len(want) - len(hit)} to encode", flush=True)
    if probe:
        return
    if hit:
        ks = list(hit); store.add(ks, np.stack([hit[k] for k in ks]))
    store.refresh(); todo = sorted(store.missing(items), key=lambda k: len(items[k][1]))
    if not todo:
        return
    m, t0 = models.build(cfg), time.time()
    for s in range(0, len(todo), run.CHUNK):
        ks = todo[s:s + run.CHUNK]; store.add(ks, run._compute(m, False, [items[k] for k in ks]))
        print(f"    {min(s + run.CHUNK, len(todo))}/{len(todo)}  {time.time() - t0:.0f}s", flush=True)


nz = lambda x: x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-12)
sgn = lambda x: np.where(x >= 0, 1.0, -1.0).astype(np.float32)


def _load(model, ckpt):
    cfg = config(model, ckpt); short, mspec = run.resolve(cfg); store = cache.Store(short)
    items, q, qr, qk, docs, dk = inputs(mspec, ckpt)
    if store.missing(items):
        raise RuntimeError(f"{short}: {len(store.missing(items))} keys not in cache -- run fill first")
    rel_of, skip_of = {}, {}
    for qid, did, lab, sk in zip(qr.query_id, qr.doc_id, qr.label, qr["skip"]):
        if sk:
            skip_of.setdefault(qid, set()).add(did)
        elif lab == 1:
            rel_of.setdefault(qid, set()).add(did)
    Dm = store.get(dk).astype(np.float32)
    P = [store.get(ks).astype(np.float32) for ks in qk]   # per query: [profile size, dim]
    return cfg, short, q, docs, Dm, P, rel_of, skip_of


_CZ = None   # 2026-12-01 HAY_DEDUP: (canon, mask) over docs, set by the caller (identical embedding rows = identical documents)


def _per_query(q, docs, scores_of, rel_of, skip_of):
    dix = {d: i for i, d in enumerate(docs)}; per = []
    for i, qid in enumerate(q.query_id):
        s = scores_of(i); keep = np.ones(len(docs), bool)
        for did in skip_of.get(qid, ()):
            keep[dix[did]] = False
        rel = np.zeros(len(docs), np.int8)
        for did in rel_of.get(qid, ()):
            rel[dix[did]] = 1
        keep, rel = H._dedup(keep, rel, _CZ)
        per.append(dict(qid=qid, n_rel=int(rel[keep].sum()), n_ranked=int(keep.sum()), profile_size=int(len(q.query_text.iloc[i].split(SEP))),
                        **H._metrics(s[keep], rel[keep])))
    return per


def _summary(per):
    return dict(n_queries=len(per), ndcg10=float(np.mean([p["ndcg10"] for p in per])), mrr=float(np.mean([p["mrr"] for p in per])),
                **{f"recall@{k}": float(np.mean([p[f"recall@{k}"] for p in per])) for k in (10, 20, 50)})


def evaluate(model, ckpt):
    cfg, short, q, docs, Dm, P, rel_of, skip_of = _load(model, ckpt)
    Dn = nz(Dm); Qm = np.stack([nz(nz(p).mean(0)) for p in P])     # mean of the L2-normalised profile embeddings; cosine
    per = _per_query(q, docs, lambda i: Dn @ Qm[i], rel_of, skip_of)
    res = dict(model=short, config_arg=cfg, task=TASK, haystack=TASK, split="test", scoring="mean", collection="v104",
               variant="profile_haystack/v1", corpus=len(docs), **_summary(per), per_query=per)
    json.dump(res, open(f"{OUT}/{short}__{TASK}.json", "w"))
    print(f"[hay eval {short}] {TASK}: q={len(per)} corpus={len(docs)} R@10={res['recall@10']:.4f} R@20={res['recall@20']:.4f} "
          f"R@50={res['recall@50']:.4f} ndcg@10={res['ndcg10']:.4f}", flush=True)


def compress(model, dims, ckpt):
    cfg, short, q, docs, Dm, P, rel_of, skip_of = _load(model, ckpt)
    name = model   # = hay_compress.py's NAME (the CLI model name)
    for d in dims:
        Dd = nz(Dm[:, :d]); Qd = np.stack([nz(nz(p[:, :d]).mean(0)) for p in P]); Db = sgn(Dm[:, :d])
        for v, (Qv, Dv) in {f"float{d}": (Qd, Dd), f"bin{d}": (sgn(Qd), Db), f"rescore{d}": (Qd, Db)}.items():
            out = f"{OUTC}/{name}__{v}__{TASK}.json"
            if os.path.exists(out):
                continue
            per = _per_query(q, docs, lambda i: Dv @ Qv[i], rel_of, skip_of)
            json.dump(dict(model=name, config_arg=cfg, variant_scoring=v, task=TASK, corpus=len(docs), **_summary(per), per_query=per), open(out, "w"))
            print(f"[hay compress {name}] {TASK} {v}: R@10={np.mean([x['recall@10'] for x in per]):.3f}", flush=True)


if __name__ == "__main__":
    ph, mdl = ARGS[0], ARGS[1]
    if ph == "compress":
        ck = ARGS[3] if len(ARGS) > 3 else None
        compress(mdl, [int(x) for x in ARGS[2].split(",")], ck)
    else:
        ck = next((a for a in ARGS[2:] if a.startswith("/")), None)
        if ph in ("probe", "fill"):
            fill(mdl, ck, probe=ph == "probe")
        else:
            evaluate(mdl, ck)
