"""(2026-12-01, user: "our design decision states that we use top 3 scoring for listwise eval, I think we should do the same for asignee
patent match, and add it to list wise evals too")
PatRepEval Assignee Patent Match (collection v104, profile_haystack v1) scored like the other list-wise sets (S2AND, LR-Bench): every profile
patent is its own query vector (embedded as hay_assignee.py does: baselines with the Same Initial Assignee instruction, our checkpoints none),
and a corpus patent's score aggregates its similarities with the profile patents. Similarity = the model's own score (cosine if it scores by
cosine, dot otherwise, negative L2 for l2 models), as hay_eval.py's list mode and listwise_eval.py.
Modes (= listwise_eval.py): top3 (s1 + s2/2 + s3/3: the design decision, the main number), max, mean, p75mean (mean of the similarities
>= their 75th percentile), onetext (the whole profile embedded as ONE query text, truncated by the model).
The v104 manifest's own `mean` scoring (cosine with the mean of the normalised profile embeddings; hay_assignee.py) is kept in
results_listwise/manifest_mean/ (and its compression in results_compress_v104mean/).
Out: results_listwise/<mode>/<short>__patrepeval_assignee_patent_match.json; `promote` copies top3 to results/<short>__<task>.json (the
haystack table's number).
Compression (phase `compress`, CPU): hay_compress.variants applied per profile patent, then top3; out results_compress/.
Usage: hay_assignee_list.py list|onetext_fill|onetext|promote <model> [<ckpt dir>] | compress <model> <dims csv> [<ckpt dir>]"""
import json, os, sys, time, shutil
import numpy as np
import pyarrow.ipc as ipc
ARGV = sys.argv[1:]
sys.path.insert(0, "/root/specterv3_development/scratch/haystack")
import hay_assignee as A            # (resets sys.argv on import)
from devfull import models
from devfull4 import cache, run

TASK = A.TASK; OUT = A.OUT; OUTL = os.environ.get("HAY_OUTL", "/root/specterv3_development/scratch/haystack/results_listwise"); OUTC = A.OUTC   # 2026-12-01: HAY_OUTL for deep-recall runs


def _sim_fn(score):
    if score == "l2":
        return lambda P, D, dsq: -np.sqrt(np.maximum((P * P).sum(1)[:, None] + dsq[None, :] - 2 * P @ D.T, 0.0))
    return lambda P, D, dsq: P @ D.T


_TXT = {}
def _doc_text():
    if not _TXT:
        tb = ipc.open_file(f"{A.D}/document_store.arrow").read_all().select(["doc_id", "text"])
        _TXT.update(zip(tb.column("doc_id").to_pylist(), tb.column("text").to_pylist()))
    return _TXT


def _prep(X, score):
    return A.nz(X) if score == "cos" else X


def agg(sim):
    """sim [profile, corpus] -> {mode: [corpus]}"""
    n = sim.shape[0]
    t = np.sort(np.partition(sim, n - 3, axis=0)[n - 3:], axis=0)[::-1] if n >= 3 else np.sort(sim, axis=0)[::-1]
    top3 = sum(t[i] / (i + 1) for i in range(t.shape[0]))
    thr = np.percentile(sim, 75, axis=0); m = sim >= thr
    return dict(top3=top3, max=t[0], mean=sim.mean(0), p75mean=(sim * m).sum(0) / m.sum(0))


def _write(mode, short, cfg, q, docs, per, score):
    os.makedirs(f"{OUTL}/{mode}", exist_ok=True)
    res = dict(model=short, config_arg=cfg, task=TASK, haystack=TASK, split="test", scoring="list" if mode != "onetext" else "single_vector",
               aggregation=mode, similarity=score or "dot", collection="v104", variant="profile_haystack/v1", corpus=len(docs), **A._summary(per),
               per_query=per)
    json.dump(res, open(f"{OUTL}/{mode}/{short}__{TASK}.json", "w"))
    print(f"[assignee {mode} {short}] R@10={res['recall@10']:.4f} R@50={res['recall@50']:.4f} ndcg@10={res['ndcg10']:.4f}", flush=True)


def listwise(model, ckpt):
    cfg, short, q, docs, Dm, P, rel_of, skip_of = A._load(model, ckpt)
    A._CZ = A.H._canon([_doc_text()[d] for d in docs]) if A.H.DEDUP else None   # 2026-12-02: by exact document text (embedding bytes merged patents that only share their first 512 tokens for truncating models)   # 2026-12-01 HAY_DEDUP (identical documents collapsed)
    score = run.resolve(cfg)[1].get("score"); D = _prep(Dm, score); dsq = (D * D).sum(1); sf = _sim_fn(score)
    S = {m: [] for m in ("top3", "max", "mean", "p75mean")}; t0 = time.time()
    for i, p in enumerate(P):
        a = agg(sf(_prep(p, score), D, dsq))
        for m in S:
            S[m].append(a[m].astype(np.float32))
        if i % 100 == 0:
            print(f"  {short} {i}/{len(P)} {time.time() - t0:.0f}s", flush=True)
    for m in S:
        per = A._per_query(q, docs, lambda i: S[m][i], rel_of, skip_of)
        _write(m, short, cfg, q, docs, per, score)


def _onetext_items(model, ckpt):
    cfg = A.config(model, ckpt); short, mspec = run.resolve(cfg); qpre, _ = A.prefixes(mspec, ckpt)
    q, *_ = A.H.load_split(A.D, "test")
    items = {}; qk = []
    for t in q.query_text:
        k = cache.emb_key("q", qpre + t); items[k] = ("q", qpre + t); qk.append(k)
    return cfg, short, items, qk


def onetext_fill(model, ckpt):
    cfg, short, items, _ = _onetext_items(model, ckpt); store = cache.Store(short); store.refresh()
    todo = sorted(store.missing(items), key=lambda k: len(items[k][1]))
    print(f"[assignee onetext {short}] {len(items)} profiles, {len(todo)} to encode", flush=True)
    if todo:
        m, t0 = models.build(cfg), time.time()
        for s in range(0, len(todo), 50):
            ks = todo[s:s + 50]; store.add(ks, run._compute(m, False, [items[k] for k in ks]))
            print(f"    {min(s + 50, len(todo))}/{len(todo)}  {time.time() - t0:.0f}s", flush=True)


def onetext(model, ckpt):
    cfg, short, items, qk = _onetext_items(model, ckpt); store = cache.Store(short)
    if store.missing(items):
        raise RuntimeError(f"{short}: {len(store.missing(items))} profiles not encoded -- run onetext_fill first")
    _, _, q, docs, Dm, _, rel_of, skip_of = A._load(model, ckpt)
    A._CZ = A.H._canon([_doc_text()[d] for d in docs]) if A.H.DEDUP else None   # 2026-12-02: the one-text mode collapses too
    score = run.resolve(cfg)[1].get("score"); D = _prep(Dm, score); dsq = (D * D).sum(1); sf = _sim_fn(score)
    Q = _prep(store.get(qk).astype(np.float32), score)
    per = A._per_query(q, docs, lambda i: sf(Q[i:i + 1], D, dsq)[0], rel_of, skip_of)
    _write("onetext", short, cfg, q, docs, per, score)


def promote(model, ckpt):
    cfg = A.config(model, ckpt); short = run.resolve(cfg)[0]
    src, dst = f"{OUTL}/top3/{short}__{TASK}.json", f"{OUT}/{short}__{TASK}.json"
    old = json.load(open(dst))
    if old.get("scoring") == "mean":
        os.makedirs(f"{OUTL}/manifest_mean", exist_ok=True); shutil.copy(dst, f"{OUTL}/manifest_mean/{short}__{TASK}.json")
    shutil.copy(src, dst); print(f"[promote {short}] haystack number = top3 (was {old.get('scoring')})", flush=True)


def variants(Q, D, full, score, dims):
    """= hay_compress.variants: {variant: (Qv, Dv)} whose dot product is that variant's score"""
    out = {}
    for d in dims:
        q, x = Q[:, :d], D[:, :d]
        out[f"float{d}"] = (A.nz(q), A.nz(x)) if (d < full or score == "cos") else (q, x)
        out[f"bin{d}"] = (A.sgn(q), A.sgn(x))
        out[f"rescore{d}"] = (q, A.sgn(x))
    return out


def compress(model, dims, ckpt):
    cfg, short, q, docs, Dm, P, rel_of, skip_of = A._load(model, ckpt)
    A._CZ = A.H._canon([_doc_text()[d] for d in docs]) if A.H.DEDUP else None   # 2026-12-02: by exact document text (embedding bytes merged patents that only share their first 512 tokens for truncating models)   # 2026-12-01 HAY_DEDUP
    score = run.resolve(cfg)[1].get("score"); full = Dm.shape[1]
    if score == "l2":
        sys.exit(f"{short}: l2 scoring not supported here")
    todo = [f"{v}{d}" for d in dims for v in ("float", "bin", "rescore") if not os.path.exists(f"{OUTC}/{model}__{v}{d}__{TASK}.json")]
    if not todo:
        return
    Dvar = {v: x for v, (_, x) in variants(Dm[:1], Dm, full, score, dims).items() if v in todo}
    S = {v: [] for v in todo}; t0 = time.time()
    for i, p in enumerate(P):
        for v, (Qv, _) in variants(p, p[:1], full, score, dims).items():
            if v in S:
                S[v].append(agg(Qv @ Dvar[v].T)["top3"].astype(np.float32))
        if i % 100 == 0:
            print(f"  {model} compress {i}/{len(P)} {time.time() - t0:.0f}s", flush=True)
    for v in S:
        per = A._per_query(q, docs, lambda i: S[v][i], rel_of, skip_of)
        json.dump(dict(model=model, config_arg=cfg, variant_scoring=v, task=TASK, aggregation="top3", corpus=len(docs), **A._summary(per), per_query=per),
                  open(f"{OUTC}/{model}__{v}__{TASK}.json", "w"))
        print(f"[hay compress {model}] {TASK} {v} (top3): R@10={np.mean([x['recall@10'] for x in per]):.3f}", flush=True)


if __name__ == "__main__":
    ph, mdl = ARGV[0], ARGV[1]
    if ph == "compress":
        compress(mdl, [int(x) for x in ARGV[2].split(",")], ARGV[3] if len(ARGV) > 3 else None)
    else:
        ck = next((a for a in ARGV[2:] if a.startswith("/")), None)
        dict(list=listwise, onetext_fill=onetext_fill, onetext=onetext, promote=promote)[ph](mdl, ck)
