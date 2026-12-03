"""Haystack evaluation of the LONG-CONTEXT quote test set (collection v98: gpt_sol_6_1_labels_cached_test_500q_pool50_long_context,
internal_quote v2/r1; user 2026-11-25). Same contract as hay_eval.py (rank every corpus document but the query's skips; unjudged = 0;
nDCG@10 / MRR / recall@10/20/50; ties against relevant), with the LC quote TEST set's document format (newsets/build_sets_v81.py):
each candidate passage is replaced by its WHOLE PAPER (title + abstract + full text joined by blank lines, from paper_store); the passage
alone when its paper is not in the store. Models read up to 32,768 tokens with the same per-model setup as the LC quote test results
(newsets/run_new.long_context: st-kind models patched; mxbai / PaECTER / PatEmbed / SPECTER2 keep their own limits).
Whole papers make every passage of one paper the SAME document, often with different labels (93 / 487 queries), so the corpus is
collapsed to one entry per paper: relevant if any of its passages is relevant for the query; else skipped if any passage is skipped;
else 0. Query prefixes = quote's (as the LC quote test set).
Embeddings: haystack scorecache; first copied from the LC quote test caches (devfull4/scorecache_v78new; same content keys).
Usage: hay_lc.py probe|fill|eval <model> [i/N] [<ckpt dir> for our checkpoints]"""
import json, os, sys, time
import numpy as np
import pyarrow.ipc as ipc, pyarrow.parquet as pq
sys.argv, ARGS = [sys.argv[0]], sys.argv[1:]
sys.path.insert(0, "/root/specterv3_development/scratch/haystack"); sys.path.insert(0, "/root/specterv3_development/scratch/mxbai")
import hay_eval as H
from devfull import models
from devfull4 import cache, run

D = os.environ.get("HAY_LC_DIR", "/weka/aps/specter3/haystack/v98/internal_quote_long_context")   # 2026-11-30: opt-in copy via HAY_LC_DIR (+ HAY_OUT); 2026-12-02: HAY_LC_COLLECTION / HAY_LC_VARIANT label the results
TASK = "quote_long_context"; OUT = H.OUT
LC_LEN = 32768; LC_BATCH = {"0.6B": 4, "270M": 4, "checkpoint": 4, "4B": 1}
NOPATCH = ("mxbai-large", "paecter", "patembed-large", "patembed-large-allprompt", "patembed-large-noprompt")   # 512-token runs (as their LC test)
H.REUSE_ALL = ["/weka/aps/specter3/devfull4/scorecache_v78new"]


def long_context(cfg):
    """newsets/run_new.long_context, verbatim"""
    spec = models.resolve(cfg)[1]
    if spec["kind"] == "cross":
        models.REGISTRY[cfg] = {**spec, "max_length": LC_LEN, "batch_size": 2}
    elif spec["kind"] == "st":
        orig = models.build; bs = LC_BATCH.get(spec.get("params"), 2)
        models.build = lambda c, device="cuda", **kw: orig(c, device=device, **{**kw, "max_seq_length": LC_LEN, "batch_size": bs})


def config(model, ckpt=None):
    if ckpt:
        return f"st:{model}={ckpt}"
    if model == "mxbai-large":
        import mxbai_reg  # noqa: F401
        return "mxbai-large"
    return H.config_of(model)


def data():
    """-> queries df, [paper key], {paper key: text}, {qid: set(rel keys)}, {qid: set(skip keys)}, stats"""
    q, c, qr = H.load_split(D, "test")
    ds = ipc.open_file(f"{D}/document_store.arrow").read_all().select(["doc_id", "text", "corpus_id"]).to_pylist()
    ds = {d["doc_id"]: d for d in ds}
    papers = {p["corpus_id"]: p for p in pq.read_table(f"{D}/paper_store.parquet", columns=["corpus_id", "title", "abstract", "full_text"]).to_pylist()}
    key, text = {}, {}
    for did in c.doc_id:
        d = ds[did]; p = papers.get(d["corpus_id"])
        k = f"paper:{d['corpus_id']}" if p is not None else f"doc:{did}"
        key[did] = k
        if k not in text:
            text[k] = "\n\n".join(x for x in ((p.get(f) or "").strip() for f in ("title", "abstract", "full_text")) if x) if p is not None else d["text"]
    rel, skip = {}, {}
    for qid, did, lab, sk in zip(qr.query_id, qr.doc_id, qr.label, qr["skip"]):
        if did not in key:
            continue
        if lab == 1 and not sk:
            rel.setdefault(qid, set()).add(key[did])
        elif sk:
            skip.setdefault(qid, set()).add(key[did])
    for qid in skip:
        skip[qid] -= rel.get(qid, set())                      # relevant passage wins over a skipped passage of the same paper
    keys = list(text)
    st = dict(corpus_documents=len(c), corpus_papers=len(keys), passage_only=sum(k.startswith("doc:") for k in keys), queries=len(q))
    return q, keys, text, rel, skip, st


def inputs(mspec):
    q, keys, text, rel, skip, st = data()
    qpre, dpre = run._prefixes({**H.TASKS["quote"], "task": TASK}, mspec)
    items, qk, dk = {}, [], []
    for t in q.query_text:
        k = cache.emb_key("q", qpre + t); items[k] = ("q", qpre + t); qk.append(k)
    for pk in keys:
        k = cache.emb_key("d", dpre + text[pk]); items[k] = ("d", dpre + text[pk]); dk.append(k)
    return items, q, keys, qk, dk, rel, skip, st


def fill(model, shard, ckpt, probe=False):
    cfg = config(model, ckpt); short, mspec = run.resolve(cfg); store = cache.Store(short)
    items, *_, st = inputs(mspec); store.refresh()
    want = {k for k in store.missing(items) if int.from_bytes(k[:4], "big") % shard[1] == shard[0]}
    hit = H.reuse_targeted(short, want)
    print(f"[lc {short}] {st}; {len(items)} keys, {len(want)} missing in haystack cache, {len(hit)} reusable from LC test cache, "
          f"{len(want) - len(hit)} to encode", flush=True)
    if probe:
        return
    if hit:
        ks = list(hit); store.add(ks, np.stack([hit[k] for k in ks]))
    store.refresh()
    todo = sorted([k for k in store.missing(items) if int.from_bytes(k[:4], "big") % shard[1] == shard[0]], key=lambda k: len(items[k][1]))
    if todo and os.environ.get("HAY_NO_ENCODE"):   # 2026-11-30: opt-in copies must be fully cached (CPU-only runs)
        raise RuntimeError(f"{len(todo)} keys not cached (HAY_NO_ENCODE)")
    if not todo:
        return
    if model not in NOPATCH:
        long_context(cfg)
    m, t0 = models.build(cfg), time.time()
    for s in range(0, len(todo), run.CHUNK):
        ks = todo[s:s + run.CHUNK]; store.add(ks, run._compute(m, False, [items[k] for k in ks]))
        print(f"    {min(s + run.CHUNK, len(todo))}/{len(todo)}  {time.time() - t0:.0f}s", flush=True)


def evaluate(model, ckpt):
    cfg = config(model, ckpt); short, mspec = run.resolve(cfg); store = cache.Store(short)
    items, q, keys, qk, dk, rel_of, skip_of, st = inputs(mspec)
    if store.missing(items):
        raise RuntimeError(f"{short}: {len(store.missing(items))} keys not in cache -- run fill first")
    Dm = store.get(dk).astype(np.float32); Qm = store.get(qk).astype(np.float32)
    if mspec.get("score") == "cos":
        Dm /= np.linalg.norm(Dm, axis=1, keepdims=True); Qm /= np.linalg.norm(Qm, axis=1, keepdims=True)
    ix = {k: i for i, k in enumerate(keys)}; per = []; cz = H._canon(list(dk)) if H.DEDUP else None   # 2026-12-01 HAY_DEDUP
    for qid, Q in zip(q.query_id, Qm):
        s = (-np.sqrt(np.maximum((Q * Q).sum() + (Dm * Dm).sum(1) - 2 * Dm @ Q, 0.0))) if mspec.get("score") == "l2" else Dm @ Q
        keep = np.ones(len(keys), bool); rel = np.zeros(len(keys), np.int8)
        for k in skip_of.get(qid, ()):
            keep[ix[k]] = False
        for k in rel_of.get(qid, ()):
            rel[ix[k]] = 1
        keep, rel = H._dedup(keep, rel, cz)
        per.append(dict(qid=qid, n_rel=int(rel[keep].sum()), n_ranked=int(keep.sum()), **H._metrics(s[keep], rel[keep])))
    res = dict(model=short, config_arg=cfg, task=TASK, haystack="internal_quote_long_context", split="test", scoring="single_vector_whole_paper",
               collection=os.environ.get("HAY_LC_COLLECTION") or ("v98" if "v98" in D else "v108"), variant=os.environ.get("HAY_LC_VARIANT") or ("gpt_sol_6_1_labels_cached_test_500q_pool50_long_context/v2/r1" if "v98" in D else "gpt_sol_6_1_labels_cached_test_500q_pool50_long_context_opt_in/v4"), stats=st, n_queries=len(per),
               corpus=len(keys), ndcg10=float(np.mean([p["ndcg10"] for p in per])), mrr=float(np.mean([p["mrr"] for p in per])),
               **{f"recall@{k}": float(np.mean([p[f"recall@{k}"] for p in per])) for k in (10, 20, 50)}, per_query=per)
    json.dump(res, open(f"{OUT}/{short}__{TASK}.json", "w"))
    print(f"[hay lc {short}] q={len(per)} papers={len(keys)} R@10={res['recall@10']:.4f} R@20={res['recall@20']:.4f} "
          f"R@50={res['recall@50']:.4f} ndcg@10={res['ndcg10']:.4f}", flush=True)


if __name__ == "__main__":
    ph, mdl = ARGS[0], ARGS[1]
    sh = next((tuple(map(int, a.split("/"))) for a in ARGS[2:] if not a.startswith("/") and "/" in a), (0, 1))
    ck = next((a for a in ARGS[2:] if a.startswith("/")), None)
    if ph in ("probe", "fill"):
        fill(mdl, sh, ck, probe=ph == "probe")
    else:
        evaluate(mdl, ck)
