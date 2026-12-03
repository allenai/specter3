"""Haystack evaluation of the S2AND name-block set (collection v101: internal_s2and_author_disambiguation / name_block_haystack v2; user
2026-11-25). Contract haystack_task_dataset/v1 with eval.corpus_scope = "group": each query (an author profile = up to 20 of the author's
papers joined by '\n\n---\n\n') ranks every paper of ITS OWN S2 name block (cap 1,000) except its skips (its own profile papers); labels
from the gold clusters; unjudged = 0. List scoring as our S2AND v2 test set: each profile paper and each candidate embedded separately, a
candidate scores s1 + s2/2 + s3/3 over its similarities with the profile papers. Metrics as hay_eval.py (nDCG@10, MRR, recall@10/20/50).
Prefixes as the S2AND v2 test set: baselines get the S2AND prompt on the query side (documents raw); our checkpoints none (symmetric set,
test_eval_ckpt.SYM_TEST). Embeddings: haystack scorecache, first copied from the S2AND v2 test caches (devfull4/scorecache_v78new).
Usage: hay_s2and.py probe|fill|eval <model> [<ckpt dir> for our checkpoints]"""
import json, sys, time
import numpy as np
import pyarrow.ipc as ipc
sys.argv, ARGS = [sys.argv[0]], sys.argv[1:]
sys.path.insert(0, "/root/specterv3_development/scratch/haystack"); sys.path.insert(0, "/root/specterv3_development/scratch/mxbai")
import hay_eval as H
from devfull import models
from devfull.run import _papers, _agg_top3
from devfull4 import cache, run

D = "/weka/aps/specter3/haystack/v101/internal_s2and_author_disambiguation"
TASK = "s2and_author_disambiguation_v2"; OUT = H.OUT
PROMPT = "Given a scientific paper title and abstract by an author, find other papers written by the same author."   # = S2AND v2 test spec
H.REUSE_ALL = ["/weka/aps/specter3/devfull4/scorecache_v78new"]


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
    ds = ipc.open_file(f"{D}/document_store.arrow").read_all().select(["doc_id", "text"]).to_pylist()
    text = {d["doc_id"]: d["text"] for d in ds}
    qpre, dpre = prefixes(mspec, ckpt)
    items, qk = {}, []
    for t in q.query_text:
        ks = []
        for p in _papers(t):
            k = cache.emb_key("q", qpre + p); items[k] = ("q", qpre + p); ks.append(k)
        qk.append(ks)
    dkey = {}
    for did in dict.fromkeys(c.doc_id):
        k = cache.emb_key("d", dpre + text[did]); items[k] = ("d", dpre + text[did]); dkey[did] = k
    return items, q, c, qr, qk, dkey


def fill(model, ckpt, probe=False):
    cfg = config(model, ckpt); short, mspec = run.resolve(cfg); store = cache.Store(short)
    items, *_ = inputs(mspec, ckpt); store.refresh()
    want = set(store.missing(items)); hit = H.reuse_targeted(short, want)
    print(f"[s2and {short}] {len(items)} keys, {len(want)} missing, {len(hit)} reusable, {len(want) - len(hit)} to encode", flush=True)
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


def evaluate(model, ckpt):
    cfg = config(model, ckpt); short, mspec = run.resolve(cfg); store = cache.Store(short)
    items, q, c, qr, qk, dkey = inputs(mspec, ckpt)
    if store.missing(items):
        raise RuntimeError(f"{short}: {len(store.missing(items))} keys not in cache -- run fill first")
    norm = (lambda X: X / np.linalg.norm(X, axis=1, keepdims=True)) if mspec.get("score") == "cos" else (lambda X: X)
    docs_of = c.groupby("group").doc_id.apply(list).to_dict()
    rel_of, skip_of = {}, {}
    for qid, did, lab, sk in zip(qr.query_id, qr.doc_id, qr.label, qr["skip"]):
        if sk:
            skip_of.setdefault(qid, set()).add(did)
        elif lab == 1:
            rel_of.setdefault(qid, set()).add(did)
    per = []
    for qid, grp, ks in zip(q.query_id, q.group, qk):
        sk = skip_of.get(qid, set()); docs = [d for d in docs_of[grp] if d not in sk]
        Q = norm(store.get(ks).astype(np.float32)); Dm = norm(store.get([dkey[d] for d in docs]).astype(np.float32))
        if mspec.get("score") == "l2":
            sim = -np.sqrt(np.maximum((Q * Q).sum(1)[:, None] + (Dm * Dm).sum(1)[None, :] - 2 * Q @ Dm.T, 0.0))
        else:
            sim = Q @ Dm.T
        s = np.array([_agg_top3(sim[:, j]) for j in range(len(docs))])
        rs = rel_of.get(qid, set()); rel = np.array([d in rs for d in docs], np.int8)
        if H.DEDUP:   # 2026-12-01 HAY_DEDUP (skipped docs are already out of `docs`)
            kp, rel = H._dedup(np.ones(len(docs), bool), rel, H._canon([dkey[d] for d in docs])); s, rel = s[kp], rel[kp]
        per.append(dict(qid=qid, group=grp, n_rel=int(rel.sum()), n_ranked=len(rel), **H._metrics(s, rel)))
    res = dict(model=short, config_arg=cfg, task=TASK, haystack="internal_s2and_author_disambiguation", split="test", scoring="list_top3",
               corpus_scope="group", collection="v101", variant="name_block_haystack/v2", n_queries=len(per),
               corpus=int(c.doc_id.nunique()), ndcg10=float(np.mean([p["ndcg10"] for p in per])), mrr=float(np.mean([p["mrr"] for p in per])),
               **{f"recall@{k}": float(np.mean([p[f"recall@{k}"] for p in per])) for k in (10, 20, 50)}, per_query=per)
    json.dump(res, open(f"{OUT}/{short}__{TASK}.json", "w"))
    print(f"[hay s2and {short}] q={len(per)} R@10={res['recall@10']:.4f} R@20={res['recall@20']:.4f} R@50={res['recall@50']:.4f} "
          f"ndcg@10={res['ndcg10']:.4f}", flush=True)


if __name__ == "__main__":
    ph, mdl = ARGS[0], ARGS[1]; ck = next((a for a in ARGS[2:] if a.startswith("/")), None)
    if ph in ("probe", "fill"):
        fill(mdl, ck, probe=ph == "probe")
    else:
        evaluate(mdl, ck)
