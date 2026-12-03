"""Haystack evaluation of the TEST pool50 sets (collection v97, variant gpt_sol_6_1_labels_cached_test_500q_pool50 v2, contract
haystack_task_dataset/v1; docs/haystack_task_datasets.md). User 2026-11-24: embedders only (no rerankers).

Protocol (the contract): for each query of a split, rank EVERY corpus document of that split except the query's skip documents;
relevance = label == 1; unjudged corpus documents count as 0. Metrics per query: nDCG@10 (binary gains, ideal over min(#rel, 10)) and
MRR (first relevant); ties broken against the relevant documents. List-scoring splits (manifest eval.scoring == "list": LR-Bench PC/RC)
split query and documents into papers (devfull's reviewer-profile separator) and score s1 + s2/2 + s3/3 over the paper x paper
similarities, as the manifest and our harness do.
Each split maps 1:1 to a test task of our harness (ct500 / t500v81 / t500v95 TASKS: entry + split), so every model gets the same
query / document prefixes as on the 500q test sets (devfull4.run._prefixes, patembed's PatenTEB prompts via patent_models).
Embeddings: content-addressed devfull4 cache under /weka/aps/specter3/haystack/scorecache (own root).
Usage: hay_eval.py fill <model> [i/N] | eval <model>      <model> = a test-baseline name (run_t500v81.config) or paecter / patembed-large
Results: scratch/haystack/results/<model>__<task>.json (per-query ndcg@10 / mrr + means)."""
import glob, json, os, sys, time
import numpy as np
import pyarrow.dataset as pad, pyarrow.ipc as ipc
sys.path.insert(0, "/root/specterv3_development/scratch/testlabels"); sys.path.insert(0, "/root/specterv3_development/scratch/cached500q")
import run_t500v81, t500v95  # noqa: F401  (registers every test task; Octen + hfmean registry entries)
import patent_models  # noqa: F401  (paecter, patembed-large + PatenTEB prompt hook)
from devfull import models
from devfull.run import _papers, _agg_top3
from devfull4 import cache, run
HAY = os.environ.get("HAY_DIR", "/weka/aps/specter3/haystack/v97"); OUT = os.environ.get("HAY_OUT", "/root/specterv3_development/scratch/haystack/results")
# 2026-11-30: HAY_OUT = results dir (opt-in copies -> results_optin). HAY_DIR=/weka/aps/specter3/haystack/v102 scores the statement haystack (collection v102, internal_statement pool50 v2; same contract)
cache.ROOT = "/weka/aps/specter3/haystack/scorecache"
TASKS = t500v95.ct500.TASKS


def splits():
    """-> [(task, dataset dir, split, list_scoring)] for every haystack split that maps to a test task"""
    by_entry = {(sp["entry"], sp["split"]): t for t, sp in TASKS.items()}
    out = []
    for man in sorted(glob.glob(f"{HAY}/*/manifest.json")):
        m = json.load(open(man)); d = os.path.dirname(man); name = os.path.basename(d)
        for sd in sorted(glob.glob(f"{d}/queries/split=*")):
            sp = sd.rsplit("=", 1)[1]
            t = by_entry.get((name, sp))
            if t is None:
                print(f"[hay] no test task for {name}/{sp}: skipped", flush=True); continue
            out.append((t, d, sp, (m.get("eval") or {}).get("scoring") == "list"))
    return out


_DS = {}
def docstore(d):
    if d not in _DS:
        f = f"{d}/document_store.arrow"
        try: tb = ipc.open_file(f).read_all()
        except Exception: tb = ipc.open_stream(f).read_all()
        _DS[d] = dict(zip(tb.column("doc_id").to_pylist(), tb.column("text").to_pylist()))
    return _DS[d]


def load_split(d, sp):
    rd = lambda k: pad.dataset(f"{d}/{k}/split={sp}", format="parquet").to_table().to_pandas()
    return rd("queries"), rd("corpus"), rd("qrels")


def config_of(model):
    return model if model in ("paecter", "patembed-large", "patembed-large-allprompt", "patembed-large-noprompt") else run_t500v81.config(model)


def inputs(task, d, sp, is_list, mspec):
    """-> (items {key: (side, text)}, query keys [per query: [keys]], corpus doc ids, corpus keys [per doc: [keys]])"""
    spec = {**TASKS[task], "task": task}
    qpre, dpre = run._prefixes(spec, mspec)
    q, c, _ = load_split(d, sp); ds = docstore(d)
    split_p = (lambda t: _papers(t)) if is_list else (lambda t: [t])
    items, qk, ck = {}, [], []
    for t in q.query_text:
        ks = []
        for p in split_p(t):
            k = cache.emb_key("q", qpre + p); items[k] = ("q", qpre + p); ks.append(k)
        qk.append(ks)
    for did in c.doc_id:
        ks = []
        for p in split_p(ds[did]):
            k = cache.emb_key("d", dpre + p); items[k] = ("d", dpre + p); ks.append(k)
        ck.append(ks)
    return items, qk, list(c.doc_id), ck


REUSE = ["/weka/aps/specter3/devtest_t500/scorecache_v81", "/weka/aps/specter3/devtest_t500/scorecache_v95"]   # same texts as 500q test sets


def _old_stores(short):
    """2026-11-24: the haystack texts are the 500q test texts (same source), so reuse this model's test-set embeddings (same content keys)"""
    out, root = [], cache.ROOT
    for r in REUSE:
        if os.path.isdir(os.path.join(r, short.replace("/", "_"))):
            cache.ROOT = r; out.append(cache.Store(short))
    cache.ROOT = root
    return out


REUSE_ALL = REUSE + ["/weka/aps/specter3/devfull2/scorecache"]   # + the shared page cache (the original 17 test sets live there)


def reuse_targeted(short, want):
    """Copy cached embeddings for the keys in `want` from every REUSE_ALL store of this model, reading only each chunk's key array
    (20 bytes/key) and loading a chunk's values only when it holds a wanted key. -> {key: vector}"""
    found, t0, nk = {}, time.time(), 0
    for r in REUSE_ALL:
        dd = os.path.join(r, short.replace("/", "_"))
        for f in sorted(glob.glob(f"{dd}/*.npz")):
            if len(found) == len(want):
                break
            z = np.load(f); ks = z["keys"]; nk += len(ks)
            rows = [i for i, k in enumerate(ks) if (b := k.tobytes()) in want and b not in found]
            if rows:
                v = z["vals"]
                for i in rows:
                    found[ks[i].tobytes()] = v[i]
    print(f"[reuse {short}] {len(found)}/{len(want)} found in cached embeddings (scanned {nk} keys, {time.time() - t0:.0f}s)", flush=True)
    return found


def fill(model, shard=(0, 1)):
    cfg = config_of(model); short, mspec = run.resolve(cfg); store = cache.Store(short); m, t0 = None, time.time()
    S = splits(); allitems = {}
    for task, d, sp, is_list in S:
        allitems.update(inputs(task, d, sp, is_list, mspec)[0])
    store.refresh()
    want = {k for k in store.missing(allitems) if int.from_bytes(k[:4], "big") % shard[1] == shard[0]}
    hit = reuse_targeted(short, want)                  # copy every cached embedding of this shard's keys first; encode only the rest
    if hit:
        ks = list(hit); store.add(ks, np.stack([hit[k] for k in ks]))
    for task, d, sp, is_list in S:
        items, *_ = inputs(task, d, sp, is_list, mspec); store.refresh()
        todo = [k for k in store.missing(items) if int.from_bytes(k[:4], "big") % shard[1] == shard[0]]
        if todo and os.environ.get("HAY_NO_ENCODE"):   # 2026-11-30: opt-in copies must be fully cached (CPU-only runs)
            raise RuntimeError(f"{len(todo)} keys not cached (HAY_NO_ENCODE)")
        print(f"[fill {short} {shard[0]}/{shard[1]}] {task}: {len(items)} keys, {len(todo)} to compute", flush=True)
        if not todo:
            continue
        if m is None:
            m = models.build(cfg)
        todo.sort(key=lambda k: len(items[k][1]))
        for s in range(0, len(todo), run.CHUNK):
            ks = todo[s:s + run.CHUNK]; store.add(ks, run._compute(m, False, [items[k] for k in ks]))
            print(f"    {min(s + run.CHUNK, len(todo))}/{len(todo)}  {time.time() - t0:.0f}s", flush=True)


# 2026-12-01: haystack corpora hold the same document under several ids (the id encodes the role it was pooled under, e.g.
# nfcorpus_pos:...:MED-10 / nfcorpus_neg:...:MED-10), and only the copy pooled for a query carries its label, so the twin of a positive counts
# as non-relevant (78-92% of queries on LR-Bench / NFCorpus / PatentMatch). HAY_DEDUP=1 collapses identical documents (same embedding keys =
# same text): a copy is relevant if any copy is; it is skipped only if a copy is skipped and none is relevant. Default off (unchanged output).
DEDUP = os.environ.get("HAY_DEDUP") == "1"


def _canon(doc_keys):
    """per-doc hashable identity (embedding key / tuple of keys) -> (canonical index per doc, mask of canonical docs)"""
    first = {}; canon = np.fromiter((first.setdefault(k, i) for i, k in enumerate(doc_keys)), np.int64, len(doc_keys))
    return canon, canon == np.arange(len(doc_keys))


def _dedup(keep, rel, cz):
    if not DEDUP or cz is None:
        return keep, rel
    canon, is_c = cz
    relc = np.zeros(len(rel), np.int8); np.maximum.at(relc, canon, rel.astype(np.int8))
    skc = np.zeros(len(rel), bool); np.logical_or.at(skc, canon, ~keep)
    return is_c & ~(skc & (relc == 0)), relc


def _metrics(scores, rel):
    """scores, rel over the ranked (non-skip) corpus; ties broken against relevant documents"""
    order = np.lexsort((rel, -scores))            # primary: score desc; ties: non-relevant (0) first
    r = rel[order]; nrel = int(rel.sum())
    gains = r[:10] / np.log2(np.arange(2, min(10, len(r)) + 2))
    ideal = (1.0 / np.log2(np.arange(2, min(nrel, 10) + 2))).sum()
    hit = np.flatnonzero(r)
    # 2026-11-24 (user): the haystack metrics are recall@10 / 20 / 50 = relevant documents in the top k / all relevant documents of the query
    # 2026-12-01 (user: "we can get R@250, R@500 and R@1000"): HAY_EXTRA_KS="250,500,1000" adds deeper recalls (default: none, unchanged output)
    ks = (10, 20, 50) + tuple(int(x) for x in os.environ.get("HAY_EXTRA_KS", "").split(",") if x)
    rec = {f"recall@{k}": float(r[:k].sum() / nrel) if nrel else 0.0 for k in ks}
    return dict(ndcg10=float(gains.sum() / ideal) if ideal > 0 else 0.0, mrr=float(1.0 / (hit[0] + 1)) if len(hit) else 0.0, **rec)


def evaluate(model):
    cfg = config_of(model); short, mspec = run.resolve(cfg); store = cache.Store(short); os.makedirs(OUT, exist_ok=True)
    for task, d, sp, is_list in splits():
        items, qk, docs, ck = inputs(task, d, sp, is_list, mspec)
        miss = store.missing(items)
        if miss:
            raise RuntimeError(f"{short} {task}: {len(miss)} keys not in cache -- run fill first")
        q, c, qr = load_split(d, sp)
        flatd = [k for ks in ck for k in ks]; D = store.get(flatd).astype(np.float32)
        if mspec.get("score") == "cos":
            D = D / np.linalg.norm(D, axis=1, keepdims=True)
        dends = np.cumsum([len(ks) for ks in ck]); dix = {did: i for i, did in enumerate(docs)}
        cz = _canon([tuple(ks) for ks in ck]) if DEDUP else None
        rel_of, skip_of = {}, {}
        for qid, did, lab, sk in zip(qr.query_id, qr.doc_id, qr.label, qr["skip"]):
            (skip_of if sk else rel_of).setdefault(qid, set()).add(did) if (sk or lab == 1) else None
        per = []
        for qid, ks in zip(q.query_id, qk):
            Q = store.get(ks).astype(np.float32)
            if mspec.get("score") == "cos":
                Q = Q / np.linalg.norm(Q, axis=1, keepdims=True)
            if mspec.get("score") == "l2":
                sim = -np.sqrt(np.maximum((Q * Q).sum(1)[:, None] + (D * D).sum(1)[None, :] - 2 * Q @ D.T, 0.0))
            else:
                sim = Q @ D.T
            if is_list:
                s = np.array([_agg_top3(sim[:, e - len(k):e]) for k, e in zip(ck, dends)])
            else:
                s = sim[0]
            keep = np.ones(len(docs), bool)
            for did in skip_of.get(qid, ()):
                keep[dix[did]] = False
            rel = np.zeros(len(docs), np.int8)
            for did in rel_of.get(qid, ()):
                rel[dix[did]] = 1
            keep, rel = _dedup(keep, rel, cz)
            per.append(dict(qid=qid, n_rel=int(rel[keep].sum()), n_ranked=int(keep.sum()), **_metrics(s[keep], rel[keep])))
        res = dict(model=short, config_arg=cfg, task=task, haystack=os.path.basename(d), split=sp, scoring="list" if is_list else "single_vector",
                   collection=os.path.basename(HAY), variant="gpt_sol_6_1_labels_cached_test_500q_pool50/v2", n_queries=len(per),
                   corpus=len(docs), ndcg10=float(np.mean([p["ndcg10"] for p in per])), mrr=float(np.mean([p["mrr"] for p in per])),
                   **{f"recall@{k}": float(np.mean([p[f"recall@{k}"] for p in per])) for k in (10, 20, 50)}, per_query=per)
        json.dump(res, open(f"{OUT}/{short}__{task}.json", "w"))
        print(f"[hay eval {short}] {task}: q={len(per)} corpus={len(docs)} R@10={res['recall@10']:.4f} R@20={res['recall@20']:.4f} R@50={res['recall@50']:.4f} ndcg@10={res['ndcg10']:.4f}", flush=True)


if __name__ == "__main__":
    ph, mdl = sys.argv[1], sys.argv[2]
    if ph == "fill":
        fill(mdl, tuple(map(int, (sys.argv[3] if len(sys.argv) > 3 else "0/1").split("/"))))
    elif ph == "eval":
        evaluate(mdl)
    else:
        for x in splits(): print(x)
