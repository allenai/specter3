"""Score PRX tasks from saved embeddings.  score.py --model M [--bench sci pat] [--device cpu|cuda]

SciRepEval (mirrors allenai/scirepeval evaluation/evaluator.py IREvaluator): for each test query with an embedding,
rank only the candidates listed in its qrels (re-ranking). Scores:
  hf models: "l2"  = -euclidean distance on the raw embeddings (exactly SciRepEval's code)
             "cos" = cosine similarity (what the SciTBERT paper says it uses)
  st models: "prompt" = prompted query vs raw doc (cosine; embeddings are unit-norm so l2 == cos ranking)
             "plain"  = unprompted query (= its document embedding) for the symmetric tasks
pytrec_eval metrics {map, ndcg} (full-list nDCG, as SciRepEval), mean over evaluated queries, x100.

PatRepEval (mirrors tgebhart/patrepeval prx.py, read not executed): rank the WHOLE corpus by cosine, keep the
top 200 per query, pytrec_eval {map, ndcg_cut_10}, mean over queries, x100. Assignee Patent Match: mean of the raw
row embeddings per query_id, then L2. Variants: query side doc-mode ("code"/"plain") or prompted ("prompt");
"+exself" additionally drops the query's own document from its ranking (paper B.5 says queries are excluded from the
corpus, but the released corpora contain some query ids and the released code does not drop them).
"""
import argparse, json, os, pickle, sys, time
import numpy as np, pytrec_eval, torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import DATA, EMB, ROOT, MODELS, SCI_SYM, PAT_SYM, LADDER_SYM, SCI_ADHOC


def load_docs(d):
    keys = open(f"{d}/doc_keys.txt").read().split("\n")
    parts = sorted(os.listdir(f"{d}/docs"))
    parts = [p for p in parts if p.startswith("part_") and p.endswith(".npy") and ".tmp" not in p]
    E = np.concatenate([np.load(f"{d}/docs/{p}") for p in parts])
    assert len(E) == len(keys), (d, len(E), len(keys))
    return {k: i for i, k in enumerate(keys)}, E


def load_queries(d, name):
    z = np.load(f"{d}/queries/{name.replace(' ', '_')}.npz")
    return {k: i for i, k in enumerate(z["keys"].tolist())}, z["emb"].astype(np.float32)


def trec(qrels, run, metrics):
    ev = pytrec_eval.RelevanceEvaluator(qrels, set(metrics))
    res = ev.evaluate(run)
    return {m: round(100 * float(np.mean([r[m] for r in res.values()])), 2) for m in metrics} | {"n_q": len(res)}


def score_sci(model, d, out):
    cfg = MODELS[model]; st = cfg["kind"] == "st"
    data = pickle.load(open(f"{DATA}/sci_tasks.pkl", "rb"))
    idx, E = load_docs(d); E = E.astype(np.float32)
    En = E / np.linalg.norm(E, axis=1, keepdims=True).clip(1e-12)
    for name, t in data["tasks"].items():
        g = t["group"]; qrels = t["qrels"]
        variants = {}
        if st and cfg.get("ladder"):   # 2026-11-24: ladder format = unprompted doc embedding on LADDER_SYM, prompted query elsewhere
            if name in LADDER_SYM:
                variants["ladder"] = ("cos", lambda q: En[idx[f"{g}\t{q}"]])
            else:
                qi, Q = load_queries(d, name)
                variants["ladder"] = ("cos", lambda q: Q[qi[q]] if q in qi else None)
        elif st:
            qi, Q = load_queries(d, name)
            variants["prompt"] = ("cos", lambda q: Q[qi[q]] if q in qi else None)
            if name in SCI_SYM:
                variants["plain"] = ("cos", lambda q: En[idx[f"{g}\t{q}"]])
        elif cfg["kind"] == "s2":       # 2026-11-24: SPECTER2-PRX (proximity on both sides) and SPECTER2-qry (adhoc_query queries)
            variants["l2"] = ("l2", lambda q: E[idx[f"{g}\t{q}"]])
            variants["cos"] = ("cos", lambda q: En[idx[f"{g}\t{q}"]])
            if name in SCI_ADHOC:
                qi, Q = load_queries(d, name)
                variants["qry_l2"] = ("l2", lambda q: Q[qi[q]] if q in qi else None)
                variants["qry_cos"] = ("cos", lambda q: Q[qi[q]] if q in qi else None)
            else:
                variants["qry_l2"], variants["qry_cos"] = variants["l2"], variants["cos"]
        else:
            variants["l2"] = ("l2", lambda q: E[idx[f"{g}\t{q}"]])
            variants["cos"] = ("cos", lambda q: En[idx[f"{g}\t{q}"]])
        res = {}
        for v, (sim, qf) in variants.items():
            run = {}
            for q, cands in qrels.items():
                if f"{g}\t{q}" not in idx:
                    continue
                qv = qf(q)
                if qv is None:
                    continue
                cids = [c for c in cands if f"{g}\t{c}" in idx]
                rows = [idx[f"{g}\t{c}"] for c in cids]
                if sim == "l2":
                    s = -np.linalg.norm(E[rows] - qv[None], axis=1)
                else:
                    s = En[rows] @ (qv / max(np.linalg.norm(qv), 1e-12))
                run[q] = {c: float(x) for c, x in zip(cids, s)}
            res[v] = trec(qrels, run, ["map", "ndcg"])
        out.setdefault("sci", {})[name] = res
        print(f"[{model}] sci {name:30s} " + "  ".join(f"{v}: map {r['map']:.2f} ndcg {r['ndcg']:.2f} (nq {r['n_q']})"
                                                       for v, r in res.items()), flush=True)


@torch.no_grad()
def topk_run(Q, C, qids, cids, k, device, exclude_self):
    Ct = torch.nn.functional.normalize(torch.as_tensor(C, dtype=torch.float32, device=device), dim=1)
    cpos = {c: i for i, c in enumerate(cids)}
    run = {}
    for s in range(0, len(Q), 1024):
        q = torch.nn.functional.normalize(torch.as_tensor(Q[s:s + 1024], dtype=torch.float32, device=device), dim=1)
        sims = q @ Ct.T
        if exclude_self:
            for j, qid in enumerate(qids[s:s + 1024]):
                if qid in cpos:
                    sims[j, cpos[qid]] = -float("inf")
        v, ix = sims.topk(k=min(k, len(cids)), dim=1)
        v, ix = v.cpu().numpy(), ix.cpu().numpy()
        for j in range(len(v)):
            run[qids[s + j]] = {cids[int(ix[j, r])]: float(v[j, r]) for r in range(ix.shape[1])}
    return run


def score_pat(model, d, out, device):
    cfg = MODELS[model]; st = cfg["kind"] == "st"
    tasks = pickle.load(open(f"{DATA}/pat_tasks.pkl", "rb"))
    idx, E = load_docs(d)
    for name, t in tasks.items():
        C = E[[idx[k] for k in t["corpus_keys"]]].astype(np.float32)
        qmodes = {}
        if st:
            qi, Qp = load_queries(d, name)
            qmodes["prompt"] = Qp[[qi[k] for k in t["query_keys"]]]
            if name in PAT_SYM:
                qmodes["plain"] = E[[idx[k] for k in t["query_keys"]]].astype(np.float32)
        else:
            qmodes["code"] = E[[idx[k] for k in t["query_keys"]]].astype(np.float32)
        res = {}
        for qm, Qrows in qmodes.items():
            if t["aggregate"]:   # patrepeval prx._maybe_aggregate: mean of the row embeddings per query_id
                order = list(dict.fromkeys(t["query_ids"]))
                pos = {q: i for i, q in enumerate(order)}
                Q = np.zeros((len(order), Qrows.shape[1]), np.float64); cnt = np.zeros(len(order))
                for r, q in enumerate(t["query_ids"]):
                    Q[pos[q]] += Qrows[r]; cnt[pos[q]] += 1
                Q = (Q / cnt[:, None]).astype(np.float32); qids = order
            else:
                Q, qids = Qrows, t["query_ids"]
            for ex in (False, True):
                if ex and t["aggregate"]:
                    continue
                t0 = time.time()
                run = topk_run(Q, C, qids, t["corpus_ids"], 200, device, ex)
                r = trec(t["qrels"], run, ["map", "ndcg_cut_10", "P_5", "P_10"])
                res[qm + ("+exself" if ex else "")] = r
                print(f"[{model}] pat {name:24s} {qm}{'+exself' if ex else '':8s} map {r['map']:.2f} ndcg@10 "
                      f"{r['ndcg_cut_10']:.2f} (nq {r['n_q']}, {time.time() - t0:.0f}s)", flush=True)
        out.setdefault("pat", {})[name] = res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True); ap.add_argument("--bench", nargs="+", default=["sci", "pat"])
    ap.add_argument("--device", default="cpu"); ap.add_argument("--tag", default="")
    a = ap.parse_args()
    torch.set_num_threads(min(64, os.cpu_count()))
    os.makedirs(f"{ROOT}/results", exist_ok=True)
    fn = f"{ROOT}/results/{a.model}{a.tag}.json"
    out = json.load(open(fn)) if os.path.exists(fn) else {}
    for b in a.bench:
        d = f"{EMB}/{a.model}{a.tag}/{b}"
        if b == "sci":
            score_sci(a.model, d, out)
        else:
            score_pat(a.model, d, out, a.device)
        json.dump(out, open(fn, "w"), indent=1)


if __name__ == "__main__":
    main()
