"""Score (model x task x variant) through the content-addressed cache.

  fill : compute every missing embedding / CE score for the given jobs; `--shard i/N` takes the missing keys
         whose digest mod N == i (so N GPUs split one model's work with no coordination).
  eval : all keys present -> per-instance metrics with devfull's own functions (score_instance, top-3 list
         aggregation) -> results/<model>__<task>__<variant>.json (+ per-instance metrics & qids, and the quote
         tag subset).
Model inputs are EXACTLY devfull's: prompted configs get `Instruct: {prompt}\\nQuery: ` on the query side, docs
raw; SPECTER2 uses its per-side adapters; list mode (gsrm, lrbench) splits the anchor AND each candidate into <=20 papers.
Usage: python -m devfull4.run {fill|eval} --config CFG [--jobs task:variant,...|--all] [--shard i/N]"""
from __future__ import annotations

import argparse, json, os, time
import numpy as np
from devfull import metrics, models
from devfull.run import _papers, _agg_top3
from devfull4 import cache, materialize, specs

INTENT_REGISTRY = "/root/specterv3_development/components/specter3_training/configs/dataset_registry_intent"
_INTENT = None


def resolve(config: str):
    """devfull.models.resolve + `st-intent:NAME=path`: a checkpoint trained with INTENT prompts (e.g. citations_1ep),
    scored with the intent registry's prompt/query_type/candidate_type for each task instead of the NL sentence."""
    if config.startswith("st-intent:"):
        short, mspec = models.resolve("st:" + config[len("st-intent:"):])
        return short, {**mspec, "intent": True}
    return models.resolve(config)


def _prefixes(spec: dict, mspec: dict) -> tuple[str, str]:
    """(query prefix, doc prefix) exactly as specter3.instructions builds them."""
    if mspec.get("intent"):
        global _INTENT
        if _INTENT is None:
            import yaml
            _INTENT = {}
            for f in ("dev.yaml", "test.yaml"):
                _INTENT.update(yaml.safe_load(open(f"{INTENT_REGISTRY}/{f}")))
        from devfull4.specter3_instructions import query_prefix, doc_prefix
        e = _INTENT[spec["prompt_from"]]
        return query_prefix(e["prompt"], e.get("query_type")), doc_prefix(e["prompt"], e.get("candidate_type"))
    return (models.query_prefix(spec["prompt"]) if mspec["prompted"] else ""), ""

RESULTS = f"{specs.OUT_ROOT}/results"
SCORES = f"{specs.OUT_ROOT}/scores"     # per-candidate scores per (model, task, variant), for later analysis
CHUNK = 200_000          # missing items encoded/scored per cache write (bounded memory, resumable)
CE_CHUNK = 20_000        # cross-encoder: ~9 min at ~37 pairs/s, so a crash loses minutes, not hours


def _inputs(data: dict, mspec: dict, is_list: bool, is_cross: bool):
    """-> (items to compute: {key: payload}, per-instance key layout). Keys hash the exact prefixed model input."""
    texts, insts = data["texts"], data["instances"]
    qpre, dpre = _prefixes(data["spec"], mspec)
    items, layout = {}, []
    for inst in insts:
        # list mode splits BOTH sides into papers: the anchor (gsrm, lrbench_rc: the reviewer profile is the query) and
        # each candidate (lrbench_pc: the reviewer profiles are the candidates), as specter3's ListModeRerankingEvaluator
        cand = [_papers(texts[t]) if is_list else [texts[t]] for t in inst["pos"] + inst["neg"]]
        anchors = _papers(texts[inst["q"]]) if is_list else [texts[inst["q"]]]
        if is_cross:
            ks = [[cache.pair_key(qpre + a, p) for a in anchors for p in ps] for ps in cand]   # [n_cand][n_anchor*n_paper]
            for ps, row in zip(cand, ks):
                for (a, p), k in zip([(a, p) for a in anchors for p in ps], row):
                    items[k] = (qpre + a, p)
            layout.append(("x", ks))
        else:
            qk = [cache.emb_key("q", qpre + a) for a in anchors]
            dk = [[cache.emb_key("d", dpre + p) for p in ps] for ps in cand]                    # [n_cand][n_paper]
            for a, k in zip(anchors, qk): items[k] = ("q", qpre + a)
            for ps, row in zip(cand, dk):
                for p, k in zip(ps, row): items[k] = ("d", dpre + p)
            layout.append(("e", qk, dk))
    return items, layout


def _score_adaptive(model, payloads: list) -> list:
    """model.score, halving the CE batch on CUDA OOM (zerank-2 at bs 32 OOMs on 2-abstract citation pairs near
    4096 tokens); the smaller batch is kept for the rest of the run since items are length-sorted ascending."""
    import torch
    while True:
        try:
            return model.score(payloads)
        except torch.OutOfMemoryError:
            torch.cuda.empty_cache()
            if model.batch_size <= 1:
                raise
            model.batch_size = max(1, model.batch_size // 2)
            print(f"    OOM -> cross-encoder batch_size {model.batch_size}", flush=True)


def _compute(model, is_cross: bool, payloads: list) -> np.ndarray:
    if is_cross:
        return np.asarray(_score_adaptive(model, payloads), dtype=np.float32)
    qs = [t for s, t in payloads if s == "q"]; ds = [t for s, t in payloads if s == "d"]
    enc_q = model.encode_queries if hasattr(model, "encode_queries") else model.encode
    enc_d = model.encode_docs if hasattr(model, "encode_docs") else model.encode
    Q = enc_q(qs) if qs else None; D = enc_d(ds) if ds else None
    out, iq, idd = [], 0, 0
    for s, _ in payloads:
        if s == "q": out.append(Q[iq]); iq += 1
        else: out.append(D[idd]); idd += 1
    return np.stack(out)


def fill(config: str, jobs, shard=(0, 1)) -> None:
    short, mspec = resolve(config)
    store = cache.Store(short)
    model, t0 = None, time.time()
    for task, variant in jobs:
        data = materialize.load(task, variant)
        is_list = data["spec"]["eval_type"] == "list"
        is_cross = mspec["kind"] == "cross"
        items, _ = _inputs(data, mspec, is_list, is_cross)
        store.refresh()
        todo = [k for k in store.missing(items) if int.from_bytes(k[:4], "big") % shard[1] == shard[0]]
        print(f"[fill {short} {shard[0]}/{shard[1]}] {task}/{variant}: {len(items)} keys, {len(todo)} to compute "
              f"(cache {len(store)})", flush=True)
        if not todo:
            continue
        if model is None:
            model = models.build(config.replace("st-intent:", "st:", 1))
        todo.sort(key=lambda k: len(items[k][1]) + (len(items[k][0]) if is_cross else 0))  # length-bucket
        step = CE_CHUNK if is_cross else CHUNK
        for s in range(0, len(todo), step):
            ks = todo[s:s + step]
            store.add(ks, _compute(model, is_cross, [items[k] for k in ks]))
            print(f"    {min(s + step, len(todo))}/{len(todo)}  {time.time() - t0:.0f}s", flush=True)


def _tag_ids(tag: dict, setting: str, split: str) -> set:
    import pyarrow.dataset as pad, pyarrow.fs as pafs
    path = f"{tag['uri']}/query_tags/dataset_setting={setting}/split={split}"
    t = pad.dataset(path, filesystem=pafs.S3FileSystem(region="us-west-2"), format="parquet").to_table()
    # tag_value is a LABEL string ('no_abstraction_span_in_any_positive' vs 'other'), not a bool -- match it the
    # way the training registry's `tag_include` does (default: the tag's own name)
    want = tag.get("include", tag["name"])
    vals = t.column(tag["column"]).to_pylist()
    return {q for q, v in zip(t.column("query_id").to_pylist(), vals) if v == want}


def evaluate(config: str, task: str, variant: str) -> dict:
    short, mspec = resolve(config)
    store = cache.Store(mspec.get("cache_as", short))       # cache_as: score another config's cached embeddings differently
    data = materialize.load(task, variant); spec = data["spec"]
    is_list, is_cross = spec["eval_type"] == "list", mspec["kind"] == "cross"
    items, layout = _inputs(data, mspec, is_list, is_cross)
    miss = store.missing(items)
    if miss:
        raise RuntimeError(f"{short} {task}/{variant}: {len(miss)} keys not in cache -- run fill first")
    per, flat, offs = [], [], [0]
    for inst, lay in zip(data["instances"], layout):
        if lay[0] == "x":
            s = [store.get(row).astype(np.float64) for row in lay[1]]
            scores = [_agg_top3(r) if is_list else float(r[0]) for r in s]
        else:
            Q = store.get(lay[1]).astype(np.float32)
            D = store.get([k for row in lay[2] for k in row]).astype(np.float32)
            if mspec.get("score") == "cos":                            # cached raw embeddings, normalised here
                Q = Q / np.linalg.norm(Q, axis=1, keepdims=True); D = D / np.linalg.norm(D, axis=1, keepdims=True)
            if mspec.get("score") == "l2":                             # raw embeddings ranked by negative Euclidean distance
                sim = -np.sqrt(np.maximum((Q * Q).sum(1)[:, None] + (D * D).sum(1)[None, :] - 2 * Q @ D.T, 0.0))
            else:
                sim = Q @ D.T                                          # [n_anchor, n_candidate_papers]
            ends = np.cumsum([len(row) for row in lay[2]])
            scores = ([_agg_top3(sim[:, e - len(row):e]) for row, e in zip(lay[2], ends)] if is_list
                      else sim[0].tolist())
        m = metrics.score_instance(scores, len(inst["pos"])); m["qid"] = inst["qid"]; per.append(m)
        flat.extend(scores); offs.append(len(flat))
    # Per-candidate scores for later analysis. Instance i's candidates are scores[offsets[i]:offsets[i+1]] in
    # materialized order (its n_pos positives first, then negatives); cand_text_ids index the task cache's `texts`
    # (devfull4.materialize.load(task, variant)["texts"]), q_text_ids the query text.
    os.makedirs(SCORES, exist_ok=True)
    spath = f"{SCORES}/{short}__{task}__{variant}.npz"
    with open(spath + ".partial", "wb") as f:
        np.savez(f, scores=np.asarray(flat, dtype=np.float32), offsets=np.asarray(offs, dtype=np.int64),
                 n_pos=np.asarray([len(i["pos"]) for i in data["instances"]], dtype=np.int32),
                 qid=np.asarray([str(i["qid"]) for i in data["instances"]]),
                 q_text_ids=np.asarray([i["q"] for i in data["instances"]], dtype=np.int64),
                 cand_text_ids=np.asarray([t for i in data["instances"] for t in i["pos"] + i["neg"]], dtype=np.int64))
    os.replace(spath + ".partial", spath)
    strip = lambda rows: [{k: v for k, v in r.items() if k != "qid"} for r in rows]
    res = dict(config=short, config_arg=config, model=mspec.get("model"), task=task, variant=variant,
               source=spec["root"], split=spec["split"], eval_type=spec["eval_type"], prompted=mspec["prompted"],
               prompt=(spec["prompt"] if mspec["prompted"] else None), intent_prefixes=(list(_prefixes(spec, mspec)) if mspec.get("intent") else None), collection=specs.COLLECTION,
               n_instances=len(per), data_stats=data["stats"], metrics=metrics.aggregate(strip(per)))
    if spec.get("tag"):
        ids = _tag_ids(spec["tag"], spec["setting"], spec["split"]); sub = [r for r in per if r["qid"] in ids]
        res["tag_subsets"] = {spec["tag"]["name"]: dict(n_instances=len(sub), n_queries=len({r['qid'] for r in sub}),
                              metrics=metrics.aggregate(strip(sub)) if sub else None)}
    res["per_instance"] = per
    os.makedirs(RESULTS, exist_ok=True)
    path = f"{RESULTS}/{short}__{task}__{variant}.json"; tmp = path + ".tmp"
    json.dump(res, open(tmp, "w")); os.replace(tmp, path)
    mm = res["metrics"]
    print(f"[eval {short}] {task}/{variant} n={len(per)} ndcg@10={mm['ndcg@10']:.4f} mrr={mm['mrr']:.4f}", flush=True)
    return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("phase", choices=["fill", "eval"]); ap.add_argument("--config", required=True)
    ap.add_argument("--jobs"); ap.add_argument("--all", action="store_true"); ap.add_argument("--shard", default="0/1")
    a = ap.parse_args()
    js = specs.jobs() if a.all else [tuple(j.split(":")) for j in a.jobs.split(",")]
    if a.phase == "fill":
        i, n = map(int, a.shard.split("/")); fill(a.config, js, (i, n))
    else:
        for t, v in js: evaluate(a.config, t, v)
