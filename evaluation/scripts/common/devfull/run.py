"""Run one (model, dataset) dev_full headroom job and write a results JSON.

  python -m devfull.run --config harrier-0.6b --dataset citations_mix5_dev_in

Both eval types come from the dev registry:
  per_query : rank each instance against its own positives + negatives
  list      : gsrm (`eval_mode: list`) -- the anchor is a reviewer profile of N
              papers joined by REVIEWER_PAPER_SEP; each candidate's score is the
              top-3 weighted aggregate s1 + s2/2 + s3/3 over ALL anchor-paper x
              candidate pairwise scores. Bi-encoders and the cross-encoder both
              score those pairs and aggregate identically, so the two families
              stay comparable.
"""
from __future__ import annotations

import argparse
import json
import os
import time

import numpy as np

from devfull import materialize, metrics, models, specs

RESULTS_DIR = "/weka/aps/specter3/devfull_headroom/results"
REVIEWER_PAPER_SEP = "\n\n---\n\n"
REVIEWER_MAX_PAPERS = 20


def _papers(text: str) -> list[str]:
    """Split a reviewer profile into papers (mirrors ReviewerMatchEvaluator._papers)."""
    ps = [p for p in (text.split(REVIEWER_PAPER_SEP) if text else []) if p] or [text or ""]
    return ps[:REVIEWER_MAX_PAPERS]


def _agg_top3(sims: np.ndarray) -> float:
    """s1 + s2/2 + s3/3 over all pairwise scores (single<->single reduces to s1)."""
    top = np.sort(np.asarray(sims).ravel())[::-1][:3]
    return float(sum(v / (i + 1) for i, v in enumerate(top)))


# ------------------------------------------------------------------ bi-encoders

def _biencoder_per_query(model, data, prompt: str, prompted: bool):
    texts, insts = data["texts"], data["instances"]
    qpre = models.query_prefix(prompt) if prompted else ""
    q_ids = sorted({i["q"] for i in insts})
    d_ids = sorted({t for i in insts for t in (i["pos"] + i["neg"])})
    q_row = {t: r for r, t in enumerate(q_ids)}
    d_row = {t: r for r, t in enumerate(d_ids)}
    if hasattr(model, "encode_queries"):          # specter2: adapter differs per side
        Q = model.encode_queries([qpre + texts[t] for t in q_ids])
        D = model.encode_docs([texts[t] for t in d_ids])
    else:
        Q = model.encode([qpre + texts[t] for t in q_ids])
        D = model.encode([texts[t] for t in d_ids])
    per, pairs = [], 0
    for inst in insts:
        cand = inst["pos"] + inst["neg"]
        sims = D[[d_row[t] for t in cand]] @ Q[q_row[inst["q"]]]
        pairs += len(cand)
        per.append(metrics.score_instance(sims.tolist(), len(inst["pos"])))
    return per, pairs, {"unique_queries_encoded": len(q_ids), "unique_docs_encoded": len(d_ids)}


def _biencoder_list(model, data, prompt: str, prompted: bool):
    texts, insts = data["texts"], data["instances"]
    qpre = models.query_prefix(prompt) if prompted else ""
    anchors = [_papers(texts[i["q"]]) for i in insts]
    a_ids = sorted({p for ap in anchors for p in ap})
    d_ids = sorted({t for i in insts for t in (i["pos"] + i["neg"])})
    a_row = {p: r for r, p in enumerate(a_ids)}
    d_row = {t: r for r, t in enumerate(d_ids)}
    if hasattr(model, "encode_queries"):
        A = model.encode_queries([qpre + p for p in a_ids])
        D = model.encode_docs([texts[t] for t in d_ids])
    else:
        A = model.encode([qpre + p for p in a_ids])
        D = model.encode([texts[t] for t in d_ids])
    per, pairs = [], 0
    for inst, ap in zip(insts, anchors):
        av = A[[a_row[p] for p in ap]]                       # [n_anchor_papers, d]
        cand = inst["pos"] + inst["neg"]
        dv = D[[d_row[t] for t in cand]]                     # [n_cand, d]
        sim = av @ dv.T                                      # [n_anchor_papers, n_cand]
        pairs += sim.size
        scores = [_agg_top3(sim[:, j]) for j in range(sim.shape[1])]
        per.append(metrics.score_instance(scores, len(inst["pos"])))
    return per, pairs, {"unique_anchor_papers_encoded": len(a_ids),
                        "unique_docs_encoded": len(d_ids)}


# ---------------------------------------------------------------- cross-encoder

def _cross_per_query(model, data, prompt: str, prompted: bool):
    texts, insts = data["texts"], data["instances"]
    qpre = models.query_prefix(prompt) if prompted else ""
    per, pairs = [], 0
    for inst in insts:
        q = qpre + texts[inst["q"]]
        cand = inst["pos"] + inst["neg"]
        scores = model.score([(q, texts[t]) for t in cand])
        pairs += len(cand)
        per.append(metrics.score_instance(scores, len(inst["pos"])))
    return per, pairs, {}


def _cross_list(model, data, prompt: str, prompted: bool):
    texts, insts = data["texts"], data["instances"]
    qpre = models.query_prefix(prompt) if prompted else ""
    per, pairs = [], 0
    for inst in insts:
        ap = _papers(texts[inst["q"]])
        cand = inst["pos"] + inst["neg"]
        flat = [(qpre + a, texts[t]) for t in cand for a in ap]
        s = np.asarray(model.score(flat)).reshape(len(cand), len(ap))
        pairs += s.size
        scores = [_agg_top3(s[j]) for j in range(len(cand))]
        per.append(metrics.score_instance(scores, len(inst["pos"])))
    return per, pairs, {}


def evaluate(config: str, dataset: str, *, out_dir: str = RESULTS_DIR,
             save_per_instance: bool = True, device: str = "cuda",
             slice_idx: int | None = None, slice_n: int | None = None) -> dict:
    return evaluate_with(models.build(config, device=device), config, dataset,
                         out_dir=out_dir, save_per_instance=save_per_instance,
                         slice_idx=slice_idx, slice_n=slice_n)


def evaluate_with(model, config: str, dataset: str, *, out_dir: str = RESULTS_DIR,
                  save_per_instance: bool = True,
                  slice_idx: int | None = None, slice_n: int | None = None) -> dict:
    """Score an ALREADY-LOADED model, so a worker can reuse one 4B model across datasets.

    `slice_idx`/`slice_n` evaluate only instances `[slice_idx::slice_n]` and write a
    `__slice<i>of<n>` file -- for splitting one very expensive job (zerank-2 on gsrm is
    542k cross-encoder pairs, ~15x a normal set) across GPUs. `devfull.merge_slices`
    reassembles them into the canonical result; because the metric aggregate is a plain
    mean over per-instance dicts, the merge is exact.
    """
    data = materialize.load(dataset)
    spec = data["spec"]
    instance_ids = list(range(len(data["instances"])))
    if slice_n:
        instance_ids = instance_ids[slice_idx::slice_n]
        data = {**data, "instances": [data["instances"][i] for i in instance_ids]}
    short, mspec = models.resolve(config)
    prompted = mspec["prompted"]
    is_list = spec["eval_type"] == "list"
    fn = {(False, False): _biencoder_per_query, (False, True): _biencoder_list,
          (True, False): _cross_per_query, (True, True): _cross_list}[
        (model.is_cross_encoder, is_list)]

    t0 = time.time()
    per, pairs, extra = fn(model, data, spec["prompt"], prompted)
    elapsed = time.time() - t0

    result = {
        "config": short, "config_arg": config, "model": mspec.get("model"),
        "params": mspec.get("params"), "dataset": dataset,
        "variant": spec["variant"], "source": spec["root"], "split": spec["split"],
        "eval_type": spec["eval_type"], "prompted": prompted,
        "prompt": spec["prompt"] if prompted else None,
        "prompt_from": spec["prompt_from"],
        "fallback_reason": spec.get("fallback_reason"),
        "n_instances": len(per), "candidate_scorings": pairs,
        "slice": (f"{slice_idx}of{slice_n}" if slice_n else None),
        "instance_ids": (instance_ids if slice_n else None),
        "max_instances": specs.MAX_INSTANCES, "max_negatives": specs.MAX_NEGATIVES,
        "max_rows_per_query": specs.MAX_ROWS_PER_QUERY, "seed": specs.SEED,
        "data_stats": data["stats"], "encode_stats": extra,
        "metrics": metrics.aggregate(per),
        "elapsed_s": round(elapsed, 1), "sec_per_instance": round(elapsed / len(per), 4),
    }
    if save_per_instance:
        result["per_instance"] = per
    os.makedirs(out_dir, exist_ok=True)
    suffix = f"__slice{slice_idx}of{slice_n}" if slice_n else ""
    path = os.path.join(out_dir, f"{short}__{dataset}{suffix}.json")
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(result, f, indent=2)
    os.replace(tmp, path)
    m = result["metrics"]
    print(f"[{short}] {dataset} ({spec['variant']}) n={len(per)} pairs={pairs} "
          f"{elapsed:.1f}s -> {path}")
    print("  " + "  ".join(f"{k}={m[k]:.4f}" for k in
                           ("recall@1", "mrr", "ndcg@10", "map@10", "mean_rank")))
    return result


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True,
                    help="registry key (%s) or st:/path[,=NAME] for a finetuned checkpoint"
                         % ", ".join(sorted(models.REGISTRY)))
    ap.add_argument("--dataset", required=True, choices=sorted(specs.SPECS))
    ap.add_argument("--out-dir", default=RESULTS_DIR)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--no-per-instance", action="store_true")
    ap.add_argument("--slice", default=None, metavar="I/N",
                    help="evaluate only instances [I::N] into a __sliceIofN file")
    a = ap.parse_args()
    si = sn = None
    if a.slice:
        si, sn = (int(x) for x in a.slice.split("/"))
    evaluate(a.config, a.dataset, out_dir=a.out_dir, device=a.device,
             save_per_instance=not a.no_per_instance, slice_idx=si, slice_n=sn)


if __name__ == "__main__":
    main()
