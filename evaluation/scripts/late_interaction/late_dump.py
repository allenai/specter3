"""(2026-12-01) Run a late-interaction harness snapshot's scripts/eval_late_interaction.py UNCHANGED (loaded as a module), and additionally
store every sample's per-candidate scores, so later restrictions (opt-in copies, subsets) need no re-encoding. The snapshot's files are not
edited: score_samples is wrapped in the loaded module (records scorer.score's output per sample, in sample order) and
report.write_dataset_result is wrapped to write <run_dir>/scores/<dataset>.npz next to the stats JSON:
  scores (float32, flat), offsets (n_samples + 1), n_pos, query_id, query_sha1 / cand_sha1 (sha1[:16] of the texts as scored, i.e. after
  --prompts formatting; candidates in the harness order = positives then negatives, or a list-mode sample's candidates), gains (flat),
  and the harness's own per-sample metrics (mrr, mean_rank, ndcg@k, map@k, recall@k) for an exact check.
Usage: late_dump.py <snapshot dir> <eval_late_interaction.py args...>"""
import hashlib, importlib.util, sys
from pathlib import Path
import numpy as np
SNAP = Path(sys.argv[1]).resolve(); ARGS = sys.argv[2:]
spec = importlib.util.spec_from_file_location("eval_late_interaction", SNAP / "scripts" / "eval_late_interaction.py")
E = importlib.util.module_from_spec(spec); sys.modules["eval_late_interaction"] = E; spec.loader.exec_module(E)
h = lambda t: hashlib.sha1(t.encode("utf-8")).hexdigest()[:16]
LAST = {}
_score_samples = E.score_samples


def score_samples(samples, scorer, *a, **k):
    rec = []; orig = scorer.score
    def score(qi, cand):
        s = orig(qi, cand); rec.append(np.asarray(s, dtype=np.float32).reshape(-1)); return s
    scorer.score = score
    try:
        out, stats = _score_samples(samples, scorer, *a, **k)
    finally:
        del scorer.score
    assert len(rec) == len(samples), (len(rec), len(samples))
    LAST.clear(); LAST.update(samples=samples, scores=rec, out=out)
    return out, stats


_write = E.report.write_dataset_result


def write_dataset_result(run_dir, dataset, metrics, keys, stats, *a, **k):
    p = _write(run_dir, dataset, metrics, keys, stats, *a, **k)
    if LAST:
        smp, sc, out = LAST["samples"], LAST["scores"], LAST["out"]
        def cands(s):
            if "candidates" in s: return [c[0] for c in s["candidates"]], [float(c[1] or 0) for c in s["candidates"]]
            return s["positive"] + s["negative"], [1.0] * len(s["positive"]) + [0.0] * len(s["negative"])
        cs = [cands(s) for s in smp]
        assert all(len(c[0]) == len(x) for c, x in zip(cs, sc))
        per = {"mrr": out["mrr"], "mean_rank": out["mean_rank"], **{f"ndcg@{kk}": v for kk, v in out["ndcg"].items()},
               **{f"map@{kk}": v for kk, v in out["map"].items()}, **{f"recall@{kk}": v for kk, v in out["recall"].items()}}
        (Path(run_dir) / "scores").mkdir(exist_ok=True)
        np.savez_compressed(Path(run_dir) / "scores" / f"{dataset}.npz",
                            scores=np.concatenate(sc).astype(np.float32), offsets=np.concatenate([[0], np.cumsum([len(x) for x in sc])]),
                            n_pos=np.array([sum(g > 0 for g in c[1]) for c in cs]), gains=np.concatenate([np.array(c[1], np.float32) for c in cs]),
                            query_id=np.array([str(s.get("query_id")) for s in smp]), query_sha1=np.array([h(s["query"]) for s in smp]),
                            cand_sha1=np.array([h(t) for c in cs for t in c[0]]),
                            **{f"m_{kk}": np.array(v, np.float64) for kk, v in per.items()})
        print(f"[late_dump] {dataset}: {len(smp)} samples, {sum(len(x) for x in sc)} candidate scores -> {run_dir}/scores/{dataset}.npz", flush=True)
        LAST.clear()
    return p


E.score_samples = score_samples
E.report.write_dataset_result = write_dataset_result
E.main(ARGS)
