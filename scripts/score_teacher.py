"""Other distillation teachers for the released training rows (the teacher-choice ablation).

The released rows carry zerank-2 scores. This script scores the same rows (positive and ten negatives) with another
reranker of configs/eval/models.yaml, and writes training rows whose teacher is chosen per task:

    # 1. score: resumable; run one process per GPU with --shard 0/4 ... 3/4. pplx-decider runs in its own environment
    #    (scripts/setup_env.sh decider), which this script switches to by itself.
    python scripts/score_teacher.py score --teacher pplx-decider --out runs/teacher

    # 2. build the rows: per task, the ensemble (sum of the two teachers' z-scored scores per row), pplx-decider alone,
    #    or the released zerank-2 scores (tasks not named keep their released rows)
    python scripts/score_teacher.py build --out runs/teacher

    # 3. train on them
    python scripts/make_config.py teacher_choice --rows runs/teacher/rows
    python scripts/train.py configs/train/ablations/teacher_choice.yaml

The default choice per task is the report's: the ensemble on abstractive descriptions, citations, search, QASPER, patent
citations and statement; pplx-decider on paper and quote; zerank-2 on PatentMatch; no teacher on entity linking and
author disambiguation. Change it with --ensemble and --alone (comma-separated part names). The new scores are scaled
per task so that the teacher distribution (softmax at temperature 2, as in training) has the mean entropy of
zerank-2's on the same rows.
"""
from __future__ import annotations

import argparse
import glob
import hashlib
import os
import subprocess
import sys

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from specter3.eval import models
from specter3.paths import resolve, set_data_root

ENSEMBLE = "abstractive_descriptions,citations_mix5,search,qasper_evidence_reranking,patent_citations,statement"
ALONE = "paper,quote"
TEACHER_TEMP = 2.0


def score(a) -> None:
    from specter3.config import load_config
    from specter3.data_train import build_train_datasets
    spec = models.select_models(a.teacher)[a.teacher]
    if not models.in_env(spec.get("env")):
        py = models.env_python(spec["env"])
        if py is None:
            raise SystemExit(f"{a.teacher} needs the {spec['env']} environment: run scripts/setup_env.sh {spec['env']}")
        raise SystemExit(subprocess.run([py, os.path.abspath(__file__)] + sys.argv[1:]).returncode)
    cfg = load_config(a.config)
    wanted = set((a.parts or f"{ENSEMBLE},{ALONE}").split(","))
    specs, seen = [], set()
    for d in cfg.data.datasets:
        part = d.path.split("/")[0]
        if d.split == "train" and d.row_selection_path and part in wanted and part not in seen:   # quote is listed twice (upsampling)
            seen.add(part)
            d.keep_row_id, d.sample_rows, d.num_negatives = True, None, 10
            specs.append(d)
    shard, n_shards = map(int, a.shard.split("/"))
    model = None
    for d in specs:
        part = d.path.split("/")[0]
        folder = f"{a.out}/{a.teacher}/{part}"
        os.makedirs(folder, exist_ok=True)
        done = {r for f in glob.glob(f"{folder}/*.parquet") for r in pq.read_table(f, columns=["row_id"]).column("row_id").to_pylist()}
        ds = build_train_datasets([d], data_cfg=cfg.data, global_seed=cfg.seed)[d.name]
        cols = ["positive"] + [f"negative_{i}" for i in range(1, 11)]
        todo = [i for i, r in enumerate(ds["row_id"])
                if r not in done and int(hashlib.sha1(str(r).encode()).hexdigest()[:8], 16) % n_shards == shard]
        print(f"[{part}] {len(todo)} rows to score ({len(done)} done)", flush=True)
        for start in range(0, len(todo), a.chunk):
            rows = ds.select(todo[start:start + a.chunk])
            model = model or models.build(a.teacher, spec, "", a.device)
            pairs = [(r["anchor"], r[c]) for r in rows for c in cols]
            s = model.score(pairs).reshape(len(rows), len(cols))
            path = f"{folder}/{shard}of{n_shards}_{start // a.chunk:06d}.parquet"
            pq.write_table(pa.table({"row_id": rows["row_id"], "scores": s.tolist()}), path + ".tmp")
            os.replace(path + ".tmp", path)
            print(f"[{part}] {min(start + a.chunk, len(todo))}/{len(todo)}", flush=True)


def entropy(scores: np.ndarray, scale: float = 1.0) -> float:
    x = scale * scores / TEACHER_TEMP
    p = np.exp(x - x.max(1, keepdims=True))
    p /= p.sum(1, keepdims=True)
    return float(-(p * np.log(np.clip(p, 1e-30, None))).sum(1).mean())


def calibrate(new: np.ndarray, reference: np.ndarray) -> float:
    """c such that softmax(c * new / 2) has the mean row entropy of softmax(reference / 2)."""
    target, lo, hi = entropy(reference), -6.0, 6.0
    for _ in range(60):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if entropy(new, np.exp(mid)) > target else (lo, mid)   # entropy falls as c grows
    return float(np.exp((lo + hi) / 2))


def build(a) -> None:
    z = lambda x: (x - x.mean(1, keepdims=True)) / np.where(x.std(1, keepdims=True) > 0, x.std(1, keepdims=True), 1.0)
    choice = {**{p: "ensemble" for p in a.ensemble.split(",") if p}, **{p: "alone" for p in a.alone.split(",") if p}}
    os.makedirs(f"{a.out}/rows", exist_ok=True)
    for part, how in choice.items():
        files = glob.glob(f"{a.out}/{a.teacher}/{part}/*.parquet")
        if not files:
            raise SystemExit(f"{part}: no {a.teacher} scores under {a.out}/{a.teacher}/{part}: run the score step first")
        new = {r: s for f in files for r, s in zip(*(pq.read_table(f).column(c).to_pylist() for c in ("row_id", "scores")))}
        rows = pq.read_table(resolve(f"{part}/train/training_rows.parquet")).to_pydict()
        short = [i for i, n in enumerate(rows["negative_doc_ids"]) if len(n) < 10]   # not trained on: fewer than ten released negatives
        keep = [i for i in range(len(rows["row_id"])) if i not in set(short)]
        missing = [rows["row_id"][i] for i in keep if rows["row_id"][i] not in new]
        if missing:
            raise SystemExit(f"{part}: {len(missing)} rows have no {a.teacher} score yet: finish the score step")
        N = np.array([new[rows["row_id"][i]] for i in keep], np.float64)
        old = rows.get("zerank2_scores") or [None] * len(rows["row_id"])
        has = np.array([old[i] is not None and len(old[i]) >= 11 for i in keep])
        Z = np.array([old[i][:11] if h else [np.nan] * 11 for i, h in zip(keep, has)], np.float64)
        if how == "ensemble":
            if not has.all():
                raise SystemExit(f"{part}: the ensemble needs zerank-2 scores on every row; use --alone for this part")
            N = z(Z) + z(N)
        c = calibrate(N[has], Z[has]) if has.any() else 1.0
        table = pa.table({"row_id": [rows["row_id"][i] for i in keep], "query_id": [rows["query_id"][i] for i in keep],
                          "negative_doc_ids": [rows["negative_doc_ids"][i][:10] for i in keep], "teacher_scores": (c * N).tolist()})
        pq.write_table(table, f"{a.out}/rows/{part}.parquet")
        above = float((N[:, 1:] >= N[:, :1]).any(1).mean())
        print(f"{part:28s} teacher {how:8s} rows {len(keep):7d}  scale {c:.3f}{'' if has.any() else ' (no zerank-2 scores to match)'}  "
              f"rows with a negative at or above the positive {above:.3f}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", choices=["score", "build"])
    ap.add_argument("--out", required=True)
    ap.add_argument("--teacher", default="pplx-decider", help="a reranker of configs/eval/models.yaml")
    ap.add_argument("--data", help="data folder (default: SPECTER3_DATA)")
    ap.add_argument("--config", default="configs/train/ladder/L6_reranker_distillation.yaml", help="score: its training datasets are scored")
    ap.add_argument("--parts", help="score: only these parts (default: those of --ensemble and --alone's defaults)")
    ap.add_argument("--shard", default="0/1", help="score: i/N, this process scores the i-th of N slices of the rows")
    ap.add_argument("--chunk", type=int, default=500, help="score: rows per saved file")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--ensemble", default=ENSEMBLE, help="build: parts whose teacher is zerank-2 + --teacher")
    ap.add_argument("--alone", default=ALONE, help="build: parts whose teacher is --teacher alone")
    a = ap.parse_args()
    if a.data:
        set_data_root(a.data)
    score(a) if a.step == "score" else build(a)


if __name__ == "__main__":
    main()
