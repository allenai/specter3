"""Score models on the released evaluation sets.

    export SPECTER3_DATA=/path/to/specter3_data
    python scripts/evaluate.py --model specter3-base --sets test                # ranking, nDCG@10 and MRR
    python scripts/evaluate.py --model specter3 --sets test --retrieval         # whole-corpus retrieval, recall@k
    python scripts/evaluate.py --model specter3-base --sets test --compress     # truncated and binary embeddings
    python scripts/evaluate.py --model baselines --sets dev,test --rerankers

--model takes a name or group (specter3, baselines, late, rerankers, deciders) from configs/eval/models.yaml, or any Sentence
Transformers id or local folder. The late-interaction models and pplx-decider run in their own environments
(scripts/setup_env.sh); this script starts them there by itself.
--sets takes dev, test, or <split>:<name> from configs/eval/sets.yaml. Results are written to <out>/<model>/ and reused on a rerun.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys

import numpy as np

from specter3.eval import metrics, models, rank
from specter3.eval.data import config_file, select_sets
from specter3.paths import set_data_root

EXPECTED = config_file("expected.json")


def run(model, name, spec, sets, kind, compress, out_dir, aggregation="top3") -> dict:
    """-> {(split, set name): {variant: metrics}}, computing what is not on disk yet."""
    results = {}
    for split, s in sets:
        if kind == "retrieval" and "retrieval" not in s:
            continue
        if aggregation != "top3" and not s.get("list"):
            continue
        path = f"{out_dir}/{name}/{kind}__{split}__{s['name']}{'__compress' if compress else ''}{'' if aggregation == 'top3' else '__' + aggregation}.json"
        if not os.path.exists(path):
            try:
                if spec.get("loader") == "ensemble":
                    res = rank.ensemble_set([json.load(open(path.replace(f"/{name}/", f"/{m}/"))) for m in spec["members"]])
                else:
                    res = rank.rank_set(model(), s, split, compress, aggregation) if kind == "ranking" else rank.retrieve_set(model(), s, compress)
            except FileNotFoundError as e:
                print(f"  {split}:{s['name']}: skipped, not found ({e})", flush=True)
                continue
            os.makedirs(os.path.dirname(path), exist_ok=True)
            json.dump({"model": spec.get("id", name), "set": s["name"], "split": split, "kind": kind, **res}, open(path + ".tmp", "w"))
            os.replace(path + ".tmp", path)
        res = json.load(open(path))
        results[(split, s["name"])] = {v: r["metrics"] for v, r in res.items() if isinstance(r, dict) and "metrics" in r}
        m = results[(split, s["name"])]["full"]
        shown = "  ".join(f"{k} {m[k]:.4f}" for k in (("ndcg@10", "mrr") if kind == "ranking" else ("recall@100", "recall@1000")))
        print(f"  {split}:{s['name']}  {shown}", flush=True)
    return results


def summarize(name, sets, results, kind, compress):
    expected = json.load(open(EXPECTED)).get(name, {})
    by = lambda keep, metric, v="full": [results[(sp, s["name"])][v][metric] for sp, s in sets if (sp, s["name"]) in results and keep(sp, s)]
    line = lambda label, vals: print(f"  {label:28s} {np.mean(vals):.4f}  ({len(vals)} sets)") if vals else None
    for split in dict.fromkeys(sp for sp, _ in sets):
        if kind == "ranking":
            print(f"[{name}] {split} ranking, mean nDCG@10 over sets")
            line("all", by(lambda sp, s: sp == split, "ndcg@10"))
            for g in ("trained", "heldout", "test_only"):
                line(g, by(lambda sp, s: sp == split and s["group"] == g, "ndcg@10"))
            for d in ("science", "patent"):
                line(d, by(lambda sp, s: sp == split and s["domain"] == d, "ndcg@10"))
            ref = expected.get(split, {})
            diffs = {s["name"]: results[(sp, s["name"])]["full"]["ndcg@10"] - ref[s["name"]] for sp, s in sets
                     if sp == split and (sp, s["name"]) in results and s["name"] in ref}
        else:
            print(f"[{name}] {split} retrieval, mean recall over sets")
            for k in (100, 500, 1000):
                line(f"recall@{k} (deep sets)", by(lambda sp, s: sp == split and s.get("retrieval", {}).get("deep"), f"recall@{k}"))
            for k in (50, 100):
                line(f"recall@{k} (small sets)", by(lambda sp, s: sp == split and not s.get("retrieval", {}).get("deep", True), f"recall@{k}"))
            ref = expected.get("retrieval", {})
            diffs = {s["name"]: results[(sp, s["name"])]["full"]["recall@100"] - ref[s["name"]]["recall@100"] for sp, s in sets
                     if sp == split and (sp, s["name"]) in results and s["name"] in ref}
        if diffs:
            worst = max(diffs, key=lambda n: abs(diffs[n]))
            print(f"  against the report's per-set values: mean difference {np.mean(list(diffs.values())):+.4f}, "
                  f"largest {diffs[worst]:+.4f} ({worst})")
        if compress:
            metric = "ndcg@10" if kind == "ranking" else "recall@100"
            keep = (lambda sp, s: sp == split) if kind == "ranking" else (lambda sp, s: sp == split and s.get("retrieval", {}).get("deep"))
            some = next((r for r in results.values()), {})
            for v in some:
                line(f"{v} {metric}", by(keep, metric, v))


def run_in_env(name: str, env: str, a) -> bool:
    """Score model `name` with the interpreter of environment `env`; its results land in the same folder."""
    py = models.env_python(env)
    if py is None:
        print(f"  needs the {env} environment, which is not set up: run scripts/setup_env.sh {env}", flush=True)
        return False
    cmd = [py, os.path.abspath(__file__), "--model", name, "--sets", a.sets, "--out", a.out, "--device", a.device]
    cmd += (["--data", a.data] if a.data else []) + (["--cache", a.cache] if a.cache else []) + (["--compress"] if a.compress else [])
    print(f"  running in the {env} environment ({py})", flush=True)
    return subprocess.run(cmd, env={**os.environ, "SPECTER3_NO_SUMMARY": "1"}).returncode == 0


def other_env():
    raise FileNotFoundError("no result from the model's own environment")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True)
    ap.add_argument("--sets", default="test")
    ap.add_argument("--retrieval", action="store_true", help="whole-corpus retrieval instead of ranking")
    ap.add_argument("--compress", action="store_true", help="also score truncated, binary and rescored embeddings")
    ap.add_argument("--rerankers", action="store_true", help="also run the rerankers of configs/eval/models.yaml (ranking only)")
    ap.add_argument("--aggregation", default="top3", choices=metrics.AGGREGATIONS,
                    help="set-to-set sets, embedders, ranking only: how the pairwise similarities are combined (top3 = the report's "
                         "s1 + s2/2 + s3/3; whole = each set embedded as one text). Another choice scores only those sets, into its own files")
    ap.add_argument("--models", help="extra model list(s) in the format of configs/eval/models.yaml, comma-separated: your own "
                                     "checkpoints with the settings they were trained with")
    ap.add_argument("--data", help="data folder (default: SPECTER3_DATA)")
    ap.add_argument("--out", default="results")
    ap.add_argument("--cache", help="embedding cache folder (default: <out>/embeddings)")
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    if a.data:
        set_data_root(a.data)
    if a.models:
        os.environ["SPECTER3_MODELS"] = a.models   # read by models.select_models, here and in a child environment
    sets = select_sets(a.sets)
    kind = "retrieval" if a.retrieval else "ranking"
    missing = []
    for name, spec in models.select_models(a.model, a.rerankers).items():
        if a.retrieval and spec.get("loader") in ("cross_encoder", "late", "decider", "ensemble"):
            continue
        if a.aggregation != "top3" and (a.retrieval or spec.get("loader", "st") not in ("st", "hf")):
            continue
        print(f"[{name}] {spec.get('id') or ' + '.join(spec['members'])}", flush=True)
        loaded = []
        model = lambda: loaded[0] if loaded else loaded.append(models.build(name, spec, a.cache or f"{a.out}/embeddings", a.device)) or loaded[0]
        if not models.in_env(spec.get("env")):   # scored by a child process in the model's environment, then read from disk here
            run_in_env(name, spec["env"], a)
            model = other_env
        results = run(model, name, spec, sets, kind, a.compress, a.out, a.aggregation)
        if os.environ.get("SPECTER3_NO_SUMMARY"):
            continue
        if results:
            summarize(name, sets, results, kind, a.compress)
        else:
            missing.append(name)
    if missing:
        raise SystemExit(f"nothing was scored for: {', '.join(missing)} (is the data in the data folder?)")


if __name__ == "__main__":
    main()
