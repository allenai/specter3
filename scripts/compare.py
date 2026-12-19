"""Difference between two scored models, with the report's significance test.

    python scripts/evaluate.py --model specter3-base,harrier-0.6b --sets dev
    python scripts/compare.py specter3-base harrier-0.6b --sets dev

Reads the per-row results that scripts/evaluate.py wrote to <out>/<model>/ and prints A - B on every set both models
were scored on and on each group of sets (macro average), with a 95% interval from a paired bootstrap that resamples
queries (1,000 draws). `*` marks an interval that excludes 0. --json <file> also writes the numbers.
"""
from __future__ import annotations

import argparse
import json
import os

from specter3.eval import stats
from specter3.eval.data import select_sets


def rows(out: str, model: str, kind: str, split: str, name: str, variant: str, compress: bool):
    for suffix in (("__compress", "") if compress else ("", "__compress")):
        path = f"{out}/{model}/{kind}__{split}__{name}{suffix}.json"
        if os.path.exists(path) and variant in (res := json.load(open(path))):
            return res[variant]["rows"]
    return None


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("a", help="model name as under <out>/ (a folder scored by path is <parent>__<folder>)")
    ap.add_argument("b")
    ap.add_argument("--sets", default="dev")
    ap.add_argument("--out", default="results")
    ap.add_argument("--retrieval", action="store_true", help="compare whole-corpus retrieval results (default metric recall@100)")
    ap.add_argument("--metric", help="default: ndcg@10 for ranking, recall@100 for retrieval")
    ap.add_argument("--variant", default="full", help="embedding variant of A, e.g. bin1024 (scored with --compress)")
    ap.add_argument("--variant-b", help="variant of B (default: the same as A's)")
    ap.add_argument("--json")
    a = ap.parse_args()
    kind = "retrieval" if a.retrieval else "ranking"
    metric = a.metric or ("recall@100" if a.retrieval else "ndcg@10")
    vb = a.variant_b or a.variant
    per_set, groups, skipped = {}, {}, []
    for split, s in select_sets(a.sets):
        ra, rb = rows(a.out, a.a, kind, split, s["name"], a.variant, a.variant != "full"), rows(a.out, a.b, kind, split, s["name"], vb, vb != "full")
        key = f"{split}:{s['name']}"
        if ra is None or rb is None:
            skipped.append(key)
            continue
        if [r["qid"] for r in ra] != [r["qid"] for r in rb]:
            raise SystemExit(f"{key}: the two models were scored on different rows")
        per_set[key] = ([r[metric] for r in ra], [r[metric] for r in rb], [r["qid"] for r in ra])
        for label in (f"{split} all", f"{split} {s['group']}", f"{split} {s['domain']}"):
            groups.setdefault(label, []).append(key)
    if not per_set:
        raise SystemExit(f"no set has {kind} results of both models under {a.out}/")
    res = stats.paired(per_set, groups)
    print(f"{a.a} - {a.b}, {kind} {metric}" + (f" ({a.variant} vs {vb})" if (a.variant, vb) != ("full", "full") else ""))
    for name in list(per_set) + list(groups):
        r = res[name]
        sets = f"  ({r['sets']} sets)" if "sets" in r else ""
        print(f"  {name:44s} {r['diff']:+.4f}{'*' if r['significant'] else ' '}  [{r['low']:+.4f}, {r['high']:+.4f}]{sets}")
    if skipped:
        print(f"  not scored for both models: {', '.join(skipped)}")
    if a.json:
        json.dump({"a": a.a, "b": a.b, "kind": kind, "metric": metric, "variants": [a.variant, vb], "results": res}, open(a.json, "w"), indent=1)


if __name__ == "__main__":
    main()
