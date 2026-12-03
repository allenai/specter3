"""(2026-11-25) Per-test-set late-interaction results from a harness run dir -> {set: {ndcg, mrr, n}} keyed like our test sets:
<name>_test500q -> <name>; the 4 ADHTEB cohorts pooled by rows; s2and_author_disambiguation_v2 -> s2and_v2.
Usage: build_late_sets.py <run dir> <out json>"""
import csv, glob, json, os, sys
R, OUT = sys.argv[1], sys.argv[2]
rows = {}
for f in glob.glob(f"{R}/PerQueryReranking_*_test500q_results.csv"):
    name = os.path.basename(f)[len("PerQueryReranking_"):-len("_test500q_results.csv")]
    m = list(csv.DictReader(open(f)))[-1]; n = json.load(open(f"{R}/stats/{name}_test500q.json"))["n_samples"]
    key = "adhteb" if name.startswith("adhteb_") else {"s2and_author_disambiguation_v2": "s2and_v2"}.get(name, name)
    rows.setdefault(key, []).append((float(m["maxsim_ndcg@10"]), float(m["maxsim_mrr"]), n))
out = {k: dict(ndcg=sum(a * c for a, _, c in v) / sum(c for *_, c in v), mrr=sum(b * c for _, b, c in v) / sum(c for *_, c in v), n=sum(c for *_, c in v))
       for k, v in rows.items()}
json.dump(out, open(OUT, "w"), indent=1); print(len(out), "sets ->", OUT)
