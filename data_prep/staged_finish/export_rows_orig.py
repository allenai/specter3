"""Run (a) CONTROL (user, 2026-11-03): the same 500q DEV queries and positives as export_rows.py (13 trained tasks), but each query's ORIGINAL
negatives, without GPT-6.1 filtering: every pre-filter candidate negative GPT judged for that query, whatever its label (retain / borderline /
remove), from the set's cooperative_labeling_verdict_records. One row per (instance, positive); K negatives sampled (seeded) from the query's
original negatives minus its positives (K = 10, 5 for paper / quote / statement, as run (a)); rows short of K topped up with random documents of
other queries. -> /weka/aps/specter3/run_a/rows_orig/<task>.parquet + stats.json (incl. the GPT label mix of the sampled negatives)"""
import collections, json, os, random, sys
sys.path.insert(0, "/root/specterv3_development/scratch/cached500q"); sys.path.insert(0, "/root/specter3-reranker-baseline")
import c500  # noqa: F401
from devfull4 import materialize, specs
from devfull import materialize as m1
import pyarrow as pa, pyarrow.parquet as pq, pyarrow.dataset as pad, pyarrow.fs as pafs
HELD = {"mdcr", "healthver", "mesh_filtered_dev_in", "mesh_filtered_dev_out", "bioasq_synergy_paper", "bioasq_synergy_snippet",
        "bioasq_task_b_answer", "cure", "gsrm", "mir", "scifact"}
OUT = "/weka/aps/specter3/run_a/rows_orig"; KMAP = {"paper": 5, "quote": 5, "statement": 5}
os.makedirs(OUT, exist_ok=True); stats = {}; fs = pafs.S3FileSystem(region="us-west-2")
for t, v in c500.JOBS:
    if t in HELD:
        continue
    K = KMAP.get(t, 10); d = materialize.load(t, v); T = d["texts"]; rng = random.Random(13)
    root = specs.TASKS[t]["roots"][v]; split = specs.TASKS[t]["split"]
    vr = [r for r in pad.dataset(f"{root}/cooperative_labeling_verdict_records", filesystem=fs, format="parquet", partitioning="hive")
          .to_table(columns=["query_id", "negative_doc_id", "label", "split"]).to_pylist() if r["split"] == split]
    negs, lab = collections.defaultdict(set), {}
    for r in vr:
        negs[str(r["query_id"])].add(r["negative_doc_id"]); lab.setdefault((str(r["query_id"]), r["negative_doc_id"]), set()).add(r["label"])
    store = m1._resolve_docs(specs.spec(t, v)["root"], {n for s in negs.values() for n in s})
    pool = sorted({c for i in d["instances"] for c in i["pos"] + i["neg"]})
    cols = {"anchor": [], "positive": [], **{f"negative_{k + 1}": [] for k in range(K)}, "qgroup": []}
    topped = missing_q = 0; mix = collections.Counter(); nneg = []
    for inst in d["instances"]:
        qid = str(inst["qid"]); pos_txt = {T[p] for p in inst["pos"]}
        cand = sorted({store[n] for n in negs.get(qid, ()) if n in store and store[n] not in pos_txt})
        if not cand: missing_q += 1
        rng.shuffle(cand); nneg.append(len(cand)); chosen = cand[:K]
        if len(chosen) < K:
            extra = [T[c] for c in rng.sample(pool, min(len(pool), 4 * K)) if T[c] not in pos_txt and T[c] not in chosen]
            chosen += extra[:K - len(chosen)]; topped += 1
        for p in inst["pos"]:
            cols["anchor"].append(T[inst["q"]]); cols["positive"].append(T[p]); cols["qgroup"].append(qid)
            for k in range(K):
                cols[f"negative_{k + 1}"].append(chosen[k])
        txt2id = {store[n]: n for n in negs.get(qid, ()) if n in store}
        for c in chosen:
            ls = lab.get((qid, txt2id.get(c)), {"random_topup"}); mix["retain" if ls == {"retain"} else ("random_topup" if "random_topup" in ls else "not_retain")] += 1
    pq.write_table(pa.table(cols), f"{OUT}/{t}.parquet")
    stats[t] = dict(rows=len(cols["anchor"]), instances=len(d["instances"]), k=K, topped_up=topped, queries_without_judged_negs=missing_q,
                    median_original_negs=sorted(nneg)[len(nneg) // 2], sampled_neg_mix=dict(mix), prompt=d["spec"].get("prompt"))
    print(t, {k: stats[t][k] for k in ("rows", "k", "topped_up", "median_original_negs", "sampled_neg_mix")}, flush=True)
json.dump(stats, open(f"{OUT}/stats.json", "w"), indent=1)
print("TOTAL rows", sum(s["rows"] for s in stats.values()))
