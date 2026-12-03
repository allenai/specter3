"""Run (a) CONTROL (user, 2026-11-03): training rows for the SAME 500q DEV queries of the 13 trained tasks, but taken from the FILTERED
dataset variant (the default dev data after the ModernBERT remove/retain filter; its own positives and negatives, no GPT-6.1 labels),
restricted to the query ids of the GPT-6.1 500q sets. Otherwise as export_rows.py (rows from the eval harness's own
materialized instances (so the labels are exactly the eval's: every positive, GPT-6.1-retained negatives only). One row per (instance, positive):
anchor = query text, positive, negative_1..K (K = 10, 5 for paper / quote / statement: a seeded sample of the instance's retained negatives; instances with fewer than K are
topped up with random documents of OTHER queries of the same set, i.e. easy random negatives), qgroup = query id (for same-query masking).
Raw texts; the recipe applies each task's prompt as training does. -> /weka/aps/specter3/run_a/rows/<task>.parquet + stats.json"""
import json, os, random, sys
sys.path.insert(0, "/root/specterv3_development/scratch/cached500q")
import c500  # noqa: F401
from devfull4 import materialize
import pyarrow as pa, pyarrow.parquet as pq
HELD = {"mdcr", "healthver", "mesh_filtered_dev_in", "mesh_filtered_dev_out", "bioasq_synergy_paper", "bioasq_synergy_snippet",
        "bioasq_task_b_answer", "cure", "gsrm", "mir", "scifact"}
OUT = "/weka/aps/specter3/run_a/rows_filt"; KMAP = {"paper": 5, "quote": 5, "statement": 5}   # median retained negatives 6-8 there
os.makedirs(OUT, exist_ok=True); stats = {}
for t, v in c500.JOBS:
    if t in HELD:
        continue
    K = KMAP.get(t, 10)
    q500 = {str(i["qid"]) for i in materialize.load(t, v)["instances"]}
    d = materialize.load(t, "filtered"); d["instances"] = [i for i in d["instances"] if str(i["qid"]) in q500]; T = d["texts"]; rng = random.Random(13); assert d["spec"]["eval_type"] != "list"
    pool = sorted({c for i in d["instances"] for c in i["pos"] + i["neg"]})
    cols = {"anchor": [], "positive": [], **{f"negative_{k + 1}": [] for k in range(K)}, "qgroup": []}; topped = 0; nneg = []
    for inst in d["instances"]:
        negs = list(inst["neg"]); rng.shuffle(negs); nneg.append(len(negs))
        if len(negs) < K:
            own = set(inst["pos"]) | set(inst["neg"]); extra = [c for c in rng.sample(pool, min(len(pool), 4 * K)) if c not in own]
            negs = negs + extra[:K - len(negs)]; topped += 1
        for p in inst["pos"]:
            cols["anchor"].append(T[inst["q"]]); cols["positive"].append(T[p]); cols["qgroup"].append(str(inst["qid"]))
            for k in range(K):
                cols[f"negative_{k + 1}"].append(T[negs[k]])
    pq.write_table(pa.table(cols), f"{OUT}/{t}.parquet")
    stats[t] = dict(rows=len(cols["anchor"]), instances=len(d["instances"]), queries=len({str(i["qid"]) for i in d["instances"]}),
                    topped_up=topped, k=K, median_retained_negs=sorted(nneg)[len(nneg) // 2], prompt=d["spec"].get("prompt"))
    print(t, stats[t], flush=True)
json.dump(stats, open(f"{OUT}/stats.json", "w"), indent=1)
print("TOTAL rows", sum(s["rows"] for s in stats.values()), "queries", sum(s["queries"] for s in stats.values()))
