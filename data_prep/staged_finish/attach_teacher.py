"""B5 + zerank distillation (user 2026-11-23): attach zerank-2 teacher scores to run (a)'s GPT-6.1 500q dev rows (/weka/aps/specter3/run_a/rows) as a
`label` column [zr positive, zr negative_1..K] for the trainer's KL term. Scores come from the headroom harness's zerank-2 cache (devfull2/scorecache/zerank-2,
key = sha1(query text + \\x1e + candidate text), zerank unprompted), i.e. the same scores the zerank-2 page column uses. Pairs not in the cache (the topped-up random
negatives) are listed for scoring; with --write, rows with any missing score get NaN (no KL for that row). Out: /weka/aps/specter3/run_a/rows_zr/<task>.parquet.
Usage: attach_teacher.py [--write]"""
import glob, json, os, sys
import numpy as np, pyarrow as pa, pyarrow.parquet as pq
sys.path.insert(0, "/root/specter3-reranker-baseline")
from devfull4 import cache
cache.ROOT = "/weka/aps/specter3/devfull2/scorecache"; store = cache.Store("zerank-2")
GATED = {"quote", "belb_entity_linking"}   # user 2026-11-23: distil only the tasks with the teacher on after L7-r3t gating (quote, belb, s2and off)
W = "--write" in sys.argv; OUT = "/weka/aps/specter3/run_a/rows_zr"; os.makedirs(OUT, exist_ok=True); miss_pairs = {}; stats = {}
for f in sorted(glob.glob("/weka/aps/specter3/run_a/rows/*.parquet")):
    t = os.path.basename(f)[:-8]; tb = pq.read_table(f).to_pydict(); K = sum(c.startswith("negative_") for c in tb)
    if t in GATED:                                      # gated task: rows unchanged, no label column -> no KL term
        if W: pq.write_table(pa.table(tb), f"{OUT}/{t}.parquet")
        stats[t] = dict(rows=len(tb["anchor"]), teacher="off (gated)"); print(t, stats[t], flush=True); continue
    labs = []; full = 0
    for i in range(len(tb["anchor"])):
        q = tb["anchor"][i]; cands = [tb["positive"][i]] + [tb[f"negative_{k+1}"][i] for k in range(K)]
        keys = [cache.pair_key(q, c) for c in cands]; have = [k in store.index for k in keys]
        if all(have): labs.append([float(store.get([k])[0]) for k in keys]); full += 1
        else:
            labs.append([float("nan")] * (K + 1))
            for c, h in zip(cands, have):
                if not h: miss_pairs[cache.pair_key(q, c).hex()] = (q, c)
    stats[t] = dict(rows=len(labs), rows_with_all_scores=full, share=round(full / len(labs), 3))
    if W: pq.write_table(pa.table({**tb, "label": labs}), f"{OUT}/{t}.parquet")
    print(t, stats[t], flush=True)
print("missing pairs:", len(miss_pairs))
json.dump([v for v in miss_pairs.values()], open("/weka/aps/specter3/run_a/zr_missing_pairs.json", "w"))
