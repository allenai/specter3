"""(2026-11-28) Small general embedders (small_reg.py) on every TEST set of the main table, same harness, caches and result locations as the
other test baselines (scratch/testlabels/run_patent_baselines.py):
  group v81   : the 39 cached_test_500q sets (t500v81.JOBS)          -> devtest_t500/results    (cache scorecache_v81)
  group prx   : the 10 PatRepEval sets (t500v95.JOBS_PRX)            -> devtest_t500/results    (cache scorecache_v95)
  group extra : s2and v2 test + long-context quote test              -> scratch/newsets/results (cache scorecache_v78new); 512 tokens
Usage: small_eval.py <denseon|ultrabert-150m> <v81|prx|extra|load>"""
import sys
model, group = sys.argv[1:3]
for p in ("/root/specterv3_development/scratch/testlabels", "/root/specterv3_development/scratch/cached500q", "/root/specterv3_development/scratch/newsets",
          "/root/specterv3_development/scratch/denseon"):
    sys.path.insert(0, p)
sys.argv = [sys.argv[0]]
if group in ("v81", "load"):
    import run_t500v81, t500v81  # noqa: F401  (cache.ROOT = scorecache_v81)
    JOBS = t500v81.JOBS
elif group == "prx":
    import run_t500v95, t500v95  # noqa: F401  (cache.ROOT = scorecache_v95)
    JOBS = t500v95.JOBS_PRX
else:
    import run_new  # noqa: F401  (cache.ROOT = scorecache_v78new, results -> scratch/newsets)
    JOBS = run_new.JOBS["s2and2test"] + run_new.JOBS["lctest"]
import small_reg  # noqa: F401,E402
from devfull import models  # noqa: E402
from devfull4 import run  # noqa: E402
if group == "load":   # smoke test: build the model and embed two texts with its prefixes
    import numpy as np
    m = models.build(model)
    q, d = small_reg.SMALL[model]["qprefix"], small_reg.SMALL[model]["dprefix"]
    e = m.encode([q + "graph neural networks for molecule property prediction", d + "We propose a message passing network for molecular property prediction."])
    print(model, "loaded; dim", e.shape[1], "cosine", float(np.dot(e[0], e[1])), "max_seq_length", m.m.max_seq_length, flush=True)
    sys.exit(0)
run.fill(model, JOBS)
for t, v in JOBS:
    run.evaluate(model, t, v)
print(f"[{model}] {group}: {len(JOBS)} sets done", flush=True)
