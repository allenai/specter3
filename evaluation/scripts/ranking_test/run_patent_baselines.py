"""PaECTER / patembed-large on the TEST sets only (user, 2026-11-24). Same harness, caches and result locations as the other test baselines:
  group v81   : the 39 cached_test_500q sets (t500v81.JOBS)        -> devtest_t500/results   (cache scorecache_v81)
  group prx   : the 6 PatRepEval sets (t500v95.JOBS_PRX)           -> devtest_t500/results   (cache scorecache_v95)
  group extra : s2and v2 test + long-context quote test             -> scratch/newsets/results (cache scorecache_v78new); both models
                read at most 512 tokens (as SPECTER2 / SciNCL / SciTBERT), so no long-context patch
Usage: run_patent_baselines.py fill|eval <paecter|patembed-large|patembed-large-noprompt> <v81|prx|extra> [i/N]"""
import sys
phase, model, group = sys.argv[1:4]
sys.path.insert(0, "/root/specterv3_development/scratch/testlabels"); sys.path.insert(0, "/root/specterv3_development/scratch/cached500q")
if group == "v81":
    import run_t500v81, t500v81  # noqa: F401  (sets cache.ROOT = scorecache_v81)
    JOBS = t500v81.JOBS
elif group == "prx":
    import run_t500v95, t500v95  # noqa: F401  (sets cache.ROOT = scorecache_v95)
    JOBS = t500v95.JOBS_PRX
else:
    sys.path.insert(0, "/root/specterv3_development/scratch/newsets")
    import run_new  # noqa: F401  (sets cache.ROOT = scorecache_v78new, run.RESULTS / SCORES = scratch/newsets)
    JOBS = run_new.JOBS["s2and2test"] + run_new.JOBS["lctest"]
import patent_models  # noqa: F401,E402  (registers the two models; import after the runner module)
from devfull4 import run  # noqa: E402
if phase == "fill":
    i, n = map(int, (sys.argv[4] if len(sys.argv) > 4 else "0/1").split("/")); run.fill(model, JOBS, (i, n))
else:
    for t, v in JOBS:
        run.evaluate(model, t, v)
    print(f"[eval {model}] {group}: {len(JOBS)} sets done", flush=True)
