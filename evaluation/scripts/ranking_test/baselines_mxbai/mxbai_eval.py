"""mxbai-large on the sets it still lacks (2026-11-24, user: production baseline wherever all models are reported).
  group dev_lq : long-query quote / paper 500q dev   (newsets/run_lq.py setup)
  group new    : s2and v2 dev + test, long-context quote dev + test (newsets/run_new.py setup; 512 tokens, no long-context patch)
  group hay    : the 47 haystack splits (haystack/hay_eval.py)
  group prx    : the PatRepEval test sets (t500v95.JOBS_PRX)
Usage: mxbai_eval.py <dev_lq|new|hay|prx>"""
import sys
G = sys.argv[1]
for p in ("/root/specterv3_development/scratch/cached500q", "/root/specterv3_development/scratch/newsets", "/root/specterv3_development/scratch/haystack",
          "/root/specterv3_development/scratch/testlabels", "/root/specterv3_development/scratch/mxbai"):
    sys.path.insert(0, p)
if G == "dev_lq":
    sys.argv = [sys.argv[0]]; import run_lq; JOBS = run_lq.JOBS["lq"]
elif G == "new":
    sys.argv = [sys.argv[0]]; import run_new; JOBS = run_new.JOBS["s2and2"] + run_new.JOBS["s2and2test"] + run_new.JOBS["lc"] + run_new.JOBS["lctest"]
elif G == "prx":   # 2026-11-25: the PatRepEval test sets (t500v95.JOBS_PRX, now 10 with collection v101), cache scorecache_v95
    sys.argv = [sys.argv[0]]; import run_t500v95, t500v95; JOBS = t500v95.JOBS_PRX
else:
    sys.argv = [sys.argv[0]]; import hay_eval
import mxbai_reg  # noqa: F401,E402
from devfull4 import run  # noqa: E402
if G == "hay":
    hay_eval.config_of = lambda m: "mxbai-large"; hay_eval.fill("mxbai-large"); hay_eval.evaluate("mxbai-large")
else:
    run.fill("mxbai-large", JOBS)
    for t, v in JOBS:
        run.evaluate("mxbai-large", t, v)
print(f"[mxbai] {G} done", flush=True)
