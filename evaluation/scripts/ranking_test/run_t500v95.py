"""Baselines on the v95 PatRepEval test 500q sets (t500v95): fill <model> i/N | eval <model>. <model> as run_t500v81 (headroom column name or
registry name). Own score cache: scorecache_v95."""
import sys
sys.path.insert(0, "/root/specterv3_development/scratch/testlabels"); sys.path.insert(0, "/root/specterv3_development/scratch/cached500q")
import t500v95
import octen  # noqa: F401
from devfull4 import cache, run
import run_t500v81
cache.ROOT = "/weka/aps/specter3/devtest_t500/scorecache_v95"
if __name__ == "__main__":
    phase, model = sys.argv[1], sys.argv[2]; cfg = run_t500v81.config(model); js = t500v95.JOBS_PRX
    if phase == "fill":
        i, n = map(int, sys.argv[3].split("/")) if len(sys.argv) > 3 else (0, 1); run.fill(cfg, js, (i, n))
    else:
        for t, v in js: run.evaluate(cfg, t, v)
        print(f"[eval {model}] {len(js)} sets done", flush=True)
