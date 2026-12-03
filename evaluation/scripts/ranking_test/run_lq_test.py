"""(2026-11-24) Score models on the two long-query TEST sets (build_sets_lq_test.py payloads) through devfull4 fill / eval, with the config
each model's quote 500q result used (baselines) or an explicit config (our checkpoints: st:<name>=<ckpt>; both sets are asymmetric, so the
ladder format = the task prompt). Cache scorecache_lq500; results -> scratch/newsets/results.
Usage: run_lq_test.py <model or name=ckpt>"""
import json, os, sys
sys.path.insert(0, "/root/specterv3_development/scratch/cached500q"); sys.path.insert(0, "/root/specterv3_development/scratch/newsets")
sys.path.insert(0, "/root/specterv3_development/scratch/mxbai")
import c500, octen  # noqa: F401
import build_sets_lq_test
import mxbai_reg  # noqa: F401
from run500 import config
from devfull4 import cache, run
build_sets_lq_test.register()
cache.ROOT = "/weka/aps/specter3/devfull4/scorecache_lq500"
OUT = "/root/specterv3_development/scratch/newsets"; run.RESULTS, run.SCORES = f"{OUT}/results", f"{OUT}/scores"
V = build_sets_lq_test.V; JOBS = [("lq_quote_test", V), ("lq_paper_test", V)]
m = sys.argv[1]
if "=" in m:
    cfg = "st:" + m
else:
    q5 = f"/root/specterv3_development/scratch/cached500q/results/{m}__quote__gpt_sol_6_1_labels_cached_500q.json"
    cfg = json.load(open(q5))["config_arg"] if os.path.exists(q5) else config(m)
run.fill(cfg, JOBS)
for t, v in JOBS:
    run.evaluate(cfg, t, v)
