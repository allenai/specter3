"""Score headroom models on the two long-query dev sets (build_sets_lq.py payloads, collection v92; 2026-11-12) through the devfull4
fill / eval path, with the exact config each model's quote 500q result used (same prompts, max lengths, prefixes as the 500q columns).
  fill <model> <set> [i/N]   set = lq_quote | lq_paper | lq (both)
  eval <model> <set>
Own score cache (scorecache_lq500: new texts; avoids loading a model's full page cache). Results / per-candidate scores ->
scratch/newsets/results, scratch/newsets/scores. CIs + paired deltas: ci_lq.py."""
import json, os, sys
sys.path.insert(0, "/root/specterv3_development/scratch/cached500q")
import c500, octen  # noqa: F401  (register Octen etc.; run500.config)
from run500 import config
from devfull4 import cache, run
cache.ROOT = "/weka/aps/specter3/devfull4/scorecache_lq500"

OUT = "/root/specterv3_development/scratch/newsets"
run.RESULTS, run.SCORES = f"{OUT}/results", f"{OUT}/scores"
V = "pf_required_criteria_appended_v3_gpt_labels_500q"
JOBS = {"lq_quote": [("lq_quote", V)], "lq_paper": [("lq_paper", V)]}
JOBS["lq"] = JOBS["lq_quote"] + JOBS["lq_paper"]

if __name__ == "__main__":
    phase, model, which = sys.argv[1], sys.argv[2], sys.argv[3]
    q5 = f"/root/specterv3_development/scratch/cached500q/results/{model}__quote__gpt_sol_6_1_labels_cached_500q.json"
    cfg = json.load(open(q5))["config_arg"] if os.path.exists(q5) else config(model)
    js = JOBS[which]
    if phase == "fill":
        i, n = map(int, (sys.argv[4] if len(sys.argv) > 4 else "0/1").split("/")); run.fill(cfg, js, (i, n))
    else:
        for t, v in js:
            run.evaluate(cfg, t, v)
