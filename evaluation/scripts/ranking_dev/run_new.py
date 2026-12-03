"""Score the headroom baselines on the two v78 dev sets (build_sets.py payloads) through devfull4's cache -> scratch/newsets/results.
  fill <model> <set> i/N   set = s2and | lc ; lc (whole papers) raises every model's input limit to 32,768 tokens (SPECTER2 keeps
                           its 512) with small batches; texts are content-keyed in the cache, so this cannot touch other sets' entries
  eval <model> <set>
<model> = a headroom column name (config from its devfull4 result file, as run500.py)."""
import json, os, sys
sys.path.insert(0, "/root/specterv3_development/scratch/cached500q")
import c500, octen  # noqa: F401  (register Octen; run500.config)
from run500 import config
from devfull import models
from devfull4 import cache, run
cache.ROOT = "/weka/aps/specter3/devfull4/scorecache_v78new"   # own cache: these texts are new, and loading a model's full page cache
                                                                # (up to 21 GB, per shard) would dominate the run

OUT = "/root/specterv3_development/scratch/newsets"
run.RESULTS, run.SCORES = f"{OUT}/results", f"{OUT}/scores"
JOBS = {"s2and": [("s2and_author_disambiguation", "dev")],
        "lc": [("quote_long_context", "gpt_sol_6_1_labels_cached_500q_long_context")],
        # collection v81 (2026-11-07): s2and v2 (retrieval format, list mode like gsrm) dev / test, and the long-context quote TEST set
        "s2and2": [("s2and_author_disambiguation_v2", "dev")], "s2and2test": [("s2and_author_disambiguation_v2", "test")],
        "lctest": [("quote_long_context", "gpt_sol_6_1_labels_cached_test_500q_long_context")]}
LC_LEN = 32768
LC_BATCH = {"0.6B": 4, "270M": 4, "checkpoint": 4, "4B": 1}


def long_context(model_name):
    """Patch devfull.models.build for whole-paper inputs: 32k-token limit, batch sized for 80 GB."""
    spec = models.resolve(model_name)[1]
    if spec["kind"] == "cross":
        models.REGISTRY[model_name] = {**spec, "max_length": LC_LEN, "batch_size": 2}     # OOM halving in run._score_adaptive
    elif spec["kind"] == "st":
        orig = models.build
        bs = LC_BATCH.get(spec.get("params"), 2)
        models.build = lambda cfg, device="cuda", **kw: orig(cfg, device=device, **{**kw, "max_seq_length": LC_LEN, "batch_size": bs})


# our checkpoints, under their page column names (the same configs their 500q results used)
ALIASES = {"mt-citmix-mrl06-s1000": "mt-citmix-mrl06-s1000=/weka/aps/specter3/multitask_runs/mt_hyb_p85k5_citmix_mrl/checkpoint-1000",
           "mt-citmix-mrl270-s1000": "mt-citmix-mrl270-s1000=/weka/aps/specter3/multitask_runs/mt_hyb_p85k5_citmix_mrl_h270m/checkpoint-1000"}

if __name__ == "__main__":
    phase, model, which = sys.argv[1], sys.argv[2], sys.argv[3]
    q5 = f"/root/specterv3_development/scratch/cached500q/results/{model}__quote__gpt_sol_6_1_labels_cached_500q.json"
    if model in ALIASES:
        cfg = config(ALIASES[model])
    elif os.path.exists(q5):                               # any headroom 500q column: the exact config its 500q results used
        cfg = json.load(open(q5))["config_arg"]
    else:
        cfg = config(model)
    js = JOBS[which]
    if which in ("lc", "lctest"):
        long_context(cfg)
    if phase == "fill":
        i, n = map(int, sys.argv[4].split("/")); run.fill(cfg, js, (i, n))
    else:
        for t, v in js:
            run.evaluate(cfg, t, v)
