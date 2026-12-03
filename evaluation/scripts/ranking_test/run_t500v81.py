"""Models on the v81 test 500q sets (t500v81): fill <model> <old|new|all> i/N | eval <model> <old|new|all>.
<model> = a headroom column name (config from its devfull4 result file), a registry name (octen-*, specter2-*-l2) or one of our checkpoint
aliases below (the configs their dev 500q results used)."""
import json, sys
sys.path.insert(0, "/root/specterv3_development/scratch/testlabels"); sys.path.insert(0, "/root/specterv3_development/scratch/cached500q")
import t500v81
import octen  # noqa: F401  (Octen registry entries, incl. octen-4b-mrl-s* / -syn10-s*, + document-prompt hook)
from devfull4 import cache, run
cache.ROOT = "/weka/aps/specter3/devtest_t500/scorecache_v81"   # own cache: every (model, set) scored here is new, and loading a model's
                                                                # full shared cache (up to 21 GB, per shard) would dominate the run

ALIASES = {"mt-citmix-mrl06-s1000": "st:mt-citmix-mrl06-s1000=/weka/aps/specter3/multitask_runs/mt_hyb_p85k5_citmix_mrl/checkpoint-1000",
           "mt-citmix-mrl270-s1000": "st:mt-citmix-mrl270-s1000=/weka/aps/specter3/multitask_runs/mt_hyb_p85k5_citmix_mrl_h270m/checkpoint-1000"}


def config(model):
    if model in ALIASES:
        return ALIASES[model]
    if model.startswith(("octen-", "scitbert-")) or model.endswith(("-l2", "-fixcos", "-fix")):
        return model
    return json.load(open(f"/weka/aps/specter3/devfull4/results/{model}__mdcr__filtered.json"))["config_arg"]


if __name__ == "__main__":
    phase, model, which = sys.argv[1], sys.argv[2], sys.argv[3]
    cfg = config(model); js = {"old": t500v81.JOBS_OLD, "new": t500v81.JOBS_NEW, "all": t500v81.JOBS}[which]
    if phase == "fill":
        i, n = map(int, sys.argv[4].split("/")); run.fill(cfg, js, (i, n))
    else:
        for t, v in js:
            run.evaluate(cfg, t, v)
        print(f"[eval {model}] {len(js)} sets done", flush=True)
