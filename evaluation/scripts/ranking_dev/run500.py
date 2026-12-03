"""Score headroom baselines on the gpt_sol_6_1_labels_cached_500q sets (and Octen-0.6B on every set the page shows).
  fill <model> i/N : compute this shard's missing embeddings / pair scores into the shared score cache
  eval <model>     : metrics for every job -> scratch/cached500q/results (+ scores/)
<model> = a headroom column name (config taken from its devfull4 result file) or octen-0.6b."""
import json, sys
import c500, octen  # noqa: F401  (register the 500q variant, Octen, results dir)
from devfull4 import run, specs

R = "/weka/aps/specter3/devfull4/results"
GSRM_R2 = "gpt_sol_6_1_high_filtered_r2"
specs.TASKS["gsrm"]["roots"][GSRM_R2] = "ai2-s2-analytics/danyh/data_share/gpt_sol_6_1_high_filtered_formatted_task_datasets/gsrm/v2/r2"


def config(model):
    if "=" in model:                       # ad-hoc checkpoint: NAME=/path/to/checkpoint (prompted like the page's checkpoint columns)
        return "st:" + model
    if model.startswith(("octen-", "scitbert-")) or model.endswith(("-fix", "-l2", "-fixcos")):   # registry configs with no page result file yet
        return model
    return json.load(open(f"{R}/{model}__mdcr__filtered.json"))["config_arg"]


def jobs(model):
    if model != "octen-0.6b" and not model.endswith("-l2"):      # -l2: SPECTER2 re-scored on every page set (2026-10-26 [SEP] fix)
        return c500.JOBS
    page = [(t, v) for t, v in specs.jobs() if v != c500.V]          # every task x variant the page shows (devfull4 v66 pins)
    return page + [("gsrm", GSRM_R2)] + c500.JOBS


if __name__ == "__main__":
    phase, model = sys.argv[1], sys.argv[2]
    cfg = config(model); js = jobs(model); model = model.split("=", 1)[0]
    if phase == "fill":
        i, n = map(int, sys.argv[3].split("/")); run.fill(cfg, js, (i, n))
    else:
        for t, v in js:
            run.evaluate(cfg, t, v)
        print(f"[eval {model}] {len(js)} sets done", flush=True)
