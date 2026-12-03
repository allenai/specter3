"""Headroom-harness payloads for the two long-query (PF required-criteria-appended) dev sets, collection v92 (2026-11-12):
  lq_quote / pf_required_criteria_appended_v3_gpt_labels_500q   .../pf_required_criteria_appended_v3_gpt_labels_500q/quote (dev)
  lq_paper / pf_required_criteria_appended_v3_gpt_labels_500q   .../pf_required_criteria_appended_v3_gpt_labels_500q/paper (dev)
Queries = original query + each required PF criterion description, one per line; GPT-6.1 (high) labels, only `retain` negatives in
query_records (as gpt_sol_6_1_labels_cached_500q). Built with the UNCHANGED devfull4.materialize.build, exactly as the quote / paper
500q payloads: each task is registered in-process with the quote / paper 500q spec (prompt, prompt_from, setting, split, eval_type)
and only root / task / variant swapped; tag = None (the quote no-abstraction-span tag release does not cover these query ids).
Payloads go to devfull4's cache dir (new file names; no existing payload is touched). Scoring: run_lq.py.
Usage: build_sets_lq.py [--force]"""
import json, sys
sys.path.insert(0, "/root/specter3-reranker-baseline")
sys.path.insert(0, "/root/specterv3_development/scratch/cached500q")
import c500  # noqa: F401
from devfull4 import materialize, specs

V = "pf_required_criteria_appended_v3_gpt_labels_500q"
ROOT = "ai2-s2-analytics/danyh/data_share/experimental_datasets/pf_useful_queries/pf_required_criteria_appended_v3_gpt_labels_500q"
SETS = {"lq_quote": ("quote", f"{ROOT}/quote"), "lq_paper": ("paper", f"{ROOT}/paper")}
_spec = specs.spec


def register():
    """Make devfull4.specs.spec / TASKS know the lq_* tasks (in-process only)."""
    base = {t: materialize.load(src, c500.V)["spec"] for t, (src, _) in SETS.items()}

    def spec(task, variant):
        if task not in SETS:
            return _spec(task, variant)
        return {**base[task], "task": task, "variant": variant, "root": SETS[task][1], "setting": None, "tag": None}
    specs.spec = spec
    for t, (src, root) in SETS.items():
        specs.TASKS[t] = dict(entry=f"pf_required_criteria_appended_v3_gpt_labels_500q/{src}", split="dev", roots={V: root})


if __name__ == "__main__":
    register()
    for t in SETS:
        p = materialize.build(t, V, force="--force" in sys.argv)
        d = materialize.load(t, V); print(t, p, json.dumps(d["stats"]), json.dumps({k: d["spec"][k] for k in ("prompt", "setting", "split", "root")}))
