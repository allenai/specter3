"""(2026-11-24) TEST counterparts of build_sets_lq.py: the two long-query (PF required-criteria-appended) sets, split=test, same
release (pf_required_criteria_appended_v3_gpt_labels_500q; GPT-6.1 labels, only `retain` negatives). Tasks lq_quote_test / lq_paper_test,
registered in-process with the quote / paper 500q spec (prompt, prompt_from, eval_type) and root / task / variant / split swapped, exactly
as build_sets_lq.py does for dev. Payloads go to devfull4's cache dir under new names. Scoring: run_lq_test.py.
Usage: build_sets_lq_test.py [--force]"""
import json, sys
sys.path.insert(0, "/root/specter3-reranker-baseline")
sys.path.insert(0, "/root/specterv3_development/scratch/cached500q")
import c500  # noqa: F401
from devfull4 import materialize, specs

V = "pf_required_criteria_appended_v3_gpt_labels_500q"
ROOT = "ai2-s2-analytics/danyh/data_share/experimental_datasets/pf_useful_queries/pf_required_criteria_appended_v3_gpt_labels_500q"
SETS = {"lq_quote_test": ("quote", f"{ROOT}/quote"), "lq_paper_test": ("paper", f"{ROOT}/paper")}
_spec = specs.spec


def register():
    base = {t: materialize.load(src, c500.V)["spec"] for t, (src, _) in SETS.items()}

    def spec(task, variant):
        if task not in SETS:
            return _spec(task, variant)
        return {**base[task], "task": task, "variant": variant, "root": SETS[task][1], "setting": None, "tag": None, "split": "test"}
    specs.spec = spec
    for t, (src, root) in SETS.items():
        specs.TASKS[t] = dict(entry=f"pf_required_criteria_appended_v3_gpt_labels_500q/{src}", split="test", roots={V: root})


if __name__ == "__main__":
    register()
    for t in SETS:
        p = materialize.build(t, V, force="--force" in sys.argv)
        d = materialize.load(t, V); print(t, p, json.dumps(d["stats"]), json.dumps({k: d["spec"][k] for k in ("prompt", "setting", "split", "root")}))
