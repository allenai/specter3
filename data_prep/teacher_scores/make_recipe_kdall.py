"""Recipe for the all-task zerank distillation run: mt_all10_gist_synced_neg10 with EVERY training task's rows replaced by its zerank selection
(/weka/aps/specter3/zr_all/sel/<task>_r3_k<K>.parquet, rule 3 = make_r3.py: every scored row minus the negatives zerank-2 scores at or above
its positive, rows with >= K negatives left; K negatives + teacher scores) and gist_distill_weight 1.0
(teacher temp 2, student temp 0.05) - i.e. the mt_all10_gist_synced_neg10_kd setup extended from citations to all tasks.
Usage: make_recipe_kdall.py <name> <task:K> ...   (task = pairs dir name, e.g. citations_mix5:10)"""
import os, sys, yaml
NAME = sys.argv[1]; KS = dict(a.split(":") for a in sys.argv[2:]); REPO = "/root/specterv3_development/components/specter3_training"
c = yaml.safe_load(open(f"{REPO}/configs/recipe_mt_all10_gist_synced_neg10.yaml")); done = []
for d in c["data"]["datasets"]:
    if d["split"] != "train": continue
    t = d["name"].removesuffix("_train"); k = int(KS[t]); sel = f"/weka/aps/specter3/zr_all/sel/{t}_r3_k{k}.parquet"
    assert os.path.exists(sel), sel
    d["row_selection_path"] = sel; d["num_negatives"] = k; d.pop("negative_source_priority", None); done.append(f"{t}:{k}")
assert len(done) == 10, done
c["loss"].update(gist_distill_weight=1.0, gist_distill_teacher_temp=2.0, gist_distill_student_temp=0.05)
c["training"]["output_dir"] = f"/weka/aps/specter3/multitask_runs/{NAME}"; c["wandb"]["run_name"] = NAME
hdr = (f"# {NAME}: mt_all10_gist_synced_neg10 with EVERY task's rows = its zerank-2 rule-3 selection (every scored row with the negatives zerank-2\n"
       "# scores at or above the positive dropped, weak positives kept, rows with >= K negatives left; ~100k+ uniformly sampled rows/task scored, rows with\n"
       "# >= 10 negatives first; teacher scores attached) and zerank-2 distillation (weight 1.0, teacher temp 2, student temp 0.05) on every task;\n"
       f"# = the neg10_kd setup extended from citations to all 10 tasks. max_rows 100k. Negatives per task: {', '.join(done)}. Requested 2026-10-13/14.\n")
open(f"{REPO}/configs/recipe_{NAME}.yaml", "w").write(hdr + yaml.safe_dump(c, sort_keys=False, width=200)); print("ok", done)
