#!/bin/bash
# B5 + zerank KD (user 2026-11-23): wait for the missing zerank scores, attach teacher scores (gated quote / belb excluded), build the config from
# recipe_b5_gpt500q_on_L7r3t.yaml with rows_zr paths, launch on the first node with 2 free/preemptible GPUs (gate, serialized).
D=/root/specterv3_development/scratch/b5kd; B=/weka/aps/specter3/ladder/beaker; C=/root/specterv3_development/components/specter3_training/configs
until grep -q "^DONE" /weka/aps/specter3/run_a/score_missing.log; do sleep 60; done
/weka/aps/specter3-training-env/bin/python $D/attach_teacher.py --write 2>&1 | grep -v -i warn | tail -15
python3 - <<'PY'
import yaml
C="/root/specterv3_development/components/specter3_training/configs"; c=yaml.safe_load(open(f"{C}/recipe_b5_gpt500q_on_L7r3t.yaml"))
for d in c["data"]["datasets"]:
    if d.get("rows_path"): d["rows_path"]=d["rows_path"].replace("/run_a/rows/","/run_a/rows_zr/")
assert c["loss"]["gist_distill_weight"]==1.0
c["training"]["output_dir"]="/weka/aps/specter3/ladder/runs/b5kd_gpt500q_on_L7r3t"; c["wandb"]["run_name"]="b5kd_gpt500q_on_L7r3t"
hdr=("# b5kd_gpt500q_on_L7r3t (user 2026-11-23): B5 (recipe_b5_gpt500q_on_L7r3t.yaml) + zerank-2 KL on the tasks with the teacher on after L7-r3t gating\n"
     "# (rows_zr: harness zerank-2 cache scores + the topped-up pairs scored for this; quote / belb rows have no teacher scores = no KL). Same 2-GPU shape as B5.\n")
open(f"{C}/recipe_b5kd_gpt500q_on_L7r3t.yaml","w").write(hdr+yaml.safe_dump(c,sort_keys=False,width=150)); print("config written")
PY
sed "s/b5_gpt500q_on_L7r3t/b5kd_gpt500q_on_L7r3t/g; s/B5 staged finish:/B5 staged finish + zerank KD:/" $B/b5_gpt500q_on_L7r3t.yaml > $B/b5kd_gpt500q_on_L7r3t.yaml
while true; do
  out=$(cd $B && ALLOW_GROUP_NODES=1 flock $B/.gate.lock python3 gated_submit_aps.py b5kd_gpt500q_on_L7r3t.yaml b5kd-$(date +%m%d%H%M) 2>&1 | tail -1)
  echo "$(date '+%F %T') $(echo "$out" | cut -c1-160)"; case "$out" in STARTED*) exit 0;; esac; sleep 600
done
