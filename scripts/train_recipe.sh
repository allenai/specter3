#!/bin/bash
# Train (or resume) one recipe on a single node: torchrun over NPROC GPUs (default 4), resuming from the newest checkpoint in the
# config's training.output_dir if there is one. This is the launcher every run in the SPECTER3 tech report used (it was
# /weka/aps/specter3/ladder/beaker/train_ladder.sh, which took a run name and read configs/recipe_<name>.yaml; this version takes the
# config path, so the configs can live in sub-folders).
#
# Usage (from anywhere):  bash components/specter3_training/scripts/train_recipe.sh configs/specter3/specter3-base.yaml [key=value ...]
#   NPROC=4 MASTER_PORT=29500 LOG_DIR=/weka/aps/specter3/ladder/logs ENV_DIR=<python env root> bash .../train_recipe.sh <config>
# On Beaker: submit a job whose command is `bash /path/to/train_recipe.sh <config>` (4 GPUs; 4B: 4 x H100/A100 80GB with ZeRO-2).
# Environment: the shared training env (never `uv sync` / `uv run` on it; see components/AGENTS.md). ENV_DIR defaults to a node-local
# copy made by /weka/aps/specter3/envs/env_setup.sh (avoids weka import stalls), falling back to /weka/aps/specter3-training-env.
set -o pipefail
CFG=$1; shift
[ -n "$CFG" ] || { echo "usage: train_recipe.sh <config.yaml> [key=value ...]"; exit 2; }
HERE=$(cd "$(dirname "$0")/.." && pwd)                       # components/specter3_training
[ -f "$CFG" ] || CFG="$HERE/$CFG"
[ -f "$CFG" ] || { echo "config not found: $1"; exit 2; }
N=$(grep -E '^\s*run_name:' "$CFG" | head -1 | awk '{print $2}')
O=$(grep -E '^\s*output_dir:' "$CFG" | head -1 | awk '{print $2}')
L=${LOG_DIR:-/weka/aps/specter3/ladder/logs}; mkdir -p "$L" /tmp/map_cache
i=1; while [ -f "$L/$N.resume$i.log" ]; do i=$((i+1)); done
# explicit latest checkpoint path (a config value of `true` reaches the trainer as the string "True" and is treated as a path)
C=$(ls -d "$O"/checkpoint-* 2>/dev/null | sort -t- -k2 -n | tail -n 1); EXTRA=""; [ -n "$C" ] && EXTRA="training.resume_from_checkpoint=$C"
echo "[$N $(date '+%F %T')] attempt $i on $(hostname) | ${EXTRA:-fresh start} | job ${BEAKER_JOB_ID:-local}" >> "$L/$N.launch.log"
ENV=${ENV_DIR:-$(bash /weka/aps/specter3/envs/env_setup.sh /tmp/specter3_localenv 2>> "$L/$N.envsetup.log")} || ENV=/weka/aps/specter3-training-env
[ -x "$ENV/bin/torchrun" ] || ENV=/weka/aps/specter3-training-env
cd "$HERE"
SPECTER3_INIT_TIMEOUT_H=3 SPECTER3_MAP_CACHE_DIR=/tmp/map_cache "$ENV/bin/torchrun" --nproc_per_node=${NPROC:-4} --master_port=${MASTER_PORT:-29500} \
  scripts/train.py "$CFG" data.local_cache_dir=/weka/aps/specter3/job_cache/ $EXTRA "$@" > "$L/$N.resume$i.log" 2>&1
rc=$?; echo "[$N $(date '+%F %T')] exit $rc" >> "$L/$N.launch.log"; exit $rc
