#!/bin/bash
# Train (or resume) one config on a single node: torchrun over NPROC GPUs (default 4), resuming from the newest
# checkpoint in the config's training.output_dir if there is one.
#
# Usage:  SPECTER3_DATA=<data folder> bash scripts/train_recipe.sh configs/train/specter3-base.yaml [key=value ...]
#   NPROC=4 MASTER_PORT=29500 LOG_DIR=logs bash scripts/train_recipe.sh <config>
# The large model was trained on 8 GPUs (NPROC=8) with DeepSpeed ZeRO-2; small and base on 4.
set -o pipefail
CFG=$1; shift
[ -n "$CFG" ] || { echo "usage: train_recipe.sh <config.yaml> [key=value ...]"; exit 2; }
HERE=$(cd "$(dirname "$0")/.." && pwd)                       # repository root
[ -f "$CFG" ] || CFG="$HERE/$CFG"
[ -f "$CFG" ] || { echo "config not found: $1"; exit 2; }
CFG=$(cd "$(dirname "$CFG")" && pwd)/$(basename "$CFG")
N=$(grep -E '^\s*run_name:' "$CFG" | head -1 | awk '{print $2}')
O=$(grep -E '^\s*output_dir:' "$CFG" | head -1 | awk '{print $2}')
cd "$HERE"
L=${LOG_DIR:-logs}; mkdir -p "$L"
i=1; while [ -f "$L/$N.resume$i.log" ]; do i=$((i+1)); done
# explicit latest checkpoint path (a config value of `true` reaches the trainer as the string "True" and is treated as a path)
C=$(ls -d "$O"/checkpoint-* 2>/dev/null | sort -t- -k2 -n | tail -n 1); EXTRA=""; [ -n "$C" ] && EXTRA="training.resume_from_checkpoint=$C"
echo "[$N $(date '+%F %T')] attempt $i on $(hostname) | ${EXTRA:-fresh start}" >> "$L/$N.launch.log"
SPECTER3_INIT_TIMEOUT_H=${SPECTER3_INIT_TIMEOUT_H:-3} torchrun --nproc_per_node=${NPROC:-4} --master_port=${MASTER_PORT:-29500} \
  scripts/train.py "$CFG" $EXTRA "$@" > "$L/$N.resume$i.log" 2>&1
rc=$?; echo "[$N $(date '+%F %T')] exit $rc" >> "$L/$N.launch.log"; exit $rc
