#!/bin/bash
# (2026-11-26) Teacher comparison chain: missing-pairs bundle -> decider scoring (5 GPUs + 2 GPUs, gated) -> rows -> training (4 GPUs, gated)
B=/weka/aps/specter3/ladder/beaker; TB=/root/specterv3_development/scratch/teacher/beaker; T=/root/specterv3_development/scratch/teacher_cmp
say(){ echo "$(date '+%F %T') $*"; }
gsub(){ for k in $(seq 1 144); do out=$(cd $(dirname $1) && ALLOW_GROUP_NODES=1 flock $B/.gate.lock python3 $B/gated_submit_aps.py $1 $2-$(date +%m%d%H%M) 2>&1 | tail -1)
    say "$2: $(echo $out | cut -c1-160)"; case "$out" in STARTED*) return 0;; WAIT*|CANCELLED*) sleep 300;; *) return 7;; esac; done; return 8; }
# scoring done = build_cmp_rows succeeds for every task (it exits non-zero while any row lacks a decider score)
until python3 -u $T/build_cmp_rows.py > $T/build_cmp_rows.log 2>&1; do sleep 1200; done
say "rows built: $(grep -c teacher= $T/build_cmp_rows.log) tasks"; cat $T/build_cmp_rows.log
gsub $B/ladder_newL7r3t_teacherbest_4g.yaml teacherbest-4g || say "training submit failed"
# (2026-11-26) dev headroom eval of the teacher-best run's best in-training checkpoint when it exits 0 (as chain_reruns.sh evalrun)
L=/weka/aps/specter3/ladder/logs; R=/weka/aps/specter3/ladder/runs; F=/root/specterv3_development/scratch/finalpage
until tail -1 $L/ladder_newL7r3t_teacherbest.launch.log 2>/dev/null | grep -qE "\] exit [0-9]+"; do sleep 300; done
tail -1 $L/ladder_newL7r3t_teacherbest.launch.log | grep -q "\] exit 0" || { say "teacherbest did not exit 0"; exit 1; }
b=$(python3 $F/best_ckpt.py ladder_newL7r3t_teacherbest); say "teacherbest finished; best checkpoint $b -> dev eval"
bash $F/submit_final_hr.sh ladder-newL7r3t-teacherbest-s$b $R/ladder_newL7r3t_teacherbest/checkpoint-$b 2>&1 | tail -1 | cut -c1-150
