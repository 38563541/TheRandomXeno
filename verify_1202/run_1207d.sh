#!/bin/bash
# 1207d step 3: --delayed_agg --logit_temp 8.347884 (tau fixed as a method hyper-parameter, NOT recomputed per shot/temp_set),
# --temp_set 2 3, -i 10020 --test_iters 10000, everything else as the 1202 baseline.
#   3a) 1-shot seeds 42, 43, 44   paired controls (1202 baseline 1-shot): 50.728 / 52.736 / 52.732
#   3b) 5-shot seed 42            paired control  (1202 baseline 5-shot s42): 74.078
# Rules FIXED before any result:
#   3a: mean of the three paired diffs >= +1.0 pp AND all three same sign -> "1-shot effective";
#       mean <= -1.0 pp -> "1-shot worse"; otherwise -> "indistinguishable".
#   3b: |diff| >= 0.3 pp = detectable.
# Order: 3a s42, s43, s44, then 3b. GPU busy before a run -> re-check every 10 min, at most 2 h, then stop.
# Abnormal exit -> stop. Stop: touch logs/stage_1207d.STOP
cd "$(dirname "$0")/.."
source ~/miniconda3/etc/profile.d/conda.sh; conda activate trx
STOP=logs/stage_1207d.STOP; CSV=results_1207_delayed_agg.csv; Q=logs/1207d_driver.log
say(){ echo "$(date '+%F %T') $*" | tee -a $Q; }
COMMON="--dataset hmdb --split 3 --scratch local --method resnet50 --way 5 --query_per_class 5 --query_per_class_test 1 --tasks_per_batch 16 -lr 0.001 --trans_linear_out_dim 1152 --seq_len 8 --img_size 224 --temp_set 2 3 --grad_ckpt -i 10020 --test_iters 10000 --num_test_tasks 10000 --delayed_agg --logit_temp 8.347884"
gpu_wait(){ for i in $(seq 0 12); do used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits); apps=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader | wc -l)
  [ "$used" -lt 300 ] && [ "$apps" -eq 0 ] && return 0; [ $i -eq 12 ] && break; say "GPU busy ($used MiB, $apps apps), re-check in 10 min"; sleep 600; done; return 1; }
run_one(){  # shot seed control
  local shot=$1 seed=$2 ctrl=$3 name=trx_hmdb_dagg_tau8.347884_${1}shot_s${2}_ts23
  [ -f "$STOP" ] && { say "STOP file -> stop before $name"; exit 0; }
  [ "$(git status --porcelain -uno | wc -l)" -ne 0 ] && { say "working tree dirty -> abort"; exit 3; }
  gpu_wait || { say "GPU busy > 2 h before $name -> stop"; exit 2; }
  local ck=~/trx_data/baseline_1202/runs/${name}_$(date +%m%d_%H%M%S) out=logs/1207d_${name}.log commit=$(git rev-parse HEAD)
  { echo "commit: $commit"; echo "branch: $(git rev-parse --abbrev-ref HEAD)"; echo "args: $COMMON --shot $shot --seed $seed -c $ck";
    echo "data: $(readlink -f ~/trx_data/baseline_1202/video_datasets/data/hmdb51_256q5.zip) $(stat -c '%s %y' ~/trx_data/baseline_1202/video_datasets/data/hmdb51_256q5.zip)";
    echo "grad_ckpt: on (6 chunks, all checkpointed, BN frozen in recompute); temp_set: 2 3; delayed_agg on, logit_temp 8.347884"; echo "host: $(hostname) $(nvidia-smi --query-gpu=name,driver_version --format=csv,noheader)"; } > $out
  say "START $name -> $ck (log $out)"
  python -u run.py $COMMON --shot $shot --seed $seed -c $ck >> $out 2>&1 &
  local P=$! pk=0 t0=$(date +%s)
  while kill -0 $P 2>/dev/null; do
    v=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits); [ "$v" -gt "$pk" ] && pk=$v
    other=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader | grep -v -w "$P" | tr '\n' ' ')
    [ -n "${other// }" ] && say "WARNING foreign GPU process(es) during $name: $other"
    sleep 30
  done
  wait $P; local rc=$? dt=$(( $(date +%s) - t0 ))
  say "END $name exit=$rc wall=${dt}s ($(awk "BEGIN{printf \"%.2f\", $dt/3600}") h) nvidia-smi peak (30 s polling) ${pk} MiB"
  [ $rc -ne 0 ] && { say "run failed -> stop"; exit 1; }
  python verify_1202/append_result_1207.py $out $CSV $name $shot $seed $ck $commit >> $Q 2>&1 || { say "append failed -> stop"; exit 4; }
  ACC=$(python -c "import ast; print([ast.literal_eval(l)['hmdb']['accuracy'] for l in open('$out') if l.startswith(\"{'hmdb'\")][-1])")
  say "RESULT $name: acc=$ACC paired diff (acc - $ctrl) = $(python -c "print($ACC-$ctrl)")"
}
run_one 1 42 50.728; A42=$ACC
run_one 1 43 52.736; A43=$ACC
run_one 1 44 52.732; A44=$ACC
python - <<PY | tee -a $Q
import statistics as st
d = [$A42 - 50.728, $A43 - 52.736, $A44 - 52.732]
m, s = st.mean(d), st.stdev(d)
same = all(x > 0 for x in d) or all(x < 0 for x in d)
v = "1-shot effective" if (m >= 1.0 and same) else ("1-shot worse" if m <= -1.0 else "indistinguishable")
print(f"RULE 3a paired diffs s42/s43/s44 = {[round(x, 4) for x in d]} mean={m:.4f} sd={s:.4f} same_sign={same} -> {v}")
print(f"RULE 3a delayed_agg tau 1-shot abs mean = {st.mean([$A42, $A43, $A44]):.4f} vs baseline 52.0653")
PY
run_one 5 42 74.078; A5=$ACC
say "RULE 3b paired diff = $(python -c "print($A5-74.078)") detectable(|d|>=0.3) = $(python -c "print(abs($A5-74.078)>=0.3)")"
say "driver finished"
