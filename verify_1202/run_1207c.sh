#!/bin/bash
# 1207c step 2: 5-shot, seed 42, --temp_set 2, -i 10020 --test_iters 10000, everything else as the 1202 baseline.
#   2a) --delayed_agg      --logit_temp 8.347884
#   2b) --delayed_agg_pure --logit_temp 3.016062
# tau values FIXED before any training, from initial-logit statistics only (reports/1207c_tau_5shot_ts2.txt; same inputs/seeds as
# step 0: input gen seed 1, init seed 42, dropout seed 123, img 112, train mode, 5-shot, temp_set 2):
#   per-query logit range mean: TRX 2.218665361404419, delayed_agg 18.521160125732422, pure 6.6916327476501465
#   tau      = 18.521160125732422 / 2.218665361404419 = 8.347883573577088 -> 8.347884
#   ratio_pure = 6.6916327476501465 / 2.218665361404419 = 3.0160622075130483 (> 2 -> rule applies) -> tau_pure = 3.016062
# Reference: 1207b run a (TRX head, temp_set 2) = 73.654. Rule: |acc - 73.654| >= 0.3 pp = detectable.
# GPU busy before a run -> re-check every 10 min, at most 2 h, then stop. Abnormal exit -> stop. Stop: touch logs/stage_1207c.STOP
cd "$(dirname "$0")/.."
source ~/miniconda3/etc/profile.d/conda.sh; conda activate trx
STOP=logs/stage_1207c.STOP; CSV=results_1207_delayed_agg.csv; Q=logs/1207c_driver.log
say(){ echo "$(date '+%F %T') $*" | tee -a $Q; }
COMMON="--dataset hmdb --split 3 --scratch local --method resnet50 --way 5 --query_per_class 5 --query_per_class_test 1 --tasks_per_batch 16 -lr 0.001 --trans_linear_out_dim 1152 --seq_len 8 --img_size 224 --temp_set 2 --grad_ckpt -i 10020 --test_iters 10000 --num_test_tasks 10000 --shot 5 --seed 42"
gpu_wait(){ for i in $(seq 0 12); do used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits); apps=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader | wc -l)
  [ "$used" -lt 300 ] && [ "$apps" -eq 0 ] && return 0; [ $i -eq 12 ] && break; say "GPU busy ($used MiB, $apps apps), re-check in 10 min"; sleep 600; done; return 1; }
run_one(){
  local name=$1 extra=$2
  [ -f "$STOP" ] && { say "STOP file -> stop before $name"; exit 0; }
  [ "$(git status --porcelain -uno | wc -l)" -ne 0 ] && { say "working tree dirty -> abort"; exit 3; }
  gpu_wait || { say "GPU busy > 2 h before $name -> stop"; exit 2; }
  local ck=~/trx_data/baseline_1202/runs/${name}_$(date +%m%d_%H%M%S) out=logs/1207c_${name}.log commit=$(git rev-parse HEAD)
  { echo "commit: $commit"; echo "branch: $(git rev-parse --abbrev-ref HEAD)"; echo "args: $COMMON $extra -c $ck";
    echo "data: $(readlink -f ~/trx_data/baseline_1202/video_datasets/data/hmdb51_256q5.zip) $(stat -c '%s %y' ~/trx_data/baseline_1202/video_datasets/data/hmdb51_256q5.zip)";
    echo "grad_ckpt: on (6 chunks, all checkpointed, BN frozen in recompute); temp_set: 2; extra: [$extra]"; echo "host: $(hostname) $(nvidia-smi --query-gpu=name,driver_version --format=csv,noheader)"; } > $out
  say "START $name -> $ck (log $out)"
  python -u run.py $COMMON $extra -c $ck >> $out 2>&1 &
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
  python verify_1202/append_result_1207.py $out $CSV $name 5 42 $ck $commit >> $Q 2>&1 || { say "append failed -> stop"; exit 4; }
  ACC=$(python -c "import ast; print([ast.literal_eval(l)['hmdb']['accuracy'] for l in open('$out') if l.startswith(\"{'hmdb'\")][-1])")
  say "RESULT $name: acc=$ACC paired diff (acc - 73.654) = $(python -c "print($ACC-73.654)") detectable(|d|>=0.3) = $(python -c "print(abs($ACC-73.654)>=0.3)")"
}
run_one trx_hmdb_dagg_tau8.347884_5shot_s42_ts2  "--delayed_agg --logit_temp 8.347884"
run_one trx_hmdb_dpure_tau3.016062_5shot_s42_ts2 "--delayed_agg_pure --logit_temp 3.016062"
say "driver finished"
