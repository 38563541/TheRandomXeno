#!/bin/bash
# 1208 driver (branch exp/hybrid-rel-1208, worktree ~/Documents/work/trx_baseline_hr). Rules FIXED before any result:
# 0) wait until the 1207d driver (step 3, in ~/Documents/work/trx_baseline) has finished; if it stopped abnormally -> stop.
# 1) memory probes (real data, fresh process, -i 49 = 3 optimizer steps, then 50 test tasks, nvidia-smi polled every 1 s):
#    --hybrid_rel x {TRX head, --delayed_agg --logit_temp 8.347884} x {1-shot, 5-shot}, --temp_set 2 3. Threshold 11.0 GiB = 11264 MiB.
# 2) 4a (TRX + --hybrid_rel, 5-shot s42) runs only if H1-H3 passed (1- and 5-shot reports say ALL PASS) AND the TRX 5-shot probe exit 0 and peak <= 11264 MiB.
#    4b (--delayed_agg --logit_temp 8.347884 --hybrid_rel, 5-shot s42) only if H1-H3 passed AND the delayed_agg 5-shot probe exit 0 and peak <= 11264 MiB.
#    Controls: 74.078 (1202 baseline 5-shot s42) for both; 4b also vs 3b (1207d 5-shot). |diff| >= 0.3 pp = detectable.
# GPU busy before a job -> re-check every 10 min, at most 2 h, then stop. Abnormal run exit -> stop. Stop: touch logs/stage_1208.STOP
cd "$(dirname "$0")/.."
source ~/miniconda3/etc/profile.d/conda.sh; conda activate trx
BASE=~/Documents/work/trx_baseline; STOP=logs/stage_1208.STOP; CSV=$BASE/results_1208_hybrid_rel.csv; Q=logs/1208_driver.log; LIM=11264
say(){ echo "$(date '+%F %T') $*" | tee -a $Q; }
COMMON="--dataset hmdb --split 3 --scratch local --method resnet50 --way 5 --query_per_class 5 --query_per_class_test 1 --tasks_per_batch 16 -lr 0.001 --trans_linear_out_dim 1152 --seq_len 8 --img_size 224 --temp_set 2 3 --grad_ckpt --seed 42 --hybrid_rel"
DAGG="--delayed_agg --logit_temp 8.347884"
gpu_wait(){ for i in $(seq 0 12); do used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits); apps=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader | wc -l)
  [ "$used" -lt 300 ] && [ "$apps" -eq 0 ] && return 0; [ $i -eq 12 ] && break; say "GPU busy ($used MiB, $apps apps), re-check in 10 min"; sleep 600; done; return 1; }
# 0) step 3
until grep -q "driver finished\|stop\|failed\|abort" $BASE/logs/1207d_driver.log; do sleep 60; done
grep -q "driver finished" $BASE/logs/1207d_driver.log || { say "1207d driver did not finish normally -> stop"; exit 5; }
B3=$(python -c "import ast; print([ast.literal_eval(l)['hmdb']['accuracy'] for l in open('$BASE/logs/1207d_trx_hmdb_dagg_tau8.347884_5shot_s42_ts23.log') if l.startswith(\"{'hmdb'\")][-1])")
say "step 3 finished; 3b acc=$B3"
HOK=no; grep -q "^ALL PASS" reports/1208_H_1shot_img112_cpu.txt && grep -q "^ALL PASS" reports/1208_H_5shot_img112_cpu.txt && HOK=yes
say "H1-H3 gate: $HOK"
# 1) probes
declare -A PEAK RC
for spec in "HP_TRX1 1 TRX" "HP_TRX5 5 TRX" "HP_DAG1 1 DAG" "HP_DAG5 5 DAG"; do
  set -- $spec; name=$1; shot=$2; X=""; [ "$3" = DAG ] && X="$DAGG"
  [ -f "$STOP" ] && { say "STOP file -> stop before $name"; exit 0; }
  [ "$(git status --porcelain -uno | wc -l)" -ne 0 ] && { say "working tree dirty -> abort"; exit 3; }
  gpu_wait || { say "GPU busy > 2 h before $name -> stop"; exit 2; }
  say "PROBE $name shot=$shot head=$3 commit $(git rev-parse --short HEAD)"
  python verify_1202/probe_run.py reports/1208_$name.json -- $COMMON $X --shot $shot -i 49 --test_iters 48 --num_test_tasks 50 --print_freq 1 \
     -c ~/trx_data/baseline_1202/probes/1208_${name}_$(date +%H%M%S) > logs/1208_$name.log 2>&1 &
  P=$!; pk=0; while kill -0 $P 2>/dev/null; do v=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits); [ "$v" -gt "$pk" ] && pk=$v; sleep 1; done
  wait $P; rc=$?; PEAK[$name]=$pk; RC[$name]=$rc
  say "PROBE $name exit=$rc nvidia-smi peak ${pk} MiB = $(awk "BEGIN{printf \"%.3f\", $pk/1024}") GiB; within 11.0 GiB: $([ $rc -eq 0 ] && [ $pk -le $LIM ] && echo yes || echo no)"
  grep -o "OutOfMemoryError[^.]*\." logs/1208_$name.log | head -1 | sed 's/^/    /' | tee -a $Q
  sleep 5
done
run_one(){  # name extra
  local name=$1 extra=$2
  [ -f "$STOP" ] && { say "STOP file -> stop before $name"; exit 0; }
  [ "$(git status --porcelain -uno | wc -l)" -ne 0 ] && { say "working tree dirty -> abort"; exit 3; }
  gpu_wait || { say "GPU busy > 2 h before $name -> stop"; exit 2; }
  local ck=~/trx_data/baseline_1202/runs/${name}_$(date +%m%d_%H%M%S) out=logs/1208_${name}.log commit=$(git rev-parse HEAD)
  { echo "commit: $commit"; echo "branch: $(git rev-parse --abbrev-ref HEAD)"; echo "args: $COMMON $extra --shot 5 -i 10020 --test_iters 10000 --num_test_tasks 10000 -c $ck";
    echo "data: $(readlink -f ~/trx_data/baseline_1202/video_datasets/data/hmdb51_256q5.zip) $(stat -c '%s %y' ~/trx_data/baseline_1202/video_datasets/data/hmdb51_256q5.zip)";
    echo "grad_ckpt: on (6 chunks, all checkpointed, BN frozen in recompute); temp_set: 2 3; hybrid_rel on; extra: [$extra]"; echo "host: $(hostname) $(nvidia-smi --query-gpu=name,driver_version --format=csv,noheader)"; } > $out
  say "START $name -> $ck (log $out)"
  python -u run.py $COMMON $extra --shot 5 -i 10020 --test_iters 10000 --num_test_tasks 10000 -c $ck >> $out 2>&1 &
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
  python verify_1202/append_result_1208.py $out $CSV $name 5 42 $ck $commit >> $Q 2>&1 || { say "append failed -> stop"; exit 4; }
  ACC=$(python -c "import ast; print([ast.literal_eval(l)['hmdb']['accuracy'] for l in open('$out') if l.startswith(\"{'hmdb'\")][-1])")
}
# 2) training, gated
if [ "$HOK" = yes ] && [ "${RC[HP_TRX5]}" -eq 0 ] && [ "${PEAK[HP_TRX5]}" -le $LIM ]; then
  run_one trx_hmdb_hrel_5shot_s42_ts23 ""
  say "RESULT 4a acc=$ACC diff vs 74.078 = $(python -c "print($ACC-74.078)") detectable(|d|>=0.3) = $(python -c "print(abs($ACC-74.078)>=0.3)")"
else say "SKIP 4a (H gate=$HOK, TRX 5-shot probe exit=${RC[HP_TRX5]} peak=${PEAK[HP_TRX5]} MiB)"; fi
if [ "$HOK" = yes ] && [ "${RC[HP_DAG5]}" -eq 0 ] && [ "${PEAK[HP_DAG5]}" -le $LIM ]; then
  run_one trx_hmdb_dagg_tau8.347884_hrel_5shot_s42_ts23 "$DAGG"
  say "RESULT 4b acc=$ACC diff vs 74.078 = $(python -c "print($ACC-74.078)") detectable=$(python -c "print(abs($ACC-74.078)>=0.3)"); diff vs 3b ($B3) = $(python -c "print($ACC-$B3)") detectable=$(python -c "print(abs($ACC-$B3)>=0.3)")"
else say "SKIP 4b (H gate=$HOK, delayed_agg 5-shot probe exit=${RC[HP_DAG5]} peak=${PEAK[HP_DAG5]} MiB)"; fi
say "driver finished"
