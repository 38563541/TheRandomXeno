#!/bin/bash
# 1208b2 (step A, relaunch) --print_freq 100: run.py keeps each task_loss WITH its autograd graph in `losses` until print_freq; with B4 per-query loop that is 8.66 GB per 1000 iterations (reports/1208b_leak_probe_gpu.txt). Logging-only change (user decision).
# 1208b (step A): 1-shot, --temp_set 2 3, seed 42, -i 10020 --test_iters 10000, everything else as the 1202 baseline; tau fixed 8.347884.
#   5a) --delayed_agg --logit_temp 8.347884 --hybrid_rel   controls: method alone s42 = 54.764 (1207d 3a), baseline s42 = 50.728
#   5b) TRX head --hybrid_rel                              control: baseline s42 = 50.728
# Code = exp/hybrid-rel-1208 @ 2b28199 (this commit only adds this driver). 1-shot memory already probed (1208_driver.log lines 4, 8).
# GPU busy before a run -> re-check every 10 min, at most 2 h, then stop. Abnormal exit -> stop. Stop: touch logs/stage_1208b.STOP
cd "$(dirname "$0")/.."
source ~/miniconda3/etc/profile.d/conda.sh; conda activate trx
BASE=~/Documents/work/trx_baseline; STOP=logs/stage_1208b2.STOP; CSV=$BASE/results_1208_hybrid_rel.csv; Q=logs/1208b2_driver.log
say(){ echo "$(date '+%F %T') $*" | tee -a $Q; }
COMMON="--dataset hmdb --split 3 --scratch local --method resnet50 --way 5 --query_per_class 5 --query_per_class_test 1 --tasks_per_batch 16 -lr 0.001 --trans_linear_out_dim 1152 --seq_len 8 --img_size 224 --temp_set 2 3 --grad_ckpt -i 10020 --test_iters 10000 --num_test_tasks 10000 --shot 1 --seed 42 --hybrid_rel --print_freq 100"
gpu_wait(){ for i in $(seq 0 12); do used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits); apps=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader | wc -l)
  [ "$used" -lt 300 ] && [ "$apps" -eq 0 ] && return 0; [ $i -eq 12 ] && break; say "GPU busy ($used MiB, $apps apps), re-check in 10 min"; sleep 600; done; return 1; }
run_one(){
  local name=$1 extra=$2
  [ -f "$STOP" ] && { say "STOP file -> stop before $name"; exit 0; }
  [ "$(git status --porcelain -uno | wc -l)" -ne 0 ] && { say "working tree dirty -> abort"; exit 3; }
  gpu_wait || { say "GPU busy > 2 h before $name -> stop"; exit 2; }
  local ck=~/trx_data/baseline_1202/runs/${name}_$(date +%m%d_%H%M%S) out=logs/1208b2_${name}.log commit=$(git rev-parse HEAD)
  { echo "commit: $commit"; echo "branch: $(git rev-parse --abbrev-ref HEAD)"; echo "args: $COMMON $extra -c $ck";
    echo "data: $(readlink -f ~/trx_data/baseline_1202/video_datasets/data/hmdb51_256q5.zip) $(stat -c '%s %y' ~/trx_data/baseline_1202/video_datasets/data/hmdb51_256q5.zip)";
    echo "grad_ckpt: on (6 chunks, all checkpointed, BN frozen in recompute); temp_set: 2 3; hybrid_rel on; extra: [$extra]"; echo "host: $(hostname) $(nvidia-smi --query-gpu=name,driver_version --format=csv,noheader)"; } > $out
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
  python verify_1202/append_result_1208.py $out $CSV $name 1 42 $ck $commit >> $Q 2>&1 || { say "append failed -> stop"; exit 4; }
  ACC=$(python -c "import ast; print([ast.literal_eval(l)['hmdb']['accuracy'] for l in open('$out') if l.startswith(\"{'hmdb'\")][-1])")
}
run_one trx_hmdb_dagg_tau8.347884_hrel_1shot_s42_ts23 "--delayed_agg --logit_temp 8.347884"
say "RESULT 5a acc=$ACC diff vs method-alone 54.764 = $(python -c "print($ACC-54.764)"); diff vs baseline 50.728 = $(python -c "print($ACC-50.728)")"
run_one trx_hmdb_hrel_1shot_s42_ts23 ""
say "RESULT 5b acc=$ACC diff vs baseline 50.728 = $(python -c "print($ACC-50.728)")"
say "driver finished"
