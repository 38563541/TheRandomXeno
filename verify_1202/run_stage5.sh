#!/bin/bash
# 1202 stage 5: TRX upstream baseline, HMDB split 3, seeds 42/43/44, 1-shot first then 5-shot, one job at a time.
# Stop (after the current run finishes): touch logs/stage5_1202.STOP      -- do not kill / systemctl.
cd "$(dirname "$0")/.."
source ~/miniconda3/etc/profile.d/conda.sh; conda activate trx
STOP=logs/stage5_1202.STOP; CSV=results_baseline_1202.csv; Q=logs/1202_stage5_driver.log
say(){ echo "$(date '+%F %T') $*" | tee -a $Q; }
COMMON="--dataset hmdb --split 3 --scratch local --method resnet50 --way 5 --query_per_class 5 --query_per_class_test 1 --tasks_per_batch 16 -lr 0.001 --trans_linear_out_dim 1152 --seq_len 8 --img_size 224 --temp_set 2 3 --grad_ckpt -i 10020 --test_iters 10000 --num_test_tasks 10000"
for spec in "1 42" "1 43" "1 44" "5 42" "5 43" "5 44"; do
  set -- $spec; shot=$1; seed=$2; name=trx_hmdb_${shot}shot_s${seed}
  [ -f "$STOP" ] && { say "STOP file present -> stop before $name"; break; }
  [ "$(git status --porcelain -uno | wc -l)" -ne 0 ] && { say "working tree dirty -> abort"; exit 3; }
  used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits); apps=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader | wc -l)
  [ "$used" -ge 300 ] || [ "$apps" -ne 0 ] && { say "GPU not idle ($used MiB, $apps apps) before $name -> abort"; exit 2; }
  ck=~/trx_data/baseline_1202/runs/${name}_$(date +%m%d_%H%M%S); out=logs/1202_stage5_${name}.log
  commit=$(git rev-parse HEAD)
  { echo "commit: $commit"; echo "branch: $(git rev-parse --abbrev-ref HEAD)"; echo "args: $COMMON --shot $shot --seed $seed -c $ck";
    echo "data: $(readlink -f ~/trx_data/baseline_1202/video_datasets/data/hmdb51_256q5.zip) $(stat -c '%s %y' ~/trx_data/baseline_1202/video_datasets/data/hmdb51_256q5.zip)";
    echo "grad_ckpt: on (6 chunks, all checkpointed, BN frozen in recompute)"; echo "host: $(hostname) $(nvidia-smi --query-gpu=name,driver_version --format=csv,noheader)"; } > $out
  say "START $name -> $ck (log $out)"
  python -u run.py $COMMON --shot $shot --seed $seed -c $ck >> $out 2>&1 &
  P=$!; pk=0; t0=$(date +%s)
  while kill -0 $P 2>/dev/null; do
    v=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits); [ "$v" -gt "$pk" ] && pk=$v
    other=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader | grep -v -w "$P" | tr '\n' ' ')
    [ -n "${other// }" ] && say "WARNING foreign GPU process(es) during $name: $other"
    sleep 30
  done
  wait $P; rc=$?; dt=$(( $(date +%s) - t0 ))
  say "END $name exit=$rc wall=${dt}s ($(awk "BEGIN{printf \"%.2f\", $dt/3600}") h) nvidia-smi peak (30 s polling) ${pk} MiB"
  if [ $rc -ne 0 ]; then say "run failed -> stop"; exit 1; fi
  python verify_1202/append_result.py $out $CSV $name $shot $seed $ck $commit 2>&1 | tee -a $Q
done
say "driver finished"
