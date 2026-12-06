#!/bin/bash
# 1207 B4: --delayed_agg memory probes through the real run.py (49 iters = 3 optimizer steps, then 50 test tasks),
# fresh process each, nvidia-smi polled every 1 s. GPU busy -> re-check every 10 min, at most 2 h, then exit 2.
cd "$(dirname "$0")/.."
source ~/miniconda3/etc/profile.d/conda.sh; conda activate trx
COMMON="--dataset hmdb --split 3 --scratch local --method resnet50 --way 5 --query_per_class 5 --query_per_class_test 1 --tasks_per_batch 16 -lr 0.001 --trans_linear_out_dim 1152 --seq_len 8 --img_size 224 --temp_set 2 3 --seed 42 --grad_ckpt --delayed_agg -i 49 --test_iters 48 --num_test_tasks 50 --print_freq 1"
gpu_wait(){ for i in $(seq 0 12); do used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits); apps=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader | wc -l)
  [ "$used" -lt 300 ] && [ "$apps" -eq 0 ] && return 0; [ $i -eq 12 ] && break; echo "$(date +%T) GPU busy ($used MiB, $apps apps), re-check in 10 min"; sleep 600; done; return 1; }
for spec in "DA1 1" "DA5 5"; do
  set -- $spec; name=$1; shot=$2
  gpu_wait || { echo "GPU busy > 2 h -> stop"; exit 2; }
  echo "$(date +%T) == $name shot=$shot delayed_agg; commit $(git rev-parse --short HEAD) dirty=$(git status --porcelain -uno | wc -l)"
  python verify_1202/probe_run.py reports/1207_B4_$name.json -- $COMMON --shot $shot -c ~/trx_data/baseline_1202/probes/1207_${name}_$(date +%H%M%S) > logs/1207_B4_$name.log 2>&1 &
  P=$!; pk=0
  while kill -0 $P 2>/dev/null; do v=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits); [ "$v" -gt "$pk" ] && pk=$v; sleep 1; done
  wait $P; rc=$?
  echo "$(date +%T) == $name exit $rc; nvidia-smi peak ${pk} MiB = $(awk "BEGIN{printf \"%.3f\", $pk/1024}") GiB"
  grep -E "RESULT|Error" logs/1207_B4_$name.log | tail -2 | cut -c1-700
  sleep 5
done
echo "$(date +%T) probes done"
