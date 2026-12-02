#!/bin/bash
# 1202 stage 4b: P1-P4 through the real run.py, fresh process each, GPU idle check, nvidia-smi polled every 1 s. Stop: touch logs/probes2_1202.STOP
cd "$(dirname "$0")/.."
source ~/miniconda3/etc/profile.d/conda.sh; conda activate trx
STOP=logs/probes2_1202.STOP
COMMON="--dataset hmdb --split 3 --scratch local --method resnet50 --way 5 --query_per_class 5 --query_per_class_test 1 --tasks_per_batch 16 -lr 0.001 --trans_linear_out_dim 1152 --seq_len 8 --img_size 224 --seed 42 --grad_ckpt -i 49 --test_iters 48 --num_test_tasks 50 --print_freq 1"
for spec in "P1 1 2_3" "P2 5 2_3" "P3 1 2" "P4 5 2"; do
  set -- $spec; name=$1; shot=$2; ts=${3//_/ }
  [ -f "$STOP" ] && { echo "STOP before $name"; break; }
  used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits); apps=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader | wc -l)
  if [ "$used" -ge 300 ] || [ "$apps" -ne 0 ]; then echo "GPU not idle ($used MiB, $apps apps) -> abort"; exit 2; fi
  echo "$(date +%T) == $name shot=$shot temp_set=$ts; GPU before: $used MiB; commit $(git rev-parse --short HEAD) dirty=$(git status --porcelain -uno | wc -l)"
  python verify_1202/probe_run.py reports/1202_stage4b_$name.json -- $COMMON --shot $shot --temp_set $ts \
     -c ~/trx_data/baseline_1202/probes/b_${name}_$(date +%H%M%S) > logs/1202_stage4b_$name.log 2>&1 &
  P=$!; pk=0
  while kill -0 $P 2>/dev/null; do v=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits); [ "$v" -gt "$pk" ] && pk=$v; sleep 1; done
  wait $P; rc=$?
  echo "$(date +%T) == $name exit $rc; nvidia-smi peak ${pk} MiB = $(awk "BEGIN{printf \"%.3f\", $pk/1024}") GiB"
  grep -E "RESULT|Error|error" logs/1202_stage4b_$name.log | grep -v -i warn | tail -2
  sleep 5
done
echo "$(date +%T) probes done"
