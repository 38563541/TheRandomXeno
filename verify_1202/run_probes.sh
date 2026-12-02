#!/bin/bash
# 1202 stage 4: P1-P4 sequentially, each a fresh process, GPU must be idle first. Stop: touch logs/probes_1202.STOP
cd "$(dirname "$0")/.."
source ~/miniconda3/etc/profile.d/conda.sh; conda activate trx
STOP=logs/probes_1202.STOP
COMMON="--dataset hmdb --split 3 --scratch local --method resnet50 --way 5 --query_per_class 5 --tasks_per_batch 16 -lr 0.001 --trans_linear_out_dim 1152 --seq_len 8 --img_size 224 -i 10020 --seed 42 --grad_ckpt"
for spec in "P1 1 2_3" "P2 5 2_3" "P3 1 2" "P4 5 2"; do
  set -- $spec; name=$1; shot=$2; ts=${3//_/ }
  [ -f "$STOP" ] && { echo "STOP before $name"; break; }
  for i in $(seq 60); do
    used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits); apps=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader | wc -l)
    [ "$used" -lt 300 ] && [ "$apps" -eq 0 ] && break; echo "$(date +%T) GPU busy ($used MiB, $apps apps), waiting"; sleep 10
  done
  echo "$(date +%T) == $name shot=$shot temp_set=$ts; GPU before: $(nvidia-smi --query-gpu=memory.used --format=csv,noheader); commit $(git rev-parse --short HEAD) dirty=$(git status --porcelain -uno | wc -l)"
  python verify_1202/probe_mem.py --iters 300 --out reports/1202_stage4_$name.json -- $COMMON --shot $shot --temp_set $ts \
     -c ~/trx_data/baseline_1202/probes/${name}_$(date +%H%M%S) 2>&1 | grep -v -i warn
  echo "$(date +%T) == $name exit ${PIPESTATUS[0]}"; sleep 5
done
echo "$(date +%T) probes done"
