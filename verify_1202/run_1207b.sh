#!/bin/bash
# 1207b step 1: two 5-shot seed-42 runs with --temp_set 2 (B1's original cardinality), from exp/delayed-agg-1207.
#   a) TRX baseline head, --temp_set 2        b) --delayed_agg, --temp_set 2
# Everything else identical to the 1202 baseline (-i 10020 --test_iters 10000, same data, --grad_ckpt).
# Rule fixed BEFORE any result: |b - a| >= 0.3 pp = detectable. Accuracy from the full-precision stdout line {'hmdb': ...}.
# GPU busy before a run -> re-check every 10 min, at most 2 h, then stop. Abnormal exit -> stop. Stop: touch logs/stage_1207b.STOP
cd "$(dirname "$0")/.."
source ~/miniconda3/etc/profile.d/conda.sh; conda activate trx
STOP=logs/stage_1207b.STOP; CSV=results_1207_delayed_agg.csv; Q=logs/1207b_driver.log
say(){ echo "$(date '+%F %T') $*" | tee -a $Q; }
COMMON="--dataset hmdb --split 3 --scratch local --method resnet50 --way 5 --query_per_class 5 --query_per_class_test 1 --tasks_per_batch 16 -lr 0.001 --trans_linear_out_dim 1152 --seq_len 8 --img_size 224 --temp_set 2 --grad_ckpt -i 10020 --test_iters 10000 --num_test_tasks 10000 --shot 5 --seed 42"
gpu_wait(){ for i in $(seq 0 12); do used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits); apps=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader | wc -l)
  [ "$used" -lt 300 ] && [ "$apps" -eq 0 ] && return 0; [ $i -eq 12 ] && break; say "GPU busy ($used MiB, $apps apps), re-check in 10 min"; sleep 600; done; return 1; }
run_one(){  # name extra_flags
  local name=$1 extra=$2
  [ -f "$STOP" ] && { say "STOP file -> stop before $name"; exit 0; }
  [ "$(git status --porcelain -uno | wc -l)" -ne 0 ] && { say "working tree dirty -> abort"; exit 3; }
  gpu_wait || { say "GPU busy > 2 h before $name -> stop"; exit 2; }
  local ck=~/trx_data/baseline_1202/runs/${name}_$(date +%m%d_%H%M%S) out=logs/1207b_${name}.log commit=$(git rev-parse HEAD)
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
}
run_one trx_hmdb_5shot_s42_ts2 "";             A=$ACC; say "RESULT a (TRX head, temp_set 2): acc=$A"
run_one trx_hmdb_dagg_5shot_s42_ts2 "--delayed_agg"; B=$ACC; say "RESULT b (delayed_agg, temp_set 2): acc=$B"
say "RULE paired diff b - a = $(python -c "print($B-$A)"); detectable(|d|>=0.3) = $(python -c "print(abs($B-$A)>=0.3)")"
say "driver finished"
