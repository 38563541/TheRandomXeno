#!/bin/bash
# 1207 C: --delayed_agg training, settings identical to the 1202 baseline + --delayed_agg. Rules fixed BEFORE any result:
#  1) 1-shot s42 -> d1 = acc - 50.728 (baseline 1-shot s42). d1 <= -1.0 -> no extra seeds (run step 2, then end).
#  2) 5-shot s42 -> d5 = acc - 74.078 (baseline 5-shot s42); |d5| >= 0.3 = detectable. No extra seeds.
#  3) if d1 > -1.0: 1-shot s43 (- 52.736), s44 (- 52.732).
#     verdict: mean of the three paired diffs >= +1.0 pp AND all three same sign -> 1-shot effective; else not.
# Accuracies parsed from the full-precision stdout line {'hmdb': {...}}. Abnormal exit -> stop.
# GPU busy before a run -> re-check every 10 min, at most 2 h, then stop.  Stop: touch logs/stage_1207.STOP
# Pause between runs (for HyRSM GPU probe): touch logs/stage_1207.PAUSE ; driver waits while it exists.
cd "$(dirname "$0")/.."
source ~/miniconda3/etc/profile.d/conda.sh; conda activate trx
STOP=logs/stage_1207.STOP; PAUSE=logs/stage_1207.PAUSE; CSV=results_1207_delayed_agg.csv; Q=logs/1207_driver.log
say(){ echo "$(date '+%F %T') $*" | tee -a $Q; }
COMMON="--dataset hmdb --split 3 --scratch local --method resnet50 --way 5 --query_per_class 5 --query_per_class_test 1 --tasks_per_batch 16 -lr 0.001 --trans_linear_out_dim 1152 --seq_len 8 --img_size 224 --temp_set 2 3 --grad_ckpt -i 10020 --test_iters 10000 --num_test_tasks 10000 --delayed_agg"
gpu_wait(){ for i in $(seq 0 12); do used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits); apps=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader | wc -l)
  [ "$used" -lt 300 ] && [ "$apps" -eq 0 ] && return 0; [ $i -eq 12 ] && break; say "GPU busy ($used MiB, $apps apps), re-check in 10 min"; sleep 600; done; return 1; }
run_one(){  # shot seed -> prints accuracy (full precision) on last line of stdout
  local shot=$1 seed=$2 name=trx_hmdb_dagg_${1}shot_s${2}
  [ -f "$STOP" ] && { say "STOP file -> stop before $name"; exit 0; }
  while [ -f "$PAUSE" ]; do sleep 60; done
  [ "$(git status --porcelain -uno | wc -l)" -ne 0 ] && { say "working tree dirty -> abort"; exit 3; }
  gpu_wait || { say "GPU busy > 2 h before $name -> stop"; exit 2; }
  local ck=~/trx_data/baseline_1202/runs/${name}_$(date +%m%d_%H%M%S) out=logs/1207_${name}.log commit=$(git rev-parse HEAD)
  { echo "commit: $commit"; echo "branch: $(git rev-parse --abbrev-ref HEAD)"; echo "args: $COMMON --shot $shot --seed $seed -c $ck";
    echo "data: $(readlink -f ~/trx_data/baseline_1202/video_datasets/data/hmdb51_256q5.zip) $(stat -c '%s %y' ~/trx_data/baseline_1202/video_datasets/data/hmdb51_256q5.zip)";
    echo "grad_ckpt: on (6 chunks, all checkpointed, BN frozen in recompute); delayed_agg: on"; echo "host: $(hostname) $(nvidia-smi --query-gpu=name,driver_version --format=csv,noheader)"; } > $out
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
  ACC=$(python -c "import ast,sys; print([ast.literal_eval(l)['hmdb']['accuracy'] for l in open('$out') if l.startswith(\"{'hmdb'\")][-1])")
}
run_one 1 42; A1=$ACC; D1=$(python -c "print($A1-50.728)"); say "RULE 1-shot s42: acc=$A1 paired diff=$D1"
EXTRA=$(python -c "print('yes' if $D1 > -1.0 else 'no')"); say "RULE extra 1-shot seeds: $EXTRA (d1 <= -1.0 -> no)"
run_one 5 42; A5=$ACC; D5=$(python -c "print($A5-74.078)"); say "RULE 5-shot s42: acc=$A5 paired diff=$D5 detectable(|d|>=0.3)=$(python -c "print(abs($D5)>=0.3)")"
if [ "$EXTRA" = yes ]; then
  run_one 1 43; A43=$ACC; run_one 1 44; A44=$ACC
  python - <<PY | tee -a $Q
import statistics as st
d=[$A1-50.728, $A43-52.736, $A44-52.732]; a=[$A1,$A43,$A44]
same=all(x>0 for x in d) or all(x<0 for x in d)
print(f"RULE 1-shot paired diffs s42/s43/s44={[round(x,4) for x in d]} mean={st.mean(d):.4f} sd={st.stdev(d):.4f} same_sign={same}")
print(f"RULE 1-shot verdict: {'EFFECTIVE' if st.mean(d)>=1.0 and same else 'NOT ESTABLISHED'} (mean>=+1.0 and same sign)")
print(f"RULE delayed_agg 1-shot abs mean={st.mean(a):.4f} vs baseline 52.065")
PY
fi
say "driver finished"
