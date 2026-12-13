#!/bin/bash
# 1213 5-shot position_mean (cross-video aggregation per tuple position, temporal aggregation delayed). Branch exp/posmean-1213. FIXED before any result:
# tau = 8.347884 (V5, reports/1213_V5_init_logits.txt: position_mean at tau 8.347884 range mean 1.92604 / TRX 1.87305 = 1.028 in [0.5, 2] -> keep).
# Gates: reports/1213_verify_{1,5}shot.txt and 1213_verify_5shot_ts2.txt all "ALL PASS" (V1-V4), else no training.
#   Probe: 5-shot ts 2 3, real run.py, 49 it (3 optimizer steps) + 50 test tasks, nvidia-smi + free RAM polled 1 s; > 11264 MiB or failure -> no training.
# 4a 5-shot --temp_set 2 3 --delayed_agg --dagg_pool position_mean --logit_temp 8.347884 seed 42; controls TRX 74.078, pooled 72.752, per-video 72.704
# 4b same with --temp_set 2;                                                                  controls TRX ts2 73.654, pooled ts2 73.900
# |diff| >= 0.3 = detectable. Run exit != 0 -> skip and report. GPU busy -> re-check 10 min, max 2 h, then stop. STOP: logs/stage_1213.STOP
cd "$(dirname "$0")/.."
source ~/miniconda3/etc/profile.d/conda.sh; conda activate trx
STOP=logs/stage_1213.STOP; CSV=results_1213_posmean.csv; Q=logs/1213_driver.log; LIM=11264; N=~/Documents/work/hyrsm_1207_notes
say(){ echo "$(date '+%F %T') $*" | tee -a $Q; }
BASE="--dataset hmdb --split 3 --scratch local --method resnet50 --way 5 --query_per_class 5 --query_per_class_test 1 --tasks_per_batch 16 -lr 0.001 --trans_linear_out_dim 1152 --seq_len 8 --img_size 224 --grad_ckpt --delayed_agg --dagg_pool position_mean --logit_temp 8.347884 --shot 5 --seed 42"
gpu_wait(){ for i in $(seq 0 12); do used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits); apps=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader | wc -l)
  [ "$used" -lt 300 ] && [ "$apps" -eq 0 ] && return 0; [ $i -eq 12 ] && break; say "GPU busy ($used MiB, $apps apps), re-check in 10 min"; sleep 600; done; return 1; }
run_one(){  # name control-list... ; uses TS
  local name=$1; shift; ACC=""
  [ -f "$STOP" ] && { say "STOP file -> stop before $name"; exit 0; }
  [ "$(git status --porcelain -uno | wc -l)" -ne 0 ] && { say "working tree dirty -> abort"; exit 3; }
  gpu_wait || { say "GPU busy > 2 h before $name -> stop"; exit 2; }
  local ck=~/trx_data/baseline_1202/runs/${name}_$(date +%m%d_%H%M%S) out=logs/1213_${name}.log commit=$(git rev-parse HEAD)
  { echo "commit: $commit"; echo "branch: $(git rev-parse --abbrev-ref HEAD)"; echo "args: $BASE --temp_set $TS -i 10020 --test_iters 10000 --num_test_tasks 10000 -c $ck";
    echo "data: $(readlink -f ~/trx_data/baseline_1202/video_datasets/data/hmdb51_256q5.zip) $(stat -c '%s %y' ~/trx_data/baseline_1202/video_datasets/data/hmdb51_256q5.zip)";
    echo "grad_ckpt: on (6 chunks, all checkpointed, BN frozen in recompute); temp_set: $TS"; echo "host: $(hostname) $(nvidia-smi --query-gpu=name,driver_version --format=csv,noheader)"; } > $out
  say "START $name -> $ck (log $out)"
  python -u run.py $BASE --temp_set $TS -i 10020 --test_iters 10000 --num_test_tasks 10000 -c $ck >> $out 2>&1 &
  local P=$! pk=0 minav=999999 t0=$(date +%s)
  while kill -0 $P 2>/dev/null; do
    v=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits); [ "$v" -gt "$pk" ] && pk=$v
    av=$(free -m | awk '/Mem:/{print $7}'); [ "$av" -lt "$minav" ] && minav=$av
    other=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader | grep -v -w "$P" | tr '\n' ' ')
    [ -n "${other// }" ] && say "WARNING foreign GPU process(es) during $name: $other"
    sleep 30
  done
  wait $P; local rc=$? dt=$(( $(date +%s) - t0 ))
  say "END $name exit=$rc wall=${dt}s ($(awk "BEGIN{printf \"%.2f\", $dt/3600}") h) nvidia-smi peak (30 s polling) ${pk} MiB; host RAM available min (30 s polling) ${minav} MiB"
  [ $rc -ne 0 ] && { say "run $name failed -> skipped (reported)"; return; }
  python verify_1202/append_result_1211.py $out $CSV $name 5 42 $ck $commit $dt $pk >> $Q 2>&1 || { say "append failed for $name"; return; }
  ACC=$(python -c "import ast; print([ast.literal_eval(l)['hmdb']['accuracy'] for l in open('$out') if l.startswith(\"{'hmdb'\")][-1])")
  say "RESULT $name: acc=$ACC"
  for c in "$@"; do say "RULE $name vs ${c%%=*} ${c#*=}: diff=$(python -c "print(round($ACC-${c#*=},4))") detectable(|d|>=0.3)=$(python -c "print(abs($ACC-${c#*=})>=0.3)")"; done
}
say "driver 1213 start, commit $(git rev-parse --short HEAD)"
for f in reports/1213_verify_1shot.txt reports/1213_verify_5shot.txt reports/1213_verify_5shot_ts2.txt; do grep -q "^ALL PASS" $f || { say "verification $f not ALL PASS -> no training"; exit 5; }; done
say "verification V1-V4 ALL PASS (1-shot, 5-shot ts 2 3, 5-shot ts 2)"
[ -f $N/ram_flag.STOP ] && mv $N/ram_flag.STOP $N/ram_flag.STOP.used_$(date +%m%d%H%M%S)
setsid nohup $N/ram_flag.sh >/dev/null 2>&1 < /dev/null &
gpu_wait || { say "GPU busy > 2 h before probe -> stop"; exit 2; }
python verify_1202/probe_run.py reports/1213_probe_pm5.json -- $BASE --temp_set 2 3 -i 49 --test_iters 48 --num_test_tasks 50 --print_freq 1 -c ~/trx_data/baseline_1202/probes/1213_pm5_$(date +%H%M%S) > logs/1213_probe_pm5.log 2>&1 &
P=$!; pk=0; minav=999999
while kill -0 $P 2>/dev/null; do v=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits); [ "$v" -gt "$pk" ] && pk=$v; av=$(free -m | awk '/Mem:/{print $7}'); [ "$av" -lt "$minav" ] && minav=$av; sleep 1; done
wait $P; rc=$?
say "PROBE pm5 exit=$rc nvidia-smi peak ${pk} MiB = $(awk "BEGIN{printf \"%.3f\", $pk/1024}") GiB; host RAM available min ${minav} MiB; $(python -c "import json; d=json.load(open('reports/1213_probe_pm5.json')); print(f\"train_task ms median {d['train_task_ms_median_excl_first']:.0f} (n={d['iters']-1}), torch max allocated {d['max_memory_allocated_GiB']:.3f} GiB, eval 50 tasks {d['eval'][0]['sec']:.1f} s\")" 2>&1)"
{ [ $rc -eq 0 ] && [ $pk -le $LIM ] && grep -q RESULT logs/1213_probe_pm5.log; } || { say "probe failed or > 11.0 GiB -> no training"; touch $N/ram_flag.STOP; exit 6; }
TS="2 3"; run_one trx_hmdb_dagg_tau8.347884_posmean_5shot_s42_ts23 TRX=74.078 pooled=72.752 per-video=72.704
TS="2";   run_one trx_hmdb_dagg_tau8.347884_posmean_5shot_s42_ts2 TRX_ts2=73.654 pooled_ts2=73.900
touch $N/ram_flag.STOP
say "driver finished"
