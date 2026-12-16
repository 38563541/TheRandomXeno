#!/bin/bash
# 1216b: 5-shot recipe + cosine on the main 5-shot setting (delayed_agg position_mean ts2). Worktree trx_baseline_rc, exp/recipe-1216 (no code change).
# Recipe identical to 1216: --lr 3e-4 --momentum 0.9 --weight_decay 5e-4 --lr_sched cosine --warmup 500 --sched_total 10000.
# Gates: K1 PASS (reports/1216b_K1.txt); K2 episode IDs (5-shot s42, train 1000 + test 10000) flags off vs S5 flags identical; K3 probes (321 it = 20 optimizer
# steps + 50 test tasks, 1 s polling) <= 11264 MiB. Runs: S4 position_mean ts2 tau 8.347884 + recipe s42; S5 position_mean ts2 + recipe + cos_temp s42.
# Rules (5-shot |diff| >= 0.3 detectable): S4 - 74.318 (recipe); S5 - S4 (cosine); S4 - 74.078, S5 - 74.078 (vs TRX). STOP: logs/stage_1216b.STOP
cd "$(dirname "$0")/.."
source ~/miniconda3/etc/profile.d/conda.sh; conda activate trx
TB=~/Documents/work/trx_baseline; STOP=logs/stage_1216b.STOP; CSV=$TB/results_1216_recipe.csv; Q=logs/1216b_driver.log; LIM=11264; R=~/trx_data/baseline_1202/runs; N=~/Documents/work/hyrsm_1207_notes; SYNC=~/Documents/work/sync_records.sh
say(){ echo "$(date '+%F %T') $*" | tee -a $Q; }
BASE="--dataset hmdb --split 3 --scratch local --method resnet50 --way 5 --query_per_class 5 --query_per_class_test 1 --tasks_per_batch 16 -lr 0.001 --trans_linear_out_dim 1152 --seq_len 8 --img_size 224 --grad_ckpt --log_head_range"
RC="--lr 3e-4 --momentum 0.9 --weight_decay 5e-4 --lr_sched cosine --warmup 500 --sched_total 10000"
F0="--delayed_agg --logit_temp 8.347884 --dagg_pool position_mean --temp_set 2"; F4="$F0 $RC"; F5="--delayed_agg --dagg_pool position_mean --temp_set 2 --dagg_distance cos_temp $RC"
gpu_ok(){ used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits); apps=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader | wc -l); [ "$used" -lt 300 ] && [ "$apps" -eq 0 ]; }
gpu_wait(){ for i in $(seq 0 12); do gpu_ok && return 0; [ $i -eq 12 ] && break; say "GPU busy, re-check in 10 min"; sleep 600; done; return 1; }
say "driver 1216b start, commit $(git rev-parse --short HEAD)"
[ "$(git status --porcelain -uno | wc -l)" -ne 0 ] && { say "working tree dirty -> abort"; exit 3; }
grep -q "^K1 PASS" reports/1216b_K1.txt || { say "K1 not PASS -> no training"; exit 5; }
say "K1 PASS (reports/1216b_K1.txt)"
[ -f $N/ram_flag.STOP ] && mv $N/ram_flag.STOP $N/ram_flag.STOP.used_$(date +%m%d%H%M%S); setsid nohup $N/ram_flag.sh >/dev/null 2>&1 < /dev/null &
export OMP_NUM_THREADS=4
for spec in "off $F0" "S5 $F5"; do set -- $spec; k=$1; shift
  python verify_1202/v2_episodes_1215.py K2_$k reports/1216b_K2_$k.json.gz $BASE --shot 5 --seed 42 $@ > logs/1216b_K2_$k.log 2>&1; say "K2 $k exit $?: $(grep '^V2' logs/1216b_K2_$k.log)"; done
python - <<'PY' | tee -a $Q
import gzip, json
a = json.load(gzip.open("reports/1216b_K2_off.json.gz", "rt")); b = json.load(gzip.open("reports/1216b_K2_S5.json.gz", "rt"))
te = sum(x == y for x, y in zip(a["test10000"], b["test10000"])); tr = sum(x == y for x, y in zip(a["train_first1000"], b["train_first1000"]))
ok = te == 10000 == len(b["test10000"]) and tr == 1000 == len(b["train_first1000"]) and a["post_init_torch_rng"] == b["post_init_torch_rng"]
print(f"K2 5-shot s42 main setting (flags off) vs S5 flags (recipe + cos_temp): identical test tasks {te}/10000, train tasks {tr}/1000, post-init torch RNG equal {a['post_init_torch_rng'] == b['post_init_torch_rng']} -> {'PASS' if ok else 'FAIL'}")
PY
grep -q "^K2 .*-> PASS" $Q || { say "K2 not PASS -> no training"; exit 6; }
declare -A POK
probe(){ local k=$1; shift; POK[$k]=no
  gpu_wait || { say "GPU busy > 2 h before probe $k -> stop"; exit 2; }
  python verify_1202/probe_run.py reports/1216b_probe_$k.json -- $BASE "$@" --shot 5 --seed 42 -i 321 --test_iters 320 --num_test_tasks 50 --print_freq 1 -c $HOME/trx_data/baseline_1202/probes/1216b_${k}_$(date +%H%M%S) > logs/1216b_probe_$k.log 2>&1 &
  local PP=$! pk=0 mn=999999; while kill -0 $PP 2>/dev/null; do v=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits); [ "$v" -gt "$pk" ] && pk=$v; a=$(free -m | awk '/Mem:/{print $7}'); [ "$a" -lt "$mn" ] && mn=$a; sleep 1; done
  wait $PP; local rc=$?; [ $rc -eq 0 ] && [ $pk -le $LIM ] && grep -q RESULT logs/1216b_probe_$k.log && POK[$k]=yes
  say "PROBE $k (K3) exit=$rc nvidia-smi peak ${pk} MiB = $(awk "BEGIN{printf \"%.3f\", $pk/1024}") GiB; host RAM avail min ${mn} MiB; $(python -c "import json; d=json.load(open('reports/1216b_probe_$k.json')); print(f\"train_task ms median {d['train_task_ms_median_excl_first']:.0f}\")" 2>&1 | tail -1); pass: ${POK[$k]}"; }
run_one(){ local k=$1 name=$2; shift 2; ACC=""
  [ -f "$STOP" ] && { say "STOP file -> stop before $name"; exit 0; }
  [ "${POK[$k]}" = yes ] || { say "SKIP $name (probe $k not passed)"; return; }
  gpu_wait || { say "GPU busy > 2 h before $name -> stop"; exit 2; }
  local ck=$R/${name}_$(date +%m%d_%H%M%S) out=logs/1216b_${name}.log commit=$(git rev-parse HEAD)
  { echo "commit: $commit"; echo "branch: $(git rev-parse --abbrev-ref HEAD)"; echo "args: $BASE $* --shot 5 --seed 42 -i 10020 --test_iters 10000 --num_test_tasks 10000 -c $ck";
    echo "data: $(readlink -f ~/trx_data/baseline_1202/video_datasets/data/hmdb51_256q5.zip) $(stat -c '%s %y' ~/trx_data/baseline_1202/video_datasets/data/hmdb51_256q5.zip)";
    echo "grad_ckpt: on (6 chunks, all checkpointed, BN frozen in recompute)"; echo "host: $(hostname) $(nvidia-smi --query-gpu=name,driver_version --format=csv,noheader)"; } > $out
  say "START $name -> $ck (log $out)"
  python -u run.py $BASE "$@" --shot 5 --seed 42 -i 10020 --test_iters 10000 --num_test_tasks 10000 -c $ck >> $out 2>&1 &
  local PP=$! pk=0 mn=999999 t0=$(date +%s)
  while kill -0 $PP 2>/dev/null; do v=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits); [ "$v" -gt "$pk" ] && pk=$v; a=$(free -m | awk '/Mem:/{print $7}'); [ "$a" -lt "$mn" ] && mn=$a
    other=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader | grep -v -w "$PP" | tr '\n' ' '); [ -n "${other// }" ] && say "WARNING foreign GPU process(es) during $name: $other"; sleep 30; done
  wait $PP; local rc=$? dt=$(( $(date +%s) - t0 ))
  say "END $name exit=$rc wall=${dt}s ($(awk "BEGIN{printf \"%.2f\", $dt/3600}") h) nvidia-smi peak (30 s) ${pk} MiB; host RAM avail min (30 s) ${mn} MiB"
  [ $rc -ne 0 ] && { say "run $name failed -> skipped (reported)"; $SYNC > /dev/null 2>&1; return; }
  python verify_1202/append_result_1216.py $out $CSV $name 5 42 $ck $commit $dt $pk >> $Q 2>&1 || say "append failed for $name"
  ACC=$(python -c "import ast; print([ast.literal_eval(l)['hmdb']['accuracy'] for l in open('$out') if l.startswith(\"{'hmdb'\")][-1])"); say "RESULT $name: acc=$ACC"
  $SYNC > logs/1216b_sync_$name.txt 2>&1; }
probe s4 $F4; probe s5 $F5
run_one s4 trx_hmdb_dagg_tau8.347884_posmean_R_5shot_s42_ts2 $F4; A4=$ACC
run_one s5 trx_hmdb_dagg_costemp_posmean_R_5shot_s42_ts2 $F5; A5=$ACC
python - "$A4" "$A5" <<'PY' | tee -a $Q
import sys
s4, s5 = [float(x) if x else None for x in sys.argv[1:3]]
def d(n, v): print(f"RULE {n}: " + ("missing run(s)" if v is None else f"{v:+.4f} detectable(|d|>=0.3) {abs(v) >= 0.3}"))
d("recipe S4 - 74.318", s4 - 74.318 if s4 is not None else None)
d("cosine S5 - S4", s5 - s4 if (s5 is not None and s4 is not None) else None)
d("S4 - TRX 74.078", s4 - 74.078 if s4 is not None else None)
d("S5 - TRX 74.078", s5 - 74.078 if s5 is not None else None)
PY
touch $N/ram_flag.STOP; $SYNC > logs/1216b_sync_final.txt 2>&1
say "driver finished"
