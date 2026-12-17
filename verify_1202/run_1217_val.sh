#!/bin/bash
# 1217 part 2 training (worktree trx_baseline_vc, exp/valcurve-1217). Waits for the HyRSM 1217 driver ("hyrsm 1217 driver finished").
# Gate: U1 model (1/5-shot) ALL PASS, U1-data + U3 ALL PASS (reports/1217_U13.txt), U2 PASS; U4 peak <= 11264 MiB
#   (else re-probe with --val_tasks 1000; still over -> skip that run).
# Runs (settings identical to 1216 / 1216b) with --val_every 1000 --val_tasks 2000 (val_seed 10001): V-S4, V-S5, V-C2, V-C3. Test only at 10000.
cd "$(dirname "$0")/.."
source ~/miniconda3/etc/profile.d/conda.sh; conda activate trx; export OMP_NUM_THREADS=4
TB=~/Documents/work/trx_baseline; Q=logs/1217_val_driver.log; CSV=$TB/results_1217_valcurve.csv; R=~/trx_data/baseline_1202/runs
N=~/Documents/work/hyrsm_1207_notes; SYNC=~/Documents/work/sync_records.sh; LIM=11264
say(){ echo "$(date '+%F %T') $*" | tee -a $Q; }
BASE="--dataset hmdb --split 3 --scratch local --method resnet50 --way 5 --query_per_class 5 --query_per_class_test 1 --tasks_per_batch 16 -lr 0.001 --trans_linear_out_dim 1152 --seq_len 8 --img_size 224 --grad_ckpt --log_head_range"
RC="--lr 3e-4 --momentum 0.9 --weight_decay 5e-4 --lr_sched cosine --warmup 500 --sched_total 10000"
flags(){ case $1 in
  s4) echo "--delayed_agg --logit_temp 8.347884 --dagg_pool position_mean --temp_set 2 $RC";;
  s5) echo "--delayed_agg --dagg_pool position_mean --temp_set 2 --dagg_distance cos_temp $RC";;
  c2) echo "--delayed_agg --logit_temp 8.347884 --temp_set 2 $RC";;
  c3) echo "--delayed_agg --temp_set 2 --dagg_distance cos_temp $RC";; esac; }
shot(){ case $1 in s4|s5) echo 5;; *) echo 1;; esac; }
gpu_idle(){ [ "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader | wc -l)" -eq 0 ]; }
say "val driver start $(git rev-parse --short HEAD); waiting for the HyRSM 1217 driver"
until grep -q "hyrsm 1217 driver finished" $N/hyrsm_1217_driver.log 2>/dev/null; do
  if ! pgrep -f run_1217_hyrsm.sh >/dev/null; then
    sleep 5
    grep -q "hyrsm 1217 driver finished" $N/hyrsm_1217_driver.log && break
    say "HyRSM driver gone without finishing -> continue with part 2 anyway (recorded)"; break
  fi
  sleep 120
done
until gpu_idle; do sleep 30; done
G=yes
for f in reports/1217_U1_model_1shot.txt reports/1217_U1_model_5shot.txt reports/1217_U13.txt; do grep -q "^ALL PASS" $f || G=no; done
grep -q "^U2 PASS" logs/1217_verify.log || G=no
say "gate U1 U2 U3: $G"
[ $G = yes ] || { say "U1-U3 not all PASS -> no training"; exit 5; }
declare -A VT
for k in s4 s5 c2 c3; do
  pk=$(grep " U4 $k exit" logs/1217_verify.log | grep -o "peak [0-9]*" | grep -o "[0-9]*")
  VT[$k]=2000
  if [ -n "$pk" ] && [ "$pk" -le $LIM ]; then continue; fi
  say "U4 $k peak ${pk:-none} MiB > $LIM -> re-probe with --val_tasks 1000"
  VT[$k]=1000
  python verify_1202/probe_run.py reports/1217_U4b_$k.json -- $BASE $(flags $k) --shot $(shot $k) --seed 42 -i 321 --test_iters 320 --num_test_tasks 50 --print_freq 1 --val_every 160 --val_tasks 100 -c $HOME/trx_data/baseline_1202/probes/1217_U4b_${k}_$(date +%H%M%S) > logs/1217_U4b_$k.log 2>&1 &
  P=$!; p2=0
  while kill -0 $P 2>/dev/null; do v=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits); [ "$v" -gt "$p2" ] && p2=$v; sleep 1; done
  wait $P
  [ "$p2" -le $LIM ] || VT[$k]=0
  say "U4b $k peak $p2 MiB -> val_tasks ${VT[$k]} (0 = skip)"
done
run_one(){ local k=$1 name=$2; local sh; sh=$(shot $k)
  [ -f logs/stage_1217.STOP ] && { say "STOP file -> stop"; exit 0; }
  [ "${VT[$k]}" -gt 0 ] || { say "SKIP $name (U4)"; return; }
  until gpu_idle; do sleep 30; done
  local ck=$R/${name}_$(date +%m%d_%H%M%S) out=logs/1217_${name}.log commit; commit=$(git rev-parse HEAD)
  { echo "commit: $commit"; echo "branch: $(git rev-parse --abbrev-ref HEAD)"; echo "args: $BASE $(flags $k) --shot $sh --seed 42 -i 10020 --test_iters 10000 --num_test_tasks 10000 --val_every 1000 --val_tasks ${VT[$k]} -c $ck";
    echo "host: $(hostname) $(nvidia-smi --query-gpu=name,driver_version --format=csv,noheader)"; } > $out
  say "START $name (val_tasks ${VT[$k]}) -> $ck (log $out)"
  python -u run.py $BASE $(flags $k) --shot $sh --seed 42 -i 10020 --test_iters 10000 --num_test_tasks 10000 --val_every 1000 --val_tasks ${VT[$k]} -c $ck >> $out 2>&1 &
  local P=$! pk=0 mn=999999 t0; t0=$(date +%s)
  while kill -0 $P 2>/dev/null; do
    v=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits); [ "$v" -gt "$pk" ] && pk=$v
    a=$(free -m | awk '/Mem:/{print $7}'); [ "$a" -lt "$mn" ] && mn=$a
    other=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader | grep -v -w "$P" | tr '\n' ' ')
    [ -n "${other// }" ] && say "WARNING foreign GPU process(es) during $name: $other"
    sleep 30
  done
  wait $P; local rc=$? dt=$(( $(date +%s) - t0 ))
  say "END $name exit=$rc wall=${dt}s ($(awk "BEGIN{printf \"%.2f\", $dt/3600}") h) nvidia-smi peak (30 s) ${pk} MiB; host RAM avail min ${mn} MiB"
  if [ $rc -ne 0 ]; then say "run $name failed -> skipped"; $SYNC >/dev/null 2>&1; return; fi
  python verify_1202/append_result_1217.py $out $CSV $name $sh 42 $ck $commit $dt $pk >> $Q 2>&1 || say "append failed for $name"
  say "RESULT $name: test $(python -c "import ast; print([ast.literal_eval(l)['hmdb']['accuracy'] for l in open('$out') if l.startswith(\"{'hmdb'\")][-1])")"
  grep "^Val" $out | tee -a $Q > /dev/null
  $SYNC > logs/1217_sync_$name.txt 2>&1; }
run_one s4 trx_hmdb_dagg_tau8.347884_posmean_R_val_5shot_s42_ts2
run_one s5 trx_hmdb_dagg_costemp_posmean_R_val_5shot_s42_ts2
run_one c2 trx_hmdb_dagg_tau8.347884_R_val_1shot_s42_ts2
run_one c3 trx_hmdb_dagg_costemp_R_val_1shot_s42_ts2
$SYNC > logs/1217_sync_final.txt 2>&1
say "val driver finished"
