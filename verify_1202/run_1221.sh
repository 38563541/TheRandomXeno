#!/bin/bash
# 1221 seeds (worktree trx_baseline_vc; training code = exp/valcurve-1217 @ 7fb2a5f; scripts on exp/seeds-1221). FIXED before any result.
# Q1: episode IDs (1-shot s42, train 1000 + test 10000) flags off (main 1-shot: delayed_agg pooled ts2 tau) vs C flags (+recipe +cos_temp +P +val) identical,
#     post-init RNG equal -> else skip the C group. Q2: probes D1 / C (321 it = 20 optimizer steps + 50 test + val), > 11264 MiB -> skip that run.
# Runs: D1 main 1-shot +recipe +cos_temp s44 (val); C1-C3 same +P s42/43/44 (val); A1/A2 5-shot delayed_agg pooled ts2 tau 8.347884, no recipe, no +P, s43/s44.
# 1-shot runs: --val_every 1000 --val_tasks 2000. Then B: test logits of pooled s42 (1207c), A1, A2 and position_mean s42/43/44 (1213 4b, 1214 #3, 1215 R1).
# Rules: see 1221 prompt (written into 1221_紀錄.md). STOP: logs/stage_1221.STOP
cd "$(dirname "$0")/.."
source ~/miniconda3/etc/profile.d/conda.sh; conda activate trx; export OMP_NUM_THREADS=4
TB=~/Documents/work/trx_baseline; Q=logs/1221_driver.log; CSV=$TB/results_1221_seeds.csv; R=~/trx_data/baseline_1202/runs
N=~/Documents/work/hyrsm_1207_notes; SYNC=~/Documents/work/sync_records.sh; LIM=11264
say(){ echo "$(date '+%F %T') $*" | tee -a $Q; }
BASE="--dataset hmdb --split 3 --scratch local --method resnet50 --way 5 --query_per_class 5 --query_per_class_test 1 --tasks_per_batch 16 -lr 0.001 --trans_linear_out_dim 1152 --seq_len 8 --img_size 224 --grad_ckpt --log_head_range"
RC="--lr 3e-4 --momentum 0.9 --weight_decay 5e-4 --lr_sched cosine --warmup 500 --sched_total 10000"
VAL="--val_every 1000 --val_tasks 2000"
FD="--delayed_agg --temp_set 2 --dagg_distance cos_temp $RC $VAL"
FC="--delayed_agg --temp_set 2 --dagg_distance cos_temp $RC --norm_meanstd --query_aug $VAL"
FA="--delayed_agg --logit_temp 8.347884 --temp_set 2"
F0="--delayed_agg --logit_temp 8.347884 --temp_set 2"
gpu_idle(){ [ "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader | wc -l)" -eq 0 ]; }
gpu_wait(){ for i in $(seq 0 12); do gpu_idle && return 0; [ $i -eq 12 ] && break; say "GPU busy, re-check in 10 min"; sleep 600; done; return 1; }
say "driver 1221 start, commit $(git rev-parse --short HEAD) (training code $(git log -1 --format=%h 7fb2a5f))"
[ "$(git status --porcelain -uno | wc -l)" -ne 0 ] && { say "working tree dirty -> abort"; exit 3; }
[ -f $N/ram_flag.STOP ] && mv $N/ram_flag.STOP $N/ram_flag.STOP.used_$(date +%m%d%H%M%S)
setsid nohup $N/ram_flag.sh >/dev/null 2>&1 < /dev/null &
python verify_1202/v2_episodes_1215.py Q1_off reports/1221_Q1_off.json.gz $BASE $F0 --shot 1 --seed 42 > logs/1221_Q1_off.log 2>&1; say "Q1 off exit $?: $(grep '^V2' logs/1221_Q1_off.log)"
python verify_1202/v2_episodes_1215.py Q1_C reports/1221_Q1_C.json.gz $BASE $FC --shot 1 --seed 42 > logs/1221_Q1_C.log 2>&1; say "Q1 C exit $?: $(grep '^V2' logs/1221_Q1_C.log)"
python - <<'PY' | tee -a $Q
import gzip, json
a = json.load(gzip.open("reports/1221_Q1_off.json.gz", "rt")); b = json.load(gzip.open("reports/1221_Q1_C.json.gz", "rt"))
te = sum(x == y for x, y in zip(a["test10000"], b["test10000"])); tr = sum(x == y for x, y in zip(a["train_first1000"], b["train_first1000"]))
ok = te == 10000 == len(b["test10000"]) and tr == 1000 == len(b["train_first1000"]) and a["post_init_torch_rng"] == b["post_init_torch_rng"]
print(f"Q1 1-shot s42 flags off vs C flags (recipe + cos_temp + norm_meanstd + query_aug + val): identical test tasks {te}/10000, train tasks {tr}/1000, post-init torch RNG equal {a['post_init_torch_rng'] == b['post_init_torch_rng']} -> {'PASS' if ok else 'FAIL'}")
PY
QC=yes; grep -q "^Q1 .*-> PASS" $Q || { QC=no; say "Q1 not PASS -> C group skipped"; }
declare -A POK CKD
probe(){ local k=$1 sh=$2; shift 2; POK[$k]=no
  gpu_wait || { say "GPU busy > 2 h before probe $k -> stop"; exit 2; }
  python verify_1202/probe_run.py reports/1221_probe_$k.json -- $BASE "$@" --shot $sh --seed 42 -i 321 --test_iters 320 --num_test_tasks 50 --print_freq 1 -c $HOME/trx_data/baseline_1202/probes/1221_${k}_$(date +%H%M%S) > logs/1221_probe_$k.log 2>&1 &
  local P=$! pk=0 mn=999999
  while kill -0 $P 2>/dev/null; do v_=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits); [ "$v_" -gt "$pk" ] && pk=$v_; a_=$(free -m | awk '/Mem:/{print $7}'); [ "$a_" -lt "$mn" ] && mn=$a_; sleep 1; done
  wait $P; local rc=$?
  [ $rc -eq 0 ] && [ $pk -le $LIM ] && grep -q RESULT logs/1221_probe_$k.log && POK[$k]=yes
  say "PROBE $k (Q2) exit=$rc nvidia-smi peak ${pk} MiB = $(awk "BEGIN{printf \"%.3f\", $pk/1024}") GiB; host RAM avail min ${mn} MiB; val evals $(grep -c '^Val' logs/1221_probe_$k.log); pass: ${POK[$k]}"; }
probe d1 1 ${FD/--val_tasks 2000/--val_tasks 100}
[ $QC = yes ] && probe c 1 ${FC/--val_tasks 2000/--val_tasks 100}
POK[a]=yes   # A1/A2 = the 1207c setting (5-shot pooled ts2), peak 10,553-10,723 MiB in 1207b/c (logs/1207c_driver.log)
run_one(){ local k=$1 name=$2 sh=$3 seed=$4; shift 4; ACC=""
  [ -f logs/stage_1221.STOP ] && { say "STOP file -> stop before $name"; exit 0; }
  [ "${POK[$k]}" = yes ] || { say "SKIP $name (probe/gate $k)"; return; }
  gpu_wait || { say "GPU busy > 2 h before $name -> stop"; exit 2; }
  local ck=$R/${name}_$(date +%m%d_%H%M%S) out=logs/1221_${name}.log commit; commit=$(git rev-parse HEAD)
  { echo "commit: $commit"; echo "branch: $(git rev-parse --abbrev-ref HEAD)"; echo "args: $BASE $* --shot $sh --seed $seed -i 10020 --test_iters 10000 --num_test_tasks 10000 -c $ck";
    echo "host: $(hostname) $(nvidia-smi --query-gpu=name,driver_version --format=csv,noheader)"; } > $out
  CKD[$name]=$ck; say "START $name -> $ck (log $out)"
  python -u run.py $BASE "$@" --shot $sh --seed $seed -i 10020 --test_iters 10000 --num_test_tasks 10000 -c $ck >> $out 2>&1 &
  local P=$! pk=0 mn=999999 t0; t0=$(date +%s)
  while kill -0 $P 2>/dev/null; do
    v_=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits); [ "$v_" -gt "$pk" ] && pk=$v_
    a_=$(free -m | awk '/Mem:/{print $7}'); [ "$a_" -lt "$mn" ] && mn=$a_
    other=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader | grep -v -w "$P" | tr '\n' ' ')
    [ -n "${other// }" ] && say "WARNING foreign GPU process(es) during $name: $other"
    sleep 30
  done
  wait $P; local rc=$? dt=$(( $(date +%s) - t0 ))
  say "END $name exit=$rc wall=${dt}s ($(awk "BEGIN{printf \"%.2f\", $dt/3600}") h) nvidia-smi peak (30 s) ${pk} MiB; host RAM avail min ${mn} MiB"
  if [ $rc -ne 0 ]; then say "run $name failed -> skipped"; $SYNC >/dev/null 2>&1; return; fi
  python verify_1202/append_result_1221.py $out $CSV $name $sh $seed $ck $commit $dt $pk >> $Q 2>&1 || say "append failed for $name"
  ACC=$(python -c "import ast; print([ast.literal_eval(l)['hmdb']['accuracy'] for l in open('$out') if l.startswith(\"{'hmdb'\")][-1])")
  say "RESULT $name: test $ACC"
  $SYNC > logs/1221_sync_$name.txt 2>&1; }
run_one d1 trx_hmdb_dagg_costemp_R_val_1shot_s44_ts2 1 44 $FD
if [ $QC = yes ]; then
  run_one c trx_hmdb_dagg_costemp_R_P_val_1shot_s42_ts2 1 42 $FC
  run_one c trx_hmdb_dagg_costemp_R_P_val_1shot_s43_ts2 1 43 $FC
  run_one c trx_hmdb_dagg_costemp_R_P_val_1shot_s44_ts2 1 44 $FC
fi
run_one a trx_hmdb_dagg_tau8.347884_5shot_s43_ts2 5 43 $FA
run_one a trx_hmdb_dagg_tau8.347884_5shot_s44_ts2 5 44 $FA
# B: test logits for pooled vs position_mean (5-shot, same seed = same tasks)
bspec(){ local k=$1 lg=$2 d=$3
  if [ -z "$d" ] || [ ! -f "$d/checkpoint10000.pt" ]; then say "B $k: checkpoint not found (${d:-no run}) -> not measured"; return; fi
  gpu_wait || { say "GPU busy > 2 h before B $k -> stop"; exit 2; }
  python verify_1202/b_margin_1221.py $k $lg $d reports/1221_B_$k.npz > logs/1221_B_$k.log 2>&1; say "B $k exit $?: $(grep '^RESULT' logs/1221_B_$k.log) ($d)"; }
bspec pooled_s42 $TB/logs/1207c_trx_hmdb_dagg_tau8.347884_5shot_s42_ts2.log $R/trx_hmdb_dagg_tau8.347884_5shot_s42_ts2_1207_181013
bspec pooled_s43 logs/1221_trx_hmdb_dagg_tau8.347884_5shot_s43_ts2.log "${CKD[trx_hmdb_dagg_tau8.347884_5shot_s43_ts2]}"
bspec pooled_s44 logs/1221_trx_hmdb_dagg_tau8.347884_5shot_s44_ts2.log "${CKD[trx_hmdb_dagg_tau8.347884_5shot_s44_ts2]}"
bspec posmean_s42 $TB/logs/1213_trx_hmdb_dagg_tau8.347884_posmean_5shot_s42_ts2.log $R/trx_hmdb_dagg_tau8.347884_posmean_5shot_s42_ts2_1213_142305
bspec posmean_s43 $TB/logs/1214_trx_hmdb_dagg_tau8.347884_posmean_5shot_s43_ts2.log $R/trx_hmdb_dagg_tau8.347884_posmean_5shot_s43_ts2_1214_084111
bspec posmean_s44 ~/Documents/work/trx_baseline_pl/logs/1215_trx_hmdb_dagg_tau8.347884_posmean_5shot_s44_ts2.log $R/trx_hmdb_dagg_tau8.347884_posmean_5shot_s44_ts2_1215_071930
python verify_1202/b_analyze_1221.py reports | tee reports/1221_B_margins.txt | tee -a $Q > /dev/null
touch $N/ram_flag.STOP; $SYNC > logs/1221_sync_final.txt 2>&1
say "driver finished"
