#!/bin/bash
# 1216 recipe + cosine distance (worktree trx_baseline_rc, branch exp/recipe-1216 from 29d49a7). FIXED before any result.
# Recipe (old repo exp/1128-recipe-grid, run cos_lr3e-4_s42 resolved_config.yaml; run.py:241-251, 338-366): SGD lr 3e-4 momentum 0.9 wd 5e-4 (all params),
#   LambdaLR cosine per training task, warmup 500, total 10000 (-> --sched_total 10000; our runs train -i 10020 and test at 10000).
# cos_temp: old pool_hausdorff(distance=cosine) on post-LayerNorm tuples, logits x exp(log s), s init 10 learnable (models/recipe.py).
# 0) wait for the 1215 driver ("driver finished"); vanished without it -> stop. 1) W1 (GPU, model flags off == 29d49a7), W4 (episode IDs off vs C3 flags);
#    W2/W3 already PASS (reports/1216_W2.txt, 1216_W3.txt). Gate for C1-C3, C5: W1-W4 PASS (C4 regardless). 2) W5 probes C1-C3 (321 it = 20 optimizer
#    steps + 50 test tasks); > 11264 MiB -> skip. 3) C1 TRX ts23 +R; C2 delayed_agg pooled ts2 tau 8.347884 +R; C3 delayed_agg pooled ts2 +R cos_temp;
#    C4 old repo as-is (worktree ~/Documents/work/trx_old_c4 @ f896d40): train with val 5000 every 1000, then pure test (seed 20001, 10000 tasks) of the
#    iteration-10000 model and of the best-val checkpoint; C5 = C3 s43. sync_records.sh after every run.
# Rules (single seed, |diff| >= 1.0 detectable): C1-50.728; C2-54.114; (C2-C1) vs +3.386; C3-C2; C3 vs C4 (unpaired) |diff| <= 1.2 "matches" else
#   "unfound differences"; C5 vs 1-shot ts2 s43 56.434 and TRX s43 52.736 (report only). STOP: logs/stage_1216.STOP
cd "$(dirname "$0")/.."
source ~/miniconda3/etc/profile.d/conda.sh; conda activate trx
TB=~/Documents/work/trx_baseline; PL=~/Documents/work/trx_baseline_pl; OLD=~/Documents/work/trx_old_c4; STOP=logs/stage_1216.STOP; CSV=$TB/results_1216_recipe.csv; Q=logs/1216_driver.log
LIM=11264; R=~/trx_data/baseline_1202/runs; N=~/Documents/work/hyrsm_1207_notes; SYNC=~/Documents/work/sync_records.sh
say(){ echo "$(date '+%F %T') $*" | tee -a $Q; }
BASE="--dataset hmdb --split 3 --scratch local --method resnet50 --way 5 --query_per_class 5 --query_per_class_test 1 --tasks_per_batch 16 -lr 0.001 --trans_linear_out_dim 1152 --seq_len 8 --img_size 224 --grad_ckpt --log_head_range"
RC="--lr 3e-4 --momentum 0.9 --weight_decay 5e-4 --lr_sched cosine --warmup 500 --sched_total 10000"
F1="--temp_set 2 3 $RC"; F2="--delayed_agg --logit_temp 8.347884 --temp_set 2 $RC"; F3="--delayed_agg --temp_set 2 --dagg_distance cos_temp $RC"
gpu_wait(){ for i in $(seq 0 12); do used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits); apps=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader | wc -l)
  [ "$used" -lt 300 ] && [ "$apps" -eq 0 ] && return 0; [ $i -eq 12 ] && break; say "GPU busy ($used MiB, $apps apps), re-check in 10 min"; sleep 600; done; return 1; }
watch(){  # pid name -> PK MN (30 s polling)
  local P=$1; PK=0; MN=999999
  while kill -0 $P 2>/dev/null; do v=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits); [ "$v" -gt "$PK" ] && PK=$v; a=$(free -m | awk '/Mem:/{print $7}'); [ "$a" -lt "$MN" ] && MN=$a
    other=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader | grep -v -w "$P" | tr '\n' ' '); [ -n "${other// }" ] && say "WARNING foreign GPU process(es) during $2: $other"; sleep 30; done; }
say "driver 1216 start, commit $(git rev-parse --short HEAD); waiting for the 1215 driver"
while ! grep -qE "^[0-9: -]+ driver finished$" $PL/logs/1215_driver.log; do
  if ! pgrep -f "verify_1202/run_1215.sh" >/dev/null; then sleep 5; grep -qE "^[0-9: -]+ driver finished$" $PL/logs/1215_driver.log && break; say "1215 driver ended WITHOUT 'driver finished' -> stop (report)"; exit 9; fi
  sleep 120
done
say "1215 driver finished: $(grep -E '^[0-9: -]+ driver finished$' $PL/logs/1215_driver.log | tail -1 | cut -c1-19)"
[ "$(git status --porcelain -uno | wc -l)" -ne 0 ] && { say "working tree dirty -> abort"; exit 3; }
[ -f $N/ram_flag.STOP ] && mv $N/ram_flag.STOP $N/ram_flag.STOP.used_$(date +%m%d%H%M%S); setsid nohup $N/ram_flag.sh >/dev/null 2>&1 < /dev/null &
export OMP_NUM_THREADS=4
gpu_wait || { say "GPU busy > 2 h -> stop"; exit 2; }
for s in 1 5; do python verify_1202/w1_1216.py --shot $s > reports/1216_W1_${s}shot.txt 2>&1; say "W1 ${s}-shot exit $?: $(grep -E '^W1|^ALL PASS|^SOME' reports/1216_W1_${s}shot.txt | sed 's/  .*//' | tr '\n' ' ')"; done
for spec in "off" "C3 $F3"; do set -- $spec; k=$1; shift
  python verify_1202/v2_episodes_1215.py W4_$k reports/1216_W4_$k.json.gz $BASE --shot 1 --seed 42 $( [ $k = off ] && echo "--delayed_agg --temp_set 2" ) $@ > logs/1216_W4_$k.log 2>&1; say "W4 $k exit $?: $(grep '^V2' logs/1216_W4_$k.log)"; done
python - <<'PY' | tee -a $Q
import gzip, json
a = json.load(gzip.open("reports/1216_W4_off.json.gz", "rt")); b = json.load(gzip.open("reports/1216_W4_C3.json.gz", "rt"))
te = sum(x == y for x, y in zip(a["test10000"], b["test10000"])); tr = sum(x == y for x, y in zip(a["train_first1000"], b["train_first1000"]))
ok = te == 10000 == len(b["test10000"]) and tr == 1000 == len(b["train_first1000"]) and a["post_init_torch_rng"] == b["post_init_torch_rng"]
print(f"W4 1-shot flags off vs C3 flags (recipe + cos_temp): identical test tasks {te}/10000, train tasks {tr}/1000, post-init torch RNG equal {a['post_init_torch_rng'] == b['post_init_torch_rng']} -> {'PASS' if ok else 'FAIL'}")
PY
G=yes
for f in reports/1216_W1_1shot.txt reports/1216_W1_5shot.txt; do grep -q "^ALL PASS" $f || G=no; done
grep -q "^W2 PASS" reports/1216_W2.txt || G=no; grep -q "^W3 PASS" reports/1216_W3.txt || G=no; grep -q "^W4 .*-> PASS" $Q || G=no
say "gate for C1-C3, C5 (W1 W2 W3 W4): $G"
declare -A POK
probe(){ local k=$1; shift; POK[$k]=no
  gpu_wait || { say "GPU busy > 2 h before probe $k -> stop"; exit 2; }
  python verify_1202/probe_run.py reports/1216_probe_$k.json -- $BASE "$@" --shot 1 --seed 42 -i 321 --test_iters 320 --num_test_tasks 50 --print_freq 1 -c $HOME/trx_data/baseline_1202/probes/1216_${k}_$(date +%H%M%S) > logs/1216_probe_$k.log 2>&1 &
  local PP=$! pk=0 mn=999999; while kill -0 $PP 2>/dev/null; do v=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits); [ "$v" -gt "$pk" ] && pk=$v; a=$(free -m | awk '/Mem:/{print $7}'); [ "$a" -lt "$mn" ] && mn=$a; sleep 1; done
  wait $PP; local rc=$?; [ $rc -eq 0 ] && [ $pk -le $LIM ] && grep -q RESULT logs/1216_probe_$k.log && POK[$k]=yes
  say "PROBE $k exit=$rc nvidia-smi peak ${pk} MiB = $(awk "BEGIN{printf \"%.3f\", $pk/1024}") GiB; host RAM avail min ${mn} MiB; $(python -c "import json; d=json.load(open('reports/1216_probe_$k.json')); print(f\"train_task ms median {d['train_task_ms_median_excl_first']:.0f}\")" 2>&1 | tail -1); pass: ${POK[$k]}"; }
run_one(){ local k=$1 name=$2 seed=$3; shift 3; ACC=""
  [ -f "$STOP" ] && { say "STOP file -> stop before $name"; exit 0; }
  [ "${POK[$k]}" = yes ] || { say "SKIP $name (gate / probe $k not passed)"; return; }
  [ "$(git status --porcelain -uno | wc -l)" -ne 0 ] && { say "working tree dirty -> abort"; exit 3; }
  gpu_wait || { say "GPU busy > 2 h before $name -> stop"; exit 2; }
  local ck=$R/${name}_$(date +%m%d_%H%M%S) out=logs/1216_${name}.log commit=$(git rev-parse HEAD)
  { echo "commit: $commit"; echo "branch: $(git rev-parse --abbrev-ref HEAD)"; echo "args: $BASE $* --shot 1 --seed $seed -i 10020 --test_iters 10000 --num_test_tasks 10000 -c $ck";
    echo "data: $(readlink -f ~/trx_data/baseline_1202/video_datasets/data/hmdb51_256q5.zip) $(stat -c '%s %y' ~/trx_data/baseline_1202/video_datasets/data/hmdb51_256q5.zip)";
    echo "grad_ckpt: on (6 chunks, all checkpointed, BN frozen in recompute)"; echo "host: $(hostname) $(nvidia-smi --query-gpu=name,driver_version --format=csv,noheader)"; } > $out
  say "START $name -> $ck (log $out)"
  python -u run.py $BASE "$@" --shot 1 --seed $seed -i 10020 --test_iters 10000 --num_test_tasks 10000 -c $ck >> $out 2>&1 &
  local PP=$! t0=$(date +%s); watch $PP $name; wait $PP; local rc=$? dt=$(( $(date +%s) - t0 ))
  say "END $name exit=$rc wall=${dt}s ($(awk "BEGIN{printf \"%.2f\", $dt/3600}") h) nvidia-smi peak (30 s) ${PK} MiB; host RAM avail min (30 s) ${MN} MiB"
  [ $rc -ne 0 ] && { say "run $name failed -> skipped (reported)"; $SYNC >/dev/null 2>&1; return; }
  python verify_1202/append_result_1216.py $out $CSV $name 1 $seed $ck $commit $dt $PK >> $Q 2>&1 || say "append failed for $name"
  ACC=$(python -c "import ast; print([ast.literal_eval(l)['hmdb']['accuracy'] for l in open('$out') if l.startswith(\"{'hmdb'\")][-1])"); say "RESULT $name: acc=$ACC"
  $SYNC > logs/1216_sync_$name.txt 2>&1; }
c4(){  # old repo as-is
  [ -f "$STOP" ] && { say "STOP file -> stop before C4"; exit 0; }
  gpu_wait || { say "GPU busy > 2 h before C4 -> stop"; exit 2; }
  local Z=$HOME/Documents/work/trx/trx_data/video_datasets/data/hmdb51_256c_fps10.zip C=$HOME/trx_data/checkpoints/1216_C4
  local OC="--config configs/stage1_bidirectional.yaml --dataset hmdb --split 3 --scratch $HOME/Documents/work/trx/trx_data --data_path $Z --opt sgd --momentum 0.9 --weight_decay 5e-4 --lr_schedule cosine --warmup_iters 500"
  local EX="--distance cosine --logit_scale 10 --logit_scale_learnable true -lr 3e-4 --seed 42"
  local out=$PWD/logs/1216_C4_train.log t0=$(date +%s)
  say "START C4 (old repo $(git -C $OLD rev-parse --short HEAD), cwd $OLD) train: val 5000 every 1000, test 0 -> $C/train (log $out)"
  ( cd $OLD && python -u run.py $OC --training_iterations 10000 --test_iters 1000 2000 3000 4000 5000 6000 7000 8000 9000 10000 --eval_at_end --num_val_tasks 5000 --num_test_tasks 0 --save_freq 1000 $EX -c $C/train ) > $out 2>&1 &
  local PP=$!; watch $PP C4; wait $PP; local rc=$? dt=$(( $(date +%s) - t0 ))
  say "END C4 train exit=$rc wall=${dt}s ($(awk "BEGIN{printf \"%.2f\", $dt/3600}") h) nvidia-smi peak (30 s) ${PK} MiB; host RAM avail min ${MN} MiB"
  [ $rc -ne 0 ] && { say "C4 train failed -> skipped"; return; }
  local RD=$(ls -d $C/train/*/ | tail -1); RD=${RD%/}
  local BEST=$(python -c "
import glob, numpy as np, re
v = {int(re.search(r'eval_val_(\d+)', f).group(1)): np.load(f)['accuracy'].mean() * 100 for f in glob.glob('$RD/eval_val_*.npz')}
b = max(sorted(v), key=lambda k: (v[k], -k)); print(b); print(' '.join(f'{k}:{v[k]:.3f}' for k in sorted(v)), file=open('$PWD/reports/1216_C4_val.txt', 'w'))")
  say "C4 val per checkpoint: $(cat reports/1216_C4_val.txt); best val checkpoint $BEST"
  mkdir -p $C/wrap && python -c "
import torch; torch.save({'model_state_dict': torch.load('$RD/fully_trained.pt', map_location='cpu', weights_only=False)}, '$C/wrap/checkpoint10000.pt')"
  for it in 10000 $([ "$BEST" != 10000 ] && echo $BEST); do
    local ckp=$([ $it = 10000 ] && echo $C/wrap/checkpoint10000.pt || echo $RD/checkpoint$it.pt) o=$PWD/logs/1216_C4_test_$it.log t1=$(date +%s)
    ( cd $OLD && python -u run.py $OC --training_iterations 10000 --num_val_tasks 0 --num_test_tasks 10000 $EX -m $ckp -c $C/test_$it ) > $o 2>&1
    local r2=$?; local f=$(ls -t $C/test_$it/*/eval_test_$it.npz 2>/dev/null | head -1)
    say "C4 pure test iteration $it exit=$r2 wall=$(( $(date +%s) - t1 ))s: $(python -c "
import numpy as np; a = np.load('$f')['accuracy']; print(f'acc={a.mean()*100!r} ci={196*a.std()/np.sqrt(len(a))!r} n={len(a)}')" 2>&1)"
  done
  $SYNC > logs/1216_sync_C4.txt 2>&1; }
[ $G = yes ] && { probe c1 $F1; probe c2 $F2; probe c3 $F3; }
c4smoke(){ local Z=$HOME/Documents/work/trx/trx_data/video_datasets/data/hmdb51_256c_fps10.zip C=$HOME/trx_data/checkpoints/1216_C4_smoke_$(date +%H%M%S)
  local OC="--config configs/stage1_bidirectional.yaml --dataset hmdb --split 3 --scratch $HOME/Documents/work/trx/trx_data --data_path $Z --opt sgd --momentum 0.9 --weight_decay 5e-4 --lr_schedule cosine --warmup_iters 500"
  local EX="--distance cosine --logit_scale 10 --logit_scale_learnable true -lr 3e-4 --seed 42"
  ( cd $OLD && python -u run.py $OC --training_iterations 60 --test_iters 30 60 --eval_at_end --num_val_tasks 20 --num_test_tasks 0 --save_freq 30 $EX -c $C/train ) > logs/1216_C4_smoke_train.log 2>&1; local r1=$?
  local RD=$(ls -d $C/train/*/ 2>/dev/null | tail -1); RD=${RD%/}
  ( cd $OLD && python -u run.py $OC --training_iterations 60 --num_val_tasks 0 --num_test_tasks 20 $EX -m $RD/checkpoint30.pt -c $C/test ) > logs/1216_C4_smoke_test.log 2>&1; local r2=$?
  say "C4 smoke (old repo, 60 it, val 20; pure test of checkpoint30, 20 tasks): train exit $r1 (val npz: $(ls $RD/eval_val_*.npz 2>/dev/null | wc -l), fully_trained.pt $( [ -f $RD/fully_trained.pt ] && echo yes || echo no)); test exit $r2 (test npz: $(ls $C/test/*/eval_test_30.npz 2>/dev/null | wc -l))"; }
gpu_wait && c4smoke
run_one c1 trx_hmdb_R_1shot_s42_ts23 42 $F1; AC1=$ACC
run_one c2 trx_hmdb_dagg_tau8.347884_R_1shot_s42_ts2 42 $F2; AC2=$ACC
run_one c3 trx_hmdb_dagg_costemp_R_1shot_s42_ts2 42 $F3; AC3=$ACC
c4
run_one c3 trx_hmdb_dagg_costemp_R_1shot_s43_ts2 43 $F3; AC5=$ACC
AC4=$(grep "C4 pure test iteration 10000" $Q | grep -o "acc=[0-9.]*" | cut -d= -f2)
python - "$AC1" "$AC2" "$AC3" "$AC4" "$AC5" <<'PY' | tee -a $Q
import sys
c1, c2, c3, c4, c5 = [float(x) if x else None for x in sys.argv[1:6]]
def d(n, v):
    if v is None: print(f"RULE {n}: missing run(s)"); return
    print(f"RULE {n}: {v:+.4f} detectable(|d|>=1.0) {abs(v) >= 1.0}")
d("recipe on baseline C1 - 50.728", c1 - 50.728 if c1 else None)
d("recipe on ours C2 - 54.114", c2 - 54.114 if c2 else None)
if c1 and c2: print(f"RULE method gap kept: C2 - C1 = {c2 - c1:+.4f} vs +3.386 (no recipe); difference {(c2 - c1) - 3.386:+.4f} detectable {abs((c2 - c1) - 3.386) >= 1.0}")
d("cosine distance C3 - C2", c3 - c2 if (c3 and c2) else None)
if c3 and c4: print(f"RULE accounts match: C3 - C4 = {c3 - c4:+.4f} (unpaired) -> " + ("MATCH (|d| <= 1.2)" if abs(c3 - c4) <= 1.2 else "UNFOUND DIFFERENCES (|d| > 1.2): see 1216_紀錄.md step-0 list (not moved: backbone RN18 vs RN50, data zip / short videos, episode RNG / val, ...)"))
if c5: print(f"C5 (C3 s43) = {c5:.4f}: vs 1-shot ts2 s43 56.434 {c5 - 56.434:+.4f}; vs TRX s43 52.736 {c5 - 52.736:+.4f}" + (f"; C3 s42 {c3:.4f}" if c3 else ""))
PY
touch $N/ram_flag.STOP
$SYNC > logs/1216_sync_final.txt 2>&1
say "driver finished"
