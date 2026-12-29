#!/bin/bash
# 1230b driver (worktree trx_baseline_pk, exp/pick-1230b; HyRSM worktree hyrsm_1230b, exp/hyrsm-1230b). Priority over 1230.
# Waits for PID $1 (1227 driver) and logs/1230b_start.GO (created after the 1227 wrap-up). Order: 1 (attention entropy) -> 2 (inference variants)
# -> probes -> 3b (HyRSM step 0 + pick) -> 3 (HyRSM step 2 + pick) -> 4 (ours 5-shot + pick) -> 5 (TRX hard attention x3) -> 6 (seeds, conditional)
# -> 7 (support-crop stress test) -> releases the waiting 1230 driver (trx_baseline_al/logs/1230_start.GO).
# Rules: one GPU job at a time; GPU busy -> re-check every 10 min, stop after 2 h; host RAM every 30 s, min < 2048 MiB -> pause after the job
# (logs/1230b_RAM.PAUSE); STOP file logs/stage_1230b.STOP; probe > 11264 MiB -> skip; abnormal job -> skipped, the rest runs.
cd "$(dirname "$0")/.."
source ~/miniconda3/etc/profile.d/conda.sh; conda activate trx; export OMP_NUM_THREADS=4
WAITPID=${1:-0}
TB=~/Documents/work/trx_baseline; Q=logs/1230b_driver.log; CSV=$TB/results_1230b.csv; REC=$TB/1230b_紀錄.md
N=~/Documents/work/hyrsm_1207_notes; SYNC=~/Documents/work/sync_records.sh; LIM=11264; R=~/trx_data/baseline_1202/runs
HY=~/Documents/work/hyrsm_1230b; HPY=~/Documents/work/hyrsm_1207_venv/bin/python; HC=configs/projects/hyrsm/hmdb51; HO=/home/ccwu/trx_data/hyrsm_1230b
VC=~/Documents/work/trx_baseline_vc; PL=~/Documents/work/trx_baseline_pl
say(){ echo "$(date '+%F %T') $*" | tee -a $Q; }
prog(){ echo "- $(date '+%m-%d %H:%M') $*" >> $REC; $SYNC > /dev/null 2>&1; }
gpu_idle(){ [ "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader | wc -l)" -eq 0 ]; }
pre(){ local w=0
  until gpu_idle; do
    [ $w -ge 7200 ] && { say "GPU busy for 2 h -> driver stops"; prog "**GPU 連續 2 h 被占用 → driver 停止**"; exit 3; }
    [ $w -eq 0 ] && say "GPU busy: $(nvidia-smi --query-compute-apps=pid,process_name --format=csv,noheader | tr '\n' ' ') -> re-check every 10 min (max 2 h)"
    sleep 600; w=$(( w + 600 )); done
  [ -f logs/stage_1230b.STOP ] && { say "STOP file -> stop"; prog "STOP 檔 -> driver 停止"; exit 0; }; }
watch(){ local P=$1 dt_=${2:-30}; PK=0; MN=999999
  while kill -0 $P 2>/dev/null; do v_=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits); [ "$v_" -gt "$PK" ] && PK=$v_
    a_=$(free -m | awk '/Mem:/{print $7}'); [ "$a_" -lt "$MN" ] && MN=$a_; sleep $dt_; done; }
ram_post(){ if [ "$MN" -lt 2048 ]; then
    say "RAM PAUSE after $1: host RAM available min ${MN} MiB < 2048 -> paused (rename logs/1230b_RAM.PAUSE to resume)"
    prog "**RAM 暫停**：$1 執行中 host RAM available 最低 ${MN} MiB < 2048 → 此 job 後暫停（logs/1230b_RAM.PAUSE）"
    touch logs/1230b_RAM.PAUSE; while [ -f logs/1230b_RAM.PAUSE ]; do sleep 60; done; say "resumed after RAM pause"; prog "RAM 暫停解除，繼續"; fi; }
csvrow(){ python - "$CSV" "$@" <<'PY'
import csv, os, sys
p = sys.argv[1]; H = ["run", "step", "shot", "seed", "kind", "accuracy", "ci95", "n_test_tasks", "exit", "wall_s", "nvidia_smi_peak_mib_30s", "host_ram_avail_min_mib", "source"]
new = not os.path.exists(p); w = csv.writer(open(p, "a", newline=""))
if new: w.writerow(H)
w.writerow(sys.argv[2:])
PY
}
argsof(){ python - "$1" <<'PY'
import shlex, sys
a = shlex.split(open(sys.argv[1]).read().splitlines()[2][len("args: "):]); out = []; i = 0
while i < len(a):
    if a[i] in ("-c", "-i", "--test_iters", "--num_test_tasks", "--seed"): i += 2; continue
    out.append(a[i]); i += 1
print(" ".join(shlex.quote(x) for x in out))
PY
}
# ---- TRX training: trx NAME STEP SHOT SEED SRC_LOG EXTRA_FLAGS...
trx(){ local name=$1 step=$2 sh=$3 seed=$4 src=$5; shift 5
  pre; local base; base=$(argsof $src); local ck=$R/${name}_$(date +%m%d_%H%M%S) out=logs/1230b_${name}.log commit; commit=$(git rev-parse HEAD)
  { echo "commit: $commit"; echo "branch: $(git rev-parse --abbrev-ref HEAD)"; echo "args: $base $* --seed $seed -i 10020 --test_iters 10000 --num_test_tasks 10000 -c $ck";
    echo "host: $(hostname) $(nvidia-smi --query-gpu=name,driver_version --format=csv,noheader)"; echo "source setting: $src"; } > $out
  say "START $step $name -> $ck (log $out)"
  eval python -u run.py $base "$@" --seed $seed -i 10020 --test_iters 10000 --num_test_tasks 10000 -c $ck >> $out 2>&1 &
  local P=$! t0; t0=$(date +%s); watch $P; wait $P; local rc=$? dt=$(( $(date +%s) - t0 ))
  local acc; acc=$(python -c "import ast; r=[ast.literal_eval(l)['hmdb'] for l in open('$out') if l.startswith(\"{'hmdb'\")]; print(f\"{r[-1]['accuracy']:.3f} ± {r[-1]['confidence']:.3f}\" if r else 'no result')")
  say "END $step $name exit=$rc wall=${dt}s ($(awk "BEGIN{printf \"%.2f\", $dt/3600}") h) peak ${PK} MiB; RAM min ${MN} MiB; test $acc"
  local a=($acc); csvrow "$name" "$step" $sh $seed "test@10000" "${a[0]}" "${a[2]}" 10000 $rc $dt $PK $MN "$PWD/$out ($commit)"
  prog "$step $name：exit $rc，test $acc，wall ${dt} s，峰值 ${PK} MiB，RAM 最低 ${MN} MiB（log \`trx_baseline_pk/$out\`）"
  [ $rc -ne 0 ] && prog "$step $name：異常結束 → 跳過"; CKD[$name]=$ck; ram_post $name; return 0; }
declare -A CKD
# ---- HyRSM: hy NAME KIND STEP SEED
hy_acc_train(){ grep -h "eval_record_1208" $HO/$1/training_log.log 2>/dev/null | tail -1 | python -c "import sys, json; l=sys.stdin.read(); d=json.loads(l[l.find('{'):]) if l else None; print(f\"official {d['accuracy']:.3f} ± {d['ci95']:.3f}\" if d else 'no eval record')"; }
hy_acc_aligned(){ python - "$HO/$1/val.log" <<'PY'
import json, sys
try: L = [l for l in open(sys.argv[1]) if '"_type": "val_epoch"' in l]
except Exception: L = []
print(f"aligned {100 - json.loads(L[-1][L[-1].find('{'):])['top1_err']:.3f}" if L else "no result")
PY
}
hy(){ local name=$1 kind=$2 step=$3 seed=$4; pre; say "START $step $name"
  ( cd $HY && PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True $HPY runs/run.py --cfg $HC/HyRSM_1230b_$name.yaml ) > $N/hyrsm_1230b_$name.out 2>&1 &
  local P=$! t0; t0=$(date +%s); watch $P; wait $P; local rc=$? dt=$(( $(date +%s) - t0 ))
  local res; if [ $kind = train ]; then res=$(hy_acc_train $name); else res=$(hy_acc_aligned $name); fi
  say "END $step $name exit=$rc wall=${dt}s ($(awk "BEGIN{printf \"%.2f\", $dt/3600}") h) peak ${PK} MiB; RAM min ${MN} MiB; $res"
  local a=($res); csvrow "HyRSM_$name" "$step" 5 $seed "${a[0]}" "${a[1]}" "${a[3]}" 10000 $rc $dt $PK $MN "$HO/$name ($N/hyrsm_1230b_$name.out; HyRSM $(git -C $HY rev-parse --short HEAD))"
  prog "$step $name：exit $rc，$res，wall ${dt} s，峰值 ${PK} MiB，RAM 最低 ${MN} MiB"; ram_post $name; return $rc; }
hyi(){ local name=$1 step=$2 seed=$3 ok=${4:-yes}
  [ "$ok" = yes ] || { say "SKIP $step $name ($ok)"; prog "$step $name：跳過（$ok）"; return 0; }
  hy $name train "$step" $seed || { prog "$step $name：訓練異常結束 → 跳過"; return 0; }
  [ -f $HO/$name/last.pyth ] && hy ${name}_aligned aligned "$step" $seed; $SYNC > /dev/null 2>&1; return 0; }
alnum(){ python - "$HO/$1/val.log" <<'PY'
import json, sys
try: L = [l for l in open(sys.argv[1]) if '"_type": "val_epoch"' in l]; print(f"{100 - json.loads(L[-1][L[-1].find('{'):])['top1_err']:.3f}")
except Exception: print("")
PY
}
testnum(){ python -c "import ast; r=[ast.literal_eval(l)['hmdb'] for l in open('$1') if l.startswith(\"{'hmdb'\")]; print(r[-1]['accuracy'] if r else '')" 2>/dev/null; }
gt0(){ [ -n "$1" ] && python -c "import sys; sys.exit(0 if $1 - $2 > 0 else 1)"; }
# ---- eval job: ev LABEL STEP LOG CKDIR ARGS...
ev(){ local lab=$1 step=$2 lg=$3 ck=$4; shift 4
  if [ ! -f $ck/checkpoint10000.pt ] || [ ! -f $lg ]; then say "$step $lab: model or log missing -> 未量測"; prog "$step $lab：模型檔或 log 不在 → 未量測"; return; fi
  pre; say "START $step $lab"
  python -u verify_1230b/eval_1230b.py $lab $lg $ck reports/1230b_${lab}.npz "$@" > logs/1230b_${lab}.log 2>&1 &
  local P=$! t0; t0=$(date +%s); watch $P; wait $P; local rc=$? dt=$(( $(date +%s) - t0 )); local r; r=$(grep '^RESULT' logs/1230b_${lab}.log)
  say "END $step $lab exit=$rc wall=${dt}s peak ${PK} MiB RAM min ${MN} MiB: $r"; csvrow "$lab" "$step" 5 "" "eval" "" "" "" $rc $dt $PK $MN "$r (logs/1230b_${lab}.log)"
  prog "$step $lab：exit $rc，${r:-無 RESULT}（wall ${dt} s）"; ram_post $lab; }
# =================================================================================================================================
say "driver 1230b start (TRX $(git rev-parse --short HEAD), HyRSM $(git -C $HY rev-parse --short HEAD)); waiting for PID $WAITPID and logs/1230b_start.GO"
while [ "$WAITPID" -gt 0 ] && kill -0 $WAITPID 2>/dev/null; do sleep 60; done
until [ -f logs/1230b_start.GO ]; do sleep 60; done
say "start"; prog "1227 結束與收尾完成 → 1230b driver 開始（1230 driver 繼續等待）"
pre
[ -f $N/ram_flag.STOP ] && mv $N/ram_flag.STOP $N/ram_flag.STOP.used_$(date +%m%d%H%M%S)
setsid nohup $N/ram_flag.sh >/dev/null 2>&1 < /dev/null &
trap 'touch $N/ram_flag.STOP' EXIT
P4L=$PL/logs/1215_trx_hmdb_dagg_tau8.347884_posmean_P_5shot_s42_ts2.log; P4C=$R/trx_hmdb_dagg_tau8.347884_posmean_P_5shot_s42_ts2_1215_145112
P43L=$VC/logs/1222_trx_hmdb_dagg_tau8.347884_posmean_P_5shot_s43_ts2.log; P43C=$R/trx_hmdb_dagg_tau8.347884_posmean_P_5shot_s43_ts2_1222_153033
P44L=$VC/logs/1222_trx_hmdb_dagg_tau8.347884_posmean_P_5shot_s44_ts2.log; P44C=$R/trx_hmdb_dagg_tau8.347884_posmean_P_5shot_s44_ts2_1222_191537
P3L=$PL/logs/1215_trx_hmdb_P_5shot_s42_ts23.log; P3C=$R/trx_hmdb_P_5shot_s42_ts23_1215_105948
declare -A AL AC
AL[42]=$VC/logs/1227_trx_hmdb_R_P_val_lr1e-4_1shot_s42_ts23.log; AC[42]=$R/trx_hmdb_R_P_val_lr1e-4_1shot_s42_ts23_1227_044800
AL[43]=$VC/logs/1227_trx_hmdb_R_P_val_lr1e-4_1shot_s43_ts23.log; AC[43]=$R/trx_hmdb_R_P_val_lr1e-4_1shot_s43_ts23_1228_211854
AL[44]=$VC/logs/1227_trx_hmdb_R_P_val_lr1e-4_1shot_s44_ts23.log; AC[44]=$R/trx_hmdb_R_P_val_lr1e-4_1shot_s44_ts23_1229_000955
# ---- step 1
for k in A1_s42:42 A2_s43:43 A3_s44:44 TRXP5_s42:P3; do lab=${k%%:*}; v=${k##*:}
  if [ $v = P3 ]; then lg=$P3L; ck=$P3C; else lg=${AL[$v]}; ck=${AC[$v]}; fi
  [ -f $ck/checkpoint10000.pt ] || { say "step1 $lab: checkpoint missing -> 未量測"; prog "第 1 步 $lab：模型檔不在 → 未量測"; continue; }
  pre; python -u verify_1230b/attn_entropy_1230b.py $lab $lg $ck reports/1230b_attn_$lab.json > logs/1230b_attn_$lab.log 2>&1 &
  P=$!; t0=$(date +%s); watch $P; wait $P; rc=$?; r=$(grep '^RESULT' logs/1230b_attn_$lab.log)
  say "END step1 $lab exit=$rc wall=$(( $(date +%s) - t0 ))s: $r"; prog "第 1 步 $lab：exit $rc，$r（reports/1230b_attn_$lab.json）"; ram_post attn_$lab
done
SKIP5=$(python - <<'PY'
import json, numpy as np
m = []
for l in ("A1_s42", "A2_s43", "A3_s44"):
    try: d = json.load(open(f"reports/1230b_attn_{l}.json"))["heads"]; m.append((d["pairs"]["within_video_all"]["median"], d["triples"]["within_video_all"]["median"]))
    except Exception: pass
print("yes" if m and all(p <= 2 and t <= 2 for p, t in m) else ("no" if m else "unknown"))
PY
)
say "step1 rule: 1-shot pairs and triples medians all <= 2 -> skip step 5: $SKIP5"; prog "第 1 步判讀：1-shot pairs 與 triples 中位數都 ≤ 2 → 跳過第 5 步：$SKIP5"
# ---- step 2
ev step2_s42 "第 2 步" $P4L $P4C --variants
ev step2_s43 "第 2 步" $P43L $P43C --variants
ev step2_s44 "第 2 步" $P44L $P44C --variants
# ---- probes
declare -A PR
for k in s0pick s2pick; do pre
  ( cd $HY && $HPY verify_1208/probe_with_snapshot.py $HC/HyRSM_1230b_probe_5shot_$k.yaml $N/hyrsm_1230b_oom_probe_$k.pickle ) > $N/hyrsm_1230b_probe_$k.out 2>&1 &
  P=$!; watch $P 1; wait $P; rc=$?; PR[$k]="probe failed (exit $rc, peak $PK MiB)"; [ $rc -eq 0 ] && [ $PK -le $LIM ] && grep -q "PROBE_DONE ok" $N/hyrsm_1230b_probe_$k.out && PR[$k]=yes
  say "PROBE HyRSM $k exit $rc peak $PK MiB ($(awk "BEGIN{printf \"%.3f\", $PK/1024}") GiB): ${PR[$k]}"; prog "probe HyRSM $k：峰值 $PK MiB（$(awk "BEGIN{printf \"%.3f\", $PK/1024}") GiB）：${PR[$k]}"; ram_post probe_$k; done
probe_trx(){ local k=$1 src=$2; shift 2; pre
  python verify_1202/probe_run.py reports/1230b_probe_$k.json -- $(argsof $src | sed 's/--val_every 1000 --val_tasks 2000/--val_every 160 --val_tasks 100/') "$@" --seed 42 -i 321 --test_iters 320 --num_test_tasks 50 --print_freq 1 -c $HOME/trx_data/baseline_1202/probes/1230b_${k}_$(date +%H%M%S) > logs/1230b_probe_$k.log 2>&1 &
  P=$!; watch $P 1; wait $P; rc=$?; PR[$k]="probe failed (exit $rc, peak $PK MiB)"; [ $rc -eq 0 ] && [ $PK -le $LIM ] && PR[$k]=yes
  say "PROBE TRX $k exit $rc peak $PK MiB ($(awk "BEGIN{printf \"%.3f\", $PK/1024}") GiB): ${PR[$k]}"; prog "probe TRX $k：峰值 $PK MiB（$(awk "BEGIN{printf \"%.3f\", $PK/1024}") GiB）：${PR[$k]}"; ram_post probe_$k; }
probe_trx pick5 $P4L --dagg_pick
[ "$SKIP5" = yes ] || probe_trx hard1 ${AL[42]} --trx_hard_attn
# ---- step 3b, 3
hyi 5shot_s0pick_s42 "第 3b 步" 42 "${PR[s0pick]}"
hyi 5shot_s2pick_s42 "第 3 步" 42 "${PR[s2pick]}"
# ---- step 4
if [ "${PR[pick5]}" = yes ]; then trx trx_hmdb_dagg_tau8.347884_posmean_pick_P_5shot_s42_ts2 "第 4 步" 5 42 $P4L --dagg_pick; else prog "第 4 步：跳過（${PR[pick5]}）"; fi
say "STEP 4 END"; prog "**第 4 步結束**"
# ---- step 5
if [ "$SKIP5" = yes ]; then say "step 5 skipped (step 1 rule)"; prog "第 5 步：依第 1 步判讀跳過";
elif [ "${PR[hard1]}" = yes ]; then for s in 42 43 44; do trx trx_hmdb_R_P_val_lr1e-4_hardattn_1shot_s${s}_ts23 "第 5 步" 1 $s ${AL[$s]} --trx_hard_attn; done
else prog "第 5 步：跳過（${PR[hard1]}）"; fi
say "STEP 5 END"; prog "**第 5 步結束**"
# ---- step 6 (conditional on the s42 differences: 3b vs 74.810, 3 vs 75.594, 4 vs 75.224)
D3B=$(alnum 5shot_s0pick_s42_aligned); D3=$(alnum 5shot_s2pick_s42_aligned); D4=$(testnum logs/1230b_trx_hmdb_dagg_tau8.347884_posmean_pick_P_5shot_s42_ts2.log)
say "step 6 inputs: 3b aligned ${D3B:-none} (vs 74.810), 3 aligned ${D3:-none} (vs 75.594), 4 test ${D4:-none} (vs 75.224)"
prog "第 6 步條件：3b 對齊 ${D3B:-無}（對照 74.810）、第 3 步對齊 ${D3:-無}（對照 75.594）、第 4 步 test ${D4:-無}（對照 75.224）；差 > 0 才補 seed"
if gt0 "$D3B" 74.810; then for s in 43 44; do hyi 5shot_s0pick_s$s "第 6 步（3b）" $s "${PR[s0pick]}"; done; else prog "第 6 步：3b 不補（差 ≤ 0 或無結果）"; fi
if gt0 "$D3" 75.594; then for s in 43 44; do hyi 5shot_s2pick_s$s "第 6 步（3）" $s "${PR[s2pick]}"; done; else prog "第 6 步：第 3 步不補（差 ≤ 0 或無結果）"; fi
if gt0 "$D4" 75.224; then trx trx_hmdb_dagg_tau8.347884_posmean_pick_P_5shot_s43_ts2 "第 6 步（4）" 5 43 $P43L --dagg_pick; trx trx_hmdb_dagg_tau8.347884_posmean_pick_P_5shot_s44_ts2 "第 6 步（4）" 5 44 $P44L --dagg_pick
else prog "第 6 步：第 4 步不補（差 ≤ 0 或無結果）"; fi
say "STEP 6 END"
# ---- step 7
PKL=logs/1230b_trx_hmdb_dagg_tau8.347884_posmean_pick_P_5shot_s42_ts2.log; PKC=${CKD[trx_hmdb_dagg_tau8.347884_posmean_pick_P_5shot_s42_ts2]}
for r in 1.0 0.75 0.5; do
  ev step7_posmean_r$r "第 7 步" $P4L $P4C --crop $r --ntasks 5000
  if [ -n "$PKC" ]; then ev step7_pick_r$r "第 7 步" $PKL $PKC --crop $r --ntasks 5000; else prog "第 7 步 pick r$r：第 4 步模型不在 → 未量測"; fi
  ev step7_trxp_r$r "第 7 步" $P3L $P3C --crop $r --ntasks 5000
done
say "STEP 7 END"; touch $N/ram_flag.STOP; $SYNC > /dev/null 2>&1; prog "**1230b 全部結束；driver 結束 → 接回 1230**"
touch ~/Documents/work/trx_baseline_al/logs/1230_start.GO; say "1230 released (trx_baseline_al/logs/1230_start.GO)"; say "driver finished"
