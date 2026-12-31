#!/bin/bash
# 0101 driver (worktree trx_baseline_wv, exp/videomean-0101 = exp/trxcos-1231 + --dagg_video_mean). Waits for PID $1 (the 1231c MAIN driver; it stops via
# STOP after 1231 step 3.5 s44). Step 1: frame-order shuffle at inference (ours / TRX+cos / TRX, s42-44). Step 2: whole-video mean trained from scratch
# (our 1-shot lr 1e-4 settings + --dagg_video_mean, s42-44). GPU idle afterwards (1230 and 1231 step 4 are NOT started).
# Before EVERY job: previous driver gone, no GPU compute process, RAM available >= 2048 MiB (else wait, stop after 2 h). RAM pause logs/0101_RAM.PAUSE.
cd "$(dirname "$0")/.."
source ~/miniconda3/etc/profile.d/conda.sh; conda activate trx; export OMP_NUM_THREADS=4
WAITPID=${1:-0}
TB=~/Documents/work/trx_baseline; Q=logs/0101_driver.log; CSV=$TB/results_0101.csv; REC=$TB/0101_紀錄.md
N=~/Documents/work/hyrsm_1207_notes; SYNC=~/Documents/work/sync_records.sh; LIM=11264; R=~/trx_data/baseline_1202/runs
HPY=~/Documents/work/hyrsm_1207_venv/bin/python; HC=configs/projects/hyrsm/hmdb51; HO=/home/ccwu/trx_data/hyrsm_1231
VC=~/Documents/work/trx_baseline_vc; PL=~/Documents/work/trx_baseline_pl
say(){ echo "$(date '+%F %T') $*" | tee -a $Q; }
prog(){ echo "- $(date '+%m-%d %H:%M') $*" >> $REC; $SYNC > /dev/null 2>&1; }
gpu_idle(){ [ "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader | wc -l)" -eq 0 ]; }
pre(){ local w=0   # 1231 放行: before EVERY job wait until (1) the previous (1231c) driver ($WAITPID) is gone, (2) no compute process on the GPU,
  # (3) host RAM available >= 2048 MiB; re-check every 10 min, stop after 2 h; never start a job while any condition fails.
  while true; do
    local why=""
    [ "$WAITPID" -gt 0 ] && kill -0 $WAITPID 2>/dev/null && why="previous (1231c) driver $WAITPID still running"
    gpu_idle || why="${why:+$why; }GPU busy: $(nvidia-smi --query-compute-apps=pid,process_name --format=csv,noheader | tr '\n' ' ')"
    local a_; a_=$(free -m | awk '/Mem:/{print $7}'); [ "$a_" -lt 2048 ] && why="${why:+$why; }host RAM available $a_ MiB < 2048"
    [ -z "$why" ] && break
    [ $w -ge 7200 ] && { say "pre-job conditions not met for 2 h ($why) -> driver stops"; prog "**開始 job 前的條件 2 h 內都不符合（$why）→ driver 停止**"; exit 3; }
    [ $w -eq 0 ] && say "waiting before the next job: $why (re-check every 10 min, max 2 h)"
    sleep 600; w=$(( w + 600 )); done
  [ -f logs/stage_0101.STOP ] && { say "STOP file -> stop"; prog "STOP 檔 -> driver 停止"; exit 0; }; }
watch(){ local P=$1 dt_=${2:-30}; PK=0; MN=999999
  while kill -0 $P 2>/dev/null; do v_=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits); [ "$v_" -gt "$PK" ] && PK=$v_
    a_=$(free -m | awk '/Mem:/{print $7}'); [ "$a_" -lt "$MN" ] && MN=$a_; sleep $dt_; done; }
ram_post(){ if [ "$MN" -lt 2048 ]; then
    say "RAM PAUSE after $1: host RAM available min ${MN} MiB < 2048 -> paused (rename logs/0101_RAM.PAUSE to resume)"
    prog "**RAM 暫停**：$1 執行中 host RAM available 最低 ${MN} MiB < 2048 → 此 job 後暫停（logs/0101_RAM.PAUSE）"
    touch logs/0101_RAM.PAUSE; while [ -f logs/0101_RAM.PAUSE ]; do sleep 60; done; say "resumed after RAM pause"; prog "RAM 暫停解除，繼續"; fi; }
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
  pre; local base; base=$(argsof $src); local ck=$R/${name}_$(date +%m%d_%H%M%S) out=logs/0101_${name}.log commit; commit=$(git rev-parse HEAD)
  { echo "commit: $commit"; echo "branch: $(git rev-parse --abbrev-ref HEAD)"; echo "args: $base $* --seed $seed -i 10020 --test_iters 10000 --num_test_tasks 10000 -c $ck";
    echo "host: $(hostname) $(nvidia-smi --query-gpu=name,driver_version --format=csv,noheader)"; echo "source setting: $src"; } > $out
  say "START $step $name -> $ck (log $out)"
  eval python -u run.py $base "$@" --seed $seed -i 10020 --test_iters 10000 --num_test_tasks 10000 -c $ck >> $out 2>&1 &
  local P=$! t0; t0=$(date +%s); watch $P; wait $P; local rc=$? dt=$(( $(date +%s) - t0 ))
  local acc; acc=$(python -c "import ast; r=[ast.literal_eval(l)['hmdb'] for l in open('$out') if l.startswith(\"{'hmdb'\")]; print(f\"{r[-1]['accuracy']:.3f} ± {r[-1]['confidence']:.3f}\" if r else 'no result')")
  say "END $step $name exit=$rc wall=${dt}s ($(awk "BEGIN{printf \"%.2f\", $dt/3600}") h) peak ${PK} MiB; RAM min ${MN} MiB; test $acc"
  local a=($acc); csvrow "$name" "$step" $sh $seed "test@10000" "${a[0]}" "${a[2]}" 10000 $rc $dt $PK $MN "$PWD/$out ($commit)"
  prog "$step $name：exit $rc，test $acc，wall ${dt} s，峰值 ${PK} MiB，RAM 最低 ${MN} MiB（log \`trx_baseline_wv/$out\`）"
  [ $rc -ne 0 ] && prog "$step $name：異常結束 → 跳過"; CKD[$name]=$ck; ram_post $name; return 0; }
declare -A CKD
testnum(){ python -c "import ast; r=[ast.literal_eval(l)['hmdb'] for l in open('$1') if l.startswith(\"{'hmdb'\")]; print(r[-1]['accuracy'] if r else '')" 2>/dev/null; }
gt0(){ [ -n "$1" ] && python -c "import sys; sys.exit(0 if $1 - $2 > 0 else 1)"; }
# ---- eval job: ev LABEL STEP LOG CKDIR ARGS...
ev(){ local lab=$1 step=$2 lg=$3 ck=$4; shift 4
  if [ ! -f $ck/checkpoint10000.pt ] || [ ! -f $lg ]; then say "$step $lab: model or log missing -> 未量測"; prog "$step $lab：模型檔或 log 不在 → 未量測"; return; fi
  pre; say "START $step $lab"
  python -u verify_1231/eval_1231.py $lab $lg $ck reports/1231_${lab}.npz "$@" > logs/1231_${lab}.log 2>&1 &
  local P=$! t0; t0=$(date +%s); watch $P; wait $P; local rc=$? dt=$(( $(date +%s) - t0 )); local r; r=$(grep '^RESULT' logs/1231_${lab}.log)
  say "END $step $lab exit=$rc wall=${dt}s peak ${PK} MiB RAM min ${MN} MiB: $r"; csvrow "$lab" "$step" 5 "" "eval" "" "" "" $rc $dt $PK $MN "$r (logs/1231_${lab}.log)"
  prog "$step $lab：exit $rc，${r:-無 RESULT}（wall ${dt} s）"; ram_post $lab; }


say "driver 0101 start (TRX $(git rev-parse --short HEAD)); waiting for PID $WAITPID: $(ps -o args= -p $WAITPID)"
while [ "$WAITPID" -gt 0 ] && kill -0 $WAITPID 2>/dev/null; do sleep 60; done
say "start"; prog "1231c 主 driver 結束（第 3.5 步 s44 後以 STOP 停住，第 4 步延後）→ 0101 driver 開始"
pre
[ -f $N/ram_flag.STOP ] && mv $N/ram_flag.STOP $N/ram_flag.STOP.used_$(date +%m%d%H%M%S)
[ "$(pgrep -f ram_flag.sh | wc -l)" -eq 0 ] && { setsid nohup $N/ram_flag.sh >/dev/null 2>&1 < /dev/null & }
trap 'touch $N/ram_flag.STOP' EXIT
CD=~/Documents/work/trx_baseline_cd
ckof(){ python -c "import shlex,sys; a=shlex.split(open(sys.argv[1]).read().splitlines()[2][6:]); print(a[a.index('-c')+1])" "$1"; }
declare -A LG
for s in 42 43 44; do
  if [ $s = 42 ]; then LG[ours_$s]=$VC/logs/1222_trx_hmdb_dagg_costemp_R_P_val_lr1e-4_1shot_s42_ts2.log; else LG[ours_$s]=$VC/logs/1224_trx_hmdb_dagg_costemp_R_P_val_lr1e-4_1shot_s${s}_ts2.log; fi
  LG[trxcos_$s]=$CD/logs/1231_trx_hmdb_R_P_val_lr1e-4_trxcos_1shot_s${s}_ts23.log
  LG[trx_$s]=$VC/logs/1227_trx_hmdb_R_P_val_lr1e-4_1shot_s${s}_ts23.log
done
for m in ours trxcos trx; do for s in 42 43 44; do lab=step1_shuffle_${m}_s$s; lg=${LG[${m}_$s]}
  if [ ! -f $lg ] || ! grep -q "^{'hmdb'" $lg; then say "$lab: run log / result missing -> 未量測"; prog "第 1 步 $lab：run log 或結果不在 → 未量測"; continue; fi
  ck=$(ckof $lg); [ -f $ck/checkpoint10000.pt ] || { say "$lab: checkpoint missing -> 未量測"; prog "第 1 步 $lab：模型檔不在 → 未量測"; continue; }
  pre; say "START 第 1 步 $lab"
  python -u verify_0101/eval_shuffle_0101.py $lab $lg $ck reports/0101_$lab.npz > logs/0101_$lab.log 2>&1 &
  P=$!; t0=$(date +%s); watch $P; wait $P; rc=$?; dt=$(( $(date +%s) - t0 )); r=$(grep '^RESULT' logs/0101_$lab.log)
  say "END 第 1 步 $lab exit=$rc wall=${dt}s peak ${PK} MiB RAM min ${MN} MiB: $r"; csvrow "$lab" "第 1 步" 1 $s "frame shuffle (inference)" "" "" 10000 $rc $dt $PK $MN "$r (logs/0101_$lab.log)"
  prog "第 1 步 $lab：exit $rc，${r:-無 RESULT}（wall ${dt} s）"; ram_post $lab
done; done
say "STEP 1 END"; prog "**第 1 步結束**"
declare -A PR; pre
python verify_1202/probe_run.py reports/0101_probe_videomean.json -- $(argsof ${LG[ours_42]} | sed 's/--val_every 1000 --val_tasks 2000/--val_every 160 --val_tasks 100/') --dagg_video_mean --seed 42 -i 321 --test_iters 320 --num_test_tasks 50 --print_freq 1 -c $HOME/trx_data/baseline_1202/probes/0101_videomean_$(date +%H%M%S) > logs/0101_probe_videomean.log 2>&1 &
P=$!; watch $P 1; wait $P; rc=$?; PR[vm]="probe failed (exit $rc, peak $PK MiB)"; [ $rc -eq 0 ] && [ $PK -le $LIM ] && PR[vm]=yes
say "PROBE videomean exit $rc peak $PK MiB ($(awk "BEGIN{printf \"%.3f\", $PK/1024}") GiB): ${PR[vm]}"; prog "probe 整支平均版：峰值 $PK MiB（$(awk "BEGIN{printf \"%.3f\", $PK/1024}") GiB）：${PR[vm]}"; ram_post probe_videomean
if [ "${PR[vm]}" = yes ]; then for s in 42 43 44; do trx trx_hmdb_dagg_costemp_R_P_val_lr1e-4_videomean_1shot_s${s}_ts2 "第 2 步" 1 $s ${LG[ours_$s]} --dagg_video_mean; if [ $s = 42 ]; then say "STEP 2 s42 END"; prog "**第 2 步 s42 結束**"; fi; done
else prog "第 2 步：跳過（${PR[vm]}）"; fi
say "STEP 2 END"; touch $N/ram_flag.STOP; $SYNC > /dev/null 2>&1; prog "**0101 全部結束；driver 結束，GPU 停著等使用者決定**"; say "driver finished (GPU idle)"
