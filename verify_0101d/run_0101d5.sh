#!/bin/bash
# 0101d supplement: ONE job, D5 = the original TRX settings of D (ts 2 3, lr 1e-3, flips as upstream, no recipe / preprocessing, no val) with --shot 5.
# Waits for PID $1 (the 0101d MAIN driver) to finish everything incl. step E. Same pre-job checks, RAM pause (logs/0101d5_RAM.PAUSE). GPU idle afterwards.
cd "$(dirname "$0")/.."
source ~/miniconda3/etc/profile.d/conda.sh; conda activate trx; export OMP_NUM_THREADS=4; . verify_0101d/settings.sh
WAITPID=${1:-0}
TB=~/Documents/work/trx_baseline; Q=logs/0101d5_driver.log; CSV=$TB/results_0101d.csv; REC=$TB/0101d_紀錄.md
N=~/Documents/work/hyrsm_1207_notes; SYNC=~/Documents/work/sync_records.sh; LIM=11264; R=~/trx_data/baseline_1202/runs
HPY=~/Documents/work/hyrsm_1207_venv/bin/python; HC=configs/projects/hyrsm/hmdb51; HO=/home/ccwu/trx_data/hyrsm_1231
VC=~/Documents/work/trx_baseline_vc; PL=~/Documents/work/trx_baseline_pl
say(){ echo "$(date '+%F %T') $*" | tee -a $Q; }
prog(){ echo "- $(date '+%m-%d %H:%M') $*" >> $REC; $SYNC > /dev/null 2>&1; }
gpu_idle(){ [ "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader | wc -l)" -eq 0 ]; }
pre(){ local w=0   # 1231 放行: before EVERY job wait until (1) the previous (0101d) driver ($WAITPID) is gone, (2) no compute process on the GPU,
  # (3) host RAM available >= 2048 MiB; re-check every 10 min, stop after 2 h; never start a job while any condition fails.
  while true; do
    local why=""
    [ "$WAITPID" -gt 0 ] && kill -0 $WAITPID 2>/dev/null && why="previous (0101d) driver $WAITPID still running"
    gpu_idle || why="${why:+$why; }GPU busy: $(nvidia-smi --query-compute-apps=pid,process_name --format=csv,noheader | tr '\n' ' ')"
    local a_; a_=$(free -m | awk '/Mem:/{print $7}'); [ "$a_" -lt 2048 ] && why="${why:+$why; }host RAM available $a_ MiB < 2048"
    [ -z "$why" ] && break
    [ $w -ge 7200 ] && { say "pre-job conditions not met for 2 h ($why) -> driver stops"; prog "**開始 job 前的條件 2 h 內都不符合（$why）→ driver 停止**"; exit 3; }
    [ $w -eq 0 ] && say "waiting before the next job: $why (re-check every 10 min, max 2 h)"
    sleep 600; w=$(( w + 600 )); done
  [ -f logs/stage_0101d5.STOP ] && { say "STOP file -> stop"; prog "STOP 檔 -> driver 停止"; exit 0; }; }
watch(){ local P=$1 dt_=${2:-30}; PK=0; MN=999999
  while kill -0 $P 2>/dev/null; do v_=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits); [ "$v_" -gt "$PK" ] && PK=$v_
    a_=$(free -m | awk '/Mem:/{print $7}'); [ "$a_" -lt "$MN" ] && MN=$a_; sleep $dt_; done; }
ram_post(){ if [ "$MN" -lt 2048 ]; then
    say "RAM PAUSE after $1: host RAM available min ${MN} MiB < 2048 -> paused (rename logs/0101d5_RAM.PAUSE to resume)"
    prog "**RAM 暫停**：$1 執行中 host RAM available 最低 ${MN} MiB < 2048 → 此 job 後暫停（logs/0101d5_RAM.PAUSE）"
    touch logs/0101d5_RAM.PAUSE; while [ -f logs/0101d5_RAM.PAUSE ]; do sleep 60; done; say "resumed after RAM pause"; prog "RAM 暫停解除，繼續"; fi; }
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

ZIP=~/trx_data/ssv2/trx/ssv2small_256q5_fps10.zip
ready(){ pre; local d; d=$(df -BG --output=avail / | tail -1 | tr -dc 0-9); [ "$d" -lt 12 ] && { say "disk $d GB < 12 -> driver stops"; prog "**磁碟剩 $d GB < 12 → driver 停止**"; exit 5; }; cat $ZIP > /dev/null; }
val(){ python -c "import re,sys; v=[m[1] for l in open(sys.argv[1]) if (m:=re.match(r'Val \[$2/\d+\]: ([\d.]+)',l))]; print(v[-1] if v else '')" "$1" 2>/dev/null; }
summ(){ python verify_0101d/analyze_d5.py > reports/0101d5_summary.txt 2>&1; $SYNC > /dev/null 2>&1; }
declare -A PR
probe(){ local k=$1; shift; ready
  python verify_1202/probe_run.py reports/0101d_probe_$k.json -- $* --seed 42 -i 321 --test_iters 320 --num_test_tasks 50 --print_freq 1 -c $HOME/trx_data/baseline_1202/probes/0101d_${k}_$(date +%H%M%S) > logs/0101d_probe_$k.log 2>&1 &
  local P=$!; watch $P 1; wait $P; local rc=$?; PR[$k]="probe failed (exit $rc, peak $PK MiB)"; [ $rc -eq 0 ] && [ $PK -le $LIM ] && PR[$k]=yes
  local ms; ms=$(python -c "import json; print(round(json.load(open('reports/0101d_probe_$k.json'))['train_task_ms_median_excl_first']))" 2>/dev/null)
  say "PROBE $k exit $rc peak $PK MiB ($(awk "BEGIN{printf \"%.3f\", $PK/1024}") GiB) train_task ${ms} ms RAM min $MN MiB: ${PR[$k]}"; prog "探針 $k：峰值 $PK MiB（$(awk "BEGIN{printf \"%.3f\", $PK/1024}") GiB），${ms} ms/task，RAM 最低 $MN MiB：${PR[$k]}"; ram_post probe_$k; }
run1(){ # NAME STEP SHOT PROBEKEY FLAGS...
  local name=$1 step=$2 sh=$3 pk=$4; shift 4
  [ "${PR[$pk]}" = yes ] || { say "SKIP $step $name (${PR[$pk]:-no probe})"; prog "$step $name：跳過（${PR[$pk]:-沒有探針}）"; return 0; }
  ready; local ck=$R/ssv2small_${name}_$(date +%m%d_%H%M%S) out=logs/0101d_ssv2_${name}.log; local all="$* --save_task_acc --shot $sh --seed 42 -i 10020 --test_iters 10000 --num_test_tasks 10000 -c $ck"
  { echo "commit: $(git rev-parse HEAD)"; echo "branch: $(git rev-parse --abbrev-ref HEAD)"; echo "args: $all"; echo "host: $(hostname) $(nvidia-smi --query-gpu=name,driver_version --format=csv,noheader)"; } > $out
  say "START $step $name -> $ck (log $out)"; python -u run.py $all >> $out 2>&1 &
  local P=$! t0; t0=$(date +%s); watch $P; wait $P; local rc=$? dt=$(( $(date +%s) - t0 )) acc
  acc=$(python -c "import ast; r=[list(ast.literal_eval(l).values())[0] for l in open('$out') if l.startswith(\"{'\") and \"'accuracy'\" in l]; print(f\"{r[-1]['accuracy']:.3f} ± {r[-1]['confidence']:.3f}\" if r else 'no result')")
  say "END $step $name exit=$rc wall=${dt}s ($(awk "BEGIN{printf \"%.2f\", $dt/3600}") h) peak ${PK} MiB; RAM min ${MN} MiB; val@10000 $(val $out 10000); test $acc"
  local a=($acc); csvrow "$name" "$step" $sh 42 "test@10000 (val@10000 $(val $out 10000))" "${a[0]}" "${a[2]}" 10000 $rc $dt $PK $MN "$PWD/$out ($(git rev-parse --short HEAD))"
  prog "$step $name：exit $rc，val@10000 $(val $out 10000)，test $acc，wall ${dt} s，峰值 ${PK} MiB，RAM 最低 ${MN} MiB（log \`trx_baseline_s2/$out\`）"; [ $rc -ne 0 ] && prog "$step $name：異常結束 → 跳過"
  summ; ram_post $name; return 0; }
shuf(){ local lab=$1 lg=logs/0101d_ssv2_$2.log; grep -q "'accuracy'" $lg 2>/dev/null || { say "E $lab: run missing -> 未量測"; prog "E $lab：run 不在或沒有結果 → 未量測"; return; }
  local ck; ck=$(sed -n 3p $lg | grep -oE -- "-c [^ ]+" | cut -c4-); ready; say "START E $lab"
  python -u verify_0101d/eval_shuffle_0101d.py $lab $lg $ck reports/0101d_shuffle_$lab.npz > logs/0101d_shuffle_$lab.log 2>&1 & local P=$! t0; t0=$(date +%s); watch $P; wait $P; local rc=$? r; r=$(grep '^RESULT' logs/0101d_shuffle_$lab.log)
  say "END E $lab exit=$rc wall=$(( $(date +%s) - t0 ))s RAM min ${MN} MiB: $r"; csvrow "$lab" E "" 42 "frame shuffle (inference)" "" "" 10000 $rc $(( $(date +%s) - t0 )) $PK $MN "$r (logs/0101d_shuffle_$lab.log)"; prog "E $lab：exit $rc，${r:-無 RESULT}"; summ; ram_post shuffle_$lab; }

A_=$(ps -o args= -p $WAITPID); say "driver 0101d5 start ($(git rev-parse --short HEAD)); waiting for PID $WAITPID: $A_"
echo "$A_" | grep -q "verify_0101d/run_0101d.sh" || { say "PID $WAITPID is not the 0101d main driver -> stop"; exit 6; }
while kill -0 $WAITPID 2>/dev/null; do sleep 30; done
if ! grep -q "driver finished (GPU idle)" logs/0101d_driver.log; then say "0101d did not finish normally -> stop, waiting for the user"; prog "**0101d driver 沒有正常結束 → D5 不啟動，等使用者**"; exit 7; fi
say "start"; prog "0101d 主 driver 正常結束 → D5 開始（使用者 01-02 補充）"
ready; [ -f $N/ram_flag.STOP ] && mv $N/ram_flag.STOP $N/ram_flag.STOP.used_$(date +%m%d%H%M%S); [ "$(pgrep -f ram_flag.sh | wc -l)" -eq 0 ] && { setsid nohup $N/ram_flag.sh >/dev/null 2>&1 < /dev/null & }; trap 'touch $N/ram_flag.STOP' EXIT
ORIG="$BASE --temp_set 2 3 -lr 0.001"
probe D5 $ORIG --shot 5
run1 D5_trx_original_5shot_s42 D5 5 D5 $ORIG
summ; prog "D5 判讀：$(tr '\n' ' ' < reports/0101d5_summary.txt)"; prog "**D5 結束；GPU 停著等使用者決定**"; say "driver finished (GPU idle)"
