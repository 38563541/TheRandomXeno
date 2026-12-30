#!/bin/bash
# 1231 driver (worktree trx_baseline_mg, exp/merge-1231). Waits for PID $1 (1230b driver; it stops via STOP after step 5 s44). Order:
# 1 (merged inference on our 1-shot lr 1e-4 s42/43/44) -> probes -> 2 (merged training x3) -> 3 (TRX attention: uniform replacement + entropy /
# score range; A = lr 1e-4 runs + TRX+P 5-shot s42, B = original TRX 1202 runs) -> 4 (one-way training x3). The GPU then stays idle; 1230 is NOT released.
# Rules as 1230b: one GPU job at a time; GPU busy -> re-check 10 min, stop after 2 h; RAM every 30 s, < 2048 MiB -> pause after the job
# (logs/1231_RAM.PAUSE); STOP file logs/stage_1231.STOP; probe > 11264 MiB -> skip; abnormal job -> skipped.
cd "$(dirname "$0")/.."
source ~/miniconda3/etc/profile.d/conda.sh; conda activate trx; export OMP_NUM_THREADS=4
WAITPID=${1:-0}
TB=~/Documents/work/trx_baseline; Q=logs/1231_driver.log; CSV=$TB/results_1231.csv; REC=$TB/1231_紀錄.md
N=~/Documents/work/hyrsm_1207_notes; SYNC=~/Documents/work/sync_records.sh; LIM=11264; R=~/trx_data/baseline_1202/runs
HPY=~/Documents/work/hyrsm_1207_venv/bin/python; HC=configs/projects/hyrsm/hmdb51; HO=/home/ccwu/trx_data/hyrsm_1231
VC=~/Documents/work/trx_baseline_vc; PL=~/Documents/work/trx_baseline_pl
say(){ echo "$(date '+%F %T') $*" | tee -a $Q; }
prog(){ echo "- $(date '+%m-%d %H:%M') $*" >> $REC; $SYNC > /dev/null 2>&1; }
gpu_idle(){ [ "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader | wc -l)" -eq 0 ]; }
pre(){ local w=0
  until gpu_idle; do
    [ $w -ge 7200 ] && { say "GPU busy for 2 h -> driver stops"; prog "**GPU 連續 2 h 被占用 → driver 停止**"; exit 3; }
    [ $w -eq 0 ] && say "GPU busy: $(nvidia-smi --query-compute-apps=pid,process_name --format=csv,noheader | tr '\n' ' ') -> re-check every 10 min (max 2 h)"
    sleep 600; w=$(( w + 600 )); done
  [ -f logs/stage_1231.STOP ] && { say "STOP file -> stop"; prog "STOP 檔 -> driver 停止"; exit 0; }; }
watch(){ local P=$1 dt_=${2:-30}; PK=0; MN=999999
  while kill -0 $P 2>/dev/null; do v_=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits); [ "$v_" -gt "$PK" ] && PK=$v_
    a_=$(free -m | awk '/Mem:/{print $7}'); [ "$a_" -lt "$MN" ] && MN=$a_; sleep $dt_; done; }
ram_post(){ if [ "$MN" -lt 2048 ]; then
    say "RAM PAUSE after $1: host RAM available min ${MN} MiB < 2048 -> paused (rename logs/1231_RAM.PAUSE to resume)"
    prog "**RAM 暫停**：$1 執行中 host RAM available 最低 ${MN} MiB < 2048 → 此 job 後暫停（logs/1231_RAM.PAUSE）"
    touch logs/1231_RAM.PAUSE; while [ -f logs/1231_RAM.PAUSE ]; do sleep 60; done; say "resumed after RAM pause"; prog "RAM 暫停解除，繼續"; fi; }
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
  pre; local base; base=$(argsof $src); local ck=$R/${name}_$(date +%m%d_%H%M%S) out=logs/1231_${name}.log commit; commit=$(git rev-parse HEAD)
  { echo "commit: $commit"; echo "branch: $(git rev-parse --abbrev-ref HEAD)"; echo "args: $base $* --seed $seed -i 10020 --test_iters 10000 --num_test_tasks 10000 -c $ck";
    echo "host: $(hostname) $(nvidia-smi --query-gpu=name,driver_version --format=csv,noheader)"; echo "source setting: $src"; } > $out
  say "START $step $name -> $ck (log $out)"
  eval python -u run.py $base "$@" --seed $seed -i 10020 --test_iters 10000 --num_test_tasks 10000 -c $ck >> $out 2>&1 &
  local P=$! t0; t0=$(date +%s); watch $P; wait $P; local rc=$? dt=$(( $(date +%s) - t0 ))
  local acc; acc=$(python -c "import ast; r=[ast.literal_eval(l)['hmdb'] for l in open('$out') if l.startswith(\"{'hmdb'\")]; print(f\"{r[-1]['accuracy']:.3f} ± {r[-1]['confidence']:.3f}\" if r else 'no result')")
  say "END $step $name exit=$rc wall=${dt}s ($(awk "BEGIN{printf \"%.2f\", $dt/3600}") h) peak ${PK} MiB; RAM min ${MN} MiB; test $acc"
  local a=($acc); csvrow "$name" "$step" $sh $seed "test@10000" "${a[0]}" "${a[2]}" 10000 $rc $dt $PK $MN "$PWD/$out ($commit)"
  prog "$step $name：exit $rc，test $acc，wall ${dt} s，峰值 ${PK} MiB，RAM 最低 ${MN} MiB（log \`trx_baseline_mg/$out\`）"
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

# =================================================================================================================================
say "driver 1231 start (TRX $(git rev-parse --short HEAD)); waiting for PID $WAITPID (1230b driver)"
while [ "$WAITPID" -gt 0 ] && kill -0 $WAITPID 2>/dev/null; do sleep 60; done
say "start"; prog "1230b driver 結束（第 5 步後以 STOP 停住，第 7 步取消）→ 1231 driver 開始；1230 不接回"
pre
[ -f $N/ram_flag.STOP ] && mv $N/ram_flag.STOP $N/ram_flag.STOP.used_$(date +%m%d%H%M%S)
setsid nohup $N/ram_flag.sh >/dev/null 2>&1 < /dev/null &
trap 'touch $N/ram_flag.STOP' EXIT
declare -A LL LC
LL[42]=$VC/logs/1222_trx_hmdb_dagg_costemp_R_P_val_lr1e-4_1shot_s42_ts2.log; LC[42]=$R/trx_hmdb_dagg_costemp_R_P_val_lr1e-4_1shot_s42_ts2_1222_095330
LL[43]=$VC/logs/1224_trx_hmdb_dagg_costemp_R_P_val_lr1e-4_1shot_s43_ts2.log; LC[43]=$R/trx_hmdb_dagg_costemp_R_P_val_lr1e-4_1shot_s43_ts2_1226_164234
LL[44]=$VC/logs/1224_trx_hmdb_dagg_costemp_R_P_val_lr1e-4_1shot_s44_ts2.log; LC[44]=$R/trx_hmdb_dagg_costemp_R_P_val_lr1e-4_1shot_s44_ts2_1226_193124
tg(){ local lab=$1 step=$2 lg=$3 ck=$4 flag=$5
  if [ ! -f $ck/checkpoint10000.pt ] || [ ! -f $lg ]; then say "$step $lab: model or log missing -> 未量測"; prog "$step $lab：模型檔或 log 不在 → 未量測"; return; fi
  pre; say "START $step $lab ($flag)"
  python -u verify_1231/eval_toggle_1231.py $lab $lg $ck reports/1231_${lab}.npz $flag > logs/1231_${lab}.log 2>&1 &
  local P=$! t0; t0=$(date +%s); watch $P; wait $P; local rc=$? dt=$(( $(date +%s) - t0 )); local r; r=$(grep '^RESULT' logs/1231_${lab}.log)
  say "END $step $lab exit=$rc wall=${dt}s peak ${PK} MiB RAM min ${MN} MiB: $r"; csvrow "$lab" "$step" "" "" "inference toggle $flag" "" "" 10000 $rc $dt $PK $MN "$r (logs/1231_${lab}.log)"
  prog "$step $lab：exit $rc，${r:-無 RESULT}（wall ${dt} s）"; ram_post $lab; }
ent(){ local lab=$1 lg=$2 ck=$3
  [ -f $ck/checkpoint10000.pt ] || { say "step3 entropy $lab: checkpoint missing -> 未量測"; prog "第 3 步 entropy $lab：模型檔不在 → 未量測"; return; }
  pre; python -u verify_1231/attn_entropy_1231.py $lab $lg $ck reports/1231_attn_$lab.json > logs/1231_attn_$lab.log 2>&1 &
  local P=$! t0; t0=$(date +%s); watch $P; wait $P; local rc=$?; local r; r=$(grep '^RESULT' logs/1231_attn_$lab.log)
  say "END step3 entropy $lab exit=$rc wall=$(( $(date +%s) - t0 ))s: $r"; prog "第 3 步 entropy／分數差距 $lab：exit $rc，$r（reports/1231_attn_$lab.json）"; ram_post attn_$lab; }
# ---- step 1
for s in 42 43 44; do tg step1_merged_s$s "第 1 步" ${LL[$s]} ${LC[$s]} dagg_support_mean; done
# ---- probes
declare -A PR
probe_trx(){ local k=$1 src=$2; shift 2; pre
  python verify_1202/probe_run.py reports/1231_probe_$k.json -- $(argsof $src | sed 's/--val_every 1000 --val_tasks 2000/--val_every 160 --val_tasks 100/') "$@" --seed 42 -i 321 --test_iters 320 --num_test_tasks 50 --print_freq 1 -c $HOME/trx_data/baseline_1202/probes/1231_${k}_$(date +%H%M%S) > logs/1231_probe_$k.log 2>&1 &
  P=$!; watch $P 1; wait $P; rc=$?; PR[$k]="probe failed (exit $rc, peak $PK MiB)"; [ $rc -eq 0 ] && [ $PK -le $LIM ] && PR[$k]=yes
  say "PROBE $k exit $rc peak $PK MiB ($(awk "BEGIN{printf \"%.3f\", $PK/1024}") GiB): ${PR[$k]}"; prog "probe $k：峰值 $PK MiB（$(awk "BEGIN{printf \"%.3f\", $PK/1024}") GiB）：${PR[$k]}"; ram_post probe_$k; }
probe_trx merged ${LL[42]} --dagg_support_mean
probe_trx oneway ${LL[42]} --dagg_one_way
# ---- step 2
if [ "${PR[merged]}" = yes ]; then for s in 42 43 44; do trx trx_hmdb_dagg_costemp_R_P_val_lr1e-4_merged_1shot_s${s}_ts2 "第 2 步" 1 $s ${LL[$s]} --dagg_support_mean; done
else prog "第 2 步：跳過（${PR[merged]}）"; fi
say "STEP 2 END"; prog "**第 2 步結束**"
# ---- step 3
declare -A AL AC
AL[42]=$VC/logs/1227_trx_hmdb_R_P_val_lr1e-4_1shot_s42_ts23.log; AC[42]=$R/trx_hmdb_R_P_val_lr1e-4_1shot_s42_ts23_1227_044800
AL[43]=$VC/logs/1227_trx_hmdb_R_P_val_lr1e-4_1shot_s43_ts23.log; AC[43]=$R/trx_hmdb_R_P_val_lr1e-4_1shot_s43_ts23_1228_211854
AL[44]=$VC/logs/1227_trx_hmdb_R_P_val_lr1e-4_1shot_s44_ts23.log; AC[44]=$R/trx_hmdb_R_P_val_lr1e-4_1shot_s44_ts23_1229_000955
P3L=$PL/logs/1215_trx_hmdb_P_5shot_s42_ts23.log; P3C=$R/trx_hmdb_P_5shot_s42_ts23_1215_105948
declare -A BL BC
for s in 42 43 44; do BL[1_$s]=$TB/logs/1202_stage5_trx_hmdb_1shot_s$s.log; done
BC[1_42]=$R/trx_hmdb_1shot_s42_1202_212549; BC[1_43]=$R/trx_hmdb_1shot_s43_1202_233459; BC[1_44]=$R/trx_hmdb_1shot_s44_1203_014409
BL[5_42]=$TB/logs/1202_stage5_trx_hmdb_5shot_s42.log; BC[5_42]=$R/trx_hmdb_5shot_s42_1203_035349
for s in 42 43 44; do tg step3A_uniform_A_s$s "第 3 步 A" ${AL[$s]} ${AC[$s]} trx_uniform_attn; done
tg step3A_uniform_TRXP5_s42 "第 3 步 A" $P3L $P3C trx_uniform_attn
for s in 42 43 44; do ent A_s$s ${AL[$s]} ${AC[$s]}; done; ent TRXP5_s42 $P3L $P3C
for k in 1_42 1_43 1_44 5_42; do ent B_$k ${BL[$k]} ${BC[$k]}; tg step3B_uniform_$k "第 3 步 B" ${BL[$k]} ${BC[$k]} trx_uniform_attn; done
say "STEP 3 END"; prog "**第 3 步結束**"
# ---- step 4
if [ "${PR[oneway]}" = yes ]; then for s in 42 43 44; do trx trx_hmdb_dagg_costemp_R_P_val_lr1e-4_oneway_1shot_s${s}_ts2 "第 4 步" 1 $s ${LL[$s]} --dagg_one_way; done
else prog "第 4 步：跳過（${PR[oneway]}）"; fi
say "STEP 4 END"; touch $N/ram_flag.STOP; $SYNC > /dev/null 2>&1; prog "**1231 全部結束；driver 結束，GPU 停著等使用者決定（1230 不接回）**"; say "driver finished (GPU idle; 1230 not released)"
