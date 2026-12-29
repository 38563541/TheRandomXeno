#!/bin/bash
# 1230 driver (worktree trx_baseline_al, exp/align-1230). Waits for PID $1 (1227 driver) to exit AND for logs/1230_start.GO (created after the 1227
# wrap-up: record, results, sync, INDEX, push). Then: A (6 test re-runs, A0 check, A1/A2 analysis) -> B0 (logit scale on 200 training tasks) ->
# configs with c_p -> probes -> B2 (2p' s42, 2q' s42, 2H s42, 2p'/2q' s43, 2p'/2q' s44; each train + aligned + post-run scale) -> C (1-shot 2f s42).
# Rules: one GPU job at a time; GPU busy -> re-check every 10 min, stop after 2 h; host RAM polled every 30 s, min < 2048 MiB -> pause after that
# job (logs/1230_RAM.PAUSE); STOP file logs/stage_1230.STOP; probe > 11264 MiB -> skip; B0 ratio 2p/step2 in [0.5, 2] -> no 2p' / 2H (2q' runs).
cd "$(dirname "$0")/.."
source ~/miniconda3/etc/profile.d/conda.sh; conda activate trx; export OMP_NUM_THREADS=4
WAITPID=${1:-0}
TB=~/Documents/work/trx_baseline; Q=logs/1230_driver.log; CSV=$TB/results_1230.csv; REC=$TB/1230_紀錄.md
N=~/Documents/work/hyrsm_1207_notes; SYNC=~/Documents/work/sync_records.sh; LIM=11264; R=~/trx_data/baseline_1202/runs
HY=~/Documents/work/hyrsm_1230; HPY=~/Documents/work/hyrsm_1207_venv/bin/python; HC=configs/projects/hyrsm/hmdb51; HO=/home/ccwu/trx_data/hyrsm_1230
say(){ echo "$(date '+%F %T') $*" | tee -a $Q; }
prog(){ echo "- $(date '+%m-%d %H:%M') $*" >> $REC; $SYNC > /dev/null 2>&1; }
gpu_idle(){ [ "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader | wc -l)" -eq 0 ]; }
pre(){ local w=0
  until gpu_idle; do
    [ $w -ge 7200 ] && { say "GPU busy for 2 h -> driver stops"; prog "**GPU 連續 2 h 被占用 → driver 停止**"; exit 3; }
    [ $w -eq 0 ] && say "GPU busy: $(nvidia-smi --query-compute-apps=pid,process_name --format=csv,noheader | tr '\n' ' ') -> re-check every 10 min (max 2 h)"
    sleep 600; w=$(( w + 600 )); done
  [ -f logs/stage_1230.STOP ] && { say "STOP file -> stop"; prog "STOP 檔 -> driver 停止"; exit 0; }; }
watch(){ local P=$1 dt_=${2:-30}; PK=0; MN=999999
  while kill -0 $P 2>/dev/null; do v_=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits); [ "$v_" -gt "$PK" ] && PK=$v_
    a_=$(free -m | awk '/Mem:/{print $7}'); [ "$a_" -lt "$MN" ] && MN=$a_; sleep $dt_; done; }
ram_post(){ if [ "$MN" -lt 2048 ]; then
    say "RAM PAUSE after $1: host RAM available min ${MN} MiB < 2048 -> paused (rename logs/1230_RAM.PAUSE to resume)"
    prog "**RAM 暫停**：$1 執行中 host RAM available 最低 ${MN} MiB < 2048 → 此 job 後暫停（logs/1230_RAM.PAUSE）"
    touch logs/1230_RAM.PAUSE; while [ -f logs/1230_RAM.PAUSE ]; do sleep 60; done; say "resumed after RAM pause"; prog "RAM 暫停解除，繼續"; fi; }
csvrow(){ python - "$CSV" "$@" <<'PY'
import csv, os, sys
p = sys.argv[1]; H = ["run", "item", "shot", "seed", "kind", "accuracy", "ci95", "n_test_tasks", "exit", "wall_s", "nvidia_smi_peak_mib_30s", "host_ram_avail_min_mib", "source"]
new = not os.path.exists(p); w = csv.writer(open(p, "a", newline=""))
if new: w.writerow(H)
w.writerow(sys.argv[2:])
PY
}
hy_acc_train(){ grep -h "eval_record_1208" $HO/$1/training_log.log 2>/dev/null | tail -1 | python -c "import sys, json; l=sys.stdin.read(); d=json.loads(l[l.find('{'):]) if l else None; print(f\"official {d['accuracy']:.3f} ± {d['ci95']:.3f}\" if d else 'no eval record')"; }
hy_acc_aligned(){ f=$HO/$1/val.log; python - "$f" <<'PY'
import json, sys, math
try: L = [l for l in open(sys.argv[1]) if '"_type": "val_epoch"' in l]
except Exception: L = []
if not L: print("no result"); sys.exit()
d = json.loads(L[-1][L[-1].find("{"):]); print(f"aligned {100 - d['top1_err']:.3f}")
PY
}
hy(){ local name=$1 kind=$2 item=$3 shot=$4 seed=$5; pre; say "START $item $name"
  ( cd $HY && PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True $HPY runs/run.py --cfg $HC/HyRSM_1230_$name.yaml ) > $N/hyrsm_1230_$name.out 2>&1 &
  local P=$! t0; t0=$(date +%s); watch $P; wait $P; local rc=$? dt=$(( $(date +%s) - t0 ))
  local res; if [ $kind = train ]; then res=$(hy_acc_train $name); else res=$(hy_acc_aligned $name); fi
  say "END $item $name exit=$rc wall=${dt}s ($(awk "BEGIN{printf \"%.2f\", $dt/3600}") h) nvidia-smi peak (30 s) ${PK} MiB; host RAM avail min ${MN} MiB; $res"
  local a=($res); csvrow "HyRSM_$name" "$item" "$shot" "$seed" "${a[0]}" "${a[1]}" "${a[3]}" 10000 $rc $dt $PK $MN "$HO/$name ($N/hyrsm_1230_$name.out; HyRSM $(git -C $HY rev-parse --short HEAD))"
  prog "$item $name：exit $rc，$res，wall ${dt} s，峰值 ${PK} MiB，RAM 最低 ${MN} MiB"; ram_post $name; return $rc; }
scale_after(){ local name=$1; pre
  ( cd $HY && $HPY verify_1230/scale_1230.py $N/hyrsm_1230_scale_$name.json $HC/HyRSM_1224_5shot_s2.yaml "$name=$HC/HyRSM_1230_$name.yaml=$HO/$name/last.pyth" ) > $N/hyrsm_1230_scale_$name.out 2>&1 &
  local P=$!; watch $P 5; wait $P; say "scale after training $name: $(grep '^SCALE ' $N/hyrsm_1230_scale_$name.out | head -1)"; prog "$name 訓練後 logit 標準差（同 200 個訓練 task）：$(grep '^SCALE ' $N/hyrsm_1230_scale_$name.out | head -1)"; }
hyi(){ local name=$1 item=$2 shot=$3 seed=$4 ok=${5:-yes}
  [ "$ok" = yes ] || { say "SKIP $item $name ($ok)"; prog "$item $name：跳過（$ok）"; return 0; }
  hy $name train "$item" $shot $seed || { say "$name train failed -> skipped"; prog "$item $name：訓練異常結束 → 跳過"; return 0; }
  [ -f $HO/$name/last.pyth ] || { say "$name: no last.pyth -> aligned skipped"; return 0; }
  hy ${name}_aligned aligned "$item" $shot $seed
  [ $shot = 5 ] && scale_after $name; $SYNC > /dev/null 2>&1; return 0; }
# ---------------------------------------------------------------------------------------------------------------------------------------------
say "driver 1230 start (align $(git rev-parse --short HEAD), HyRSM $(git -C $HY rev-parse --short HEAD)); waiting for PID $WAITPID and logs/1230_start.GO"
while [ "$WAITPID" -gt 0 ] && kill -0 $WAITPID 2>/dev/null; do sleep 60; done
until [ -f logs/1230_start.GO ]; do sleep 60; done
say "1227 driver gone and 1227 wrap-up done (1230_start.GO) -> start"; prog "1227 driver 結束、1227 收尾完成 → 1230 driver 開始"
pre
[ -f $N/ram_flag.STOP ] && mv $N/ram_flag.STOP $N/ram_flag.STOP.used_$(date +%m%d%H%M%S)
setsid nohup $N/ram_flag.sh >/dev/null 2>&1 < /dev/null &
trap 'touch $N/ram_flag.STOP' EXIT
# ---------------- A
say "A start"
VC=~/Documents/work/trx_baseline_vc; PL=~/Documents/work/trx_baseline_pl
declare -A ALOG ACK
ALOG[pooled_s42]=$TB/logs/1207c_trx_hmdb_dagg_tau8.347884_5shot_s42_ts2.log;            ACK[pooled_s42]=$R/trx_hmdb_dagg_tau8.347884_5shot_s42_ts2_1207_181013
ALOG[pooled_s43]=$VC/logs/1221_trx_hmdb_dagg_tau8.347884_5shot_s43_ts2.log;             ACK[pooled_s43]=$R/trx_hmdb_dagg_tau8.347884_5shot_s43_ts2_1221_132357
ALOG[pooled_s44]=$VC/logs/1221_trx_hmdb_dagg_tau8.347884_5shot_s44_ts2.log;             ACK[pooled_s44]=$R/trx_hmdb_dagg_tau8.347884_5shot_s44_ts2_1221_170523
ALOG[posmean_s42]=$TB/logs/1213_trx_hmdb_dagg_tau8.347884_posmean_5shot_s42_ts2.log;    ACK[posmean_s42]=$R/trx_hmdb_dagg_tau8.347884_posmean_5shot_s42_ts2_1213_142305
ALOG[posmean_s43]=$TB/logs/1214_trx_hmdb_dagg_tau8.347884_posmean_5shot_s43_ts2.log;    ACK[posmean_s43]=$R/trx_hmdb_dagg_tau8.347884_posmean_5shot_s43_ts2_1214_084111
ALOG[posmean_s44]=$PL/logs/1215_trx_hmdb_dagg_tau8.347884_posmean_5shot_s44_ts2.log;    ACK[posmean_s44]=$R/trx_hmdb_dagg_tau8.347884_posmean_5shot_s44_ts2_1215_071930
AOK=yes
for s in 42 43 44; do for k in posmean pooled; do
  [ $AOK = yes ] || break 2
  key=${k}_s$s
  if [ ! -f ${ACK[$key]}/checkpoint10000.pt ] || [ ! -f ${ALOG[$key]} ]; then say "A $key: checkpoint or log missing -> 未量測"; prog "A $key：模型檔或 log 不在 → 未量測"; continue; fi
  pre; say "START A $key"
  python -u verify_1230/align_1230.py $key ${ALOG[$key]} ${ACK[$key]} reports/1230_A_$key.npz > logs/1230_A_$key.log 2>&1 &
  P=$!; t0=$(date +%s); watch $P; wait $P; rc=$?; dt=$(( $(date +%s) - t0 ))
  r=$(grep '^RESULT' logs/1230_A_$key.log); say "END A $key exit=$rc wall=${dt}s peak ${PK} MiB RAM min ${MN} MiB: $r"
  csvrow "A_$key" A0 5 $s "test re-run" "$(echo "$r" | grep -o 'acc=[0-9.]*' | cut -d= -f2)" "$(echo "$r" | grep -o 'ci=[0-9.]*' | cut -d= -f2)" 10000 $rc $dt $PK $MN "$PWD/logs/1230_A_$key.log; reports/1230_A_$key.npz"
  prog "A0 $key：exit $rc，${r:-無 RESULT}（wall ${dt} s，峰值 ${PK} MiB，RAM 最低 ${MN} MiB）"
  if [ $rc -ne 0 ] || ! echo "$r" | grep -q "A0=PASS"; then AOK=no; say "A0 failed for $key -> A stopped, continue with B"; prog "**A0 不通過（$key）→ 停止 A，直接做 B**"; fi
  ram_post A_$key
done; done
python verify_1230/align_analyze_1230.py reports > reports/1230_A_summary.txt 2>&1; say "A analysis: $(grep -E '^A1|^A2' reports/1230_A_summary.txt | tr '\n' ' ')"
prog "A 分析（reports/1230_A_summary.txt）：$(grep -E '^A1|^A2' reports/1230_A_summary.txt | tr '\n' ' ')"; $SYNC > /dev/null 2>&1
say "A END"
# ---------------- B0
( cd $HY && python3 verify_1230/make_cfg_1230.py 1.0 ) > /dev/null
pre; say "START B0"
( cd $HY && $HPY verify_1230/scale_1230.py $N/hyrsm_1230_B0.json $HC/HyRSM_1224_5shot_s2.yaml \
    init_s2=$HC/HyRSM_1224_5shot_s2.yaml=init init_2p=$HC/HyRSM_1227_5shot_2p_s42.yaml=init init_2q=$HC/HyRSM_1227_5shot_2q_s42.yaml=init init_2qp=$HC/HyRSM_1230_5shot_2qp_s42.yaml=init \
    trained_s2=$HC/HyRSM_1224_5shot_s2.yaml=/home/ccwu/trx_data/hyrsm_1224/5shot_s2/last.pyth trained_2p=$HC/HyRSM_1227_5shot_2p_s42.yaml=/home/ccwu/trx_data/hyrsm_1227/5shot_2p_s42/last.pyth \
    trained_2q=$HC/HyRSM_1227_5shot_2q_s42.yaml=/home/ccwu/trx_data/hyrsm_1227/5shot_2q_s42/last.pyth ) > $N/hyrsm_1230_B0.out 2>&1 &
P=$!; t0=$(date +%s); watch $P 5; wait $P; rc=$?; say "END B0 exit=$rc wall=$(( $(date +%s) - t0 ))s peak ${PK} MiB RAM min ${MN}; $(grep '^SCALE ' $N/hyrsm_1230_B0.out | tr '\n' ' ')"
prog "B0（logit 標準差，200 個訓練 task，$N/hyrsm_1230_B0.json）：exit $rc；$(grep '^SCALE ' $N/hyrsm_1230_B0.out | tr '\n' ' ')"
read CP RATIO RQ <<<$(python -c "import json; m=json.load(open('$N/hyrsm_1230_B0.json'))['models']; s2=m['init_s2']['logit_std_mean']; p=m['init_2p']['logit_std_mean']; q=m['init_2qp']['logit_std_mean']; print(repr(s2/p), repr(p/s2), repr(q/s2))" 2>/dev/null)
OKP=yes
if [ $rc -ne 0 ] || [ -z "$CP" ]; then OKP="B0 failed"; say "B0 failed -> no 2p'/2H (c_p unknown)";
elif python -c "import sys; sys.exit(0 if 0.5 <= $RATIO <= 2.0 else 1)"; then OKP="B0 ratio 2p/step2 = $RATIO in [0.5, 2]: scales already similar"; say "$OKP -> no 2p'/2H"; fi
say "c_p = $CP (ratio 2p/step2 $RATIO; 2q'/step2 init ratio $RQ)"; prog "c_p＝步驟 2 初始標準差 ÷ 2p 初始標準差＝$CP（2p／步驟 2＝$RATIO；2q′／步驟 2 初始比值＝$RQ）；2p′／2H：$OKP"
( cd $HY && python3 verify_1230/make_cfg_1230.py ${CP:-1.0} ) > /dev/null
( cd $HY && git add $HC/HyRSM_1230_*.yaml && git commit -q -m "1230: B/C configs (c_p = ${CP:-none} from B0)

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>" ) && say "HyRSM configs committed $(git -C $HY rev-parse --short HEAD)"
# ---------------- probes
declare -A PR
for k in 5shot_2pp 5shot_2qp 5shot_2H 1shot_2f; do
  if [ "$OKP" != yes ] && { [ $k = 5shot_2pp ] || [ $k = 5shot_2H ]; }; then PR[$k]="$OKP"; continue; fi
  pre
  ( cd $HY && $HPY verify_1208/probe_with_snapshot.py $HC/HyRSM_1230_probe_$k.yaml $N/hyrsm_1230_oom_probe_$k.pickle ) > $N/hyrsm_1230_probe_$k.out 2>&1 &
  P=$!; watch $P 1; wait $P; rc=$?; PR[$k]="probe failed (exit $rc, peak $PK MiB)"
  [ $rc -eq 0 ] && [ $PK -le $LIM ] && grep -q "PROBE_DONE ok" $N/hyrsm_1230_probe_$k.out && PR[$k]=yes
  say "PROBE $k exit $rc peak $PK MiB = $(awk "BEGIN{printf \"%.3f\", $PK/1024}") GiB RAM min $MN; ${PR[$k]}"; prog "probe $k：exit $rc，峰值 $PK MiB（$(awk "BEGIN{printf \"%.3f\", $PK/1024}") GiB）：${PR[$k]}"; ram_post probe_$k; done
# ---------------- B2
say "B2 start"
hyi 5shot_2pp_s42 "B 2p'" 5 42 "${PR[5shot_2pp]}"
hyi 5shot_2qp_s42 "B 2q'" 5 42 "${PR[5shot_2qp]}"
hyi 5shot_2H_s42 "B 2H" 5 42 "${PR[5shot_2H]}"
say "B s42 END"; prog "**B 的 s42 三個 run 結束**"
hyi 5shot_2pp_s43 "B 2p'" 5 43 "${PR[5shot_2pp]}"
hyi 5shot_2qp_s43 "B 2q'" 5 43 "${PR[5shot_2qp]}"
hyi 5shot_2pp_s44 "B 2p'" 5 44 "${PR[5shot_2pp]}"
hyi 5shot_2qp_s44 "B 2q'" 5 44 "${PR[5shot_2qp]}"
say "B END"; prog "**B 全部結束**"
# ---------------- C
hyi 1shot_2f_s42 "C 2f" 1 42 "${PR[1shot_2f]}"
say "C END"; touch $N/ram_flag.STOP; $SYNC > /dev/null 2>&1; prog "**全部結束；driver 結束**"; say "driver finished"
