#!/bin/bash
# 1227 driver. Waits for the 1224 driver (PID $1) to exit, renames logs/stage_1224.STOP, then:
#   step 0.2 GPU check (HyRSM 5-shot, 48 it: step0+SEED_WORKERS x2, step2+SEED_WORKERS, step0 flag off) -> probes (TRX A, HyRSM 2p/2f/2q 5-shot, 2p 1-shot)
#   stage 1: A1 -> E1 -> D -> F -> A4 -> B ; stage 2: E3 -> E2 ; stage 3: A2 -> A3 -> C s43 (step 0, step 2) -> C s44 (step 0, step 2)
#   stage 4 (time permitting): A lr 3e-4 s43/s44 (only if A4 val@10000 >= A1 val@10000 + 1.0) -> 1224 7a (HyRSM 1-shot step 1b).
# Rules: one GPU job at a time (GPU idle before each job); every job must END before 2026-12-30 06:00 (estimate = measured duration; else "因時限未跑");
# a C seed starts only if both steps fit; host RAM polled every 30 s during every job, if the minimum < 2048 MiB the driver pauses AFTER that job
# (logs/1227_RAM.PAUSE; resumes when the file is renamed); STOP file logs/stage_1227.STOP; HyRSM new step without a passing probe -> skipped (next item runs).
# TRX code: this worktree (training code = exp/valcurve-1217 @ 7fb2a5f). HyRSM: hyrsm_1217_ladder @ exp/hyrsm-1227.
cd "$(dirname "$0")/.."
source ~/miniconda3/etc/profile.d/conda.sh; conda activate trx; export OMP_NUM_THREADS=4
WAITPID=${1:-0}
TB=~/Documents/work/trx_baseline; Q=logs/1227_driver.log; CSV=$TB/results_1227.csv; REC=$TB/1227_紀錄.md; R=~/trx_data/baseline_1202/runs
N=~/Documents/work/hyrsm_1207_notes; SYNC=~/Documents/work/sync_records.sh; LIM=11264
HY=~/Documents/work/hyrsm_1217_ladder; HPY=~/Documents/work/hyrsm_1207_venv/bin/python; HC=configs/projects/hyrsm/hmdb51; HO=/home/ccwu/trx_data/hyrsm_1227
DEADLINE=$(date -d "2026-12-30 06:00" +%s)
say(){ echo "$(date '+%F %T') $*" | tee -a $Q; }
prog(){ echo "- $(date '+%m-%d %H:%M') $*" >> $REC; $SYNC > /dev/null 2>&1; }
BASE="--dataset hmdb --split 3 --scratch local --method resnet50 --way 5 --query_per_class 5 --query_per_class_test 1 --tasks_per_batch 16 -lr 0.001 --trans_linear_out_dim 1152 --seq_len 8 --img_size 224 --grad_ckpt --log_head_range"
RC="--momentum 0.9 --weight_decay 5e-4 --lr_sched cosine --warmup 500 --sched_total 10000"
FA="--temp_set 2 3 $RC --norm_meanstd --query_aug --val_every 1000 --val_tasks 2000"                                   # A: TRX head ts 2 3 + recipe + P + val
FL="--delayed_agg --temp_set 2 --dagg_distance cos_temp $RC --norm_meanstd --query_aug --val_every 1000 --val_tasks 2000"   # B: 1222 L1 setting
# estimates (s, measured): A ~ TRX 1-shot + val (1222 L1 10,071-10,131 s; ts 2 3 head assumed slower -> 11,000 until A1 is measured);
# B 10,200 (1222 L1); HyRSM 5-shot item = train 11,292 + aligned 3,664 (1224 5shot_s2) -> 15,100; 1-shot item = 33,842 + 1,261 (1224 1shot_s0) -> 35,300.
EA=11000; EB=10200; E5=15100; E1=35300
gpu_idle(){ [ "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader | wc -l)" -eq 0 ]; }
fits(){ local est=$1 name=$2; local end=$(( $(date +%s) + est ))
  if [ $end -gt $DEADLINE ]; then say "DEADLINE: $name not started (estimated end $(date -d @$end '+%m-%d %H:%M') > 12-30 06:00; estimate ${est}s)"; prog "$name：因時限未跑（預估結束 $(date -d @$end '+%m-%d %H:%M') > 12-30 06:00，預估 ${est} s）"; return 1; fi
  say "$name estimated end $(date -d @$end '+%m-%d %H:%M') (estimate ${est}s)"; return 0; }
pre(){ local w=0   # standing rule: GPU busy -> re-check every 10 min, at most 2 h, then stop and report
  until gpu_idle; do
    [ $w -ge 7200 ] && { say "GPU busy for 2 h before the next job -> driver stops"; prog "**GPU 連續 2 h 被占用 → driver 停止**（$(nvidia-smi --query-compute-apps=pid,process_name --format=csv,noheader | tr '\n' ' ')）"; exit 3; }
    [ $w -eq 0 ] && say "GPU busy before the next job: $(nvidia-smi --query-compute-apps=pid,process_name --format=csv,noheader | tr '\n' ' ') -> re-check every 10 min (max 2 h)"
    sleep 600; w=$(( w + 600 )); done
  [ -f logs/stage_1227.STOP ] && { say "STOP file -> stop"; prog "STOP 檔 -> driver 停止"; exit 0; }; }
watch(){ local P=$1 name=$2 dt_=${3:-30}; PK=0; MN=999999
  while kill -0 $P 2>/dev/null; do v_=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits); [ "$v_" -gt "$PK" ] && PK=$v_
    a_=$(free -m | awk '/Mem:/{print $7}'); [ "$a_" -lt "$MN" ] && MN=$a_
    sleep $dt_; done; }
ram_post(){ if [ "$MN" -lt 2048 ]; then
    say "RAM PAUSE after $1: host RAM available min ${MN} MiB < 2048 -> paused (rename logs/1227_RAM.PAUSE to resume)"
    prog "**RAM 暫停**：$1 執行中 host RAM available 最低 ${MN} MiB < 2048 → 此 job 後暫停（logs/1227_RAM.PAUSE）"
    touch logs/1227_RAM.PAUSE; while [ -f logs/1227_RAM.PAUSE ]; do sleep 60; done; say "resumed after RAM pause"; prog "RAM 暫停解除，繼續"; fi; }
csvrow(){ python - "$CSV" "$@" <<'PY'
import csv, os, sys
p = sys.argv[1]; H = ["run", "item", "shot", "seed", "kind", "accuracy", "ci95", "val@10000", "n_test_tasks", "exit", "wall_s", "nvidia_smi_peak_mib_30s", "host_ram_avail_min_mib", "source"]
new = not os.path.exists(p); w = csv.writer(open(p, "a", newline=""))
if new: w.writerow(H)
w.writerow(sys.argv[2:])
PY
}
hy_acc_train(){ grep -h "eval_record_1208" $2/$1/training_log.log 2>/dev/null | tail -1 | python -c "import sys, json; l=sys.stdin.read(); d=json.loads(l[l.find('{'):]) if l else None; print(f\"official {d['accuracy']:.3f} ± {d['ci95']:.3f}\" if d else 'no eval record')"; }
hy_acc_aligned(){ grep -h '"_type": "val_epoch"' $2/$1/val.log 2>/dev/null | tail -1 | python -c "import sys, json; l=sys.stdin.read(); d=json.loads(l[l.find('{'):]) if l else None; print(f\"aligned {100 - d['top1_err']:.3f}\" if d else 'no result')"; }
# hy NAME CFG KIND ITEM SHOT SEED [OUTROOT]
hy(){ local name=$1 cfg=$2 kind=$3 item=$4 shot=$5 seed=$6 ho=${7:-$HO}; pre; say "START $name ($cfg)"
  ( cd $HY && PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True $HPY runs/run.py --cfg $HC/$cfg ) > $N/hyrsm_1227_$name.out 2>&1 &
  local P=$! t0; t0=$(date +%s); watch $P $name; wait $P; local rc=$? dt=$(( $(date +%s) - t0 ))
  local res; if [ $kind = train ]; then res=$(hy_acc_train $name $ho); else res=$(hy_acc_aligned $name $ho); fi
  say "END $name exit=$rc wall=${dt}s ($(awk "BEGIN{printf \"%.2f\", $dt/3600}") h) nvidia-smi peak (30 s) ${PK} MiB; host RAM avail min ${MN} MiB; $res"
  local a=($res); csvrow "HyRSM_$name" "$item" "$shot" "$seed" "${a[0]}" "${a[1]}" "${a[3]}" "" 10000 $rc $dt $PK $MN "$ho/$name ($N/hyrsm_1227_$name.out; HyRSM $(git -C $HY rev-parse --short HEAD))"
  prog "$item $name：exit $rc，$res，wall ${dt} s，峰值 ${PK} MiB，RAM 最低 ${MN} MiB（driver log）"; $SYNC > logs/1227_sync_$name.txt 2>&1; ram_post $name; LAST_DT=$dt; return $rc; }
# hyi NAME ITEM SHOT SEED EST [OK]: train (final official eval) + aligned eval
hyi(){ local name=$1 item=$2 shot=$3 seed=$4 est=$5 ok=${6:-yes}
  [ "$ok" = yes ] || { say "SKIP $item $name (probe / verification not passed)"; prog "$item $name：跳過（probe 或 CPU 驗證未通過）"; return 0; }
  fits $est "$item $name" || return 0
  local t0; t0=$(date +%s)
  hy $name HyRSM_1227_$name.yaml train "$item" $shot $seed || { say "$name train failed -> aligned skipped"; return 0; }
  [ -f $HO/$name/last.pyth ] || { say "$name: no last.pyth -> aligned skipped"; return 0; }
  hy ${name}_aligned HyRSM_1227_${name}_aligned.yaml aligned "$item" $shot $seed
  ITEM_DT=$(( $(date +%s) - t0 )); return 0; }
val10k(){ python -c "import re; v=[float(re.match(r'Val \[10000/\d+\]: ([0-9.]+)', l).group(1)) for l in open('$1') if l.startswith('Val [10000/')]; print(v[-1] if v else '')"; }
okA(){ [ "$OKA" = yes ] && return 1; say "SKIP $1 (probe A not passed)"; prog "$1：跳過（probe A 未通過）"; return 0; }
# trx NAME ITEM SHOT SEED EST ARGS...
trx(){ local name=$1 item=$2 sh=$3 seed=$4 est=$5; shift 5
  fits $est "$item $name" || return 0
  pre; local ck=$R/${name}_$(date +%m%d_%H%M%S) out=logs/1227_${name}.log commit; commit=$(git rev-parse HEAD)
  { echo "commit: $commit"; echo "branch: $(git rev-parse --abbrev-ref HEAD)"; echo "args: $BASE $* --shot $sh --seed $seed -i 10020 --test_iters 10000 --num_test_tasks 10000 -c $ck";
    echo "host: $(hostname) $(nvidia-smi --query-gpu=name,driver_version --format=csv,noheader)"; } > $out
  say "START $item $name -> $ck (log $out)"
  python -u run.py $BASE "$@" --shot $sh --seed $seed -i 10020 --test_iters 10000 --num_test_tasks 10000 -c $ck >> $out 2>&1 &
  local P=$! t0; t0=$(date +%s); watch $P $name; wait $P; local rc=$? dt=$(( $(date +%s) - t0 ))
  local acc v; acc=$(python -c "import ast; r=[ast.literal_eval(l)['hmdb'] for l in open('$out') if l.startswith(\"{'hmdb'\")]; print(f\"{r[-1]['accuracy']:.3f} ± {r[-1]['confidence']:.3f}\" if r else 'no result')"); v=$(val10k $out)
  say "END $item $name exit=$rc wall=${dt}s ($(awk "BEGIN{printf \"%.2f\", $dt/3600}") h) nvidia-smi peak (30 s) ${PK} MiB; host RAM avail min ${MN} MiB; test $acc; val@10000 $v"
  local a=($acc); csvrow "$name" "$item" $sh $seed "test@10000" "${a[0]}" "${a[2]}" "$v" 10000 $rc $dt $PK $MN "$PWD/$out ($commit)"
  prog "$item $name：exit $rc，test $acc，val@10000 $v，wall ${dt} s，峰值 ${PK} MiB，RAM 最低 ${MN} MiB（log \`trx_baseline_vc/$out\`）"
  $SYNC > logs/1227_sync_$name.txt 2>&1; ram_post $name; LAST_DT=$dt; return 0; }
# ---------------------------------------------------------------------------------------------------------------------------------------
say "driver 1227 start (TRX $(git rev-parse --short HEAD) on $(git rev-parse --abbrev-ref HEAD), HyRSM $(git -C $HY rev-parse --short HEAD) on $(git -C $HY rev-parse --abbrev-ref HEAD)); waiting for PID $WAITPID"
while [ "$WAITPID" -gt 0 ] && kill -0 $WAITPID 2>/dev/null; do sleep 30; done
if [ -f logs/stage_1224.STOP ]; then mv logs/stage_1224.STOP logs/stage_1224.STOP.used_1227_$(date +%m%d%H%M%S); say "1224 driver gone; logs/stage_1224.STOP renamed"; fi
prog "1224 driver 結束；stage_1224.STOP 已改名收起；1227 driver 開始"
pre
[ -f $N/ram_flag.STOP ] && mv $N/ram_flag.STOP $N/ram_flag.STOP.used_$(date +%m%d%H%M%S)
setsid nohup $N/ram_flag.sh >/dev/null 2>&1 < /dev/null &
trap 'touch $N/ram_flag.STOP' EXIT
# step 0.2 GPU check
for k in s0_a s0_b s2 s0_noflag; do pre
  ( cd $HY && $HPY verify_1224/check20_wrap_1224.py $HC/HyRSM_1227_rng_$k.yaml $N/hyrsm_1227_rng_$k.json ) > $N/hyrsm_1227_rng_$k.out 2>&1 &
  P=$!; t0=$(date +%s); watch $P rng_$k 1; wait $P; rc_=$?; say "rng $k exit $rc_ wall $(( $(date +%s) - t0 ))s peak $PK MiB RAM min $MN MiB: $(grep '^CHECK20 done' $N/hyrsm_1227_rng_$k.out)"; ram_post rng_$k; done
( cd $HY && $HPY verify_1227/rng_compare_1227.py $N/hyrsm_1227_rng_s0_a.json $N/hyrsm_1227_rng_s0_b.json $N/hyrsm_1227_rng_s2.json $N/hyrsm_1227_rng_s0_noflag.json ) > reports/1227_rng_check.txt 2>&1
cat reports/1227_rng_check.txt | tee -a $Q > /dev/null; prog "第 0 步-2 GPU 檢查：$(tr '\n' ' ' < reports/1227_rng_check.txt)（reports/1227_rng_check.txt）"
# probes (1 s polling)
pre
python verify_1202/probe_run.py reports/1227_probe_A.json -- $BASE ${FA/--val_every 1000 --val_tasks 2000/--val_every 160 --val_tasks 100} --lr 1e-4 --shot 1 --seed 42 -i 321 --test_iters 320 --num_test_tasks 50 --print_freq 1 -c $HOME/trx_data/baseline_1202/probes/1227_A_$(date +%H%M%S) > logs/1227_probe_A.log 2>&1 &
P=$!; watch $P probe_A 1; wait $P; rc=$?; OKA=no; [ $rc -eq 0 ] && [ $PK -le $LIM ] && OKA=yes
say "PROBE A (TRX ts 2 3 + recipe + P + val 160x100, lr 1e-4) exit $rc peak $PK MiB = $(awk "BEGIN{printf \"%.3f\", $PK/1024}") GiB RAM min $MN; val evals $(grep -c '^Val' logs/1227_probe_A.log); pass $OKA"
prog "probe A：exit $rc，峰值 $PK MiB（$(awk "BEGIN{printf \"%.3f\", $PK/1024}") GiB），通過 $OKA"; ram_post probe_A
declare -A OKH
for k in 5shot_2p 5shot_2f 5shot_2q 1shot_2p; do pre
  ( cd $HY && $HPY verify_1208/probe_with_snapshot.py $HC/HyRSM_1227_probe_$k.yaml $N/hyrsm_1227_oom_probe_$k.pickle ) > $N/hyrsm_1227_probe_$k.out 2>&1 &
  P=$!; watch $P probe_$k 1; wait $P; rc=$?; OKH[$k]=no
  [ $rc -eq 0 ] && [ $PK -le $LIM ] && grep -q "PROBE_DONE ok" $N/hyrsm_1227_probe_$k.out && grep -q "^ALL PASS" $N/hyrsm_1227_L0_summary.txt && grep -q "^FORMULA PASS" $N/hyrsm_1227_L0_summary.txt && OKH[$k]=yes
  say "PROBE HyRSM $k exit $rc peak $PK MiB = $(awk "BEGIN{printf \"%.3f\", $PK/1024}") GiB RAM min $MN; pass ${OKH[$k]}"
  prog "probe HyRSM $k：exit $rc，峰值 $PK MiB（$(awk "BEGIN{printf \"%.3f\", $PK/1024}") GiB），通過 ${OKH[$k]}"; ram_post probe_$k; done
# stage 1
say "STAGE 1 start"
okA A1 || trx trx_hmdb_R_P_val_lr1e-4_1shot_s42_ts23 A1 1 42 $EA $FA --lr 1e-4; [ -n "$LAST_DT" ] && EA=$(( LAST_DT + 300 ))
hyi 5shot_2p_s42 E1 5 42 $E5 ${OKH[5shot_2p]}; [ -n "$ITEM_DT" ] && E5=$(( ITEM_DT + 300 ))
hyi 5shot_2f_s42 D 5 42 $E5 ${OKH[5shot_2f]}
hyi 5shot_2q_s42 F 5 42 $E5 ${OKH[5shot_2q]}
okA A4 || trx trx_hmdb_R_P_val_lr3e-4_1shot_s42_ts23 A4 1 42 $EA $FA --lr 3e-4
trx trx_hmdb_dagg_costemp_R_P_val_lr3e-5_1shot_s42_ts2 B 1 42 $EB $FL --lr 3e-5
say "STAGE 1 END"; prog "**階段一結束**"
# stage 2
say "STAGE 2 start"
hyi 1shot_s2_s42 E3 1 42 $E1 yes
hyi 1shot_2p_s42 E2 1 42 $E1 ${OKH[1shot_2p]}
say "STAGE 2 END"; prog "**階段二結束**"
# stage 3
say "STAGE 3 start"
okA A2 || trx trx_hmdb_R_P_val_lr1e-4_1shot_s43_ts23 A2 1 43 $EA $FA --lr 1e-4
okA A3 || trx trx_hmdb_R_P_val_lr1e-4_1shot_s44_ts23 A3 1 44 $EA $FA --lr 1e-4
for s in 43 44; do
  if fits $(( 2 * E5 )) "C s$s (step 0 + step 2)"; then hyi 5shot_s0_s$s C 5 $s $E5 yes; hyi 5shot_s2_s$s C 5 $s $E5 yes; fi
done
say "STAGE 3 END"; prog "**階段三結束**"
# stage 4
say "STAGE 4 start"
VA1=$(val10k logs/1227_trx_hmdb_R_P_val_lr1e-4_1shot_s42_ts23.log 2>/dev/null); VA4=$(val10k logs/1227_trx_hmdb_R_P_val_lr3e-4_1shot_s42_ts23.log 2>/dev/null)
if [ -n "$VA1" ] && [ -n "$VA4" ] && python -c "import sys; sys.exit(0 if $VA4 >= $VA1 + 1.0 else 1)"; then
  say "A4 val@10000 $VA4 >= A1 $VA1 + 1.0 -> TRX representative lr 3e-4; adding 3e-4 s43/s44"; prog "A4 val@10000 $VA4 ≥ A1 $VA1 + 1.0 → TRX 代表用 3e-4，加跑 3e-4 s43/s44"
  trx trx_hmdb_R_P_val_lr3e-4_1shot_s43_ts23 A-3e-4 1 43 $EA $FA --lr 3e-4
  trx trx_hmdb_R_P_val_lr3e-4_1shot_s44_ts23 A-3e-4 1 44 $EA $FA --lr 3e-4
else say "A4 val@10000 ${VA4:-none} < A1 ${VA1:-none} + 1.0 (or missing) -> TRX representative lr 1e-4"; prog "A4 val@10000 ${VA4:-無} < A1 ${VA1:-無} + 1.0 → TRX 代表用 1e-4（不加跑）"; fi
if fits $E1 "1224 7a (HyRSM 1-shot step 1b)"; then
  hy 1shot_s1b HyRSM_1224_1shot_s1b.yaml train 1224-7a 1 42 /home/ccwu/trx_data/hyrsm_1224 && [ -f /home/ccwu/trx_data/hyrsm_1224/1shot_s1b/last.pyth ] && \
    hy 1shot_s1b_aligned HyRSM_1224_1shot_s1b_aligned.yaml aligned 1224-7a 1 42 /home/ccwu/trx_data/hyrsm_1224
fi
say "STAGE 4 END"; touch $N/ram_flag.STOP; $SYNC > logs/1227_sync_final.txt 2>&1
prog "**階段四結束；driver 結束**"; say "driver finished"
