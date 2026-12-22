#!/bin/bash
# 1222 (deadline: every GPU job must END before 2026-12-23 06:30; a job whose estimated end (now + measured duration) is later is not started).
# Priority order: probes -> L1 (lr 1e-4) -> L3 (lr 1e-3) -> P4-43 -> P4-44 -> H5-0 (train + final official eval) -> H5-1 (same) -> H5-0 aligned -> H5-1 aligned.
# (Aligned HyRSM evaluations deferred after both H5 trainings so that H5-1 - H5-0 is available on the same (official) evaluation; recorded as a deviation.)
# TRX code: exp/valcurve-1217 @ 7fb2a5f (this worktree's run.py/model.py/video_reader.py are identical). HyRSM: hyrsm_1217_ladder @ exp/hyrsm-1222 (= 8c7f3a4 + configs).
# Estimates (measured): L 10,071-10,131 s (1221 C1-C3); P4 13,493 s (1215 P4); H5 train 8000 x 0.95 s (1217 E) + final eval ~3,700 s (1209b) + startup; aligned eval ~3,700 s.
cd "$(dirname "$0")/.."
source ~/miniconda3/etc/profile.d/conda.sh; conda activate trx; export OMP_NUM_THREADS=4
TB=~/Documents/work/trx_baseline; Q=logs/1222_driver.log; CSV=$TB/results_1222.csv; R=~/trx_data/baseline_1202/runs
N=~/Documents/work/hyrsm_1207_notes; SYNC=~/Documents/work/sync_records.sh; LIM=11264
HY=~/Documents/work/hyrsm_1217_ladder; HPY=~/Documents/work/hyrsm_1207_venv/bin/python; HC=configs/projects/hyrsm/hmdb51
DEADLINE=$(date -d "2026-12-23 06:30" +%s)
say(){ echo "$(date '+%F %T') $*" | tee -a $Q; }
BASE="--dataset hmdb --split 3 --scratch local --method resnet50 --way 5 --query_per_class 5 --query_per_class_test 1 --tasks_per_batch 16 -lr 0.001 --trans_linear_out_dim 1152 --seq_len 8 --img_size 224 --grad_ckpt --log_head_range"
FB="--delayed_agg --temp_set 2 --dagg_distance cos_temp --momentum 0.9 --weight_decay 5e-4 --lr_sched cosine --warmup 500 --sched_total 10000 --norm_meanstd --query_aug --val_every 1000 --val_tasks 2000"
FP="--delayed_agg --logit_temp 8.347884 --dagg_pool position_mean --temp_set 2 --norm_meanstd --query_aug"
gpu_idle(){ [ "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader | wc -l)" -eq 0 ]; }
fits(){ local est=$1 name=$2; local end=$(( $(date +%s) + est ))
  if [ $end -gt $DEADLINE ]; then say "DEADLINE: $name not started (estimated end $(date -d @$end '+%m-%d %H:%M') > 12-23 06:30; estimate ${est}s)"; return 1; fi
  say "$name estimated end $(date -d @$end '+%m-%d %H:%M') (estimate ${est}s)"; return 0; }
watch(){ local P=$1 name=$2; PK=0; MN=999999
  while kill -0 $P 2>/dev/null; do v_=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits); [ "$v_" -gt "$PK" ] && PK=$v_
    a_=$(free -m | awk '/Mem:/{print $7}'); [ "$a_" -lt "$MN" ] && MN=$a_
    other=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader | grep -v -w "$P" | tr '\n' ' ')
    [ -n "${other// }" ] && [ "$name" != "${name#H5}" ] || { [ -n "${other// }" ] && say "WARNING foreign GPU process(es) during $name: $other"; }
    sleep 30; done; }
say "driver 1222 start, TRX commit $(git rev-parse --short HEAD), HyRSM $(git -C $HY rev-parse --short HEAD)"
until gpu_idle; do sleep 30; done
[ -f $N/ram_flag.STOP ] && mv $N/ram_flag.STOP $N/ram_flag.STOP.used_$(date +%m%d%H%M%S)
setsid nohup $N/ram_flag.sh >/dev/null 2>&1 < /dev/null &
trap 'touch $N/ram_flag.STOP' EXIT   # stop the RAM logger on any exit (incl. deadline)
# probes (1 s polling)
python verify_1202/probe_run.py reports/1222_probe_L.json -- $BASE ${FB/--val_every 1000 --val_tasks 2000/--val_every 160 --val_tasks 100} --lr 1e-4 --shot 1 --seed 42 -i 321 --test_iters 320 --num_test_tasks 50 --print_freq 1 -c $HOME/trx_data/baseline_1202/probes/1222_L_$(date +%H%M%S) > logs/1222_probe_L.log 2>&1 &
P=$!; pk=0; while kill -0 $P 2>/dev/null; do v_=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits); [ "$v_" -gt "$pk" ] && pk=$v_; sleep 1; done; wait $P; rcL=$?
OKL=no; [ $rcL -eq 0 ] && [ $pk -le $LIM ] && OKL=yes
say "PROBE part1 (L setting, lr 1e-4, val every 160 x 100 tasks) exit $rcL nvidia-smi peak $pk MiB = $(awk "BEGIN{printf \"%.3f\", $pk/1024}") GiB; val evals $(grep -c '^Val' logs/1222_probe_L.log); pass $OKL"
( cd $HY && $HPY verify_1208/probe_with_snapshot.py $HC/HyRSM_1222_probe_H5_0.yaml $N/hyrsm_1222_oom_probe.pickle ) > $N/hyrsm_1222_probe_H5_0.out 2>&1 &
P=$!; pk=0; while kill -0 $P 2>/dev/null; do v_=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits); [ "$v_" -gt "$pk" ] && pk=$v_; sleep 1; done; wait $P; rcH=$?
OKH=no; [ $rcH -eq 0 ] && [ $pk -le $LIM ] && grep -q "PROBE_DONE ok" $N/hyrsm_1222_probe_H5_0.out && OKH=yes
say "PROBE part3 (HyRSM 5-shot step 0, 160 it + 50 test) exit $rcH nvidia-smi peak $pk MiB = $(awk "BEGIN{printf \"%.3f\", $pk/1024}") GiB; pass $OKH (step 1 probe 1217 E: 9,600 MiB)"
trx_run(){ local ok=$1 est=$2 name=$3 sh=$4 seed=$5; shift 5
  [ -f logs/stage_1222.STOP ] && { say "STOP file -> stop"; return 1; }
  [ $ok = yes ] || { say "SKIP $name (probe)"; return 0; }
  fits $est $name || return 1
  until gpu_idle; do sleep 30; done
  local ck=$R/${name}_$(date +%m%d_%H%M%S) out=logs/1222_${name}.log commit; commit=$(git rev-parse HEAD)
  { echo "commit: $commit"; echo "branch: $(git rev-parse --abbrev-ref HEAD)"; echo "args: $BASE $* --shot $sh --seed $seed -i 10020 --test_iters 10000 --num_test_tasks 10000 -c $ck";
    echo "host: $(hostname) $(nvidia-smi --query-gpu=name,driver_version --format=csv,noheader)"; } > $out
  say "START $name -> $ck (log $out)"
  python -u run.py $BASE "$@" --shot $sh --seed $seed -i 10020 --test_iters 10000 --num_test_tasks 10000 -c $ck >> $out 2>&1 &
  local P=$! t0; t0=$(date +%s); watch $P $name; wait $P; local rc=$? dt=$(( $(date +%s) - t0 ))
  say "END $name exit=$rc wall=${dt}s ($(awk "BEGIN{printf \"%.2f\", $dt/3600}") h) nvidia-smi peak (30 s) ${PK} MiB; host RAM avail min ${MN} MiB"
  if [ $rc -ne 0 ]; then say "run $name failed -> skipped"; $SYNC >/dev/null 2>&1; return 0; fi
  python verify_1202/append_result_1222.py $out $CSV $name $sh $seed $ck $commit $dt $PK >> $Q 2>&1 || say "append failed for $name"
  say "RESULT $name: test $(python -c "import ast; print([ast.literal_eval(l)['hmdb']['accuracy'] for l in open('$out') if l.startswith(\"{'hmdb'\")][-1])")"
  $SYNC > logs/1222_sync_$name.txt 2>&1; return 0; }
hy_run(){ local est=$1 name=$2 cfg=$3
  [ -f logs/stage_1222.STOP ] && { say "STOP file -> stop"; return 1; }
  fits $est $name || return 1
  until gpu_idle; do sleep 30; done
  say "START $name ($cfg)"
  ( cd $HY && PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True $HPY runs/run.py --cfg $HC/$cfg ) > $N/hyrsm_1222_$name.out 2>&1 &
  local P=$! t0; t0=$(date +%s); watch $P $name; wait $P; local rc=$? dt=$(( $(date +%s) - t0 ))
  say "END $name exit=$rc wall=${dt}s ($(awk "BEGIN{printf \"%.2f\", $dt/3600}") h) nvidia-smi peak (30 s) ${PK} MiB; host RAM avail min ${MN} MiB"
  $SYNC > logs/1222_sync_$name.txt 2>&1; return 0; }
trx_run $OKL 10200 trx_hmdb_dagg_costemp_R_P_val_lr1e-4_1shot_s42_ts2 1 42 $FB --lr 1e-4 || { say "deadline/stop -> wrap-up"; exit 0; }
trx_run $OKL 10200 trx_hmdb_dagg_costemp_R_P_val_lr1e-3_1shot_s42_ts2 1 42 $FB --lr 1e-3 || { say "deadline/stop -> wrap-up"; exit 0; }
trx_run yes 13600 trx_hmdb_dagg_tau8.347884_posmean_P_5shot_s43_ts2 5 43 $FP || { say "deadline/stop -> wrap-up"; exit 0; }
trx_run yes 13600 trx_hmdb_dagg_tau8.347884_posmean_P_5shot_s44_ts2 5 44 $FP || { say "deadline/stop -> wrap-up"; exit 0; }
if [ $OKH = yes ]; then
  hy_run 11700 H5_0 HyRSM_1222_H5_0.yaml || { say "deadline/stop -> wrap-up"; exit 0; }
  hy_run 11700 H5_1 HyRSM_1222_H5_1.yaml || { say "deadline/stop -> wrap-up"; exit 0; }
  [ -f /home/ccwu/trx_data/hyrsm_1222/H5_0/last.pyth ] && { hy_run 3800 H5_0_aligned HyRSM_1222_H5_0_aligned.yaml || { say "deadline/stop -> wrap-up"; exit 0; }; }
  [ -f /home/ccwu/trx_data/hyrsm_1222/H5_1/last.pyth ] && { hy_run 3800 H5_1_aligned HyRSM_1222_H5_1_aligned.yaml || { say "deadline/stop -> wrap-up"; exit 0; }; }
else say "SKIP H5-0/H5-1 (HyRSM probe)"; fi
touch $N/ram_flag.STOP; $SYNC > logs/1222_sync_final.txt 2>&1
say "driver finished"
