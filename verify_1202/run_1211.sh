#!/bin/bash
# 1211 premise check (1-shot 2x2) + 5-shot per-video aggregation. Branch exp/premise-1211. Everything below FIXED before any result.
# Training as 1202 baseline / 1207d: -i 10020 --test_iters 10000 --temp_set 2 3 (COMMON identical to run_1207d.sh minus the head flags).
# tau_nv = 4.634662 (reports/1211_tau_nv.txt: step-0 inputs/seeds, 1-shot, ts 2 3: norm_v range mean 27.5698299 / TRX 5.9486170 = 4.634662 > 2;
#          post-tau ratio 1.000000). Fixed, never recomputed.
# Per-video (--dagg_pool per_video_mean, reconstructed definition): class distance = mean over the K support videos of the bidirectional
#          mean-Hausdorff between the query tuple set and that ONE video's tuple set (pooled = one Hausdorff to all K videos' tuples).
# Runs:  a) 1-shot --delayed_agg_pure --logit_temp 3.016062, seeds 42 43 44
#        b) 1-shot --trx_norm_v --logit_temp 4.634662,       seeds 42 43 44
#        c) 5-shot --delayed_agg --logit_temp 8.347884 --dagg_pool per_video_mean, seed 42
# Paired controls (same seed): TRX 1-shot 50.728/52.736/52.732; module-1 (delayed_agg tau 8.347884) 1-shot 54.764/55.382/55.162;
#        c vs TRX 5-shot s42 74.078 and pooled delayed_agg 5-shot s42 72.752 (|diff| >= 0.3 = detectable).
# Verdicts: effective = mean of 3 paired diffs >= +1.0 AND all same sign; worse = mean <= -1.0; else indistinguishable.
#   pure - TRX | TRX+norm_v - TRX | module1 - pure ; interaction = (module1 - pure) - (TRX+norm_v - TRX), per seed and mean.
# Stops: bitwise verification failed -> skip dependent runs (a: V1,V3; b: V1,N1-N3; c: V1,V2,P2-P4), others continue;
#   probe (49 it + 50 test tasks, nvidia-smi 1 s) > 11264 MiB or failed -> skip that group; run exit != 0 -> skip, report, continue.
#   GPU busy before a job -> re-check every 10 min, max 2 h, then stop. STOP file logs/stage_1211.STOP; skip c only: logs/skip_1211c.
cd "$(dirname "$0")/.."
source ~/miniconda3/etc/profile.d/conda.sh; conda activate trx
STOP=logs/stage_1211.STOP; CSV=results_1211_premise.csv; Q=logs/1211_driver.log; LIM=11264
say(){ echo "$(date '+%F %T') $*" | tee -a $Q; }
COMMON="--dataset hmdb --split 3 --scratch local --method resnet50 --way 5 --query_per_class 5 --query_per_class_test 1 --tasks_per_batch 16 -lr 0.001 --trans_linear_out_dim 1152 --seq_len 8 --img_size 224 --temp_set 2 3 --grad_ckpt"
FA="--delayed_agg_pure --logit_temp 3.016062"; FB="--trx_norm_v --logit_temp 4.634662"; FC="--delayed_agg --logit_temp 8.347884 --dagg_pool per_video_mean"
gpu_wait(){ for i in $(seq 0 12); do used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits); apps=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader | wc -l)
  [ "$used" -lt 300 ] && [ "$apps" -eq 0 ] && return 0; [ $i -eq 12 ] && break; say "GPU busy ($used MiB, $apps apps), re-check in 10 min"; sleep 600; done; return 1; }
vpass(){ local ok=1; for k in "$@"; do for s in 1 5; do f=reports/1211_verify_${s}shot.txt; [ $k = P2 ] && [ $s = 5 ] && continue; [ $k = P3 ] && [ $s = 1 ] && continue
  grep -q "^$k .*: PASS" $f || { say "verification $k (${s}-shot) not PASS"; ok=0; }; done; done; [ $ok = 1 ]; }
probe(){  # name shot flags -> PROBE_OK
  local name=$1 shot=$2; shift 2; PROBE_OK=no
  gpu_wait || { say "GPU busy > 2 h before probe $name -> stop"; exit 2; }
  python verify_1202/probe_run.py reports/1211_probe_$name.json -- $COMMON "$@" --shot $shot --seed 42 -i 49 --test_iters 48 --num_test_tasks 50 --print_freq 1 \
    -c ~/trx_data/baseline_1202/probes/1211_${name}_$(date +%H%M%S) > logs/1211_probe_$name.log 2>&1 &
  local P=$! pk=0; while kill -0 $P 2>/dev/null; do v=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits); [ "$v" -gt "$pk" ] && pk=$v; sleep 1; done
  wait $P; local rc=$?
  [ $rc -eq 0 ] && [ $pk -le $LIM ] && grep -q "RESULT" logs/1211_probe_$name.log && PROBE_OK=yes
  say "PROBE $name exit=$rc nvidia-smi peak ${pk} MiB = $(awk "BEGIN{printf \"%.3f\", $pk/1024}") GiB; $(python -c "import json; d=json.load(open('reports/1211_probe_$name.json')); print(f\"train_task ms median {d['train_task_ms_median_excl_first']:.0f}, torch max allocated {d['max_memory_allocated_GiB']:.3f} GiB\")" 2>/dev/null); pass: $PROBE_OK"
}
run_one(){  # name shot seed flags... -> ACC (empty if skipped/failed)
  local name=$1 shot=$2 seed=$3; shift 3; ACC=""
  [ -f "$STOP" ] && { say "STOP file -> stop before $name"; exit 0; }
  [ "$(git status --porcelain -uno | wc -l)" -ne 0 ] && { say "working tree dirty -> abort"; exit 3; }
  gpu_wait || { say "GPU busy > 2 h before $name -> stop"; exit 2; }
  local ck=~/trx_data/baseline_1202/runs/${name}_$(date +%m%d_%H%M%S) out=logs/1211_${name}.log commit=$(git rev-parse HEAD)
  { echo "commit: $commit"; echo "branch: $(git rev-parse --abbrev-ref HEAD)"; echo "args: $COMMON $* -i 10020 --test_iters 10000 --num_test_tasks 10000 --shot $shot --seed $seed -c $ck";
    echo "data: $(readlink -f ~/trx_data/baseline_1202/video_datasets/data/hmdb51_256q5.zip) $(stat -c '%s %y' ~/trx_data/baseline_1202/video_datasets/data/hmdb51_256q5.zip)";
    echo "grad_ckpt: on (6 chunks, all checkpointed, BN frozen in recompute); temp_set: 2 3"; echo "host: $(hostname) $(nvidia-smi --query-gpu=name,driver_version --format=csv,noheader)"; } > $out
  say "START $name -> $ck (log $out)"
  python -u run.py $COMMON "$@" -i 10020 --test_iters 10000 --num_test_tasks 10000 --shot $shot --seed $seed -c $ck >> $out 2>&1 &
  local P=$! pk=0 t0=$(date +%s)
  while kill -0 $P 2>/dev/null; do
    v=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits); [ "$v" -gt "$pk" ] && pk=$v
    other=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader | grep -v -w "$P" | tr '\n' ' ')
    [ -n "${other// }" ] && say "WARNING foreign GPU process(es) during $name: $other"
    sleep 30
  done
  wait $P; local rc=$? dt=$(( $(date +%s) - t0 ))
  say "END $name exit=$rc wall=${dt}s ($(awk "BEGIN{printf \"%.2f\", $dt/3600}") h) nvidia-smi peak (30 s polling) ${pk} MiB"
  [ $rc -ne 0 ] && { say "run $name failed -> skipped (reported), continue"; return; }
  python verify_1202/append_result_1211.py $out $CSV $name $shot $seed $ck $commit $dt $pk >> $Q 2>&1 || { say "append failed for $name -> skipped"; return; }
  ACC=$(python -c "import ast; print([ast.literal_eval(l)['hmdb']['accuracy'] for l in open('$out') if l.startswith(\"{'hmdb'\")][-1])")
  say "RESULT $name: acc=$ACC"
}
say "driver 1211 start, commit $(git rev-parse --short HEAD)"
[ -n "$(git diff 0184584 HEAD -- model.py)" ] && { say "model.py changed since the verified commit 0184584 -> abort"; exit 3; }
GA=no; GB=no; GC=no
vpass V1 V3 && GA=yes; vpass V1 N1 N2 N3 && GB=yes; vpass V1 V2 P2 P3 P4 && GC=yes
say "verification gates: a=$GA b=$GB c=$GC"
[ $GA = yes ] && { probe pure1 1 $FA; GA=$PROBE_OK; }
[ $GB = yes ] && { probe nv1 1 $FB; GB=$PROBE_OK; }
[ $GC = yes ] && { probe pv5 5 $FC; GC=$PROBE_OK; }
say "after probes: a=$GA b=$GB c=$GC"
declare -A A B
for s in 42 43 44; do [ $GA = yes ] && { run_one trx_hmdb_dpure_tau3.016062_1shot_s${s}_ts23 1 $s $FA; A[$s]=$ACC; }; done
for s in 42 43 44; do [ $GB = yes ] && { run_one trx_hmdb_normv_tau4.634662_1shot_s${s}_ts23 1 $s $FB; B[$s]=$ACC; }; done
python - "${A[42]}" "${A[43]}" "${A[44]}" "${B[42]}" "${B[43]}" "${B[44]}" <<'PY' | tee -a $Q
import statistics as st, sys
v = [float(x) if x else None for x in sys.argv[1:]]; P, N = v[:3], v[3:]
T = [50.728, 52.736, 52.732]; M = [54.764, 55.382, 55.162]
def rule(name, x, y):
    if None in x or None in y: print(f"RULE {name}: incomplete (missing runs) -> no verdict"); return None
    d = [a - b for a, b in zip(x, y)]; m = st.mean(d); same = all(t > 0 for t in d) or all(t < 0 for t in d)
    vd = "effective" if (m >= 1.0 and same) else ("worse" if m <= -1.0 else "indistinguishable")
    print(f"RULE {name}: paired diffs s42/s43/s44 = {[round(t, 4) for t in d]} mean={m:.4f} sd={st.stdev(d):.4f} same_sign={same} -> {vd}"); return d
for nm, c in (("TRX", T), ("pure", P), ("TRX+norm_v", N), ("module1", M)):
    print(f"CELL {nm}: " + (f"{[round(t, 3) for t in c]} mean={st.mean(c):.4f} sd={st.stdev(c):.4f}" if None not in c else f"{c} incomplete"))
d1 = rule("pure - TRX", P, T); d2 = rule("TRX+norm_v - TRX", N, T); d3 = rule("module1 - pure", M, P)
if d2 and d3:
    it = [a - b for a, b in zip(d3, d2)]
    print(f"INTERACTION (module1 - pure) - (TRX+norm_v - TRX) per seed = {[round(t, 4) for t in it]} mean={st.mean(it):.4f}")
PY
[ -f logs/skip_1211c ] && { say "skip_1211c -> c skipped"; GC=no; }
if [ $GC = yes ]; then
  run_one trx_hmdb_dagg_tau8.347884_pervideo_5shot_s42_ts23 5 42 $FC
  [ -n "$ACC" ] && say "RULE c: vs TRX 74.078 diff=$(python -c "print(round($ACC-74.078,4))") detectable=$(python -c "print(abs($ACC-74.078)>=0.3)"); vs pooled 72.752 diff=$(python -c "print(round($ACC-72.752,4))") detectable=$(python -c "print(abs($ACC-72.752)>=0.3)")"
fi
say "driver finished"
