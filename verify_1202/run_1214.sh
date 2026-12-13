#!/bin/bash
# 1214 head-scale alignment. Branch exp/headscale-1214 (from 4eae851). FIXED before any result.
# Gates: reports/1214_verify_{1,5}shot.txt ALL PASS (O1 flags off == 4eae851, O2, B1, B2) else no B1/B2 runs; probes (49 it + 50 test, 1 s polling)
#   > 11264 MiB or failed -> skip that run. Run exit != 0 -> skip, report, continue. GPU busy -> 10 min re-checks, max 2 h, then stop.
# A4 diagnostics (GPU, first 1000 test tasks of M1 M2 M4 M6) first. All new runs: --log_head_range (per-head range every 1000 tasks).
# 1 5-shot ts 2 3 position_mean + --head_scale_ema s42   2 5-shot ts 2 3 position_mean + --ln_no_affine s42   (controls 72.888 / 74.318 / TRX 74.078)
# 3 5-shot ts 2 position_mean s43 (controls TRX s43 74.156; position_mean ts2 s42 74.318)
# 4-6 1-shot ts 2 module-1 (pooled, tau 8.347884) s42 43 44 (controls TRX 50.728/52.736/52.732; module-1 ts23 54.764/55.382/55.162)
# 7-9 1-shot ts 2 3 module-1 + B (the one of #1/#2 that is >= 72.888 + 0.3; both -> higher; none -> skip), s42 43 44 (controls as 4-6)
# Rules: 5-shot |diff| >= 0.3 detectable; "triples can stay" = #1 or #2 >= 74.018. 1-shot: effective = mean paired diff >= +1.0 and all same sign;
#   worse = mean <= -1.0; else indistinguishable (#4-6 vs TRX, vs module-1 ts23; #7-9 vs TRX, vs module-1 ts23). STOP: logs/stage_1214.STOP
cd "$(dirname "$0")/.."
source ~/miniconda3/etc/profile.d/conda.sh; conda activate trx
STOP=logs/stage_1214.STOP; CSV=results_1214_headscale.csv; Q=logs/1214_driver.log; LIM=11264; N=~/Documents/work/hyrsm_1207_notes; R=~/trx_data/baseline_1202/runs
say(){ echo "$(date '+%F %T') $*" | tee -a $Q; }
COMMON="--dataset hmdb --split 3 --scratch local --method resnet50 --way 5 --query_per_class 5 --query_per_class_test 1 --tasks_per_batch 16 -lr 0.001 --trans_linear_out_dim 1152 --seq_len 8 --img_size 224 --grad_ckpt --delayed_agg --logit_temp 8.347884 --log_head_range"
PM="--dagg_pool position_mean"
gpu_wait(){ for i in $(seq 0 12); do used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits); apps=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader | wc -l)
  [ "$used" -lt 300 ] && [ "$apps" -eq 0 ] && return 0; [ $i -eq 12 ] && break; say "GPU busy ($used MiB, $apps apps), re-check in 10 min"; sleep 600; done; return 1; }
declare -A POK
probe(){  # key shot flags...
  local k=$1 shot=$2; shift 2; POK[$k]=no
  gpu_wait || { say "GPU busy > 2 h before probe $k -> stop"; exit 2; }
  python verify_1202/probe_run.py reports/1214_probe_$k.json -- $COMMON "$@" --shot $shot --seed 42 -i 49 --test_iters 48 --num_test_tasks 50 --print_freq 1 -c $HOME/trx_data/baseline_1202/probes/1214_${k}_$(date +%H%M%S) > logs/1214_probe_$k.log 2>&1 &
  local P=$! pk=0 mn=999999; while kill -0 $P 2>/dev/null; do v=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits); [ "$v" -gt "$pk" ] && pk=$v; a=$(free -m | awk '/Mem:/{print $7}'); [ "$a" -lt "$mn" ] && mn=$a; sleep 1; done
  wait $P; local rc=$?
  [ $rc -eq 0 ] && [ $pk -le $LIM ] && grep -q RESULT logs/1214_probe_$k.log && POK[$k]=yes
  say "PROBE $k exit=$rc nvidia-smi peak ${pk} MiB = $(awk "BEGIN{printf \"%.3f\", $pk/1024}") GiB; host RAM avail min ${mn} MiB; $(python -c "import json; d=json.load(open('reports/1214_probe_$k.json')); print(f\"train_task ms median {d['train_task_ms_median_excl_first']:.0f}\")" 2>&1 | tail -1); pass: ${POK[$k]}"
}
run_one(){  # probe-key name shot seed flags... -> ACC
  local k=$1 name=$2 shot=$3 seed=$4; shift 4; ACC=""
  [ -f "$STOP" ] && { say "STOP file -> stop before $name"; exit 0; }
  [ "${POK[$k]}" = yes ] || { say "SKIP $name (probe $k not passed)"; return; }
  [ "$(git status --porcelain -uno | wc -l)" -ne 0 ] && { say "working tree dirty -> abort"; exit 3; }
  gpu_wait || { say "GPU busy > 2 h before $name -> stop"; exit 2; }
  local ck=$R/${name}_$(date +%m%d_%H%M%S) out=logs/1214_${name}.log commit=$(git rev-parse HEAD)
  { echo "commit: $commit"; echo "branch: $(git rev-parse --abbrev-ref HEAD)"; echo "args: $COMMON $* --shot $shot --seed $seed -i 10020 --test_iters 10000 --num_test_tasks 10000 -c $ck";
    echo "data: $(readlink -f ~/trx_data/baseline_1202/video_datasets/data/hmdb51_256q5.zip) $(stat -c '%s %y' ~/trx_data/baseline_1202/video_datasets/data/hmdb51_256q5.zip)";
    echo "grad_ckpt: on (6 chunks, all checkpointed, BN frozen in recompute)"; echo "host: $(hostname) $(nvidia-smi --query-gpu=name,driver_version --format=csv,noheader)"; } > $out
  say "START $name -> $ck (log $out)"
  python -u run.py $COMMON "$@" --shot $shot --seed $seed -i 10020 --test_iters 10000 --num_test_tasks 10000 -c $ck >> $out 2>&1 &
  local P=$! pk=0 mn=999999 t0=$(date +%s)
  while kill -0 $P 2>/dev/null; do
    v=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits); [ "$v" -gt "$pk" ] && pk=$v; a=$(free -m | awk '/Mem:/{print $7}'); [ "$a" -lt "$mn" ] && mn=$a
    other=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader | grep -v -w "$P" | tr '\n' ' '); [ -n "${other// }" ] && say "WARNING foreign GPU process(es) during $name: $other"
    sleep 30
  done
  wait $P; local rc=$? dt=$(( $(date +%s) - t0 ))
  say "END $name exit=$rc wall=${dt}s ($(awk "BEGIN{printf \"%.2f\", $dt/3600}") h) nvidia-smi peak (30 s) ${pk} MiB; host RAM avail min (30 s) ${mn} MiB"
  [ $rc -ne 0 ] && { say "run $name failed -> skipped (reported)"; return; }
  python verify_1202/append_result_1214.py $out $CSV $name $shot $seed $ck $commit $dt $pk >> $Q 2>&1 || { say "append failed for $name"; return; }
  ACC=$(python -c "import ast; print([ast.literal_eval(l)['hmdb']['accuracy'] for l in open('$out') if l.startswith(\"{'hmdb'\")][-1])")
  say "RESULT $name: acc=$ACC"
}
d5(){ say "RULE $1: $(python -c "a=$2; print('; '.join(f'vs {n} {c}: diff {a-c:+.4f} detectable {abs(a-c)>=0.3}' for n,c in [$3]))")"; }
say "driver 1214 start, commit $(git rev-parse --short HEAD)"
GB=yes; for f in reports/1214_verify_1shot.txt reports/1214_verify_5shot.txt; do grep -q "^ALL PASS" $f || GB=no; done
say "verification gate (O1 O2 B1 B2): $GB"
[ -f $N/ram_flag.STOP ] && mv $N/ram_flag.STOP $N/ram_flag.STOP.used_$(date +%m%d%H%M%S); setsid nohup $N/ram_flag.sh >/dev/null 2>&1 < /dev/null &
for spec in "M1 logs/1202_stage5_trx_hmdb_5shot_s42.log $R/trx_hmdb_5shot_s42_1203_035349" "M2 logs/1207d_trx_hmdb_dagg_tau8.347884_5shot_s42_ts23.log $R/trx_hmdb_dagg_tau8.347884_5shot_s42_ts23_1208_075959" \
            "M4 logs/1213_trx_hmdb_dagg_tau8.347884_posmean_5shot_s42_ts23.log $R/trx_hmdb_dagg_tau8.347884_posmean_5shot_s42_ts23_1213_103947" "M6 logs/1207d_trx_hmdb_dagg_tau8.347884_1shot_s42_ts23.log $R/trx_hmdb_dagg_tau8.347884_1shot_s42_ts23_1208_013701"; do
  set -- $spec; gpu_wait || { say "GPU busy > 2 h -> stop"; exit 2; }
  python verify_1202/diag_heads_1214.py $1 $2 $3 1000 > logs/1214_diag_$1.log 2>&1; say "DIAG $1 exit=$? (logs/1214_diag_$1.log)"; grep -E "^(WEIGHTS|GEOM|LOGITS)" logs/1214_diag_$1.log | tee -a $Q
done
[ $GB = yes ] && { probe hs5 5 $PM --temp_set 2 3 --head_scale_ema; probe ln5 5 $PM --temp_set 2 3 --ln_no_affine; probe hs1 1 --temp_set 2 3 --head_scale_ema; probe ln1 1 --temp_set 2 3 --ln_no_affine; }
probe pm5ts2 5 $PM --temp_set 2; probe dg1ts2 1 --temp_set 2
run_one hs5 trx_hmdb_dagg_tau8.347884_posmean_hsema_5shot_s42_ts23 5 42 $PM --temp_set 2 3 --head_scale_ema; A1=$ACC
[ -n "$A1" ] && d5 "#1 B1" $A1 "('pm ts23',72.888),('pm ts2',74.318),('TRX',74.078)"
run_one ln5 trx_hmdb_dagg_tau8.347884_posmean_lnnoaff_5shot_s42_ts23 5 42 $PM --temp_set 2 3 --ln_no_affine; A2=$ACC
[ -n "$A2" ] && d5 "#2 B2" $A2 "('pm ts23',72.888),('pm ts2',74.318),('TRX',74.078)"
say "RULE triples-can-stay (#1 or #2 >= 74.018): #1=${A1:-none} #2=${A2:-none} -> $(python -c "v=[x for x in ['$A1','$A2'] if x]; print(any(float(x)>=74.018 for x in v))")"
run_one pm5ts2 trx_hmdb_dagg_tau8.347884_posmean_5shot_s43_ts2 5 43 $PM --temp_set 2; A3=$ACC
[ -n "$A3" ] && d5 "#3 ts2 s43" $A3 "('TRX s43',74.156),('pm ts2 s42 (different seed)',74.318)"
declare -A G
for s in 42 43 44; do run_one dg1ts2 trx_hmdb_dagg_tau8.347884_1shot_s${s}_ts2 1 $s --temp_set 2; G[$s]=$ACC; done
SEL=$(python -c "
c=[(float(a),n) for a,n in [('$A1','hs'),('$A2','ln')] if a and float(a)>=72.888+0.3]
print(max(c)[1] if c else 'none')")
say "SELECT #7-9 balance: $SEL (#1=${A1:-none} #2=${A2:-none}; needs >= 73.188)"
declare -A H
if [ "$SEL" = hs ]; then for s in 42 43 44; do run_one hs1 trx_hmdb_dagg_tau8.347884_hsema_1shot_s${s}_ts23 1 $s --temp_set 2 3 --head_scale_ema; H[$s]=$ACC; done
elif [ "$SEL" = ln ]; then for s in 42 43 44; do run_one ln1 trx_hmdb_dagg_tau8.347884_lnnoaff_1shot_s${s}_ts23 1 $s --temp_set 2 3 --ln_no_affine; H[$s]=$ACC; done
else say "#7-9 skipped (neither #1 nor #2 >= 73.188)"; fi
python - "${G[42]}" "${G[43]}" "${G[44]}" "${H[42]}" "${H[43]}" "${H[44]}" <<'PY' | tee -a $Q
import statistics as st, sys
v = [float(x) if x else None for x in sys.argv[1:]]; G, H = v[:3], v[3:]
T = [50.728, 52.736, 52.732]; M = [54.764, 55.382, 55.162]
def rule(name, x, y):
    if None in x: print(f"RULE {name}: incomplete -> no verdict"); return
    d = [a - b for a, b in zip(x, y)]; m = st.mean(d); same = all(t > 0 for t in d) or all(t < 0 for t in d)
    print(f"RULE {name}: paired diffs s42/s43/s44 = {[round(t, 4) for t in d]} mean={m:.4f} sd={st.stdev(d):.4f} same_sign={same} -> " + ("effective" if (m >= 1.0 and same) else "worse" if m <= -1.0 else "indistinguishable"))
for n, c in (("1-shot ts2 module-1", G), ("1-shot ts23 module-1 + B", H)):
    print(f"CELL {n}: " + (f"{c} mean={st.mean(c):.4f} sd={st.stdev(c):.4f}" if None not in c else f"{c} incomplete"))
rule("#4-6 ts2 vs TRX", G, T); rule("#4-6 ts2 vs module-1 ts23", G, M); rule("#7-9 +B vs TRX", H, T); rule("#7-9 +B vs module-1 ts23", H, M)
PY
touch $N/ram_flag.STOP
say "driver finished"
