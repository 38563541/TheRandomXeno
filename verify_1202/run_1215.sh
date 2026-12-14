#!/bin/bash
# 1215 (worktree trx_baseline_pl, branch exp/pipeline-1215). FIXED before any result.
# 0) Wait for the 1214 driver (trx_baseline/logs/1214_driver.log "driver finished"); if it ends without that line -> stop and report.
# 1) CPU verification (after 1214, so the 2 GB-per-instance dataset / CPU activations do not compete with a training run):
#    V1a model == 11529e0 + S2 (1-shot position_mean == pooled) [verify_1215_cpu.py model]; V1b data path flags off == 11529e0, V3, V4
#    [verify_1215_cpu.py data]; V2 episode IDs flags off vs +P (1-shot, 5-shot; train first 1000, test 10000) [v2_episodes_1215.py].
#    Gate for P1-P4: V1a, V1b, V2, V3 all PASS. R1 (and R2 if needed) run regardless.
# 2) V5 probes (49 it + 50 test, nvidia-smi 1 s) for P1-P4 and R1; > 11264 MiB or failure -> skip that run.
# 3) Runs: [R2 1-shot pooled ts2 s44 only if 1214 #6 has no result] P1 TRX ts23 +P 1-shot s42; P2 main 1-shot (pooled ts2) +P s42;
#    R1 main 5-shot (position_mean ts2) s44; P3 TRX ts23 +P 5-shot s42; P4 main 5-shot +P s42. +P = --norm_meanstd --query_aug.
# Rules: main setting 3 seeds vs TRX ts23 same seed (5-shot 74.078/74.156/74.062; 1-shot 50.728/52.736/52.732): 5-shot effective = mean >= +0.3
#   and same sign; 1-shot effective = mean >= +1.0 and same sign. Pipeline 1-shot: P1 - 50.728 >= +3.0 large, <= +1.0 small, else uncertain
#   (suggest s43); method gap (P2 - P1) vs +3.386. 5-shot: P3 - 74.078, (P4 - P3) vs +0.240; |diff| >= 0.3 detectable. STOP: logs/stage_1215.STOP
cd "$(dirname "$0")/.."
source ~/miniconda3/etc/profile.d/conda.sh; conda activate trx
TB=~/Documents/work/trx_baseline; STOP=logs/stage_1215.STOP; CSV=$TB/results_1215_pipeline.csv; Q=logs/1215_driver.log; LIM=11264; R=~/trx_data/baseline_1202/runs; N=~/Documents/work/hyrsm_1207_notes
say(){ echo "$(date '+%F %T') $*" | tee -a $Q; }
BASE="--dataset hmdb --split 3 --scratch local --method resnet50 --way 5 --query_per_class 5 --query_per_class_test 1 --tasks_per_batch 16 -lr 0.001 --trans_linear_out_dim 1152 --seq_len 8 --img_size 224 --grad_ckpt --log_head_range"
TRX="--temp_set 2 3"; M1S="--delayed_agg --logit_temp 8.347884 --temp_set 2"; M5S="--delayed_agg --logit_temp 8.347884 --dagg_pool position_mean --temp_set 2"; P="--norm_meanstd --query_aug"
gpu_wait(){ for i in $(seq 0 12); do used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits); apps=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader | wc -l)
  [ "$used" -lt 300 ] && [ "$apps" -eq 0 ] && return 0; [ $i -eq 12 ] && break; say "GPU busy ($used MiB, $apps apps), re-check in 10 min"; sleep 600; done; return 1; }
say "driver 1215 start, commit $(git rev-parse --short HEAD); waiting for the 1214 driver"
while ! grep -q "driver finished" $TB/logs/1214_driver.log; do
  if ! pgrep -f "verify_1202/run_1214.sh" >/dev/null; then sleep 5; grep -q "driver finished" $TB/logs/1214_driver.log && break; say "1214 driver ended WITHOUT 'driver finished' -> stop (report)"; exit 9; fi
  sleep 300
done
say "1214 driver finished: $(grep 'driver finished' $TB/logs/1214_driver.log | tail -1 | cut -c1-19)"
[ "$(git status --porcelain -uno | wc -l)" -ne 0 ] && { say "working tree dirty -> abort"; exit 3; }
[ -f $N/ram_flag.STOP ] && mv $N/ram_flag.STOP $N/ram_flag.STOP.used_$(date +%m%d%H%M%S); setsid nohup $N/ram_flag.sh >/dev/null 2>&1 < /dev/null &
export OMP_NUM_THREADS=4
python verify_1202/verify_1215_cpu.py model > reports/1215_verify_cpu_model.txt 2>&1; say "CPU verification model part exit $?: $(grep -E '^(V1a|S2)' reports/1215_verify_cpu_model.txt | sed 's/  .*//' | tr '\n' ' ')"
python verify_1202/verify_1215_cpu.py data > reports/1215_verify_cpu_data.txt 2>&1; say "CPU verification data part exit $?: $(grep -E '^(V1b|V3|V4)' reports/1215_verify_cpu_data.txt | sed 's/  .*//' | tr '\n' ' ')"
for spec in "1off 1" "1P 1 $P" "5off 5" "5P 5 $P"; do set -- $spec; k=$1 sh=$2; shift 2
  python verify_1202/v2_episodes_1215.py $k reports/1215_V2_$k.json.gz $BASE $TRX --shot $sh --seed 42 $@ > logs/1215_V2_$k.log 2>&1; say "V2 $k exit $?: $(grep '^V2' logs/1215_V2_$k.log)"; done
python - <<'PY' | tee -a $Q
import gzip, json
ok = True
for s in (1, 5):
    a = json.load(gzip.open(f"reports/1215_V2_{s}off.json.gz", "rt")); b = json.load(gzip.open(f"reports/1215_V2_{s}P.json.gz", "rt"))
    te = sum(x == y for x, y in zip(a["test10000"], b["test10000"])); tr = sum(x == y for x, y in zip(a["train_first1000"], b["train_first1000"]))
    good = te == 10000 == len(a["test10000"]) and tr == 1000 == len(a["train_first1000"]) and a["post_init_torch_rng"] == b["post_init_torch_rng"]
    ok &= good
    print(f"V2 {s}-shot off vs +P: identical test tasks {te}/10000, train tasks {tr}/1000, post-init RNG equal {a['post_init_torch_rng'] == b['post_init_torch_rng']}; "
          f"first train task support sha {a['first_train_task_support_sha']}/{b['first_train_task_support_sha']} query sha {a['first_train_task_query_sha']}/{b['first_train_task_query_sha']} -> {'PASS' if good else 'FAIL'}")
print(f"V2 {'PASS' if ok else 'FAIL'}")
PY
GP=yes
grep -q "^V1a model == 11529e0: PASS" reports/1215_verify_cpu_model.txt || GP=no
grep -q "^V1b data path flags off == 11529e0: PASS" reports/1215_verify_cpu_data.txt || GP=no
grep -q "^V3 --query_aug: PASS" reports/1215_verify_cpu_data.txt || GP=no
grep -q "^V2 PASS" $Q || GP=no
say "gate for P1-P4 (V1a V1b V2 V3): $GP"
declare -A POK
probe(){ local k=$1 shot=$2; shift 2; POK[$k]=no
  gpu_wait || { say "GPU busy > 2 h before probe $k -> stop"; exit 2; }
  python verify_1202/probe_run.py reports/1215_probe_$k.json -- $BASE "$@" --shot $shot --seed 42 -i 49 --test_iters 48 --num_test_tasks 50 --print_freq 1 -c $HOME/trx_data/baseline_1202/probes/1215_${k}_$(date +%H%M%S) > logs/1215_probe_$k.log 2>&1 &
  local PP=$! pk=0 mn=999999; while kill -0 $PP 2>/dev/null; do v=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits); [ "$v" -gt "$pk" ] && pk=$v; a=$(free -m | awk '/Mem:/{print $7}'); [ "$a" -lt "$mn" ] && mn=$a; sleep 1; done
  wait $PP; local rc=$?; [ $rc -eq 0 ] && [ $pk -le $LIM ] && grep -q RESULT logs/1215_probe_$k.log && POK[$k]=yes
  say "PROBE $k exit=$rc nvidia-smi peak ${pk} MiB = $(awk "BEGIN{printf \"%.3f\", $pk/1024}") GiB; host RAM avail min ${mn} MiB; $(python -c "import json; d=json.load(open('reports/1215_probe_$k.json')); print(f\"train_task ms median {d['train_task_ms_median_excl_first']:.0f}\")" 2>&1 | tail -1); pass: ${POK[$k]}"; }
run_one(){ local k=$1 name=$2 shot=$3 seed=$4; shift 4; ACC=""
  [ -f "$STOP" ] && { say "STOP file -> stop before $name"; exit 0; }
  [ "${POK[$k]}" = yes ] || { say "SKIP $name (probe $k not passed / not run)"; return; }
  [ "$(git status --porcelain -uno | wc -l)" -ne 0 ] && { say "working tree dirty -> abort"; exit 3; }
  gpu_wait || { say "GPU busy > 2 h before $name -> stop"; exit 2; }
  local ck=$R/${name}_$(date +%m%d_%H%M%S) out=logs/1215_${name}.log commit=$(git rev-parse HEAD)
  { echo "commit: $commit"; echo "branch: $(git rev-parse --abbrev-ref HEAD)"; echo "args: $BASE $* --shot $shot --seed $seed -i 10020 --test_iters 10000 --num_test_tasks 10000 -c $ck";
    echo "data: $(readlink -f ~/trx_data/baseline_1202/video_datasets/data/hmdb51_256q5.zip) $(stat -c '%s %y' ~/trx_data/baseline_1202/video_datasets/data/hmdb51_256q5.zip)";
    echo "grad_ckpt: on (6 chunks, all checkpointed, BN frozen in recompute)"; echo "host: $(hostname) $(nvidia-smi --query-gpu=name,driver_version --format=csv,noheader)"; } > $out
  say "START $name -> $ck (log $out)"
  python -u run.py $BASE "$@" --shot $shot --seed $seed -i 10020 --test_iters 10000 --num_test_tasks 10000 -c $ck >> $out 2>&1 &
  local PP=$! pk=0 mn=999999 t0=$(date +%s)
  while kill -0 $PP 2>/dev/null; do v=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits); [ "$v" -gt "$pk" ] && pk=$v; a=$(free -m | awk '/Mem:/{print $7}'); [ "$a" -lt "$mn" ] && mn=$a
    other=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader | grep -v -w "$PP" | tr '\n' ' '); [ -n "${other// }" ] && say "WARNING foreign GPU process(es) during $name: $other"; sleep 30; done
  wait $PP; local rc=$? dt=$(( $(date +%s) - t0 ))
  say "END $name exit=$rc wall=${dt}s ($(awk "BEGIN{printf \"%.2f\", $dt/3600}") h) nvidia-smi peak (30 s) ${pk} MiB; host RAM avail min (30 s) ${mn} MiB"
  [ $rc -ne 0 ] && { say "run $name failed -> skipped (reported)"; return; }
  python verify_1202/append_result_1215.py $out $CSV $name $shot $seed $ck $commit $dt $pk >> $Q 2>&1 || { say "append failed for $name"; return; }
  ACC=$(python -c "import ast; print([ast.literal_eval(l)['hmdb']['accuracy'] for l in open('$out') if l.startswith(\"{'hmdb'\")][-1])"); say "RESULT $name: acc=$ACC"; }
R2DONE=$(grep -c "^trx_hmdb_dagg_tau8.347884_1shot_s44_ts2," $TB/results_1214_headscale.csv)
[ "$R2DONE" -eq 0 ] && probe r2 1 $M1S
if [ $GP = yes ]; then probe p1 1 $TRX $P; probe p2 1 $M1S $P; probe p3 5 $TRX $P; probe p4 5 $M5S $P; fi
probe r1 5 $M5S
[ "$R2DONE" -eq 0 ] && { say "1214 #6 (1-shot pooled ts2 s44) has no result -> run R2"; run_one r2 trx_hmdb_dagg_tau8.347884_1shot_s44_ts2 1 44 $M1S; } || say "R2 = 1214 #6 (already done) -> not re-run"
run_one p1 trx_hmdb_P_1shot_s42_ts23 1 42 $TRX $P; AP1=$ACC
run_one p2 trx_hmdb_dagg_tau8.347884_P_1shot_s42_ts2 1 42 $M1S $P; AP2=$ACC
run_one r1 trx_hmdb_dagg_tau8.347884_posmean_5shot_s44_ts2 5 44 $M5S; AR1=$ACC
run_one p3 trx_hmdb_P_5shot_s42_ts23 5 42 $TRX $P; AP3=$ACC
run_one p4 trx_hmdb_dagg_tau8.347884_posmean_P_5shot_s42_ts2 5 42 $M5S $P; AP4=$ACC
python - "$AP1" "$AP2" "$AP3" "$AP4" "$AR1" $TB <<'PY' | tee -a $Q
import csv, statistics as st, sys
p1, p2, p3, p4, r1 = [float(x) if x else None for x in sys.argv[1:6]]; TB = sys.argv[6]
def acc(f, run):
    for r in csv.DictReader(open(f)):
        if r["run"] == run: return float(r["accuracy"])
m1 = [acc(f"{TB}/results_1214_headscale.csv", f"trx_hmdb_dagg_tau8.347884_1shot_s{s}_ts2") for s in (42, 43, 44)]
if m1[2] is None: m1[2] = acc(f"{TB}/results_1215_pipeline.csv", "trx_hmdb_dagg_tau8.347884_1shot_s44_ts2")
m5 = [74.318, acc(f"{TB}/results_1214_headscale.csv", "trx_hmdb_dagg_tau8.347884_posmean_5shot_s43_ts2"), r1]
for nm, v, T, thr in (("main 1-shot (pooled ts2)", m1, [50.728, 52.736, 52.732], 1.0), ("main 5-shot (position_mean ts2)", m5, [74.078, 74.156, 74.062], 0.3)):
    if None in v: print(f"RULE {nm}: incomplete {v}"); continue
    d = [a - b for a, b in zip(v, T)]; m = st.mean(d); same = all(x > 0 for x in d) or all(x < 0 for x in d)
    print(f"RULE {nm}: s42/s43/s44 = {v} vs TRX ts23 {T}; paired diffs {[round(x, 4) for x in d]} mean {m:+.4f} sd {st.stdev(d):.4f} same_sign {same} -> {'effective' if (m >= thr and same) else 'not effective'} (threshold +{thr})")
if p1 is not None:
    e = p1 - 50.728; print(f"RULE pipeline 1-shot: P1 - 50.728 = {e:+.4f} -> " + ("pipeline effect LARGE" if e >= 3.0 else "pipeline effect SMALL" if e <= 1.0 else "UNCERTAIN (suggest s43)"))
    if p2 is not None: print(f"RULE method gap 1-shot: P2 - P1 = {p2 - p1:+.4f} vs no-P 54.114 - 50.728 = +3.386; difference {(p2 - p1) - 3.386:+.4f}")
if p3 is not None:
    e = p3 - 74.078; print(f"RULE pipeline 5-shot: P3 - 74.078 = {e:+.4f} detectable {abs(e) >= 0.3}")
    if p4 is not None: g = p4 - p3; print(f"RULE method gap 5-shot: P4 - P3 = {g:+.4f} vs no-P 74.318 - 74.078 = +0.240; difference {g - 0.240:+.4f} detectable {abs(g - 0.240) >= 0.3}")
PY
touch $N/ram_flag.STOP
say "driver finished"
