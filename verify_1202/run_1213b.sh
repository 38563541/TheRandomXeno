#!/bin/bash
# 1213b head ablation (inference only, no training). Order M1-M4 (5-shot) then M5, M6 (1-shot). FIXED before any result:
#  E2: training code (run.py model.py utils.py video_reader.py) byte-identical to 40831a3 (git diff + sha256) -> else stop.
#  E1: "all" accuracy (and CI) == the run's reported iteration-10000 value in its stdout log, exactly (float repr) -> else stop and report.
#  Model file missing -> skip. GPU busy -> re-check 10 min, max 2 h, then stop. STOP: logs/stage_1213b.STOP
cd "$(dirname "$0")/.."
source ~/miniconda3/etc/profile.d/conda.sh; conda activate trx
Q=logs/1213b_driver.log; R=~/trx_data/baseline_1202/runs
say(){ echo "$(date '+%F %T') $*" | tee -a $Q; }
gpu_wait(){ for i in $(seq 0 12); do used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits); apps=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader | wc -l)
  [ "$used" -lt 300 ] && [ "$apps" -eq 0 ] && return 0; [ $i -eq 12 ] && break; say "GPU busy ($used MiB, $apps apps), re-check in 10 min"; sleep 600; done; return 1; }
say "driver 1213b start, commit $(git rev-parse --short HEAD)"
F="run.py model.py utils.py video_reader.py"
if git diff --quiet 40831a3 -- $F && [ "$(sha256sum $F)" = "$(for f in $F; do git show 40831a3:$f | sha256sum | sed "s|-|$f|"; done)" ]; then say "E2 PASS: $F byte-identical to 40831a3 (git diff empty, sha256 equal)"
else say "E2 FAIL -> stop"; exit 5; fi
one(){  # label log ckdir
  local k=$1 lg=$2 ck=$3
  [ -f logs/stage_1213b.STOP ] && { say "STOP file -> stop"; exit 0; }
  [ -f $ck/checkpoint10000.pt ] || { say "$k: $ck/checkpoint10000.pt 未找到 -> skip"; return; }
  gpu_wait || { say "GPU busy > 2 h -> stop"; exit 2; }
  say "START $k ($lg, $ck/checkpoint10000.pt, sha256 $(sha256sum $ck/checkpoint10000.pt | cut -c1-16))"
  local t0=$(date +%s) pk=0
  python -u verify_1202/eval_heads_1213b.py $k $lg $ck reports/1213b_$k.npz > logs/1213b_eval_$k.log 2>&1 &
  local P=$!; while kill -0 $P 2>/dev/null; do v=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits); [ "$v" -gt "$pk" ] && pk=$v; sleep 10; done; wait $P; local rc=$?
  say "END $k exit=$rc wall=$(( $(date +%s) - t0 ))s nvidia-smi peak ${pk} MiB; $(grep '^RESULT' logs/1213b_eval_$k.log)"
  python - $k $lg logs/1213b_eval_$k.log <<'PY' | tee -a $Q
import ast, re, sys
k, lg, ev = sys.argv[1:4]
ln, d = [(i, ast.literal_eval(l)["hmdb"]) for i, l in enumerate(open(lg), 1) if l.startswith("{'hmdb'")][-1]
r = [l for l in open(ev) if l.startswith("RESULT")]
if not r: print(f"E1 {k} FAIL: no RESULT"); sys.exit(1)
a = float(re.search(r"all=([\d.e+-]+) ci=([\d.e+-]+)", r[0]).group(1)); c = float(re.search(r"all=([\d.e+-]+) ci=([\d.e+-]+)", r[0]).group(2))
ok = a == d["accuracy"] and c == d["confidence"]
print(f"E1 {k} {'PASS' if ok else 'FAIL'}: all={a!r} ci={c!r} vs reported {d['accuracy']!r} ± {d['confidence']!r} ({lg} line {ln})")
sys.exit(0 if ok else 1)
PY
  [ ${PIPESTATUS[0]} -eq 0 ] || { say "E1 failed for $k -> stop"; exit 7; }
}
one M1 logs/1202_stage5_trx_hmdb_5shot_s42.log $R/trx_hmdb_5shot_s42_1203_035349
one M2 logs/1207d_trx_hmdb_dagg_tau8.347884_5shot_s42_ts23.log $R/trx_hmdb_dagg_tau8.347884_5shot_s42_ts23_1208_075959
one M3 logs/1211_trx_hmdb_dagg_tau8.347884_pervideo_5shot_s42_ts23.log $R/trx_hmdb_dagg_tau8.347884_pervideo_5shot_s42_ts23_1212_093654
one M4 logs/1213_trx_hmdb_dagg_tau8.347884_posmean_5shot_s42_ts23.log $R/trx_hmdb_dagg_tau8.347884_posmean_5shot_s42_ts23_1213_103947
one M5 logs/1202_stage5_trx_hmdb_1shot_s42.log $R/trx_hmdb_1shot_s42_1202_212549
one M6 logs/1207d_trx_hmdb_dagg_tau8.347884_1shot_s42_ts23.log $R/trx_hmdb_dagg_tau8.347884_1shot_s42_ts23_1208_013701
say "driver finished"
