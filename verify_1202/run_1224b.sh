#!/bin/bash
# 1224 backlog (no deadline). Order: 1 H5-1 aligned -> 2-0 check (A/B/C) -> 2-1 -> 2-3a -> (2-0r) -> 3-2 -> 3-3a -> 3-3b -> 4 (TRX+P 5-shot s43/s44)
#   -> 5 (lr 1e-4 s43/s44) -> 6 (hybrid_rel s42/s43, only if reports/1224_hrel_gate.txt says GATE PASS) -> 7a (1-shot step 1b) -> 7b (1-shot step 2).
# Every job: GPU idle; host RAM available >= 2048 MiB before starting (else pause, re-check every 10 min, logged); nvidia-smi/RAM polled; sync after;
# a progress line appended to trx_baseline/1224_紀錄.md. HyRSM ladder jobs = train (only final official eval) + aligned pure eval.
# Memory: HyRSM steps probed in 1217 E (1-shot <= 10.78 GiB, 5-shot <= 10.14), TRX+P 5-shot (1215 P3 probe 10.395), lr 1e-4 (1222 probe 9.475).
cd "$(dirname "$0")/.."
source ~/miniconda3/etc/profile.d/conda.sh; conda activate trx; export OMP_NUM_THREADS=4
TB=~/Documents/work/trx_baseline; Q=logs/1224_driver.log; CSV=$TB/results_1224.csv; REC=$TB/1224_紀錄.md; R=~/trx_data/baseline_1202/runs
N=~/Documents/work/hyrsm_1207_notes; SYNC=~/Documents/work/sync_records.sh
HY=~/Documents/work/hyrsm_1217_ladder; HPY=~/Documents/work/hyrsm_1207_venv/bin/python; HC=configs/projects/hyrsm/hmdb51; HO=/home/ccwu/trx_data/hyrsm_1224
HR2=~/Documents/work/trx_baseline_hr2
say(){ echo "$(date '+%F %T') $*" | tee -a $Q; }
prog(){ echo "- $(date '+%m-%d %H:%M') $*" >> $REC; $SYNC > /dev/null 2>&1; }
BASE="--dataset hmdb --split 3 --scratch local --method resnet50 --way 5 --query_per_class 5 --query_per_class_test 1 --tasks_per_batch 16 -lr 0.001 --trans_linear_out_dim 1152 --seq_len 8 --img_size 224 --grad_ckpt --log_head_range"
FP3="--temp_set 2 3 --norm_meanstd --query_aug"
FL="--delayed_agg --temp_set 2 --dagg_distance cos_temp --momentum 0.9 --weight_decay 5e-4 --lr_sched cosine --warmup 500 --sched_total 10000 --norm_meanstd --query_aug --val_every 1000 --val_tasks 2000"
gpu_idle(){ [ "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader | wc -l)" -eq 0 ]; }
pre(){ until gpu_idle; do sleep 30; done
  local a; a=$(free -m | awk '/Mem:/{print $7}')
  while [ "$a" -lt 2048 ]; do say "PAUSE before $1: host RAM available $a MiB < 2048 (re-check in 10 min)"; sleep 600; a=$(free -m | awk '/Mem:/{print $7}'); done
  [ -f logs/stage_1224.STOP ] && { say "STOP file -> stop"; exit 0; }; }
watch(){ local P=$1 name=$2 trx=$3; PK=0; MN=999999
  while kill -0 $P 2>/dev/null; do v_=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits); [ "$v_" -gt "$PK" ] && PK=$v_
    a_=$(free -m | awk '/Mem:/{print $7}'); [ "$a_" -lt "$MN" ] && MN=$a_
    if [ "$trx" = yes ]; then other=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader | grep -v -w "$P" | tr '\n' ' '); [ -n "${other// }" ] && say "WARNING foreign GPU process(es) during $name: $other"; fi
    sleep 30; done; }
hy_acc_train(){ grep -h "eval_record_1208" $HO/$1/training_log.log 2>/dev/null | tail -1 | python -c "import sys, json; l=sys.stdin.read(); d=json.loads(l[l.find('{'):]) if l else None; print(f\"official {d['accuracy']:.3f} ± {d['ci95']:.3f}\" if d else 'no eval record')"; }
hy_acc_aligned(){ grep -h '"_type": "val_epoch"' $HO/$1/val.log 2>/dev/null | tail -1 | python -c "import sys, json; l=sys.stdin.read(); d=json.loads(l[l.find('{'):]) if l else None; print(f\"aligned {100 - d['top1_err']:.3f}\" if d else 'no result')"; }
hy(){ local name=$1 cfg=$2 kind=$3; pre $name; say "START $name ($cfg)"
  ( cd $HY && PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True $HPY runs/run.py --cfg $HC/$cfg ) > $N/hyrsm_1224_$name.out 2>&1 &
  local P=$! t0; t0=$(date +%s); watch $P $name no; wait $P; local rc=$? dt=$(( $(date +%s) - t0 ))
  local res; if [ $kind = train ]; then res=$(hy_acc_train $name); else res=$(hy_acc_aligned $name); fi
  say "END $name exit=$rc wall=${dt}s ($(awk "BEGIN{printf \"%.2f\", $dt/3600}") h) nvidia-smi peak (30 s) ${PK} MiB; host RAM avail min ${MN} MiB; $res"
  python - "$name" "$res" "$rc" "$dt" "$PK" "$CSV" <<'PY'
import csv, os, sys
name, res, rc, dt, pk, p = sys.argv[1:7]
H = ["run", "shot", "seed", "kind", "accuracy", "ci95", "n_test_tasks", "exit", "wall_s", "nvidia_smi_peak_mib_30s", "source"]
new = not os.path.exists(p); w = csv.writer(open(p, "a", newline=""))
if new: w.writerow(H)
parts = res.split(); acc = parts[1] if len(parts) > 1 else ""; ci = parts[3] if len(parts) > 3 else ""
w.writerow([f"HyRSM_{name}", name[0] if name[0] in "15" else "", "42", parts[0] if parts else "", acc, ci, "10000", rc, dt, pk, f"/home/ccwu/trx_data/hyrsm_1224/{name}"])
PY
  prog "$name: exit $rc, $res, wall ${dt}s, 峰值 ${PK} MiB（driver log）"; return $rc; }
trx(){ local name=$1 sh=$2 seed=$3 wd=$4; shift 4; pre $name
  local ck=$R/${name}_$(date +%m%d_%H%M%S) out=$wd/logs/1224_${name}.log commit; commit=$(git -C $wd rev-parse HEAD)
  { echo "commit: $commit"; echo "branch: $(git -C $wd rev-parse --abbrev-ref HEAD)"; echo "args: $BASE $* --shot $sh --seed $seed -i 10020 --test_iters 10000 --num_test_tasks 10000 -c $ck";
    echo "host: $(hostname) $(nvidia-smi --query-gpu=name,driver_version --format=csv,noheader)"; } > $out
  say "START $name ($wd) -> $ck (log $out)"
  ( cd $wd && python -u run.py $BASE "$@" --shot $sh --seed $seed -i 10020 --test_iters 10000 --num_test_tasks 10000 -c $ck ) >> $out 2>&1 &
  local P=$! t0; t0=$(date +%s); watch $P $name no; wait $P; local rc=$? dt=$(( $(date +%s) - t0 ))
  local acc; acc=$(python -c "import ast; r=[ast.literal_eval(l)['hmdb'] for l in open('$out') if l.startswith(\"{'hmdb'\")]; print(f\"{r[-1]['accuracy']:.3f} ± {r[-1]['confidence']:.3f}\" if r else 'no result')")
  say "END $name exit=$rc wall=${dt}s ($(awk "BEGIN{printf \"%.2f\", $dt/3600}") h) nvidia-smi peak (30 s) ${PK} MiB; host RAM avail min ${MN} MiB; test $acc"
  python - "$name" "$sh" "$seed" "$acc" "$rc" "$dt" "$PK" "$CSV" "$out" "$commit" <<'PY'
import csv, os, sys
name, sh, seed, acc, rc, dt, pk, p, out, commit = sys.argv[1:11]
H = ["run", "shot", "seed", "kind", "accuracy", "ci95", "n_test_tasks", "exit", "wall_s", "nvidia_smi_peak_mib_30s", "source"]
new = not os.path.exists(p); w = csv.writer(open(p, "a", newline=""))
if new: w.writerow(H)
a = acc.split(); w.writerow([name, sh, seed, "test@10000", a[0] if a and a[0] != "no" else "", a[2] if len(a) > 2 else "", "10000", rc, dt, pk, f"{out} ({commit[:7]})"])
PY
  prog "$name: exit $rc, test $acc, wall ${dt}s, 峰值 ${PK} MiB（log \`$out\`）"; }
say "driver 1224b (resume) start (TRX $(git rev-parse --short HEAD), HyRSM $(git -C $HY rev-parse --short HEAD))"
[ -f $N/ram_flag.STOP ] && mv $N/ram_flag.STOP $N/ram_flag.STOP.used_$(date +%m%d%H%M%S)
setsid nohup $N/ram_flag.sh >/dev/null 2>&1 < /dev/null &
trap 'touch $N/ram_flag.STOP' EXIT
# 1224b resume (the first driver was stopped with the STOP file after item 1 so the hybrid_rel gate could use the GPU).
# item-6 gate first: H0 (flags off == 7fb2a5f, 1-shot/5-shot, ckpt on/off), H1 (hybrid_rel: logits change, relation + conv1 grads, RNG aligned, ckpt bitwise),
# probe (1221 C1 setting + --hybrid_rel, 321 it, val every 160 x 100 tasks) <= 11264 MiB -> reports/1224_hrel_gate.txt "GATE PASS" else "GATE FAIL".
pre gate
for s_ in 1 5; do ( cd $HR2 && python verify_1202/hrel_h0_1224.py --shot $s_ ) > reports/1224_hrel_H0_${s_}shot.txt 2>&1; done
( cd $HR2 && python verify_1202/hrel_h1_1224.py ) > reports/1224_hrel_H1.txt 2>&1
( cd $HR2 && python verify_1202/probe_run.py $PWD/reports/1224_hrel_probe.json -- $BASE ${FL/--val_every 1000 --val_tasks 2000/--val_every 160 --val_tasks 100} --hybrid_rel --shot 1 --seed 42 -i 321 --test_iters 320 --num_test_tasks 50 --print_freq 1 -c $HOME/trx_data/baseline_1202/probes/1224_hrel_$(date +%H%M%S) ) > logs/1224_hrel_probe.log 2>&1 &
P=$!; pk=0; while kill -0 $P 2>/dev/null; do v_=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits); [ "$v_" -gt "$pk" ] && pk=$v_; sleep 1; done; wait $P; prc=$?
G=PASS; for f in reports/1224_hrel_H0_1shot.txt reports/1224_hrel_H0_5shot.txt; do grep -q "^ALL PASS" $f || G=FAIL; done; grep -q "^H1 PASS" reports/1224_hrel_H1.txt || G=FAIL
[ $prc -eq 0 ] && [ $pk -le 11264 ] || G=FAIL
{ echo "GATE $G"; echo "H0 1-shot: $(tail -1 reports/1224_hrel_H0_1shot.txt)"; echo "H0 5-shot: $(tail -1 reports/1224_hrel_H0_5shot.txt)"; grep -v -i warn reports/1224_hrel_H1.txt | tail -4;
  echo "probe exit $prc nvidia-smi peak $pk MiB; val evals $(grep -c '^Val' logs/1224_hrel_probe.log); train_task ms median $(python -c "import json; print(round(json.load(open('reports/1224_hrel_probe.json'))['train_task_ms_median_excl_first']))" 2>/dev/null)"; } > reports/1224_hrel_gate.txt
say "hybrid_rel gate: $(head -1 reports/1224_hrel_gate.txt) (reports/1224_hrel_gate.txt)"; prog "6 的閘門（hybrid_rel）：$(tr '\n' ' ' < reports/1224_hrel_gate.txt)"
# 2-0 check
for k in A B C; do pre check20_$k
  ( cd $HY && $HPY verify_1224/check20_wrap_1224.py $HC/HyRSM_1224_check20_$k.yaml $N/hyrsm_1224_check20_$k.json ) > $N/hyrsm_1224_check20_$k.out 2>&1 &
  P=$!; watch $P check20_$k no; wait $P; say "check20 $k exit $?: $(grep '^CHECK20 done' $N/hyrsm_1224_check20_$k.out)"; done
( cd $HY && $HPY verify_1224/check20_compare_1224.py $N/hyrsm_1224_check20_A.json $N/hyrsm_1224_check20_B.json $N/hyrsm_1224_check20_C.json ) | tee -a $Q
RERUN0=yes; grep -q "^CHECK20 IDENTICAL" $Q && RERUN0=no
prog "2-0 檢查：$(grep '^CHECK20 ' $Q | tail -1)；步驟 0 重跑：$RERUN0"
hy 1shot_s1 HyRSM_1224_1shot_s1.yaml train; hy 1shot_s1_aligned HyRSM_1224_1shot_s1_aligned.yaml aligned
hy 1shot_s3a HyRSM_1224_1shot_s3a.yaml train; hy 1shot_s3a_aligned HyRSM_1224_1shot_s3a_aligned.yaml aligned
if [ $RERUN0 = yes ]; then hy 1shot_s0 HyRSM_1224_1shot_s0.yaml train; hy 1shot_s0_aligned HyRSM_1224_1shot_s0_aligned.yaml aligned; fi
for st in 2 3a 3b; do hy 5shot_s$st HyRSM_1224_5shot_s$st.yaml train; hy 5shot_s${st}_aligned HyRSM_1224_5shot_s${st}_aligned.yaml aligned; done
for s in 43 44; do trx trx_hmdb_P_5shot_s${s}_ts23 5 $s $PWD $FP3; done
for s in 43 44; do trx trx_hmdb_dagg_costemp_R_P_val_lr1e-4_1shot_s${s}_ts2 1 $s $PWD $FL --lr 1e-4; done
if grep -q "^GATE PASS" reports/1224_hrel_gate.txt 2>/dev/null && [ -d $HR2 ]; then
  for s in 42 43; do trx trx_hmdb_dagg_costemp_R_P_hrel_val_1shot_s${s}_ts2 1 $s $HR2 $FL --hybrid_rel; done
else say "SKIP item 6 (hybrid_rel gate not PASS: reports/1224_hrel_gate.txt)"; prog "6 hybrid_rel：跳過（閘門未通過，見 reports/1224_hrel_gate.txt）"; fi
hy 1shot_s1b HyRSM_1224_1shot_s1b.yaml train; hy 1shot_s1b_aligned HyRSM_1224_1shot_s1b_aligned.yaml aligned
hy 1shot_s2 HyRSM_1224_1shot_s2.yaml train; hy 1shot_s2_aligned HyRSM_1224_1shot_s2_aligned.yaml aligned
$SYNC > logs/1224_sync_final.txt 2>&1
say "driver finished"
