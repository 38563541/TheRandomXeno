#!/bin/bash
# 1217 part-2 GPU checks: U1 model (1/5-shot), U2 (1-shot -i 600: A val off, B --val_every 200 --val_tasks 30, C val off; all --deterministic), U4 probes.
cd "$(dirname "$0")/.."
source ~/miniconda3/etc/profile.d/conda.sh; conda activate trx; export OMP_NUM_THREADS=4
Q=logs/1217_verify.log; say(){ echo "$(date '+%F %T') $*" | tee -a $Q; }
BASE="--dataset hmdb --split 3 --scratch local --method resnet50 --way 5 --query_per_class 5 --query_per_class_test 1 --tasks_per_batch 16 -lr 0.001 --trans_linear_out_dim 1152 --seq_len 8 --img_size 224 --grad_ckpt --log_head_range"
RC="--lr 3e-4 --momentum 0.9 --weight_decay 5e-4 --lr_sched cosine --warmup 500 --sched_total 10000"
S4="--delayed_agg --logit_temp 8.347884 --dagg_pool position_mean --temp_set 2 $RC"; S5="--delayed_agg --dagg_pool position_mean --temp_set 2 --dagg_distance cos_temp $RC"
C2="--delayed_agg --logit_temp 8.347884 --temp_set 2 $RC"; C3="--delayed_agg --temp_set 2 --dagg_distance cos_temp $RC"
say "start $(git rev-parse --short HEAD)"
for s in 1 5; do python verify_1202/u1_model_1217.py --shot $s > reports/1217_U1_model_${s}shot.txt 2>&1; say "U1 model ${s}-shot: $(grep -E '^(U1|ALL|SOME)' reports/1217_U1_model_${s}shot.txt | sed 's/  .*//' | tr '\n' ' ')"; done
for k in A B C; do V=""; [ $k = B ] && V="--val_every 200 --val_tasks 30"
  python verify_1202/u2_1217.py reports/1217_U2_$k.json $BASE $C3 --shot 1 --seed 42 -i 600 --print_freq 200 --deterministic $V -c $HOME/trx_data/baseline_1202/probes/1217_U2_${k}_$(date +%H%M%S) > logs/1217_U2_$k.log 2>&1
  say "U2 run $k exit $?: $(grep -E '^U2 done|^Val' logs/1217_U2_$k.log | tr '\n' ' ')"; done
python verify_1202/u2_compare_1217.py reports/1217_U2_A.json reports/1217_U2_B.json reports/1217_U2_C.json | tee -a $Q
for spec in "s4 5 $S4" "s5 5 $S5" "c2 1 $C2" "c3 1 $C3"; do set -- $spec; k=$1 sh=$2; shift 2
  python verify_1202/probe_run.py reports/1217_U4_$k.json -- $BASE "$@" --shot $sh --seed 42 -i 321 --test_iters 320 --num_test_tasks 50 --print_freq 1 --val_every 160 --val_tasks 100 -c $HOME/trx_data/baseline_1202/probes/1217_U4_${k}_$(date +%H%M%S) > logs/1217_U4_$k.log 2>&1 &
  P=$!; pk=0; mn=999999; while kill -0 $P 2>/dev/null; do v=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits); [ "$v" -gt "$pk" ] && pk=$v; a=$(free -m | awk '/Mem:/{print $7}'); [ "$a" -lt "$mn" ] && mn=$a; sleep 1; done; wait $P
  say "U4 $k exit $? nvidia-smi peak ${pk} MiB = $(awk "BEGIN{printf \"%.3f\", $pk/1024}") GiB; host RAM avail min ${mn} MiB; $(grep -c '^Val' logs/1217_U4_$k.log) val evals"; done
say "verify finished"
