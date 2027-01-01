#!/bin/bash
cd "$(dirname "$0")/.."; . verify_0101d/settings.sh; : > reports/0101d_fingerprint.txt
for sh in 1 5; do for m in M O T G; do [ $sh = 5 ] && [ $m = G ] && continue
 nice -n 19 ~/miniconda3/envs/trx/bin/python verify_0101d/fingerprint.py ${m}_${sh}shot 12 $BASE $REC_ARGS $(method $m $sh) --lr 1e-4 --shot $sh --seed 42 -i 10020 --test_iters 10000 --num_test_tasks 10000 -c ~/trx_data/baseline_1202/eval_0101d/fp_${m}${sh}_$(date +%H%M%S) 2>&1 | grep -E "^FP|Error" | tee -a reports/0101d_fingerprint.txt; done; done
python3 - <<'PY'
import collections
d=collections.defaultdict(set); n=0
for l in open("reports/0101d_fingerprint.txt"):
    w=l.split(); n+=1; d[w[1].split("_")[1]].add(tuple(w[3:]))
r="FINGERPRINT PASS" if n==7 and all(len(v)==1 for v in d.values()) else "FINGERPRINT FAIL"; open("reports/0101d_fingerprint.txt","a").write(r+"\n"); print(r)
PY
