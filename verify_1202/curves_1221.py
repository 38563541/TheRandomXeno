"""1221: 1-shot val curves (Val lines every 1000 tasks) for D1, C1-C3 (+ 1217 V-C3 = recipe+cos s42 for reference): peak task, max drop after the peak (>= 1.0 flagged)."""
import re
L = "/home/ccwu/Documents/work/trx_baseline_vc/logs/"
RUNS = {"D1 recipe+cos s44": "1221_trx_hmdb_dagg_costemp_R_val_1shot_s44_ts2.log", "C1 +P s42": "1221_trx_hmdb_dagg_costemp_R_P_val_1shot_s42_ts2.log",
        "C2 +P s43": "1221_trx_hmdb_dagg_costemp_R_P_val_1shot_s43_ts2.log", "C3 +P s44": "1221_trx_hmdb_dagg_costemp_R_P_val_1shot_s44_ts2.log",
        "(1217 V-C3 recipe+cos s42)": "1217_trx_hmdb_dagg_costemp_R_val_1shot_s42_ts2.log", "(1217 V-C2 recipe, no cos, s42)": "1217_trx_hmdb_dagg_tau8.347884_R_val_1shot_s42_ts2.log"}
T = list(range(1000, 10001, 1000))
print("| run | " + " | ".join(str(t) for t in T) + " | peak (task) | max drop after peak |\n|---|" + "---|" * (len(T) + 2))
for k, f in RUNS.items():
    v, ln = {}, []
    for i, l in enumerate(open(L + f), 1):
        m = re.match(r"Val \[(\d+)/\d+\]: ([\d.]+)", l)
        if m: v[int(m.group(1))] = float(m.group(2)); ln.append(i)
    pk = max(T, key=lambda t: (v[t], -t)); drop = v[pk] - min(v[t] for t in T if t >= pk)
    print(f"| {k} | " + " | ".join(f"{v[t]:.2f}" for t in T) + f" | {v[pk]:.2f} ({pk}) | {drop:.2f}" + (" **flag**" if drop >= 1.0 else "") + f" |  <!-- {f} lines {ln[0]}-{ln[-1]} -->")
