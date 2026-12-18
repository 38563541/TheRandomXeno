"""1217: learning curves from the run logs (Val, Task, HeadRange, LogitScale lines, every 1000 tasks) + pre-registered rules."""
import re, sys
L = "/home/ccwu/Documents/work/trx_baseline_vc/logs/"
RUNS = {"V-S4": "1217_trx_hmdb_dagg_tau8.347884_posmean_R_val_5shot_s42_ts2.log", "V-S5": "1217_trx_hmdb_dagg_costemp_posmean_R_val_5shot_s42_ts2.log",
        "V-C2": "1217_trx_hmdb_dagg_tau8.347884_R_val_1shot_s42_ts2.log", "V-C3": "1217_trx_hmdb_dagg_costemp_R_val_1shot_s42_ts2.log"}
D = {}
for k, f in RUNS.items():
    d = {"val": {}, "tr": {}, "hr": {}, "ls": {}, "test": None, "lines": {}}
    for i, l in enumerate(open(L + f), 1):
        m = re.match(r"Val \[(\d+)/\d+\]: ([\d.]+) \+/- ([\d.]+)", l)
        if m: d["val"][int(m.group(1))] = (float(m.group(2)), float(m.group(3))); d["lines"].setdefault("val", []).append(i)
        m = re.match(r"Task \[(\d+)/\d+\], Train Loss: [\d.]+, Train Accuracy: ([\d.]+)", l)
        if m: d["tr"][int(m.group(1))] = float(m.group(2)) * 100
        m = re.match(r"HeadRange \[(\d+)/\d+\].*= \[([\d.]+)\]", l)
        if m: d["hr"][int(m.group(1))] = float(m.group(2))
        m = re.match(r"LogitScale \[(\d+)/\d+\]: ([\d.]+)", l)
        if m: d["ls"][int(m.group(1))] = float(m.group(2))
        if l.startswith("{'hmdb'"): d["test"] = float(re.search(r"'accuracy': ([\d.]+)", l).group(1)); d["lines"]["test"] = i
    D[k] = d
T = range(1000, 10001, 1000)
print("# 1217 learning curves (measured; val = 2,000 val-class tasks, fixed val_seed 10001; train acc / HeadRange = last 1000 training tasks; LogitScale = cos_temp temperature)\n")
for k, f in RUNS.items():
    d = D[k]; print(f"## {k}  (`trx_baseline_vc/logs/{f}`; Val lines {d['lines']['val'][0]}-{d['lines']['val'][-1]}, test line {d['lines']['test']})\n")
    print("| task | val acc ± CI | train acc | logit range | temperature |\n|---|---|---|---|---|")
    for t in T:
        v = d["val"].get(t); print(f"| {t} | {v[0]:.3f} ± {v[1]:.3f} | {d['tr'].get(t, float('nan')):.2f} | {d['hr'].get(t, float('nan')):.3f} | " + (f"{d['ls'][t]:.3f}" if t in d["ls"] else "—") + " |")
    print(f"\ntest (iteration 10000): {d['test']:.4f}\n")
REF = {"V-S4": 74.494, "V-S5": 74.104, "V-C2": 54.724, "V-C3": 56.454}
print("## Rules (pre-registered)\n")
for k in RUNS: print(f"- reproduction {k}: test {D[k]['test']:.3f} vs earlier {REF[k]:.3f}: diff {D[k]['test'] - REF[k]:+.3f}")
def pair(a, b):
    g = {t: D[b]["val"][t][0] - D[a]["val"][t][0] for t in T}
    first = next((t for t in T if abs(g[t]) >= 1.0), None)
    persistent = first is not None and all(abs(g[t]) >= 1.0 and (g[t] > 0) == (g[first] > 0) for t in T if t >= first)
    if first is not None and first < 3000 and persistent: verdict = "learned differently from the start"
    elif first is not None and first >= 3000 and all(abs(g[t]) < 1.0 for t in T if t < 3000): verdict = "separates late"
    else: verdict = "undetermined"
    print(f"- {b} − {a} val gap per 1000 tasks: " + ", ".join(f"{t}: {g[t]:+.2f}" for t in T))
    print(f"  first task with |gap| >= 1.0: {first if first else 'none'}; persistent after it: {persistent if first else '—'} -> **{verdict}**")
    lv = D[b]["val"][10000][0] - D[a]["val"][10000][0]; lt = D[b]["test"] - D[a]["test"]
    print(f"  val (last point) {b}−{a} {lv:+.3f} vs test {lt:+.3f}: same direction {(lv > 0) == (lt > 0)}")
for k in RUNS:
    v = D[k]["val"]; pk = max(T, key=lambda t: (v[t][0], -t)); drop = v[pk][0] - min(v[t][0] for t in T if t >= pk)
    print(f"- val peak {k}: task {pk} ({v[pk][0]:.3f}); max drop after peak {drop:.3f}" + (" -> flagged (drop >= 1.0)" if drop >= 1.0 else ""))
pair("V-S4", "V-S5"); pair("V-C2", "V-C3")
