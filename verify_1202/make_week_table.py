"""Build reports/week1208_all_runs.csv: every full training run since 2026-12-02 (1202 baseline, 1207, 1207b, 1207c, 1207d, 1208b).
Accuracy / CI from the run log's full-precision {'hmdb': ...} line; settings from the run log's Options line; wall / peak / start from driver logs.
Paired control = the control the user specified for that run."""
import ast, csv, glob, os, re, sys
B = os.path.expanduser("~/Documents/work/trx_baseline"); HR = os.path.expanduser("~/Documents/work/trx_baseline_hr")
DRIVERS = [(f"{B}/logs/1202_stage5_driver.log", B), (f"{B}/logs/1207_driver.log", B), (f"{B}/logs/1207b_driver.log", B),
           (f"{B}/logs/1207c_driver.log", B), (f"{B}/logs/1207d_driver.log", B), (f"{HR}/logs/1208b_driver.log", HR), (f"{HR}/logs/1208b2_driver.log", HR)]
BASE = {(1, 42): 50.728, (1, 43): 52.736, (1, 44): 52.732, (5, 42): 74.078, (5, 43): 74.156, (5, 44): 74.062}
rows = []
for dlog, root in DRIVERS:
    if not os.path.exists(dlog): continue
    lines = open(dlog).read().splitlines(); starts = {}
    for i, l in enumerate(lines, 1):
        m = re.match(r"(\S+ \S+) START (\S+) -> \S+ \(log (\S+)\)", l)
        if m: starts[m.group(2)] = (m.group(1), m.group(3), i)
        m = re.match(r"(\S+ \S+) END (\S+) exit=(\d+) wall=(\d+)s .* peak \(30 s polling\) (\d+) MiB", l)
        if not m: continue
        name = m.group(2); st, logrel, sline = starts[name]; log = os.path.join(root, logrel)
        txt = open(log).read().splitlines()
        evl = [(ln, ast.literal_eval(x)["hmdb"]) for ln, x in enumerate(txt, 1) if x.startswith("{'hmdb'")]
        opts = next(x for x in txt if x.startswith("Options: "))
        g = lambda k, d=None: (re.search(rf"\b{k}=([^,)]+)", opts).group(1) if re.search(rf"\b{k}=", opts) else d)
        commit = next((x.split()[1] for x in txt if x.startswith("commit: ")), "")
        shot, seed = int(g("shot")), int(g("seed"))
        ts = re.search(r"temp_set=\[([^\]]*)\]", opts).group(1).replace(", ", " ")
        head = "pure" if g("delayed_agg_pure", "False") == "True" else "delayed_agg" if g("delayed_agg", "False") == "True" else "TRX"
        hrel = g("hybrid_rel", "False") == "True"; lt = float(g("logit_temp", "1.0"))
        if "1202_stage5" in dlog: ctrl, cname = None, "(baseline)"
        elif "_ts2" in name and ts == "2": ctrl, cname = 73.654, "1207b a (TRX; temp_set 2)"
        else: ctrl, cname = BASE[(shot, seed)], f"1202 baseline {shot}-shot s{seed}"
        if name == "trx_hmdb_5shot_s42_ts2": ctrl, cname = None, "(control for temp_set 2 runs)"
        aborted = int(m.group(3)) != 0 or not evl
        if aborted:
            rows.append(dict(run=name, round=os.path.basename(dlog).split("_driver")[0], start=st, branch_commit=commit[:7], shot=shot, seed=seed,
                             temp_set=ts, head=head, logit_temp=lt, hybrid_rel=hrel, accuracy="", ci95="", paired_control="ABORTED (exit %s; no evaluation)" % m.group(3),
                             control_acc="", paired_diff="", wall_s=int(m.group(4)), smi_peak_MiB=int(m.group(5)), exit=int(m.group(3)),
                             source=f"driver {os.path.relpath(dlog, os.path.expanduser('~/Documents/work'))}:{i} (run log later overwritten by the relaunch)"))
            continue
        ln, ev = evl[-1]; acc = float(ev["accuracy"])
        rows.append(dict(run=name, round=os.path.basename(dlog).split("_driver")[0], start=st, branch_commit=commit[:7], shot=shot, seed=seed,
                         temp_set=ts, head=head, logit_temp=lt, hybrid_rel=hrel, accuracy=f"{acc:.4f}", ci95=f"{float(ev['confidence']):.4f}",
                         paired_control=cname, control_acc=("" if ctrl is None else ctrl), paired_diff=("" if ctrl is None else f"{acc - ctrl:+.4f}"),
                         wall_s=int(m.group(4)), smi_peak_MiB=int(m.group(5)), exit=int(m.group(3)),
                         source=f"{os.path.relpath(log, os.path.expanduser('~/Documents/work'))}:{ln}; driver {os.path.relpath(dlog, os.path.expanduser('~/Documents/work'))}:{i}"))
out = f"{B}/reports/week1208_all_runs.csv"
with open(out, "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
print(f"{len(rows)} runs -> {out}; total wall {sum(r['wall_s'] for r in rows)} s = {sum(r['wall_s'] for r in rows)/3600:.2f} h")
