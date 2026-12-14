"""1214: per-run head-range trajectories (HeadRange lines: mean per-query logit range of each head on the training tasks of each print window)
and train acc (Task lines), every 1000 tasks; ratio triples/pairs for two-head runs. Writes markdown to stdout."""
import glob, re
runs = [("#1 5s ts23 pm+B1 s42", "posmean_hsema_5shot_s42_ts23"), ("#2 5s ts23 pm+B2 s42", "posmean_lnnoaff_5shot_s42_ts23"), ("#3 5s ts2 pm s43", "posmean_5shot_s43_ts2"),
        ("#4 1s ts2 s42", "1shot_s42_ts2"), ("#5 1s ts2 s43", "1shot_s43_ts2"), ("#6 1s ts2 s44", "1shot_s44_ts2"),
        ("#7 1s ts23+B1 s42", "hsema_1shot_s42_ts23"), ("#8 1s ts23+B1 s43", "hsema_1shot_s43_ts23"), ("#9 1s ts23+B1 s44", "hsema_1shot_s44_ts23")]
print("# 1214 head-range trajectories (measured; logs/1214_trx_hmdb_dagg_tau8.347884_*.log, HeadRange and Task lines)\n")
print("Range = mean over the training tasks of the window of the per-query logit range (max - min over 5 classes) of each head, raw (before B1 rescaling). Window = 999 tasks (first) / 1000.\n")
for title, key in runs:
    f = f"logs/1214_trx_hmdb_dagg_tau8.347884_{key}.log"; L = open(f).read().splitlines()
    hr = [(i + 1, l) for i, l in enumerate(L) if l.startswith("HeadRange [")]; ta = {int(re.search(r"Task \[(\d+)/", l).group(1)): float(re.search(r"Accuracy: ([\d.]+)", l).group(1)) * 100 for l in L if l.startswith("Task [")}
    two = "," in re.search(r"= \[([^\]]*)\]", hr[0][1]).group(1)
    print(f"## {title}  (`{f}` lines {hr[0][0]}-{hr[-1][0]})\n")
    print("| task | train acc | " + ("pairs range | triples range | ratio t/p |" if two else "pairs range |") + (" s_h (B1) |" if "head_scale" in hr[0][1] else "") + "\n|---|---|" + ("---|---|---|" if two else "---|") + ("---|" if "head_scale" in hr[0][1] else ""))
    for _, l in hr:
        t = int(re.search(r"HeadRange \[(\d+)/", l).group(1)); v = [float(x) for x in re.search(r"= \[([^\]]*)\]", l).group(1).split(",")]
        row = f"| {t} | {ta.get(t, float('nan')):.2f} | " + (f"{v[0]:.3f} | {v[1]:.3f} | {v[1]/v[0]:.3f} |" if two else f"{v[0]:.3f} |")
        m = re.search(r"head_scale s_h = \[([^\]]*)\]", l)
        if m: row += f" {m.group(1)} |"
        print(row)
    print()
