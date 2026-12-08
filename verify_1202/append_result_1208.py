"""1208: parse one finished run's stdout log and append a row to results_1208_hybrid_rel.csv (header checked).
Header = 1202 baseline header + delayed_agg + hybrid_rel + logit_temp."""
import ast, csv, os, re, sys
log, csv_path, run_name, shot, seed, ckdir, commit = sys.argv[1:8]
HEADER = ["run", "shot", "seed", "eval_iter", "accuracy", "ci95", "n_test_tasks", "commit", "checkpoint_dir", "stdout_log", "stdout_line",
          "delayed_agg", "hybrid_rel", "logit_temp"]
txt = open(log).read().splitlines()
rows = [(ln, float(ast.literal_eval(l)["hmdb"]["accuracy"]), float(ast.literal_eval(l)["hmdb"]["confidence"]))
        for ln, l in enumerate(txt, 1) if l.startswith("{'hmdb'")]
opts = next(l for l in txt if l.startswith("Options: "))
test_iters = ast.literal_eval(re.search(r"test_iters=(\[[^\]]*\])", opts).group(1))
ntt = re.search(r"num_test_tasks=(\d+)", opts).group(1)
dagg = "pure" if "delayed_agg_pure=True" in opts else "on" if "delayed_agg=True" in opts else "off"
hrel = "on" if "hybrid_rel=True" in opts else "off"
lt = re.search(r"logit_temp=([0-9.]+)", opts).group(1)
assert len(rows) == len(test_iters), f"found {len(rows)} eval lines, expected {len(test_iters)}"
new = not os.path.exists(csv_path)
if not new:
    with open(csv_path) as f:
        assert next(csv.reader(f)) == HEADER, "header mismatch"
with open(csv_path, "a", newline="") as f:
    w = csv.writer(f)
    if new: w.writerow(HEADER)
    for (ln, acc, ci), it in zip(rows, test_iters):
        r = [run_name, shot, seed, it, f"{acc:.4f}", f"{ci:.4f}", ntt, commit, ckdir, log, ln, dagg, hrel, lt]
        assert len(r) == len(HEADER); w.writerow(r); print("appended", r)
