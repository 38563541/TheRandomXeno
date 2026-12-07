"""1207: parse one finished run's stdout log and append a row to results_1207_delayed_agg.csv (baseline header + delayed_agg) (header checked)."""
import ast, csv, os, re, sys
log, csv_path, run_name, shot, seed, ckdir, commit = sys.argv[1:8]
HEADER = ["run", "shot", "seed", "eval_iter", "accuracy", "ci95", "n_test_tasks", "commit", "checkpoint_dir", "stdout_log", "stdout_line", "delayed_agg"]
txt = open(log).read().splitlines()
rows = []
for ln, line in enumerate(txt, 1):
    if line.startswith("{'hmdb'"):
        d = ast.literal_eval(line)["hmdb"]
        rows.append((ln, float(d["accuracy"]), float(d["confidence"])))
opts = next(l for l in txt if l.startswith("Options: "))
test_iters = ast.literal_eval(re.search(r"test_iters=(\[[^\]]*\])", opts).group(1))
ntt = re.search(r"num_test_tasks=(\d+)", opts).group(1)
assert len(rows) == len(test_iters), f"found {len(rows)} eval lines, expected {len(test_iters)} ({test_iters})"
new = not os.path.exists(csv_path)
if not new:
    with open(csv_path) as f:
        hdr = next(csv.reader(f))
    assert hdr == HEADER, f"header mismatch: {hdr}"
with open(csv_path, "a", newline="") as f:
    w = csv.writer(f)
    if new:
        w.writerow(HEADER)
    for (ln, acc, ci), it in zip(rows, test_iters):
        r = [run_name, shot, seed, it, f"{acc:.4f}", f"{ci:.4f}", ntt, commit, ckdir, log, ln, ("pure" if "delayed_agg_pure=True" in opts else "on" if "delayed_agg=True" in opts else "off")]
        assert len(r) == len(HEADER)
        w.writerow(r); print("appended", r)
