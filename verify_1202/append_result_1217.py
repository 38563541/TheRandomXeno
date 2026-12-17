"""1217: parse one finished run's stdout log and append a row to results_1217_valcurve.csv (header checked). Also last train loss/acc (Task [10000/...])."""
import ast, csv, os, re, sys
log, csv_path, run_name, shot, seed, ckdir, commit, wall, peak = sys.argv[1:10]
HEADER = ["run", "shot", "seed", "eval_iter", "accuracy", "ci95", "n_test_tasks", "head", "logit_temp", "dagg_pool", "temp_set", "head_scale_ema", "ln_no_affine", "norm_meanstd", "query_aug", "momentum", "weight_decay", "lr_sched", "warmup", "lr", "dagg_distance",
          "train_loss_10000", "train_acc_10000", "wall_s", "nvidia_smi_peak_mib_30s", "commit", "checkpoint_dir", "stdout_log", "stdout_line"]
txt = open(log).read().splitlines()
rows = [(ln, ast.literal_eval(l)["hmdb"]) for ln, l in enumerate(txt, 1) if l.startswith("{'hmdb'")]
opts = next(l for l in txt if l.startswith("Options: "))
test_iters = ast.literal_eval(re.search(r"test_iters=(\[[^\]]*\])", opts).group(1))
assert len(rows) == len(test_iters), f"found {len(rows)} eval lines, expected {len(test_iters)}"
o = lambda k: re.search(rf"\b{k}=([^,)]+)", opts).group(1)
head = "pure" if o("delayed_agg_pure") == "True" else "delayed_agg" if o("delayed_agg") == "True" else "trx_norm_v" if o("trx_norm_v") == "True" else "trx"
ts = re.search(r"temp_set=\[([^\]]*)\]", opts).group(1).replace(",", "")
tr = [l for l in txt if l.startswith("Task [10000/")]
m = re.search(r"Train Loss: ([\d.]+), Train Accuracy: ([\d.]+)", tr[-1]) if tr else None
new = not os.path.exists(csv_path)
if not new:
    with open(csv_path) as f: assert next(csv.reader(f)) == HEADER, "header mismatch"
with open(csv_path, "a", newline="") as f:
    w = csv.writer(f)
    if new: w.writerow(HEADER)
    for (ln, d), it in zip(rows, test_iters):
        r = [run_name, shot, seed, it, f"{float(d['accuracy']):.4f}", f"{float(d['confidence']):.4f}", o("num_test_tasks"), head, o("logit_temp"), o("dagg_pool").strip("'"), ts, o("head_scale_ema"), o("ln_no_affine"), o("norm_meanstd"), o("query_aug"), o("momentum"), o("weight_decay"), o("lr_sched").strip("'"), o("warmup"), o("learning_rate"), o("dagg_distance").strip("'"),
             m.group(1) if m else "", m.group(2) if m else "", wall, peak, commit, ckdir, log, ln]
        w.writerow(r); print("appended", r)
