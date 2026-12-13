"""1214 A (CPU): inference-time head combination from reports/1213b_<M>.npz (per test task: pairs/triples logits, 5 queries x 5 classes).
Rules: all = mean of the two heads' logits (= original); pairs-only; triples-only;
zavg (PRIMARY, fixed): per head, per query z-score over the 5 classes (minus mean, divided by population sd, ddof=0), then average;
prob-avg (reference): mean of per-head softmax; spread-avg (reference): each head divided by its mean per-query range over ALL test queries, then average.
Accuracy = mean over tasks of per-task accuracy (5 queries) x 100; CI = 196 * std / sqrt(n_tasks) (as run.py)."""
import sys, numpy as np
def acc(logits, y):   # logits (n_tasks, 5, 5), y (n_tasks, 5)
    a = (logits.argmax(-1) == y).mean(1); return a.mean() * 100, 196 * a.std() / np.sqrt(len(a))
def z(x): return (x - x.mean(-1, keepdims=True)) / x.std(-1, keepdims=True)
def sm(x): e = np.exp(x - x.max(-1, keepdims=True)); return e / e.sum(-1, keepdims=True)
for k in sys.argv[1:]:
    d = np.load(f"reports/1213b_{k}.npz"); P, T, Y = d["pairs"].astype(np.float64), d["triples"].astype(np.float64), d["labels"]
    rp, rt = (P.max(-1) - P.min(-1)).mean(), (T.max(-1) - T.min(-1)).mean()
    R = {"all": d["all"].astype(np.float64), "pairs-only": P, "triples-only": T, "zavg": (z(P) + z(T)) / 2, "prob-avg": (sm(P) + sm(T)) / 2, "spread-avg": (P / rp + T / rt) / 2}
    res = {n: acc(v, Y) for n, v in R.items()}
    print(f"{k} " + " | ".join(f"{n} {a:.3f} ± {c:.3f}" for n, (a, c) in res.items()) + f" | zavg - all = {res['zavg'][0] - res['all'][0]:+.3f} detectable(>=0.3) {abs(res['zavg'][0] - res['all'][0]) >= 0.3}"
          + f" | all per-task == 1213b (float32): {np.array_equal((R['all'].argmax(-1) == Y).mean(1).astype(np.float32), d['acc_all'].astype(np.float32))}")
