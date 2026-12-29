"""1230 A1/A2 analysis (CPU) of reports/1230_A_{posmean,pooled}_s{42,43,44}.npz (verify_1230/align_1230.py).
A1: per query, align = align of its correct class in its task (position_mean model's pre-LayerNorm support tuples). Quartiles Q1 (least aligned) - Q4 are cut
    INSIDE each real action class (rank-based: q = floor(4 * rank / n_class_queries)); both models use the same grouping (same tasks: checked).
    D = (posmean - pooled at Q4) - (posmean - pooled at Q1). Rule (fixed beforehand): mean D over seeds >= +1.0 and same sign -> holds; mean D <= 0 -> not
    supported; else uncertain. Also Q1 posmean - pooled per seed.
A2: accuracy of (a) position mean, (b) shuffled positions, (c) align-then-average; (a)-(b), (c)-(a); 3-seed mean, |diff| >= 0.5 and same sign -> detectable.
Accuracies: per-task accuracy mean x 100, 95% CI = 196 * std / sqrt(n_tasks) (as run.py). Usage: align_analyze_1230.py REPORT_DIR"""
import os, sys
import numpy as np
D_ = sys.argv[1]; SEEDS = (42, 43, 44)
def acc_ci(correct):            # correct (n_tasks, nq) bool
    a = correct.mean(1); return a.mean() * 100.0, 196.0 * a.std() / np.sqrt(len(a))
R = {}; out = []
P = lambda *x: out.append(" ".join(str(y) for y in x))
for s in SEEDS:
    fp, fo = f"{D_}/1230_A_posmean_s{s}.npz", f"{D_}/1230_A_pooled_s{s}.npz"
    if not (os.path.exists(fp) and os.path.exists(fo)): P(f"s{s}: missing npz -> 未量測"); continue
    p, o = np.load(fp), np.load(fo)
    same = all(np.array_equal(p[k], o[k]) for k in ("labels", "real_labels", "batch_classes"))
    P(f"== s{s}: same tasks (labels, real labels, task classes) in both models: {same}")
    if not same: continue
    y = p["labels"]; nt, nq = y.shape
    cp = p["logits"].argmax(-1) == y; co = o["logits"].argmax(-1) == y
    ca, cb, cc = (p["la"].argmax(-1) == y), (p["lb"].argmax(-1) == y), (p["lc"].argmax(-1) == y)
    al_q = np.take_along_axis(p["align"], y, 1)                       # (nt, nq): align of each query's correct class
    rc = p["real_labels"]
    q_ = np.zeros_like(y)
    for c in np.unique(rc):
        m = rc == c; v = al_q[m]; rk = np.argsort(np.argsort(v, kind="stable"), kind="stable"); q_[m] = (4 * rk) // len(v)
    res = dict()
    P(f"accuracy posmean {acc_ci(cp)[0]:.3f} ± {acc_ci(cp)[1]:.3f}; pooled {acc_ci(co)[0]:.3f} ± {acc_ci(co)[1]:.3f}")
    diffs = []
    for k in range(4):
        m = q_ == k; a1, a2 = cp[m].mean() * 100, co[m].mean() * 100; diffs.append(a1 - a2)
        P(f"  Q{k + 1} (n={m.sum()}, align mean {al_q[m].mean():+.5f}): posmean {a1:.3f}  pooled {a2:.3f}  diff {a1 - a2:+.3f}")
    res["D"] = diffs[3] - diffs[0]; res["Q1"] = diffs[0]; res["diffs"] = diffs
    P(f"  D = (Q4 diff) - (Q1 diff) = {diffs[3]:+.3f} - ({diffs[0]:+.3f}) = {res['D']:+.3f}")
    A, SS, SD = p["align"].ravel(), p["s_same"].ravel(), p["s_diff"].ravel()
    P(f"  align per (task, class) n={A.size}: mean {A.mean():+.5f}, quartiles {np.percentile(A, 25):+.5f} / {np.median(A):+.5f} / {np.percentile(A, 75):+.5f}; "
      f"S_same mean {SS.mean():.5f}, S_diff mean {SD.mean():.5f}; share align > 0 {(A > 0).mean() * 100:.1f}%")
    bc = p["batch_classes"]; rows = []
    for c in np.unique(bc):
        mc = bc == c; mq = rc == c
        rows.append((int(c), p["align"][mc].mean(), (cp[mq].mean() - co[mq].mean()) * 100, int(mq.sum())))
    rows.sort(key=lambda r: r[1])
    P("  per test class (sorted by mean align): class / mean align / posmean - pooled (queries)")
    for r in rows: P(f"    class {r[0]:3d}  align {r[1]:+.5f}  diff {r[2]:+.3f}  (n={r[3]})")
    al_c, df_c = np.array([r[1] for r in rows]), np.array([r[2] for r in rows])
    res["class_corr"] = float(np.corrcoef(al_c, df_c)[0, 1]); P(f"  Pearson r (class mean align vs class diff, {len(rows)} classes): {res['class_corr']:+.3f}")
    (aa, ea), (ab, eb), (ac, ec) = acc_ci(ca), acc_ci(cb), acc_ci(cc)
    res.update(a=aa, b=ab, c=ac, ab=aa - ab, ca=ac - aa)
    P(f"  A2: (a) {aa:.3f} ± {ea:.3f}; (b) shuffled {ab:.3f} ± {eb:.3f}; (c) align-then-average {ac:.3f} ± {ec:.3f}; (a)-(b) {aa - ab:+.3f}; (c)-(a) {ac - aa:+.3f}")
    R[s] = res
P("== summary over seeds " + str(sorted(R)))
if R:
    Ds = np.array([R[s]["D"] for s in sorted(R)]); md = Ds.mean(); sg = np.all(Ds > 0) or np.all(Ds < 0)
    v = "成立（越對齊，先平均越有利）" if (md >= 1.0 and sg) else ("不支持" if md <= 0 else "不確定")
    P(f"A1: D per seed {np.round(Ds, 3).tolist()} mean {md:+.3f} same sign {sg} -> {v}")
    P(f"A1: Q1 posmean - pooled per seed {[round(R[s]['Q1'], 3) for s in sorted(R)]} (negative = averaging hurts the least aligned)")
    for k, nm in (("ab", "(a)-(b)"), ("ca", "(c)-(a)")):
        x = np.array([R[s][k] for s in sorted(R)]); sg = np.all(x > 0) or np.all(x < 0)
        P(f"A2 {nm}: per seed {np.round(x, 3).tolist()} mean {x.mean():+.3f} -> {'可偵測' if (abs(x.mean()) >= 0.5 and sg) else '不可偵測'}")
print("\n".join(out))
