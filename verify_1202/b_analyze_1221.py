"""1221 B analysis: per query, class distances d = -logit * tau (temp_set 2: one head, logit = -d / tau, tau 8.347884); d+ = true class, d- = nearest wrong
class; margin = d- - d+ (> 0 correct); standardized margin = margin / std(5 class distances, population). Per model: mean, median, P(margin < 0) vs error rate.
Pooled vs position_mean on the SAME tasks (same seed): distribution of the per-query margin difference (standardized). Usage: b_analyze_1221.py reports_dir"""
import sys, numpy as np
TAU = 8.347884; R = sys.argv[1]
def load(k):
    try: z = np.load(f"{R}/1221_B_{k}.npz")
    except FileNotFoundError: return None
    d = -z["logits"].astype(np.float64) * TAU; y = z["labels"]
    dp = np.take_along_axis(d, y[..., None], -1)[..., 0]; dw = d.copy(); np.put_along_axis(dw, y[..., None], np.inf, -1); dm = dw.min(-1)
    m = dm - dp; sm = m / d.std(-1); err = 1 - z["acc"].mean()
    return dict(m=m.reshape(-1), sm=sm.reshape(-1), err=err, acc=z["acc"].mean() * 100)
for s in (42, 43, 44):
    P, Q = load(f"pooled_s{s}"), load(f"posmean_s{s}")
    for nm, X in (("pooled", P), ("position_mean", Q)):
        if X is None: print(f"s{s} {nm}: not measured (no npz)"); continue
        print(f"s{s} {nm}: acc {X['acc']:.3f}; margin mean {X['m'].mean():.4f} median {np.median(X['m']):.4f}; std-margin mean {X['sm'].mean():.4f} median {np.median(X['sm']):.4f}; "
              f"P(margin<0) {np.mean(X['m'] < 0) * 100:.3f}% vs error rate {X['err'] * 100:.3f}% (ties counted as wrong by argmax? margin==0: {np.mean(X['m'] == 0) * 100:.3f}%)")
    if P is not None and Q is not None:
        dd = Q["sm"] - P["sm"]; q = np.percentile(dd, [5, 25, 50, 75, 95])
        print(f"s{s} position_mean - pooled std-margin per query: mean {dd.mean():+.4f} median {np.median(dd):+.4f} p5/p25/p75/p95 {q[0]:+.3f}/{q[1]:+.3f}/{q[3]:+.3f}/{q[4]:+.3f}; "
              f"share > 0 {np.mean(dd > 0) * 100:.2f}%; both correct {np.mean((P['m'] > 0) & (Q['m'] > 0)) * 100:.2f}% only pooled {np.mean((P['m'] > 0) & (Q['m'] <= 0)) * 100:.2f}% "
              f"only posmean {np.mean((P['m'] <= 0) & (Q['m'] > 0)) * 100:.2f}% both wrong {np.mean((P['m'] <= 0) & (Q['m'] <= 0)) * 100:.2f}%")
