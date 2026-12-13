"""1213b: logit statistics and pairs/triples agreement from reports/1213b_<M>.npz (per test task: pairs/triples/all logits (5 queries x 5 classes), labels).
Per head: logits mean / sd over all values; per-query range (max - min over the 5 class logits) mean / median / max; range ratio triples / pairs.
Agreement (query level, 10000 tasks x 5 queries): same argmax; both correct / only pairs / only triples / both wrong.
Correlation: Pearson r of the 5 class logits of the two heads per query -> mean and median over queries; and pooled r of per-query-centred logits."""
import sys, numpy as np
for k in sys.argv[1:]:
    try: z = np.load(f"reports/1213b_{k}.npz")
    except FileNotFoundError: print(f"{k}: npz not found"); continue
    P, T, A, Y = z["pairs"].reshape(-1, 5).astype(np.float64), z["triples"].reshape(-1, 5).astype(np.float64), z["all"].reshape(-1, 5), z["labels"].reshape(-1)
    assert np.allclose(A, (P + T) / 2, rtol=1e-5, atol=1e-4)
    rp, rt = P.max(1) - P.min(1), T.max(1) - T.min(1)
    pp, pt = P.argmax(1), T.argmax(1); cp, ct = pp == Y, pt == Y
    Pc, Tc = P - P.mean(1, keepdims=True), T - T.mean(1, keepdims=True)
    r = (Pc * Tc).sum(1) / np.sqrt((Pc ** 2).sum(1) * (Tc ** 2).sum(1))
    pooled = (Pc * Tc).sum() / np.sqrt((Pc ** 2).sum() * (Tc ** 2).sum())
    n = len(Y)
    print(f"{k} queries={n} | pairs: mean {P.mean():.4f} sd {P.std(ddof=1):.4f} range mean/median/max {rp.mean():.4f}/{np.median(rp):.4f}/{rp.max():.4f} | "
          f"triples: mean {T.mean():.4f} sd {T.std(ddof=1):.4f} range mean/median/max {rt.mean():.4f}/{np.median(rt):.4f}/{rt.max():.4f} | range ratio triples/pairs {rt.mean()/rp.mean():.4f} | "
          f"same prediction {np.mean(pp == pt)*100:.3f}% | both correct {np.mean(cp & ct)*100:.3f}% only pairs {np.mean(cp & ~ct)*100:.3f}% only triples {np.mean(~cp & ct)*100:.3f}% both wrong {np.mean(~cp & ~ct)*100:.3f}% | "
          f"per-query r mean {np.nanmean(r):.4f} median {np.nanmedian(r):.4f} (nan {np.isnan(r).sum()}) pooled centred r {pooled:.4f} | query-level acc pairs {cp.mean()*100:.3f} triples {ct.mean()*100:.3f} all {np.mean(A.argmax(1)==Y)*100:.3f}")
