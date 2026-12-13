"""1214 A4: per-head scale diagnostics of a finished run's checkpoint10000.pt (iteration-10000 test model).
Weights (CPU): LayerNorm weight mean / L2 norm (delayed_agg heads: norm; TRX: norm_k (keys only; TRX values are not normalised)),
embed_linear (delayed_agg) or v_linear (TRX) weight Frobenius norm.
Geometry (first 1000 iteration-10000 test tasks, reproduced as eval_heads_1213b.py; head logits asserted bitwise equal to reports/1213b_<M>.npz):
in the space each head compares (delayed_agg: post-LayerNorm tuples; position_mean: query tuples vs the class position-mean tuples; TRX: value tuples
v_linear(pe(tuple)) of query and support), per head: mean squared tuple norm, mean squared query-support tuple distance over all pairs,
and the Hausdorff ingredients vs the true class (mean over query tuples of the min distance; mean over class tuples of the min distance).
Usage: python verify_1202/diag_heads_1214.py LABEL RUN_STDOUT_LOG CKPT_DIR N_TASKS"""
import os, shlex, sys, time
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, ROOT); os.chdir(ROOT)
label, runlog, ckdir, ntask = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4])
args = shlex.split(open(runlog).read().splitlines()[2][len("args: "):])
i = args.index("-c"); args[i + 1] = os.path.expanduser(f"~/trx_data/baseline_1202/eval_1214/{label}_{time.strftime('%m%d_%H%M%S')}")
sys.argv = ["run.py"] + args
import numpy as np, torch, run
from model import TemporalCrossTransformer, DelayedAggTRX
L = run.Learner()
sd = torch.load(os.path.join(ckdir, "checkpoint10000.pt"), map_location="cpu", weights_only=False)["model_state_dict"]
for h, s in enumerate(L.args.temp_set):
    p = f"transformers.{h}."
    if f"{p}embed_linear.weight" in sd:
        w = sd.get(f"{p}norm.weight")
        print(f"WEIGHTS {label} head {h} (set {s}): LayerNorm weight mean {w.mean().item():.5f} L2 {w.norm().item():.4f} (|w| mean {w.abs().mean().item():.5f}), bias L2 {sd[f'{p}norm.bias'].norm().item():.4f}; "
              f"embed_linear weight Frobenius {sd[f'{p}embed_linear.weight'].norm().item():.4f}", flush=True)
    else:
        w = sd[f"{p}norm_k.weight"]
        print(f"WEIGHTS {label} head {h} (set {s}): TRX values un-normalised; norm_k weight mean {w.mean().item():.5f} L2 {w.norm().item():.4f}; "
              f"v_linear weight Frobenius {sd[f'{p}v_linear.weight'].norm().item():.4f}; k_linear Frobenius {sd[f'{p}k_linear.weight'].norm().item():.4f}", flush=True)
it = iter(L.video_loader); del it
L.model.load_state_dict(torch.load(os.path.join(ckdir, "checkpoint10000.pt"), map_location=L.device, weights_only=False)["model_state_dict"])
ref = np.load(f"reports/1213b_{label}.npz")
cap = {}
hs = [t.register_forward_hook(lambda m, i_, o, k=k: cap.__setitem__(k, ([x.detach() for x in i_], o["logits"].detach().float().cpu()))) for k, t in enumerate(L.model.transformers)]
def tuples_trx(t, x):
    x = t.pe(x); return t.v_linear(torch.stack([torch.index_select(x, -2, p.to(x.device)).reshape(x.shape[0], -1) for p in t.tuples], -2))
acc = {h: {k: 0.0 for k in ("norm2", "pair", "q2s", "s2q")} for h in range(len(L.model.transformers))}
L.model.eval(); n = 0; eq = True
with torch.no_grad():
    L.video_loader.dataset.train = False
    for task_dict in L.video_loader:
        if n >= ntask: break
        ci, ti, cl, tl, _, _ = L.prepare_task(task_dict); L.model(ci, cl, ti)
        for h, t in enumerate(L.model.transformers):
            (sf, sl_, qf), lo = cap[h]
            eq &= np.array_equal(lo.numpy(), ref["pairs" if h == 0 else "triples"][n])
            if isinstance(t, DelayedAggTRX):
                q = t._make_tuple_set(qf)
                if getattr(L.args, "dagg_pool", "pooled") == "position_mean":
                    pre = t._embed_tuples(sf); cls = torch.unique(sl_)
                    S = {int(c): t.norm(pre[sl_ == c].mean(0, keepdim=True)) for c in cls}
                else:
                    s_all = t._make_tuple_set(sf); S = {int(c): s_all[sl_ == c] for c in torch.unique(sl_)}
            else:
                q = tuples_trx(t, qf); s_all = tuples_trx(t, sf); S = {int(c): s_all[sl_ == c] for c in torch.unique(sl_)}
            allS = torch.cat([v.reshape(-1, v.shape[-1]) for v in S.values()])
            qf_ = q.reshape(-1, q.shape[-1])
            a = acc[h]; a["norm2"] += (torch.cat([qf_, allS]) ** 2).sum(-1).mean().item()
            a["pair"] += (torch.cdist(qf_.double(), allS.double()) ** 2).mean().item()
            q2s = s2q = 0.0
            for j in range(q.shape[0]):
                St = S[int(tl[j])].reshape(-1, q.shape[-1]).double(); d2 = torch.cdist(q[j].double(), St) ** 2
                q2s += d2.min(1).values.mean().item(); s2q += d2.min(0).values.mean().item()
            a["q2s"] += q2s / q.shape[0]; a["s2q"] += s2q / q.shape[0]
        n += 1
for h, a in acc.items():
    print(f"GEOM {label} head {h} (set {L.args.temp_set[h]}) over {n} tasks: mean |tuple|^2 {a['norm2']/n:.3f}; mean query-support tuple d^2 (all pairs) {a['pair']/n:.3f}; "
          f"true class: mean_q min_s d^2 {a['q2s']/n:.3f}, mean_s min_q d^2 {a['s2q']/n:.3f}", flush=True)
print(f"LOGITS_MATCH_1213b {label} first {n} tasks bitwise: {eq}", flush=True)
os._exit(0)
