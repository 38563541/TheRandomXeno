"""1213 verification (GPU, cudnn deterministic, img 112, random frames, train mode, temp_set from --temp_set; --shot 1|5). Reference = 756d674 (git show).
V1 every other head == 756d674 (TRX; TRX+norm_v tau 4.634662; pure tau 3.016062; delayed_agg tau 8.347884 pooled; delayed_agg per_video_mean):
   logits, grads, BN running stats, post-init RNG; ckpt off and on
V2 1-shot: position_mean == pooled bitwise (logits, grads, BN)
V3 5-shot: position_mean logits != pooled; embed_linear + conv1 grads non-zero; head logits vs independent float64 implementation, relative error <= 1e-6
V4 position_mean: ckpt on vs off bitwise          + tuple order check: tuples buffer == itertools.combinations(range(8), s), shared by all videos"""
import argparse, importlib.util, itertools, os, random, subprocess, sys, tempfile
import numpy as np, torch, torch.nn as nn
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, ROOT)
from model import CNN_TRX
from utils import loss as trx_loss
p = argparse.ArgumentParser(); p.add_argument("--shot", type=int, default=1); p.add_argument("--temp_set", type=int, nargs="+", default=[2, 3]); cli = p.parse_args()
torch.backends.cudnn.deterministic = True; torch.backends.cudnn.benchmark = False
dev = "cuda"; TAU_D = 8.347884
def mk(**kw):
    d = dict(method="resnet50", trans_linear_in_dim=2048, trans_linear_out_dim=1152, way=5, shot=cli.shot, query_per_class=5, trans_dropout=0.1,
             seq_len=8, img_size=112, num_gpus=1, temp_set=list(cli.temp_set), grad_ckpt=False, delayed_agg=False, delayed_agg_pure=False, logit_temp=1.0)
    d.update(kw); return argparse.Namespace(**d)
def seed(s): random.seed(s); np.random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)
td = tempfile.mkdtemp(); f = os.path.join(td, "m_756d674.py")
open(f, "w").write(subprocess.check_output(["git", "-C", ROOT, "show", "756d674:model.py"]).decode())
sp = importlib.util.spec_from_file_location("m_756d674", f); ref = importlib.util.module_from_spec(sp); sp.loader.exec_module(ref)
def build(cls, a):
    seed(42); m = cls(a); r = torch.get_rng_state().clone(); return m.to(dev).train(), r
g = torch.Generator().manual_seed(1)
sup = torch.rand(5 * cli.shot * 8, 3, 112, 112, generator=g).to(dev); tgt = torch.rand(25 * 8, 3, 112, 112, generator=g).to(dev)
sl = torch.arange(5).repeat_interleave(cli.shot).float().to(dev); tl = torch.arange(5).repeat_interleave(5).to(dev)
def step(m):
    m.zero_grad(set_to_none=True); seed(123); lo = m(sup, sl, tgt)["logits"]; (trx_loss(lo, tl, dev) / 16).backward()
    gr = {n: (None if q.grad is None else q.grad.detach().clone()) for n, q in m.named_parameters()}
    bn = {n: (b.running_mean.clone(), b.running_var.clone()) for n, b in m.resnet.named_modules() if isinstance(b, nn.BatchNorm2d)}
    return lo.detach().clone(), gr, bn
def same(x, y):
    (la, ga, ba), (lb, gb, bb) = x, y
    gw = max((ga[n] - gb[n]).abs().max().item() for n in ga if ga[n] is not None and gb.get(n) is not None)
    nm = [n for n in ga if (ga[n] is None) != (gb.get(n) is None)]
    bw = max(max((ba[n][0] - bb[n][0]).abs().max().item(), (ba[n][1] - bb[n][1]).abs().max().item()) for n in ba)
    l = (la - lb).abs().max().item()
    return (l == 0 and gw == 0 and not nm and bw == 0), f"logits {l:.1e} grads {gw:.1e} None-mismatch {nm} BN {bw:.1e}"
R = {}; print(f"shot={cli.shot} temp_set={cli.temp_set} reference=756d674 torch={torch.__version__}")
v1 = []
for name, kw in (("TRX", {}), ("TRX+norm_v", dict(trx_norm_v=True, logit_temp=4.634662)), ("pure", dict(delayed_agg_pure=True, logit_temp=3.016062)),
                 ("dagg pooled", dict(delayed_agg=True, logit_temp=TAU_D)), ("dagg per_video_mean", dict(delayed_agg=True, logit_temp=TAU_D, dagg_pool="per_video_mean"))):
    for ck in (False, True):
        mr, rr = build(ref.CNN_TRX, mk(grad_ckpt=ck, **kw)); mn, rn = build(CNN_TRX, mk(grad_ckpt=ck, **kw))
        ok, s = same(step(mr), step(mn)); v1.append((ok and torch.equal(rr, rn), f"{name} ckpt={ck}: {s} RNG {torch.equal(rr, rn)}"))
        del mr, mn; torch.cuda.empty_cache()
R["V1 other heads == 756d674"] = (all(x for x, _ in v1), " | ".join(s for _, s in v1))
KW = dict(delayed_agg=True, logit_temp=TAU_D)
mp, _ = build(CNN_TRX, mk(**KW)); po = step(mp); del mp
mq, _ = build(CNN_TRX, mk(dagg_pool="position_mean", **KW)); qo = step(mq)
tok = all(torch.equal(t.tuples.cpu(), torch.tensor(list(itertools.combinations(range(8), s)))) for t, s in zip(mq.transformers, cli.temp_set))
R["tuple order"] = (tok, f"tuples buffer == itertools.combinations(range(8), s) for s in {cli.temp_set}: {tok}; one buffer per head, indexed identically for every video (index_select on the frame axis)")
if cli.shot == 1:
    ok, s = same(po, qo); R["V2 1-shot position_mean == pooled"] = (ok, s)
else:
    feats = {}
    h = mq.transformers[0].register_forward_hook(lambda mod, i, o: feats.__setitem__("in", [x.detach() for x in i]))
    seed(123)
    with torch.no_grad(): mq(sup, sl, tgt)
    h.remove(); s_f, s_l, q_f = feats["in"]
    errs = []
    with torch.no_grad():
        for t, ss in zip(mq.transformers, cli.temp_set):
            t.eval(); lo = t(s_f, s_l, q_f)["logits"].double(); t.train()
            W, b = t.embed_linear.weight.double(), t.embed_linear.bias.double(); gw, gb, eps = t.norm.weight.double(), t.norm.bias.double(), t.norm.eps
            pe = t.pe.pe[0, :8].double()
            combs = list(itertools.combinations(range(8), ss))
            def emb(x):   # (n, 8, 2048) -> (n, T, D) pre-LN, float64, explicit tuple loop
                x = x.double() + pe
                return torch.stack([x[:, list(c), :].reshape(x.shape[0], -1) for c in combs], 1) @ W.t() + b
            def ln(z): mu = z.mean(-1, keepdim=True); var = ((z - mu) ** 2).mean(-1, keepdim=True); return (z - mu) / torch.sqrt(var + eps) * gw + gb
            qs = ln(emb(q_f)); se = emb(s_f)
            refl = torch.zeros_like(lo)
            for c in torch.unique(s_l):
                cs = ln(se[s_l == c].mean(0))                               # (T, D)
                d2 = ((qs[:, :, None, :] - cs[None, None]) ** 2).sum(-1)    # (nq, Tq, Ts) direct differences
                refl[:, c.long()] = -0.5 * (d2.min(-1).values.mean(-1) + d2.min(-2).values.mean(-1)) / TAU_D
            errs.append(((lo - refl).abs().max() / refl.abs().max()).item())
    eg = [qo[1][n].abs().sum().item() for n in qo[1] if "embed_linear.weight" in n]
    c1 = qo[1]["resnet.0.weight"].abs().sum().item()
    ok3 = (not torch.equal(po[0], qo[0])) and max(errs) <= 1e-6 and all(x > 0 for x in eg) and c1 > 0
    R["V3 5-shot position_mean"] = (ok3, f"logits vs pooled max|d|={(po[0]-qo[0]).abs().max().item():.4e}; relative error vs float64 implementation per head = {[f'{e:.2e}' for e in errs]} (limit 1e-6); "
                                    f"embed_linear.weight grad |sum| per head = {[f'{x:.4e}' for x in eg]}; conv1 grad {c1:.4e}")
del mq
m0, _ = build(CNN_TRX, mk(dagg_pool="position_mean", **KW)); m1, _ = build(CNN_TRX, mk(dagg_pool="position_mean", grad_ckpt=True, **KW))
ok, s = same(step(m0), step(m1)); R["V4 position_mean ckpt on vs off"] = (ok, s); del m0, m1
try: CNN_TRX(mk(dagg_pool="position_mean")); R["guard"] = (False, "no error")
except ValueError: R["guard"] = (True, "position_mean without --delayed_agg -> ValueError")
for k, (ok, s) in R.items(): print(f"{k}: {'PASS' if ok else 'FAIL'}  {s}")
print("ALL PASS" if all(ok for ok, _ in R.values()) else "SOME FAILED (see above)")
