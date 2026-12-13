"""1214 verification (GPU, cudnn deterministic, img 112, random frames, train mode, temp_set 2 3; --shot 1|5). Reference = 4eae851 (git show).
O1 flags off == 4eae851: TRX, TRX+norm_v, pure, delayed_agg pooled / per_video_mean / position_mean (logits, grads, BN, post-init RNG; ckpt off & on)
O2 --log_head_range (logging only) == off (logits, grads, BN)
B1 --head_scale_ema: first batch s_h / s_ref reported; logits change vs off; head_scale is a buffer (not a parameter, no grad); ckpt on vs off bitwise
   (incl. head_scale); eval() forward does not change head_scale
B2 --ln_no_affine: logits at init == flag off (bitwise); LayerNorm has no parameters; ckpt on vs off bitwise"""
import argparse, importlib.util, os, random, subprocess, sys, tempfile
import numpy as np, torch, torch.nn as nn
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, ROOT)
from model import CNN_TRX
from utils import loss as trx_loss
p = argparse.ArgumentParser(); p.add_argument("--shot", type=int, default=1); cli = p.parse_args()
torch.backends.cudnn.deterministic = True; torch.backends.cudnn.benchmark = False
dev = "cuda"; TD = 8.347884
def mk(**kw):
    d = dict(method="resnet50", trans_linear_in_dim=2048, trans_linear_out_dim=1152, way=5, shot=cli.shot, query_per_class=5, trans_dropout=0.1,
             seq_len=8, img_size=112, num_gpus=1, temp_set=[2, 3], grad_ckpt=False, delayed_agg=False, delayed_agg_pure=False, logit_temp=1.0)
    d.update(kw); return argparse.Namespace(**d)
def seed(s): random.seed(s); np.random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)
td = tempfile.mkdtemp(); f = os.path.join(td, "m_4eae851.py")
open(f, "w").write(subprocess.check_output(["git", "-C", ROOT, "show", "4eae851:model.py"]).decode())
sp = importlib.util.spec_from_file_location("m_4eae851", f); ref = importlib.util.module_from_spec(sp); sp.loader.exec_module(ref)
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
    nm = [n for n in ga if (ga[n] is None) != (gb.get(n) is None)] + [n for n in gb if n not in ga]
    bw = max(max((ba[n][0] - bb[n][0]).abs().max().item(), (ba[n][1] - bb[n][1]).abs().max().item()) for n in ba)
    l = (la - lb).abs().max().item()
    return (l == 0 and gw == 0 and not nm and bw == 0), f"logits {l:.1e} grads {gw:.1e} key/None-mismatch {nm} BN {bw:.1e}"
R = {}; print(f"shot={cli.shot} temp_set=[2, 3] reference=4eae851 torch={torch.__version__}")
HEADS = (("TRX", {}), ("TRX+norm_v", dict(trx_norm_v=True, logit_temp=4.634662)), ("pure", dict(delayed_agg_pure=True, logit_temp=3.016062)),
         ("pooled", dict(delayed_agg=True, logit_temp=TD)), ("per_video_mean", dict(delayed_agg=True, logit_temp=TD, dagg_pool="per_video_mean")),
         ("position_mean", dict(delayed_agg=True, logit_temp=TD, dagg_pool="position_mean")))
o1, o2 = [], []
for name, kw in HEADS:
    for ck in (False, True):
        mr, rr = build(ref.CNN_TRX, mk(grad_ckpt=ck, **kw)); mn, rn = build(CNN_TRX, mk(grad_ckpt=ck, **kw))
        ok, s = same(step(mr), step(mn)); o1.append((ok and torch.equal(rr, rn), f"{name} ckpt={ck}: {s} RNG {torch.equal(rr, rn)}"))
        if not ck:
            mf, _ = build(CNN_TRX, mk(**kw)); ml, _ = build(CNN_TRX, mk(log_head_range=True, **kw)); ok2, s2 = same(step(mf), step(ml)); del mf   # fresh models
            o2.append((ok2 and ml.last_head_ranges is not None, f"{name}: {s2}; logged ranges {[round(x, 4) for x in ml.last_head_ranges.tolist()]}")); del ml
        del mr, mn; torch.cuda.empty_cache()
R["O1 flags off == 4eae851"] = (all(x for x, _ in o1), " | ".join(s for _, s in o1))
R["O2 --log_head_range == off"] = (all(x for x, _ in o2), " | ".join(s for _, s in o2))
DK = dict(delayed_agg=True, logit_temp=TD, dagg_pool="position_mean" if cli.shot == 5 else "pooled")
m0, _ = build(CNN_TRX, mk(**DK)); out0 = step(m0); del m0
m1, _ = build(CNN_TRX, mk(head_scale_ema=True, **DK))
pn = [n for n, _ in m1.named_parameters()]; bufs = dict(m1.named_buffers())
out1 = step(m1); s = m1.head_scale.clone()
m1.eval()
with torch.no_grad(): seed(123); m1(sup, sl, tgt)
ev_same = torch.equal(m1.head_scale, s); m1.train()
m1c, _ = build(CNN_TRX, mk(head_scale_ema=True, grad_ckpt=True, **DK)); out1c = step(m1c)
okc, sc = same(out1, out1c); bufeq = torch.equal(s, m1c.head_scale)
ok = (not torch.equal(out0[0], out1[0])) and "head_scale" in bufs and "head_scale" not in pn and not m1.head_scale.requires_grad and okc and bufeq and ev_same
R["B1 --head_scale_ema"] = (ok, f"{DK['dagg_pool']}: first batch s_h = {[f'{x:.6f}' for x in s.tolist()]}, s_ref = {s.mean().item():.6f}, s_ref/s_h = {[f'{x:.6f}' for x in (s.mean() / s).tolist()]}; "
                             f"logits vs off max|d| = {(out0[0]-out1[0]).abs().max().item():.4e}; head_scale buffer (in state_dict: {'head_scale' in m1.state_dict()}), not a parameter, requires_grad {m1.head_scale.requires_grad}; "
                             f"ckpt on vs off: {sc}, head_scale equal {bufeq}; eval forward leaves head_scale unchanged: {ev_same}")
del m1, m1c
mA, _ = build(CNN_TRX, mk(**DK)); mB, _ = build(CNN_TRX, mk(ln_no_affine=True, **DK))
seed(123)
with torch.no_grad(): la = mA(sup, sl, tgt)["logits"]
seed(123)
with torch.no_grad(): lb = mB(sup, sl, tgt)["logits"]
lnp = [n for n, _ in mB.named_parameters() if ".norm." in n]
mBc, _ = build(CNN_TRX, mk(ln_no_affine=True, grad_ckpt=True, **DK)); mB2, _ = build(CNN_TRX, mk(ln_no_affine=True, **DK))
okc, sc = same(step(mB2), step(mBc))
R["B2 --ln_no_affine"] = (torch.equal(la, lb) and not lnp and okc, f"{DK['dagg_pool']}: init logits (train mode, same seeds) vs flag off max|d| = {(la-lb).abs().max().item():.1e} (bitwise {torch.equal(la, lb)}); "
                          f"LayerNorm parameters: {lnp or 'none'}; params {sum(q.numel() for q in mA.parameters()):,} -> {sum(q.numel() for q in mB.parameters()):,}; ckpt on vs off: {sc}")
for kw in (dict(ln_no_affine=True), ):
    try: CNN_TRX(mk(**kw)); R["guard"] = (False, "no error")
    except ValueError: R["guard"] = (True, "--ln_no_affine without --delayed_agg -> ValueError")
for k, (ok, s) in R.items(): print(f"{k}: {'PASS' if ok else 'FAIL'}  {s}")
print("ALL PASS" if all(ok for ok, _ in R.values()) else "SOME FAILED (see above)")
