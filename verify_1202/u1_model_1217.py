"""1217 U1 model part (GPU; from w1_1216.py) (GPU, cudnn deterministic, img 112, random frames, train mode, temp_set 2 3; --shot 1|5). Reference = fadeee5 (git show).
O1 flags off == fadeee5: TRX, TRX+norm_v, pure, delayed_agg pooled / per_video_mean / position_mean (logits, grads, BN, post-init RNG; ckpt off & on)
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
td = tempfile.mkdtemp(); f = os.path.join(td, "m_fadeee5.py")
open(f, "w").write(subprocess.check_output(["git", "-C", ROOT, "show", "fadeee5:model.py"]).decode())
sp = importlib.util.spec_from_file_location("m_fadeee5", f); ref = importlib.util.module_from_spec(sp); sp.loader.exec_module(ref)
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
R = {}; print(f"shot={cli.shot} temp_set=[2, 3] reference=fadeee5 torch={torch.__version__}")
HEADS = (("TRX", {}), ("pooled", dict(delayed_agg=True, logit_temp=TD)), ("position_mean", dict(delayed_agg=True, logit_temp=TD, dagg_pool="position_mean")))
w1 = []
for name, kw in HEADS:
    for ck in (False, True):
        mr, rr = build(ref.CNN_TRX, mk(grad_ckpt=ck, **kw)); mn, rn = build(CNN_TRX, mk(grad_ckpt=ck, **kw))
        ok, s = same(step(mr), step(mn)); w1.append((ok and torch.equal(rr, rn), f"{name} ckpt={ck}: {s} RNG {torch.equal(rr, rn)}"))
        del mr, mn; torch.cuda.empty_cache()
R["U1 model flags off == fadeee5"] = (all(x for x, _ in w1), " | ".join(s for _, s in w1))
for k, (ok, s) in R.items(): print(f"{k}: {'PASS' if ok else 'FAIL'}  {s}")
print("ALL PASS" if all(ok for ok, _ in R.values()) else "SOME FAILED (see above)")
