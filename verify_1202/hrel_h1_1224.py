"""1224 hybrid_rel gate H1 (GPU, cudnn deterministic, img 112, random frames, 1-shot, temp_set 2): --hybrid_rel with the 1221 C1 model setting
(delayed_agg pooled ts2, cos_temp): logits change vs no relation (shared weights identical); relation params (intra/inter) and conv1 have non-zero grads;
post-init CPU torch/python/numpy RNG == no relation; checkpointing on vs off bitwise."""
import argparse, os, random, sys
import numpy as np, torch, torch.nn as nn
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, ROOT)
from model import CNN_TRX
from utils import loss as trx_loss
torch.backends.cudnn.deterministic = True; torch.backends.cudnn.benchmark = False
def mk(**kw):
    d = dict(method="resnet50", trans_linear_in_dim=2048, trans_linear_out_dim=1152, way=5, shot=1, query_per_class=5, trans_dropout=0.1, seq_len=8, img_size=112,
             num_gpus=1, temp_set=[2], grad_ckpt=False, delayed_agg=True, logit_temp=1.0, dagg_distance="cos_temp"); d.update(kw); return argparse.Namespace(**d)
def seed(s): random.seed(s); np.random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)
def build(a): seed(42); m = CNN_TRX(a); r = (torch.get_rng_state().clone(), repr(random.getstate()), repr(np.random.get_state())); return m.cuda().train(), r
g = torch.Generator().manual_seed(1)
sup = torch.rand(40, 3, 112, 112, generator=g).cuda(); tgt = torch.rand(200, 3, 112, 112, generator=g).cuda()
sl = torch.arange(5).float().cuda(); tl = torch.arange(5).repeat_interleave(5).cuda()
def step(m):
    m.zero_grad(set_to_none=True); seed(123); lo = m(sup, sl, tgt)["logits"]; (trx_loss(lo, tl, "cuda") / 16).backward()
    return lo.detach(), {n: (None if q.grad is None else q.grad.detach().clone()) for n, q in m.named_parameters()}
m0, r0 = build(mk()); m1, r1 = build(mk(hybrid_rel=True))
shared = all(torch.equal(m0.state_dict()[k], m1.state_dict()[k]) for k in m0.state_dict())
l0, g0 = step(m0); l1, g1 = step(m1)
rel = {n: (None if v is None else float(v.abs().sum())) for n, v in g1.items() if ".intra." in n or ".inter." in n}
c1 = float(g1["resnet.0.weight"].abs().sum())
rng = torch.equal(r0[0], r1[0]) and r0[1] == r1[1] and r0[2] == r1[2]
m2, _ = build(mk(hybrid_rel=True)); m3, _ = build(mk(hybrid_rel=True, grad_ckpt=True)); l2, g2 = step(m2); l3, g3 = step(m3)
ck = torch.equal(l2, l3) and all((g2[n] is None and g3[n] is None) or torch.equal(g2[n], g3[n]) for n in g2)
nrel = sum(q.numel() for n, q in m1.named_parameters() if ".intra." in n or ".inter." in n)
print(f"shared weights identical: {shared}; logits changed: {not torch.equal(l0, l1)} (max|d| {(l0 - l1).abs().max().item():.4e})")
print(f"relation params {nrel:,}; zero/None grads among them: {[n for n, v in rel.items() if not v]}; min |grad sum| {min(v for v in rel.values() if v):.3e}; conv1 grad {c1:.4e}")
print(f"post-init RNG == no relation: {rng}; ckpt on vs off bitwise: {ck}")
ok = shared and not torch.equal(l0, l1) and all(rel.values()) and c1 > 0 and rng and ck
print("H1 PASS" if ok else "H1 FAIL")
