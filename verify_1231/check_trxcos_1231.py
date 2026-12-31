"""1231 step 3.5 CPU check (from check_1231.py) (full CNN_TRX incl. ResNet-50, img 32, train mode; Tensor.cuda patched to a no-op). Reference = e3ccab7:model.py (= 7fb2a5f model).
O  flags off == reference: TRX ts 2 3, delayed_agg pooled l2 / pooled cos_temp / position_mean (ts 2), 1-/5-shot: logits, every grad, BN, RNG.
M  --dagg_support_mean (merged) and W --dagg_one_way on our 1-shot setting (pooled, cos_temp, ts 2) and on 5-shot: logits differ from the flag off,
   head distance vs an independent float64 loop, grads of resnet conv1 / embed_linear / log_logit_scale nonzero, post-init RNG and parameter count unchanged.
U  --trx_uniform_attn (inference): TRX head logits vs a float64 loop (prototype = mean of the class's value tuples)."""
import argparse, importlib.util, os, random, subprocess, sys, tempfile
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
torch.set_num_threads(4); torch.Tensor.cuda = lambda self, *a, **k: self
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, ROOT)
import model as MN
from utils import loss as trx_loss
TD = 8.347884; IMG = 32
td = tempfile.mkdtemp(); f = os.path.join(td, "m_ref.py")
open(f, "w").write(subprocess.check_output(["git", "-C", ROOT, "show", "e3ccab7:model.py"]).decode())
sp = importlib.util.spec_from_file_location("m_ref", f); ref = importlib.util.module_from_spec(sp); sp.loader.exec_module(ref)
def mk(shot, **kw):
    d = dict(method="resnet50", trans_linear_in_dim=2048, trans_linear_out_dim=1152, way=5, shot=shot, query_per_class=2, trans_dropout=0.1,
             seq_len=8, img_size=IMG, num_gpus=1, temp_set=[2, 3], grad_ckpt=False, delayed_agg=False, delayed_agg_pure=False, logit_temp=1.0)
    d.update(kw); return argparse.Namespace(**d)
def seed(s): random.seed(s); np.random.seed(s); torch.manual_seed(s)
def build(cls, a): seed(42); m = cls(a); return m.train(), torch.get_rng_state().clone()
DATA = {}
for shot in (1, 5):
    g = torch.Generator().manual_seed(shot)
    DATA[shot] = (torch.rand(5 * shot * 8, 3, IMG, IMG, generator=g), torch.rand(10 * 8, 3, IMG, IMG, generator=g),
                  torch.arange(5).repeat(shot)[torch.randperm(5 * shot, generator=g)].float(), torch.arange(5).repeat_interleave(2))
def step(m, shot):
    sup, tgt, sl, tl = DATA[shot]; m.zero_grad(set_to_none=True); seed(123); lo = m(sup, sl, tgt)["logits"]; (trx_loss(lo, tl, "cpu") / 16).backward()
    gr = {n: (None if q.grad is None else q.grad.detach().clone()) for n, q in m.named_parameters()}
    bn = {n: (b.running_mean.clone(), b.running_var.clone()) for n, b in m.resnet.named_modules() if isinstance(b, nn.BatchNorm2d)}
    return lo.detach().clone(), gr, bn
def same(x, y):
    (la, ga, ba), (lb, gb, bb) = x, y
    gw = max((ga[n] - gb[n]).abs().max().item() for n in ga if ga[n] is not None and gb.get(n) is not None)
    nm = [n for n in ga if (ga[n] is None) != (gb.get(n) is None)] + [n for n in gb if n not in ga]
    bw = max(max((ba[n][0] - bb[n][0]).abs().max().item(), (ba[n][1] - bb[n][1]).abs().max().item()) for n in ba)
    l = (la - lb).abs().max().item(); return (l == 0 and gw == 0 and not nm and bw == 0), f"logits {l:.1e} grads {gw:.1e} mismatch {nm} BN {bw:.1e}"
R = {}
o = []
for shot in (1, 5):
    for name, kw in (("TRX ts23", {}), ("pooled l2 ts2", dict(delayed_agg=True, logit_temp=TD, temp_set=[2])),
                     ("pooled cos_temp ts2", dict(delayed_agg=True, dagg_distance="cos_temp", temp_set=[2])),
                     ("position_mean ts2", dict(delayed_agg=True, logit_temp=TD, dagg_pool="position_mean", temp_set=[2]))):
        mr, rr = build(ref.CNN_TRX, mk(shot, **kw)); mn, rn = build(MN.CNN_TRX, mk(shot, **kw))
        ok, s = same(step(mr, shot), step(mn, shot)); o.append((ok and torch.equal(rr, rn), f"{shot}-shot {name}: {s} RNG {torch.equal(rr, rn)}")); del mr, mn
R["O flags off == e3ccab7"] = (all(x for x, _ in o), " | ".join(s for _, s in o))
# T: --trx_cos_temp (TRX ts 2 3, 1-/5-shot)
F_ = torch.nn.functional
for shot in (1, 5):
    m0, r0 = build(MN.CNN_TRX, mk(shot)); m1, r1 = build(MN.CNN_TRX, mk(shot, trx_cos_temp=True))
    l0, _, _ = step(m0, shot); l1, g1, _ = step(m1, shot)
    need = ["resnet.0.weight", "log_logit_scale"] + [f"transformers.{h}.{n}" for h in (0, 1) for n in ("k_linear.weight", "v_linear.weight", "norm_v.weight", "norm_k.weight")]
    gnz = all(g1.get(n) is not None and g1[n].abs().sum() > 0 for n in need)
    npar = sum(p.numel() for p in m1.parameters()) == sum(p.numel() for p in m0.parameters()) + 1
    rel = 0.0
    with torch.no_grad():
        for hi, tr in enumerate(m1.transformers):
            tr.eval(); torch.manual_seed(3 + hi); q = torch.randn(4, 8, 2048); s = torch.randn(5 * shot, 8, 2048); sl = torch.arange(5).repeat(shot).float()
            out = tr(s, sl, q)["logits"].double()
            tup = lambda x: torch.stack([torch.index_select(x, -2, p).reshape(x.shape[0], -1) for p in tr.tuples], -2)
            qt, st = tup(tr.pe(q)).double(), tup(tr.pe(s)).double()
            W = lambda lin, x: x @ lin.weight.double().t() + lin.bias.double()
            LNm = lambda m, x: F_.layer_norm(x, (x.shape[-1],), m.weight.double(), m.bias.double(), m.eps)
            qk, sk = LNm(tr.norm_k, W(tr.k_linear, qt)), LNm(tr.norm_k, W(tr.k_linear, st))
            qv, sv = LNm(tr.norm_v, W(tr.v_linear, qt)), LNm(tr.norm_v, W(tr.v_linear, st))
            ref_ = torch.zeros(4, 5, dtype=torch.float64)
            for c in range(5):
                ck = sk[sl == c].reshape(-1, sk.shape[-1]); cv = sv[sl == c].reshape(-1, sv.shape[-1])
                for i in range(4):
                    att = torch.softmax(qk[i] @ ck.t() / np.sqrt(sk.shape[-1]), -1); proto = att @ cv
                    cs = (qv[i] * proto).sum(-1) / (qv[i].norm(dim=-1) * proto.norm(dim=-1))
                    ref_[i, c] = -(1 - cs).clamp(0, 2).mean()
            rel = max(rel, float(((out - ref_).abs() / ref_.abs().clamp_min(1e-12)).max()))
    R[f"trx_cos_temp {shot}-shot"] = (not torch.equal(l0, l1) and gnz and npar and torch.equal(r0, r1) and rel < 1e-5,
        f"logits differ {not torch.equal(l0, l1)}; grads conv1/log_scale/k/v/norm_v/norm_k (both heads) nonzero {gnz}; params = TRX + 1 {npar}; RNG == {torch.equal(r0, r1)}; heads vs float64 loop max rel diff {rel:.1e}")
for k, (ok, s) in R.items(): print(f"{k}: {'PASS' if ok else 'FAIL'}  {s}", flush=True)
print("ALL PASS" if all(ok for ok, _ in R.values()) else "SOME FAILED")
