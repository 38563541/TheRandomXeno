"""1231 CPU check (full CNN_TRX incl. ResNet-50, img 32, train mode; Tensor.cuda patched to a no-op). Reference = e3ccab7:model.py (= 7fb2a5f model).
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
OURS = dict(delayed_agg=True, dagg_distance="cos_temp", temp_set=[2])
LN = lambda h, x: F.layer_norm(x, (x.shape[-1],), h.norm.weight.double(), h.norm.bias.double(), h.norm.eps)
dcos = lambda a, b: min(max(1 - float(a @ b / (a.norm() * b.norm())), 0.0), 2.0)
for flag in ("dagg_support_mean", "dagg_one_way"):
    for shot in (1, 5):
        m0, r0 = build(MN.CNN_TRX, mk(shot, **OURS)); m1, r1 = build(MN.CNN_TRX, mk(shot, **{flag: True}, **OURS))
        l0, _, _ = step(m0, shot); l1, g1, _ = step(m1, shot)
        gnz = all(g1[n] is not None and g1[n].abs().sum() > 0 for n in ("resnet.0.weight", "transformers.0.embed_linear.weight", "log_logit_scale"))
        npar = sum(p.numel() for p in m0.parameters()) == sum(p.numel() for p in m1.parameters())
        h = m1.transformers[0].eval(); torch.manual_seed(7); q = torch.randn(4, 8, 2048); s = torch.randn(5 * shot, 8, 2048); sl = torch.arange(5).repeat(shot).float()
        with torch.no_grad():
            out = h(s, sl, q)["logits"].double()
            qd = h._make_tuple_set(q).double(); sp_ = h._embed_tuples(s).double(); spn = LN(h, sp_); ref_ = torch.zeros(4, 5, dtype=torch.float64)
            for c in range(5):
                if flag == "dagg_support_mean":
                    S = [LN(h, sp_[sl == c].reshape(-1, sp_.shape[-1]).mean(0))]                      # one merged vector
                else:
                    S = list(spn[sl == c].reshape(-1, spn.shape[-1]))
                for i in range(4):
                    q2s = np.mean([min(dcos(qd[i, t], v) for v in S) for t in range(qd.shape[1])])
                    s2q = np.mean([min(dcos(v, qd[i, t]) for t in range(qd.shape[1])) for v in S])
                    ref_[i, c] = -(q2s if flag == "dagg_one_way" else 0.5 * (q2s + s2q))
            rel = float(((out - ref_).abs() / ref_.abs().clamp_min(1e-12)).max())
        R[f"{flag} {shot}-shot"] = (not torch.equal(l0, l1) and gnz and npar and torch.equal(r0, r1) and rel < 1e-5,
                                    f"logits differ {not torch.equal(l0, l1)}; grads conv1/embed/log_scale nonzero {gnz}; params equal {npar}; RNG == {torch.equal(r0, r1)}; head vs float64 loop max rel diff {rel:.1e}")
for shot in (1, 5):
    mu, _ = build(MN.CNN_TRX, mk(shot, trx_uniform_attn=True)); tr = mu.transformers[0].eval()
    torch.manual_seed(1); q = torch.randn(4, 8, 2048); s = torch.randn(5 * shot, 8, 2048); sl = torch.arange(5).repeat(shot).float()
    with torch.no_grad():
        out = tr(s, sl, q)["logits"].double()
        tup = lambda x: torch.stack([torch.index_select(x, -2, p).reshape(x.shape[0], -1) for p in tr.tuples], -2)
        qv = tup(tr.pe(q)).double() @ tr.v_linear.weight.double().t() + tr.v_linear.bias.double()
        sv = tup(tr.pe(s)).double() @ tr.v_linear.weight.double().t() + tr.v_linear.bias.double()
        ref_ = torch.zeros(4, 5, dtype=torch.float64)
        for c in range(5):
            proto = sv[sl == c].reshape(-1, sv.shape[-1]).mean(0)
            for i in range(4): ref_[i, c] = -((qv[i] - proto) ** 2).sum() / tr.tuples_len
        rel = float(((out - ref_).abs() / ref_.abs()).max())
    R[f"trx_uniform_attn {shot}-shot"] = (rel < 1e-4, f"head vs float64 loop max rel diff {rel:.1e}")
for k, (ok, s) in R.items(): print(f"{k}: {'PASS' if ok else 'FAIL'}  {s}", flush=True)
print("ALL PASS" if all(ok for ok, _ in R.values()) else "SOME FAILED")
