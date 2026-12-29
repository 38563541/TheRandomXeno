"""1230b CPU check of the TRX-side flags (full CNN_TRX incl. ResNet-50, img 32 so it runs on CPU while the GPU trains; train mode; Tensor.cuda patched
to a no-op because TemporalCrossTransformer hard-codes .cuda()). Reference = e3ccab7:model.py (= 7fb2a5f model.py).
O  flags off == reference: TRX ts 2 3 (1-/5-shot), delayed_agg pooled / position_mean / position_mean cos_temp (ts 2; 1-/5-shot): logits, every grad, BN, RNG.
P  --dagg_pick: K = 1 == position_mean bitwise (logits + grads); K = 5: logits differ, head distance vs an independent float64 per-query loop,
   grads of resnet conv1 and embed_linear nonzero, post-init RNG == position_mean.
H  --trx_hard_attn: logits vs an independent float64 loop (prototype = value of the max-weight tuple), grads of k_linear / v_linear / resnet conv1 nonzero,
   RNG == TRX."""
import argparse, importlib.util, math, os, random, subprocess, sys, tempfile
import numpy as np, torch, torch.nn as nn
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
# O
o = []
for shot in (1, 5):
    for name, kw in (("TRX ts23", {}), ("pooled ts2", dict(delayed_agg=True, logit_temp=TD, temp_set=[2])),
                     ("position_mean ts2", dict(delayed_agg=True, logit_temp=TD, dagg_pool="position_mean", temp_set=[2])),
                     ("position_mean cos_temp ts2", dict(delayed_agg=True, dagg_pool="position_mean", dagg_distance="cos_temp", temp_set=[2]))):
        mr, rr = build(ref.CNN_TRX, mk(shot, **kw)); mn, rn = build(MN.CNN_TRX, mk(shot, **kw))
        ok, s = same(step(mr, shot), step(mn, shot)); o.append((ok and torch.equal(rr, rn), f"{shot}-shot {name}: {s} RNG {torch.equal(rr, rn)}")); del mr, mn
R["O flags off == e3ccab7"] = (all(x for x, _ in o), " | ".join(s for _, s in o))
# P
PM = dict(delayed_agg=True, logit_temp=TD, dagg_pool="position_mean", temp_set=[2])
m0, r0 = build(MN.CNN_TRX, mk(1, **PM)); m1, r1 = build(MN.CNN_TRX, mk(1, dagg_pick=True, **PM))
ok1, s1 = same(step(m0, 1), step(m1, 1))
m0, r0 = build(MN.CNN_TRX, mk(5, **PM)); m5, r5 = build(MN.CNN_TRX, mk(5, dagg_pick=True, **PM))
l0, _, _ = step(m0, 5); l5, g5, _ = step(m5, 5)
gnz = all(g5[n] is not None and g5[n].abs().sum() > 0 for n in ("resnet.0.weight", "transformers.0.embed_linear.weight"))
# float64 reference of the head distance
head = m5.transformers[0]; torch.manual_seed(0)
q = torch.randn(6, 8, 2048); s = torch.randn(5, 8, 2048)
with torch.no_grad():
    head.eval(); qs = head._make_tuple_set(q); sp_ = head._embed_tuples(s); dm = MN.pick_mean_hausdorff(qs, sp_, head.norm).double()
    qd, sd = qs.double(), sp_.double(); LN = lambda x: torch.nn.functional.layer_norm(x, (x.shape[-1],), head.norm.weight.double(), head.norm.bias.double(), head.norm.eps)
    sdn = LN(sd); dr = torch.zeros(6, dtype=torch.float64)
    for i in range(6):
        q2s = []
        for t in range(qd.shape[1]):
            picks = [sd[k][((qd[i, t] - sdn[k]) ** 2).sum(-1).argmin()] for k in range(5)]
            q2s.append(((qd[i, t] - LN(torch.stack(picks).mean(0))) ** 2).sum())
        s2q = [torch.stack([((sdn[k][u] - qd[i]) ** 2).sum(-1).min() for u in range(sd.shape[1])]).mean() for k in range(5)]
        dr[i] = 0.5 * (torch.stack(q2s).mean() + torch.stack(s2q).mean())
    rel = float(((dm - dr).abs() / dr.abs()).max())
    s1v = sp_[:1]; gen1 = MN.pick_mean_hausdorff(qs, s1v, head.norm, force_general=True); pool1 = MN.pool_hausdorff_bidirectional(qs, head.norm(s1v))
    rel1 = float(((gen1 - pool1).abs() / pool1.abs()).max())
R["P dagg_pick"] = (ok1 and not torch.equal(l0, l5) and gnz and torch.equal(r0, r5) and torch.equal(r0, r1) and rel < 1e-5 and rel1 < 1e-6,
                    f"K=1 == position_mean: {ok1} ({s1}); K=5 logits differ {not torch.equal(l0, l5)}; conv1/embed grads nonzero {gnz}; RNG == {torch.equal(r0, r5)}; "
                    f"head distance vs float64 loop max rel diff {rel:.1e}; general path at K=1 vs pool_hausdorff max rel diff {rel1:.1e}")
# H
for shot in (1, 5):
    mt, rt = build(MN.CNN_TRX, mk(shot)); mh, rh = build(MN.CNN_TRX, mk(shot, trx_hard_attn=True))
    lt, _, _ = step(mt, shot); lh, gh, _ = step(mh, shot)
    gnz = all(gh[n] is not None and gh[n].abs().sum() > 0 for n in ("resnet.0.weight", "transformers.0.k_linear.weight", "transformers.0.v_linear.weight",
                                                                         "transformers.1.k_linear.weight", "transformers.1.v_linear.weight"))
    tr = mh.transformers[0]; torch.manual_seed(1); q = torch.randn(4, 8, 2048); s = torch.randn(5 * shot, 8, 2048); sl = torch.arange(5).repeat(shot).float()
    with torch.no_grad():
        tr.eval(); out = tr(s, sl, q)["logits"].double()
        qp, spp = tr.pe(q), tr.pe(s)
        tup = lambda x: torch.stack([torch.index_select(x, -2, p).reshape(x.shape[0], -1) for p in tr.tuples], -2)
        qt, st = tup(qp).double(), tup(spp).double()
        W = lambda lin, x: x @ lin.weight.double().t() + lin.bias.double()
        LNk = lambda x: torch.nn.functional.layer_norm(x, (x.shape[-1],), tr.norm_k.weight.double(), tr.norm_k.bias.double(), tr.norm_k.eps)
        qk, qv, sk, sv = LNk(W(tr.k_linear, qt)), W(tr.v_linear, qt), LNk(W(tr.k_linear, st)), W(tr.v_linear, st)
        ref_ = torch.zeros(4, 5, dtype=torch.float64)
        for c in range(5):
            ck = sk[sl == c].reshape(-1, sk.shape[-1]); cv = sv[sl == c].reshape(-1, sv.shape[-1])
            for i in range(4):
                j = (qk[i] @ ck.t()).argmax(-1)                     # per query tuple: the max-weight support tuple (softmax is monotone)
                ref_[i, c] = -((qv[i] - cv[j]) ** 2).sum() / tr.tuples_len
        rel = float(((out - ref_).abs() / ref_.abs()).max())
    R[f"H trx_hard_attn {shot}-shot"] = (gnz and torch.equal(rt, rh) and not torch.equal(lt, lh) and rel < 1e-4,
                                         f"grads conv1/k/v nonzero {gnz}; RNG == TRX {torch.equal(rt, rh)}; logits differ from soft {not torch.equal(lt, lh)}; "
                                         f"head vs float64 loop max rel diff {rel:.1e}")
for k, (ok, s) in R.items(): print(f"{k}: {'PASS' if ok else 'FAIL'}  {s}", flush=True)
print("ALL PASS" if all(ok for ok, _ in R.values()) else "SOME FAILED")
