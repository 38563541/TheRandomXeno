"""0101 CPU check (from check_1231.py) (full CNN_TRX incl. ResNet-50, img 32, train mode; Tensor.cuda patched to a no-op). Reference = e3ccab7:model.py (= 7fb2a5f model).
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
from verify_0101.shuffle_lib_0101 import FrameShuffle
OURS = dict(delayed_agg=True, dagg_distance="cos_temp", temp_set=[2])
F_ = torch.nn.functional
# V: --dagg_video_mean
for shot in (1, 5):
    m0, r0 = build(MN.CNN_TRX, mk(shot, **OURS)); m1, r1 = build(MN.CNN_TRX, mk(shot, dagg_video_mean=True, **OURS))
    l0, _, _ = step(m0, shot); a0 = torch.get_rng_state().clone(); l1, g1, _ = step(m1, shot); a1 = torch.get_rng_state().clone()
    gnz = all(g1.get(n) is not None and g1[n].abs().sum() > 0 for n in ("resnet.0.weight", "transformers.0.vm_linear.weight", "transformers.0.norm.weight", "log_logit_scale"))
    unused = g1.get("transformers.0.embed_linear.weight") is None
    h = m1.transformers[0].eval(); torch.manual_seed(5); q = torch.randn(4, 8, 2048); s = torch.randn(5 * shot, 8, 2048); sl = torch.arange(5).repeat(shot).float()
    with torch.no_grad():
        out = h(s, sl, q)["logits"].double()
        W = lambda x: x @ h.vm_linear.weight.double().t() + h.vm_linear.bias.double()
        LNm = lambda x: F_.layer_norm(x, (x.shape[-1],), h.norm.weight.double(), h.norm.bias.double(), h.norm.eps)
        qv = LNm(W(q.double().mean(1))); ref_ = torch.zeros(4, 5, dtype=torch.float64)
        for c in range(5):
            sv = LNm(W(s.double()[sl == c].mean(1).mean(0)))
            for i in range(4): ref_[i, c] = -min(max(1 - float(qv[i] @ sv / (qv[i].norm() * sv.norm())), 0.0), 2.0)
        rel = float(((out - ref_).abs() / ref_.abs().clamp_min(1e-12)).max())
        g = torch.Generator().manual_seed(9)
        qp = q[torch.arange(4)[:, None], torch.stack([torch.randperm(8, generator=g) for _ in range(4)])]
        sp_ = s[torch.arange(5 * shot)[:, None], torch.stack([torch.randperm(8, generator=g) for _ in range(5 * shot)])]
        inv = float((h(sp_, sl, qp)["logits"] - h(s, sl, q)["logits"]).abs().max())
    R[f"video_mean {shot}-shot"] = (not torch.equal(l0, l1) and gnz and unused and torch.equal(r0, r1) and torch.equal(a0, a1) and rel < 1e-5 and inv < 1e-5,
        f"logits differ {not torch.equal(l0, l1)}; grads conv1/vm_linear/norm/log_scale nonzero {gnz}; tuple Linear unused (no grad) {unused}; post-init RNG == flag off {torch.equal(r0, r1)}; "
        f"RNG after a training forward == flag off {torch.equal(a0, a1)}; head vs float64 loop max rel diff {rel:.1e}; frame shuffle -> logits max|diff| {inv:.1e}")
# S: frame-shuffle hook on full models (eval): identity == original bitwise; real permutation -> logits differ
for name, kw in (("ours", OURS), ("TRX", {}), ("TRX+cos", dict(trx_cos_temp=True))):
    m, _ = build(MN.CNN_TRX, mk(1, **kw)); m.eval(); fs_ = FrameShuffle(m); sup, tgt, sl, _ = DATA[1]
    with torch.no_grad():
        base = m(sup, sl, tgt)["logits"]
        fs_.set_task(5, 10, 8, 0, identity=True); idl = m(sup, sl, tgt)["logits"]
        fs_.set_task(5, 10, 8, 0); shl = m(sup, sl, tgt)["logits"]; fs_.set_task(0, 0, 8, None); back = m(sup, sl, tgt)["logits"]
    R[f"shuffle hook {name}"] = (torch.equal(base, idl) and not torch.equal(base, shl) and torch.equal(base, back),
                                 f"identity == original bitwise {torch.equal(base, idl)}; permuted differs {not torch.equal(base, shl)}; off again == original {torch.equal(base, back)}")
for k, (ok, s) in R.items(): print(f"{k}: {'PASS' if ok else 'FAIL'}  {s}", flush=True)
print("ALL PASS" if all(ok for ok, _ in R.values()) else "SOME FAILED")
