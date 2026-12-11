"""1211 verification (GPU, cudnn deterministic, img 112, random frames, train mode, temp_set 2 3; --shot 1 or 5). Reference = 43bdcd3 (git show).
V1 flags off == 43bdcd3            V2 --delayed_agg --logit_temp 8.347884 (dagg_pool pooled) == 43bdcd3 (= P1)
V3 --delayed_agg_pure --logit_temp 3.016062 == 43bdcd3            (all: logits, grads, BN running stats, post-init RNG; ckpt off and on)
N1 --trx_norm_v (logit_temp tau_nv): logits change; norm_v weight/bias grads non-None and > 0; conv1 grad > 0; init state_dict + RNG == baseline
N2 --trx_norm_v: ckpt on vs off bitwise          N3 --trx_norm_v: logits(tau) == logits(1)/tau
P2 1-shot: per_video_mean == pooled bitwise      P3 5-shot: per_video_mean logits change vs pooled; head logits == independent cdist reference
                                                    (eval-mode head, per video Hausdorff, mean over K); grads flow (conv1, embed_linear)
P4 per_video_mean: ckpt on vs off bitwise         G guards (ValueError)"""
import argparse, importlib.util, os, random, subprocess, sys, tempfile
import numpy as np, torch, torch.nn as nn
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, ROOT)
from model import CNN_TRX
from utils import loss as trx_loss
p = argparse.ArgumentParser(); p.add_argument("--shot", type=int, default=1); cli = p.parse_args()
torch.backends.cudnn.deterministic = True; torch.backends.cudnn.benchmark = False
dev = "cuda"; TAU_D, TAU_P, TAU_NV = 8.347884, 3.016062, 4.634662
def mk(**kw):
    d = dict(method="resnet50", trans_linear_in_dim=2048, trans_linear_out_dim=1152, way=5, shot=cli.shot, query_per_class=5, trans_dropout=0.1,
             seq_len=8, img_size=112, num_gpus=1, temp_set=[2, 3], grad_ckpt=False, delayed_agg=False, delayed_agg_pure=False, logit_temp=1.0)
    d.update(kw); return argparse.Namespace(**d)
def seed(s): random.seed(s); np.random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)
td = tempfile.mkdtemp(); f = os.path.join(td, "m_43bdcd3.py")
open(f, "w").write(subprocess.check_output(["git", "-C", ROOT, "show", "43bdcd3:model.py"]).decode())
sp = importlib.util.spec_from_file_location("m_43bdcd3", f); ref = importlib.util.module_from_spec(sp); sp.loader.exec_module(ref)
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
def cmp(x, y):
    (la, ga, ba), (lb, gb, bb) = x, y
    gw = max((ga[n] - gb[n]).abs().max().item() for n in ga if ga[n] is not None and gb.get(n) is not None)
    nm = [n for n in ga if (ga[n] is None) != (gb.get(n) is None)]
    bw = max(max((ba[n][0] - bb[n][0]).abs().max().item(), (ba[n][1] - bb[n][1]).abs().max().item()) for n in ba)
    return (la - lb).abs().max().item(), gw, nm, bw
def same(x, y): l, gw, nm, bw = cmp(x, y); return (l == 0 and gw == 0 and not nm and bw == 0), f"logits {l:.1e} grads {gw:.1e} None-mismatch {nm} BN {bw:.1e}"
R = {}; print(f"shot={cli.shot} temp_set=[2, 3] reference=43bdcd3 torch={torch.__version__}")
for key, kw in (("V1 flags off", {}), ("V2 --delayed_agg tau 8.347884 pooled", dict(delayed_agg=True, logit_temp=TAU_D)),
                ("V3 --delayed_agg_pure tau 3.016062", dict(delayed_agg_pure=True, logit_temp=TAU_P))):
    res = []
    for ck in (False, True):
        mr, rr = build(ref.CNN_TRX, mk(grad_ckpt=ck, **kw)); mn, rn = build(CNN_TRX, mk(grad_ckpt=ck, **kw))
        ok, s = same(step(mr), step(mn)); res.append((ok and torch.equal(rr, rn), f"ckpt={ck}: {s} RNG equal {torch.equal(rr, rn)}"))
        del mr, mn; torch.cuda.empty_cache()
    R[key + " == 43bdcd3"] = (all(x for x, _ in res), " | ".join(s for _, s in res))
# N1
mb, rb = build(CNN_TRX, mk()); base_sd = {k: v.clone() for k, v in mb.state_dict().items()}; bo = step(mb); del mb
mv, rv = build(CNN_TRX, mk(trx_norm_v=True, logit_temp=TAU_NV))
init_eq = all(torch.equal(mv.state_dict()[k], base_sd[k]) for k in base_sd) and list(mv.state_dict()) == list(base_sd)
vo = step(mv); nvg = {n: v for n, v in vo[1].items() if "norm_v" in n}
ok = (not torch.equal(vo[0], bo[0])) and all(v is not None and v.abs().sum().item() > 0 for v in nvg.values()) and len(nvg) == 4 \
     and vo[1]["resnet.0.weight"].abs().sum().item() > 0 and init_eq and torch.equal(rv, rb)
R["N1 --trx_norm_v on"] = (ok, f"logits vs TRX max|d|={(vo[0]-bo[0]).abs().max().item():.4e}; norm_v grads: " + "; ".join(f"{n} {'None' if v is None else f'{v.abs().sum().item():.4e}'}" for n, v in nvg.items())
                           + f"; conv1 grad {vo[1]['resnet.0.weight'].abs().sum().item():.4e}; init state_dict == TRX: {init_eq}; post-init RNG == TRX: {torch.equal(rv, rb)}")
del mv
m0, _ = build(CNN_TRX, mk(trx_norm_v=True, logit_temp=TAU_NV)); m1, _ = build(CNN_TRX, mk(trx_norm_v=True, logit_temp=TAU_NV, grad_ckpt=True))
okk, s = same(step(m0), step(m1)); R["N2 --trx_norm_v ckpt on vs off"] = (okk, s); del m0, m1
mA, _ = build(CNN_TRX, mk(trx_norm_v=True)); mB, _ = build(CNN_TRX, mk(trx_norm_v=True, logit_temp=TAU_NV))
seed(123)
with torch.no_grad(): la = mA(sup, sl, tgt)["logits"]
seed(123)
with torch.no_grad(): lb = mB(sup, sl, tgt)["logits"]
rel = ((lb - la / TAU_NV).abs().max() / (la / TAU_NV).abs().max()).item(); R["N3 --trx_norm_v logit_temp"] = (rel < 1e-6, f"relative max|logits(tau)-logits(1)/tau| = {rel:.2e}"); del mA, mB
# P
KW = dict(delayed_agg=True, logit_temp=TAU_D)
mp, _ = build(CNN_TRX, mk(**KW)); po = step(mp); del mp
mq, rq = build(CNN_TRX, mk(dagg_pool="per_video_mean", **KW)); qo = step(mq)
if cli.shot == 1:
    okp, s = same(po, qo); R["P2 1-shot per_video_mean == pooled"] = (okp, s)
else:
    head = mq.transformers[0]
    feats = {}
    h = head.register_forward_hook(lambda mod, i, o: feats.__setitem__("in", [x.detach() for x in i]))
    seed(123)
    with torch.no_grad(): mq(sup, sl, tgt)
    h.remove()
    s_f, s_l, q_f = feats["in"]
    errs = []
    with torch.no_grad():
        for t in mq.transformers:
            t.eval(); lo = t(s_f, s_l, q_f)["logits"]
            qs, ss = t._make_tuple_set(q_f), t._make_tuple_set(s_f)
            refl = torch.zeros_like(lo)
            for c in torch.unique(s_l):
                cs = ss[s_l == c]
                dk = []
                for k in range(cs.shape[0]):
                    d2 = torch.cdist(qs.double(), cs[k:k + 1].double().expand(qs.shape[0], -1, -1)) ** 2   # (nq, Tq, Ts)
                    dk.append(0.5 * (d2.min(-1).values.mean(-1) + d2.min(-2).values.mean(-1)))
                refl[:, c.long()] = (-torch.stack(dk).mean(0) / TAU_D).float()
            errs.append(((lo - refl).abs().max() / refl.abs().max()).item()); t.train()
    flow = qo[1]["resnet.0.weight"].abs().sum().item() > 0 and all(v is not None and v.abs().sum().item() > 0 for n, v in qo[1].items() if "embed_linear.weight" in n)
    ok3 = (not torch.equal(po[0], qo[0])) and max(errs) < 1e-4 and flow
    R["P3 5-shot per_video_mean"] = (ok3, f"logits vs pooled max|d|={(po[0]-qo[0]).abs().max().item():.4e}; per head relative error vs float64 cdist reference = {[f'{e:.1e}' for e in errs]}; "
                                    f"conv1 grad {qo[1]['resnet.0.weight'].abs().sum().item():.4e}; embed_linear grads > 0: {flow}")
del mq
m0, _ = build(CNN_TRX, mk(dagg_pool="per_video_mean", **KW)); m1, _ = build(CNN_TRX, mk(dagg_pool="per_video_mean", grad_ckpt=True, **KW))
okk, s = same(step(m0), step(m1)); R["P4 per_video_mean ckpt on vs off"] = (okk, s); del m0, m1
gg = []
for kw in (dict(trx_norm_v=True, delayed_agg=True), dict(trx_norm_v=True, delayed_agg_pure=True), dict(dagg_pool="per_video_mean"),
           dict(dagg_pool="per_video_mean", delayed_agg_pure=True), dict(logit_temp=2.0)):
    try: CNN_TRX(mk(**kw)); gg.append((False, f"{kw}: no error"))
    except ValueError as e: gg.append((True, f"{kw}: ValueError"))
R["G guards"] = (all(x for x, _ in gg), " | ".join(s for _, s in gg))
for k, (ok, s) in R.items(): print(f"{k}: {'PASS' if ok else 'FAIL'}  {s}")
print("ALL PASS" if all(ok for ok, _ in R.values()) else "SOME FAILED (see above)")
