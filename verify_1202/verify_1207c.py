"""1207c verification (img 112, random frames, train mode, cudnn deterministic, temp_set from --temp_set):
E1 flags off == cf8bdd9 (logits, grads, BN; ckpt off/on)          E2 --delayed_agg (logit_temp 1) == de8669b --delayed_agg
E3 --delayed_agg_pure on: logits change; grads per head param; conv1 grad; init k/v/norm_k == TRX head; post-init RNG == baseline
E4 --delayed_agg_pure: ckpt on vs off bitwise (logits, grads, BN)  E5 --logit_temp divides logits (dagg, pure)
E6 guards: dagg+pure raises; logit_temp without a new head raises  + trainable/grad-receiving param counts per head"""
import argparse, importlib.util, os, random, subprocess, sys, tempfile
import numpy as np, torch, torch.nn as nn
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, ROOT)
from model import CNN_TRX
from utils import loss as trx_loss
p = argparse.ArgumentParser(); p.add_argument("--shot", type=int, default=5); p.add_argument("--temp_set", type=int, nargs="+", default=[2])
cli = p.parse_args()
torch.backends.cudnn.deterministic = True; torch.backends.cudnn.benchmark = False
dev = "cuda"
def mk(**kw):
    d = dict(method="resnet50", trans_linear_in_dim=2048, trans_linear_out_dim=1152, way=5, shot=cli.shot, query_per_class=5, trans_dropout=0.1,
             seq_len=8, img_size=112, num_gpus=1, temp_set=list(cli.temp_set), grad_ckpt=False, delayed_agg=False, delayed_agg_pure=False, logit_temp=1.0)
    d.update(kw); return argparse.Namespace(**d)
def seed(s): random.seed(s); np.random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)
def load(commit):
    td = tempfile.mkdtemp(); f = os.path.join(td, f"m_{commit}.py")
    open(f, "w").write(subprocess.check_output(["git", "-C", ROOT, "show", f"{commit}:model.py"]).decode())
    sp = importlib.util.spec_from_file_location(f"m_{commit}", f); m = importlib.util.module_from_spec(sp); sp.loader.exec_module(m); return m
base, prev = load("cf8bdd9"), load("de8669b")
def build(cls, a):
    seed(42); m = cls(a); r = torch.get_rng_state().clone(); return m.to(dev).train(), r
g = torch.Generator().manual_seed(1)
S, T = 5 * cli.shot * 8, 25 * 8
sup = torch.rand(S, 3, 112, 112, generator=g).to(dev); tgt = torch.rand(T, 3, 112, 112, generator=g).to(dev)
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
R = {}
print(f"shot={cli.shot} temp_set={cli.temp_set}")
# E1
e1 = []
for ck in (False, True):
    mb, rb = build(base.CNN_TRX, mk(grad_ckpt=ck)); mn, rn = build(CNN_TRX, mk(grad_ckpt=ck))
    l, gw, nm, bw = cmp(step(mb), step(mn))
    e1.append((l == 0 and gw == 0 and not nm and bw == 0 and torch.equal(rb, rn), f"ckpt={ck}: logits {l:.1e} grads {gw:.1e} None-mismatch {nm} BN {bw:.1e} RNG equal {torch.equal(rb, rn)}"))
    if not ck: base_out = step(mn); base_np = {n: q.numel() for n, q in mn.named_parameters()}; base_sd = {k: v.clone() for k, v in mb.state_dict().items()}
    del mb, mn; torch.cuda.empty_cache()
R["E1 flags off == cf8bdd9"] = (all(x for x, _ in e1), " | ".join(s for _, s in e1))
# E2
mp, _ = build(prev.CNN_TRX, mk(delayed_agg=True)); mc, _ = build(CNN_TRX, mk(delayed_agg=True))
l, gw, nm, bw = cmp(step(mp), step(mc)); dagg_out = step(mc)
R["E2 --delayed_agg == de8669b"] = (l == 0 and gw == 0 and not nm and bw == 0, f"logits {l:.1e} grads {gw:.1e} None-mismatch {nm} BN {bw:.1e}")
dagg_np = {n: q.numel() for n, q in mc.named_parameters()}; del mp, mc
# E3
m0, r0 = build(CNN_TRX, mk(delayed_agg_pure=True)); _, rbase = build(base.CNN_TRX, mk())
init_eq = all(torch.equal(m0.state_dict()[k].cpu(), base_sd[k].cpu()) for k in m0.state_dict() if k.startswith("transformers"))
keys_eq = list(m0.state_dict()) == list(base_sd)
po = step(m0)
hp = {n: g_ for n, g_ in po[1].items() if n.startswith("transformers")}
gtxt = "; ".join(f"{n}: {'None' if v is None else f'{v.abs().sum().item():.4e}'}" for n, v in hp.items())
ok3 = (not torch.equal(po[0], base_out[0])) and po[1]["resnet.0.weight"].abs().sum().item() > 0 and all(
    (v is not None and v.abs().sum().item() > 0) for n, v in hp.items() if "v_linear.weight" in n) and init_eq and torch.equal(r0, rbase)
R["E3 --delayed_agg_pure on"] = (ok3, f"logits vs flags-off max|d|={(po[0]-base_out[0]).abs().max().item():.4e}; conv1 grad={po[1]['resnet.0.weight'].abs().sum().item():.4e}; "
    f"head init (all transformers.* tensors) == TRX head: {init_eq}; state_dict keys == baseline: {keys_eq}; post-init RNG == baseline: {torch.equal(r0, rbase)}; head grads: {gtxt}")
pure_np = {n: q.numel() for n, q in m0.named_parameters()}
pure_recv = sum(pure_np[n] for n, v in po[1].items() if v is not None and n.startswith("transformers"))
# E4
m1, _ = build(CNN_TRX, mk(delayed_agg_pure=True, grad_ckpt=True))   # fresh, same seed -> same init as m0b (m0 has already stepped)
m0b, _ = build(CNN_TRX, mk(delayed_agg_pure=True))
l, gw, nm, bw = cmp(step(m0b), step(m1))
R["E4 pure: ckpt on vs off"] = (l == 0 and gw == 0 and not nm and bw == 0, f"logits {l:.1e} grads {gw:.1e} None-mismatch {nm} BN {bw:.1e}; recomputes={m1.ckpt_recomputes}")
del m0, m1, m0b
# E5
e5 = []
for name, kw, tau in (("dagg", dict(delayed_agg=True), 8.347884), ("pure", dict(delayed_agg_pure=True), 3.016062)):
    mA, _ = build(CNN_TRX, mk(**kw)); mB, _ = build(CNN_TRX, mk(logit_temp=tau, **kw))
    seed(123)
    with torch.no_grad(): la = mA(sup, sl, tgt)["logits"]
    seed(123)
    with torch.no_grad(): lb = mB(sup, sl, tgt)["logits"]
    rel = ((lb - la / tau).abs().max() / (la / tau).abs().max()).item()
    e5.append((rel < 1e-6, f"{name} tau={tau}: max|logits(tau) - logits(1)/tau| relative={rel:.2e}")); del mA, mB
R["E5 --logit_temp"] = (all(x for x, _ in e5), " | ".join(s for _, s in e5))
# E6
e6 = []
for kw in (dict(delayed_agg=True, delayed_agg_pure=True), dict(logit_temp=2.0)):
    try: CNN_TRX(mk(**kw)); e6.append((False, f"{kw}: no error"))
    except ValueError as e: e6.append((True, f"{kw}: ValueError '{e}'"))
R["E6 guards"] = (all(x for x, _ in e6), " | ".join(s for _, s in e6))
for k, (ok, s) in R.items(): print(f"{k}: {'PASS' if ok else 'FAIL'}  {s}")
def head_counts(np_, recv=None):
    tot = sum(v for n, v in np_.items() if n.startswith("transformers"))
    return tot
print(f"PARAMS (head = transformers.*, temp_set={cli.temp_set}): TRX head {head_counts(base_np):,} (all receive grad except norm_v: "
      f"{sum(v for n, v in base_np.items() if n.startswith('transformers') and 'norm_v' not in n):,}); "
      f"delayed_agg head {head_counts(dagg_np):,}; pure head {head_counts(pure_np):,} in module, {pure_recv:,} receive gradient; "
      f"backbone {sum(v for n, v in base_np.items() if n.startswith('resnet')):,}")
print("ALL PASS" if all(ok for ok, _ in R.values()) else "SOME FAILED (see above)")
