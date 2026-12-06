"""1207: verify --delayed_agg (D1-D4) + CPU-RNG alignment with the baseline.
D1 flag off == cf8bdd9 (logits, all grads, ckpt on and off), D2 flag on changes logits / conv1 grad nonzero / param diff,
D3 flag on: ckpt on vs off bitwise (logits, grads, BN running stats), D4 state_dict keys flag off == cf8bdd9.
Run from repo root: python verify_1202/verify_delayed_agg.py --shot 1 [--img_size 112]"""
import argparse, copy, importlib.util, os, random, subprocess, sys, tempfile
import numpy as np, torch, torch.nn as nn

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from model import CNN_TRX
from utils import loss as trx_loss

p = argparse.ArgumentParser()
p.add_argument("--img_size", type=int, default=112)
p.add_argument("--shot", type=int, default=1)
cli = p.parse_args()
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False
dev = "cuda"


def mkargs(delayed, ckpt):
    return argparse.Namespace(method="resnet50", trans_linear_in_dim=2048, trans_linear_out_dim=1152, way=5, shot=cli.shot,
                              query_per_class=5, trans_dropout=0.1, seq_len=8, img_size=cli.img_size, num_gpus=1,
                              temp_set=[2, 3], grad_ckpt=ckpt, delayed_agg=delayed)


def seed(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)


td = tempfile.mkdtemp()
src = subprocess.check_output(["git", "-C", ROOT, "show", "cf8bdd9:model.py"]).decode()
open(os.path.join(td, "base_model.py"), "w").write(src)
spec = importlib.util.spec_from_file_location("base_model", os.path.join(td, "base_model.py"))
bm = importlib.util.module_from_spec(spec); spec.loader.exec_module(bm)


def build(cls, delayed, ckpt):
    seed(42)
    m = cls(mkargs(delayed, ckpt))
    rng_after = torch.get_rng_state().clone()
    return m.to(dev).train(), rng_after


g = torch.Generator().manual_seed(1)
a = mkargs(False, False)
sup = torch.rand(a.way * a.shot * a.seq_len, 3, a.img_size, a.img_size, generator=g).to(dev)
tgt = torch.rand(a.way * a.query_per_class * a.seq_len, 3, a.img_size, a.img_size, generator=g).to(dev)
sup_lab = torch.arange(a.way).repeat_interleave(a.shot).float().to(dev)
perm = torch.randperm(len(sup_lab), generator=g)
sup = sup.view(len(sup_lab), a.seq_len, *sup.shape[1:])[perm].reshape_as(sup); sup_lab = sup_lab[perm]
tgt_lab = torch.arange(a.way).repeat_interleave(a.query_per_class).long().to(dev)


def step(m):
    m.zero_grad(set_to_none=True)
    seed(123)
    lo = m(sup, sup_lab, tgt)["logits"]
    (trx_loss(lo, tgt_lab, dev) / 16).backward()
    grads = {n: (None if q.grad is None else q.grad.detach().clone()) for n, q in m.named_parameters()}
    bn = {n: (b.running_mean.clone(), b.running_var.clone()) for n, b in m.resnet.named_modules() if isinstance(b, nn.BatchNorm2d)}
    return lo.detach().clone(), grads, bn


def gdiff(ga, gb):
    assert set(ga) == set(gb), (set(ga) ^ set(gb))
    w, nm = 0.0, []
    for n in ga:
        if (ga[n] is None) != (gb[n] is None): nm.append(n); continue
        if ga[n] is not None: w = max(w, (ga[n] - gb[n]).abs().max().item())
    return w, nm


def bndiff(ba, bb):
    return max(max((ba[n][0] - bb[n][0]).abs().max().item(), (ba[n][1] - bb[n][1]).abs().max().item()) for n in ba)


res = {}
print(f"torch {torch.__version__} img={cli.img_size} shot={cli.shot} temp_set=[2,3] cudnn.deterministic=True")
# ---- D1 / D4: flag off vs cf8bdd9, checkpointing off and on
d1, d4 = [], None
for ck in (False, True):
    mb, rb = build(bm.CNN_TRX, False, ck)
    mn, rn = build(CNN_TRX, False, ck)
    sd_eq = all(torch.equal(mb.state_dict()[k], v) for k, v in mn.state_dict().items()) and list(mb.state_dict()) == list(mn.state_dict())
    lb, gb, bb = step(mb); ln, gn, bnn = step(mn)
    gw, gnm = gdiff(gb, gn)
    d1.append((torch.equal(lb, ln) and gw == 0 and not gnm and bndiff(bb, bnn) == 0 and sd_eq and torch.equal(rb, rn),
               f"grad_ckpt={ck}: init state_dict equal={sd_eq}, post-init CPU RNG equal={torch.equal(rb, rn)}, "
               f"logits max|d|={(lb - ln).abs().max().item():.3e}, grads max|d|={gw:.3e} (None-mismatch {gnm}), BN max|d|={bndiff(bb, bnn):.3e}"))
    if d4 is None:
        kb, kn = list(mb.state_dict()), list(mn.state_dict())
        d4 = (kb == kn, f"flag off keys == cf8bdd9 keys (same order): {kb == kn}, n={len(kn)}")
    base_logits, base_params = lb, {n for n, _ in mn.named_parameters()}
    del mb, mn; torch.cuda.empty_cache()
res["D1"] = (all(x for x, _ in d1), " | ".join(s for _, s in d1))
res["D4"] = d4

# ---- D2 / D3: flag on
m0, r0 = build(CNN_TRX, True, False)
m1, r1 = build(CNN_TRX, True, True)
_, rbase = build(bm.CNN_TRX, False, False)
m1.load_state_dict(m0.state_dict())
_mb, _ = build(bm.CNN_TRX, False, False)
bb_equal = all(torch.equal(_mb.resnet.state_dict()[k], v) for k, v in m0.resnet.state_dict().items())  # before any step
del _mb
l0, g0, b0 = step(m0); l1, g1, b1 = step(m1)
on_params = {n: q.numel() for n, q in m0.named_parameters()}
_mb, _ = build(bm.CNN_TRX, False, False); base_np = {n: q.numel() for n, q in _mb.named_parameters()}
added = sorted(set(on_params) - set(base_np)); removed = sorted(set(base_np) - set(on_params))
del _mb
gc1 = g0["resnet.0.weight"]
res["D2"] = ((not torch.equal(l0, base_logits)) and gc1 is not None and gc1.abs().sum().item() > 0,
             f"logits differ from flag off: max|d|={(l0 - base_logits).abs().max().item():.4e}; conv1 grad abs().sum()={gc1.abs().sum().item():.6e}; "
             f"backbone init identical to baseline={bb_equal}; post-init CPU RNG == baseline: {torch.equal(r0, rbase)}; "
             f"added {len(added)} tensors / {sum(on_params[n] for n in added):,} params: {[(n, on_params[n]) for n in added]}; "
             f"removed {len(removed)} tensors / {sum(base_np[n] for n in removed):,} params: {[(n, base_np[n]) for n in removed]}; "
             f"head params on={sum(on_params[n] for n in on_params if n.startswith('transformers')):,} vs baseline={sum(base_np[n] for n in base_np if n.startswith('transformers')):,}; "
             f"None grads with flag on: {[n for n, v in g0.items() if v is None]}")
gw, gnm = gdiff(g0, g1)
res["D3"] = (torch.equal(l0, l1) and gw == 0 and not gnm and bndiff(b0, b1) == 0,
             f"flag on, ckpt on vs off: logits max|d|={(l0 - l1).abs().max().item():.3e}, grads max|d|={gw:.3e} (None-mismatch {gnm}), "
             f"BN running stats max|d|={bndiff(b0, b1):.3e}; ckpt calls={m1.ckpt_calls}, recomputes={m1.ckpt_recomputes}")
for k in sorted(res):
    print(f"{k}: {'PASS' if res[k][0] else 'FAIL'}  {res[k][1]}")
print("ALL PASS" if all(v[0] for v in res.values()) else "SOME FAILED")
