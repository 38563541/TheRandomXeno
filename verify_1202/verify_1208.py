"""1208 --hybrid_rel verification on CPU (img 112, random frames, train mode, temp_set from --temp_set):
H1 flag off: TRX head and --delayed_agg --logit_temp 8.347884 == 7ae308d (logits, all grads, BN; ckpt off and on; post-init RNG)
H2 flag on: logits change; every relation param + conv1 non-zero grad; post-init RNG == 7ae308d; relation param counts
H3 flag on: ckpt on vs off bitwise (logits, grads, BN)
H4 flag on: initial logit statistics (step-0 table) for both heads, tau unchanged"""
import argparse, importlib.util, os, random, subprocess, sys, tempfile
os.environ["CUDA_VISIBLE_DEVICES"] = ""
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
torch.Tensor.cuda = lambda self, *a, **k: self
torch.set_num_threads(8)
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, ROOT)
from model import CNN_TRX
from utils import loss as trx_loss
p = argparse.ArgumentParser(); p.add_argument("--shot", type=int, default=1); p.add_argument("--temp_set", type=int, nargs="+", default=[2, 3])
cli = p.parse_args()
TAU = 8.347884
def mk(**kw):
    d = dict(method="resnet50", trans_linear_in_dim=2048, trans_linear_out_dim=1152, way=5, shot=cli.shot, query_per_class=5, trans_dropout=0.1,
             seq_len=8, img_size=112, num_gpus=1, temp_set=list(cli.temp_set), grad_ckpt=False, delayed_agg=False, delayed_agg_pure=False,
             logit_temp=1.0, hybrid_rel=False)
    d.update(kw); return argparse.Namespace(**d)
def seed(s): random.seed(s); np.random.seed(s); torch.manual_seed(s)
td = tempfile.mkdtemp(); f = os.path.join(td, "m7ae.py")
open(f, "w").write(subprocess.check_output(["git", "-C", ROOT, "show", "7ae308d:model.py"]).decode())
sp = importlib.util.spec_from_file_location("m7ae", f); ref = importlib.util.module_from_spec(sp); sp.loader.exec_module(ref)
def build(cls, a):
    seed(42); m = cls(a); return m.train(), torch.get_rng_state().clone()
g = torch.Generator().manual_seed(1)
sup = torch.rand(5 * cli.shot * 8, 3, 112, 112, generator=g); tgt = torch.rand(25 * 8, 3, 112, 112, generator=g)
sl = torch.arange(5).repeat_interleave(cli.shot).float(); tl = torch.arange(5).repeat_interleave(5)
def step(m):
    m.zero_grad(set_to_none=True); seed(123); lo = m(sup, sl, tgt)["logits"]; (trx_loss(lo, tl, "cpu") / 16).backward()
    gr = {n: (None if q.grad is None else q.grad.detach().clone()) for n, q in m.named_parameters()}
    bn = {n: (b.running_mean.clone(), b.running_var.clone()) for n, b in m.resnet.named_modules() if isinstance(b, nn.BatchNorm2d)}
    return lo.detach().clone(), gr, bn
def cmp(x, y):
    (la, ga, ba), (lb, gb, bb) = x, y
    gw = max((ga[n] - gb[n]).abs().max().item() for n in ga if ga[n] is not None and gb.get(n) is not None)
    nm = [n for n in set(ga) | set(gb) if (ga.get(n) is None) != (gb.get(n) is None)]
    bw = max(max((ba[n][0] - bb[n][0]).abs().max().item(), (ba[n][1] - bb[n][1]).abs().max().item()) for n in ba)
    return (la - lb).abs().max().item(), gw, nm, bw
HEADS = (("TRX", dict()), ("dagg_tau", dict(delayed_agg=True, logit_temp=TAU)))
R = {}; print(f"shot={cli.shot} temp_set={cli.temp_set} (CPU)")
h1, off_out = [], {}
for hn, kw in HEADS:
    for ck in (False, True):
        mr, rr = build(ref.CNN_TRX, mk(grad_ckpt=ck, **kw)); mn, rn = build(CNN_TRX, mk(grad_ckpt=ck, **kw))
        o = step(mn); l, gw, nm, bw = cmp(step(mr), o)
        keys = list(mr.state_dict()) == list(mn.state_dict())
        h1.append((l == 0 and gw == 0 and not nm and bw == 0 and torch.equal(rr, rn) and keys,
                   f"{hn} ckpt={ck}: logits {l:.1e} grads {gw:.1e} None-mismatch {nm} BN {bw:.1e} RNG {torch.equal(rr, rn)} keys {keys}"))
        if not ck: off_out[hn] = (o, rr)
        del mr, mn
R["H1 flag off == 7ae308d"] = (all(x for x, _ in h1), " | ".join(s for _, s in h1))
h2, h3, stats, counts = [], [], [], {}
for hn, kw in HEADS:
    m0, r0 = build(CNN_TRX, mk(hybrid_rel=True, **kw))
    rel = {n: q.numel() for n, q in m0.named_parameters() if ".intra." in n or ".inter." in n}
    counts[hn] = (sum(rel.values()), {k: sum(v for n, v in rel.items() if f".{k}." in n) for k in ("intra", "inter")},
                  sum(q.numel() for n, q in m0.named_parameters() if n.startswith("transformers")))
    o = step(m0)
    rg = {n: o[1][n] for n in rel}
    zero = [n for n, v in rg.items() if v is None or v.abs().sum().item() == 0]
    small = sorted(((v.abs().sum().item(), n) for n, v in rg.items() if v is not None))[:3]
    conv1 = o[1]["resnet.0.weight"].abs().sum().item()
    h2.append((not torch.equal(o[0], off_out[hn][0][0]) and not zero and conv1 > 0 and torch.equal(r0, off_out[hn][1]),
               f"{hn}: logits vs flag off max|d|={(o[0] - off_out[hn][0][0]).abs().max().item():.4e}; relation tensors {len(rg)}, None/zero-grad {zero}; "
               f"3 smallest grad abs-sums {[(n.split('transformers.')[1], f'{v:.3e}') for v, n in small]}; conv1 {conv1:.4e}; post-init RNG == 7ae308d {torch.equal(r0, off_out[hn][1])}"))
    m1, _ = build(CNN_TRX, mk(hybrid_rel=True, grad_ckpt=True, **kw)); m0b, _ = build(CNN_TRX, mk(hybrid_rel=True, **kw))
    l, gw, nm, bw = cmp(step(m0b), step(m1))
    h3.append((l == 0 and gw == 0 and not nm and bw == 0, f"{hn}: logits {l:.1e} grads {gw:.1e} None-mismatch {nm} BN {bw:.1e}"))
    mS, _ = build(CNN_TRX, mk(hybrid_rel=True, **kw)); seed(123)
    with torch.no_grad(): L = mS(sup, sl, tgt)["logits"].squeeze(0)
    rng = L.max(1).values - L.min(1).values; pr = F.softmax(L, 1); ent = -(pr * torch.log(pr.clamp_min(1e-45))).sum(1)
    stats.append(f"H4 {cli.shot}-shot {hn}+hybrid_rel: logits mean={L.mean().item():.4f} sd={L.std().item():.4f} | per-query max-min mean={rng.mean().item():.4f} "
                 f"median={rng.median().item():.4f} max={rng.max().item():.4f} | entropy mean={ent.mean().item():.4f} | loss upstream={trx_loss(L.unsqueeze(0), tl, 'cpu').item():.4f} "
                 f"per-query CE={F.cross_entropy(L, tl).item():.4f}")
    del m0, m1, m0b, mS
R["H2 flag on"] = (all(x for x, _ in h2), " | ".join(s for _, s in h2))
R["H3 flag on: ckpt on vs off"] = (all(x for x, _ in h3), " | ".join(s for _, s in h3))
for k, (ok, s) in R.items(): print(f"{k}: {'PASS' if ok else 'FAIL'}  {s}")
for s in stats: print(s)
for hn, (tot, parts, head) in counts.items():
    print(f"PARAMS {hn}+hybrid_rel temp_set={cli.temp_set}: relation {tot:,} (intra {parts['intra']:,}, inter {parts['inter']:,}); whole head incl. relation {head:,}")
print("ALL PASS" if all(ok for ok, _ in R.values()) else "SOME FAILED")
