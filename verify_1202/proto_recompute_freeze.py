"""1202 G4 alternative (PROTOTYPE, not in model.py): keep BN momentum 0.1; during backward recompute set BN momentum=0
(running = 1.0*running + 0*batch, bit-exact no-op). Same segmentation as checkpoint_sequential(8). Compares G1/G2/G4 vs flag off."""
import argparse, contextlib, copy, os, random, sys, numpy as np, torch, torch.nn as nn
from torch.utils.checkpoint import checkpoint
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from model import CNN_TRX
from utils import loss as trx_loss
torch.backends.cudnn.deterministic = True; torch.backends.cudnn.benchmark = False
img = int(sys.argv[1]) if len(sys.argv) > 1 else 112
mk = lambda f: argparse.Namespace(method="resnet50", trans_linear_in_dim=2048, trans_linear_out_dim=1152, way=5, shot=1,
        query_per_class=5, trans_dropout=0.1, seq_len=8, img_size=img, num_gpus=1, temp_set=[2, 3], grad_ckpt=f)
def seed(s): random.seed(s); np.random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)
seed(0); off = CNN_TRX(mk(False)).cuda().train(); on = CNN_TRX(mk(True)).cuda().train()
on.load_state_dict(off.state_dict())
bns = [m for m in on.resnet.modules() if isinstance(m, nn.BatchNorm2d)]
for m in bns: m.momentum = 0.1                      # undo the 0.0513 setting
@contextlib.contextmanager
def freeze():
    old = [m.momentum for m in bns]
    for m in bns: m.momentum = 0.0
    try: yield
    finally:
        for m, o in zip(bns, old): m.momentum = o
ctx = lambda: (contextlib.nullcontext(), freeze())
def backbone(x):
    blocks, S = on._ckpt_blocks, on.ckpt_segments; seg = len(blocks) // S
    run = lambda s, e: (lambda inp: [inp := blocks[j](inp) for j in range(s, e + 1)][-1])
    end = -1
    for s in range(0, seg * (S - 1), seg):
        end = s + seg - 1
        x = checkpoint(run(s, end), x, use_reentrant=False, context_fn=ctx)
    on.ckpt_calls += 1
    return run(end + 1, len(blocks) - 1)(x)
on._backbone = backbone
g = torch.Generator().manual_seed(1)
sup = torch.rand(40, 3, img, img, generator=g).cuda(); tgt = torch.rand(200, 3, img, img, generator=g).cuda()
sl = torch.arange(5).float().cuda(); tl = torch.arange(5).repeat_interleave(5).cuda()
def step(m):
    m.zero_grad(set_to_none=True); seed(123); lo = m(sup, sl, tgt)["logits"]; (trx_loss(lo, tl, "cuda") / 16).backward()
    return lo.detach(), {n: p.grad for n, p in m.named_parameters()}, \
        {n: (b.running_mean.clone(), b.running_var.clone()) for n, b in m.resnet.named_modules() if isinstance(b, nn.BatchNorm2d)}
lo0, g0, b0 = step(off); lo1, g1, b1 = step(on)
print(f"img={img} ckpt_calls={on.ckpt_calls}")
print(f"G1 logits max|d| = {(lo0 - lo1).abs().max().item():.3e}")
print(f"G2 grads  max|d| = {max((g0[n] - g1[n]).abs().max().item() for n in g0 if g0[n] is not None):.3e}; None-mismatch={[n for n in g0 if (g0[n] is None) != (g1[n] is None)]}")
print(f"G4 BN     max|d| = {max(max((b0[n][0]-b1[n][0]).abs().max().item(), (b0[n][1]-b1[n][1]).abs().max().item()) for n in b0):.3e} over {len(b0)} BNs")
print(f"state_dict keys equal: {list(on.state_dict()) == list(off.state_dict())}")
