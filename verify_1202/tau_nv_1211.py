"""1211: tau_nv for --trx_norm_v, fixed from init statistics. Same inputs/seeds as step 0 (verify_1202/init_logit_stats.py): input generator
seed 1, init seed 42, dropout seed 123, img 112, train mode, CPU, 1-shot, temp_set 2 3, 5 queries/class.
tau_nv = mean per-query logit range (max-min over 5 classes) with norm_v on / same for the TRX head; ratio in [0.5, 2] -> tau_nv = 1.
Optional argv[1] = tau to check (prints the post-tau range ratio)."""
import argparse, os, random, sys
os.environ["CUDA_VISIBLE_DEVICES"] = ""
import numpy as np, torch
torch.set_num_threads(4)
torch.Tensor.cuda = lambda self, *a, **k: self
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from model import CNN_TRX
def seed(s): random.seed(s); np.random.seed(s); torch.manual_seed(s)
shot = 1
g = torch.Generator().manual_seed(1)
sup = torch.rand(5 * shot * 8, 3, 112, 112, generator=g); tgt = torch.rand(25 * 8, 3, 112, 112, generator=g)
sl = torch.arange(5).repeat_interleave(shot).float()
def rng_mean(**kw):
    a = argparse.Namespace(method="resnet50", trans_linear_in_dim=2048, trans_linear_out_dim=1152, way=5, shot=shot, query_per_class=5,
                           trans_dropout=0.1, seq_len=8, img_size=112, num_gpus=1, temp_set=[2, 3], grad_ckpt=False, **kw)
    seed(42); m = CNN_TRX(a).train(); seed(123)
    with torch.no_grad(): L = m(sup, sl, tgt)["logits"].squeeze(0)
    r = L.max(1).values - L.min(1).values
    return r.mean().item(), L.mean().item(), L.std().item()
trx = rng_mean(); nv = rng_mean(trx_norm_v=True)
ratio = nv[0] / trx[0]
print(f"TRX head (1-shot, ts 2 3): range mean {trx[0]!r} (step 0: 5.9486...), logits mean {trx[1]:.4f} sd {trx[2]:.4f}")
print(f"TRX + norm_v           : range mean {nv[0]!r}, logits mean {nv[1]:.4f} sd {nv[2]:.4f}")
print(f"ratio = {nv[0]!r} / {trx[0]!r} = {ratio!r} -> " + ("in [0.5, 2] -> tau_nv = 1" if 0.5 <= ratio <= 2 else f"outside [0.5, 2] -> tau_nv = {ratio:.6f}"))
if len(sys.argv) > 1:
    t = float(sys.argv[1]); c = rng_mean(trx_norm_v=True, logit_temp=t)
    print(f"check tau={t}: range mean {c[0]!r}, ratio to TRX {c[0] / trx[0]:.6f}")
