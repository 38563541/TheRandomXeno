"""1213 V5 (CPU): initial logit statistics as step 0 (verify_1202/init_logit_stats.py: input generator seed 1, init seed 42, dropout seed 123,
img 112, train mode, 5 queries/class), 5-shot, temp_set 2 3: TRX head, delayed_agg pooled tau 8.347884, position_mean tau 1 and tau 8.347884.
Ratio = position_mean (tau 8.347884) per-query range mean / TRX range mean; in [0.5, 2] -> keep tau; else tau_pos = raw (tau 1) range / TRX range."""
import argparse, math, os, random, sys
os.environ["CUDA_VISIBLE_DEVICES"] = ""
import numpy as np, torch, torch.nn.functional as F
torch.set_num_threads(4)
torch.Tensor.cuda = lambda self, *a, **k: self
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from model import CNN_TRX
from utils import loss as trx_loss
def seed(s): random.seed(s); np.random.seed(s); torch.manual_seed(s)
shot = 5
g = torch.Generator().manual_seed(1)
sup = torch.rand(5 * shot * 8, 3, 112, 112, generator=g); tgt = torch.rand(25 * 8, 3, 112, 112, generator=g)
sl = torch.arange(5).repeat_interleave(shot).float(); tl = torch.arange(5).repeat_interleave(5)
print(f"reference: ln 5 = {math.log(5):.4f}")
out = {}
for name, kw in (("TRX head", {}), ("delayed_agg pooled tau 8.347884", dict(delayed_agg=True, logit_temp=8.347884)),
                 ("position_mean tau 1 (raw)", dict(delayed_agg=True, dagg_pool="position_mean")),
                 ("position_mean tau 8.347884", dict(delayed_agg=True, dagg_pool="position_mean", logit_temp=8.347884))):
    a = argparse.Namespace(method="resnet50", trans_linear_in_dim=2048, trans_linear_out_dim=1152, way=5, shot=shot, query_per_class=5,
                           trans_dropout=0.1, seq_len=8, img_size=112, num_gpus=1, temp_set=[2, 3], grad_ckpt=False, **kw)
    seed(42); m = CNN_TRX(a).train(); seed(123)
    with torch.no_grad(): lo = m(sup, sl, tgt)["logits"]
    L = lo.squeeze(0); r = L.max(1).values - L.min(1).values
    p = F.softmax(L, 1); ent = -(p * torch.log(p.clamp_min(1e-45))).sum(1); ce = F.cross_entropy(L, tl, reduction="none")
    out[name] = r.mean().item()
    print(f"5-shot {name}: logits mean={L.mean().item():.4f} sd={L.std().item():.4f} | range mean/median/max={r.mean().item():.4f}/{r.median().item():.4f}/{r.max().item():.4f} "
          f"| entropy={ent.mean().item():.4f} | upstream loss={trx_loss(lo, tl, 'cpu').item():.4f} per-query CE={ce.mean().item():.4f} | range mean repr {r.mean().item()!r}")
t = out["TRX head"]; rt = out["position_mean tau 8.347884"] / t
print(f"ratio position_mean(tau 8.347884) / TRX = {out['position_mean tau 8.347884']!r} / {t!r} = {rt!r} -> "
      + ("in [0.5, 2] -> keep tau 8.347884" if 0.5 <= rt <= 2 else f"outside -> tau_pos = raw {out['position_mean tau 1 (raw)']!r} / TRX = {out['position_mean tau 1 (raw)'] / t:.6f}"))
