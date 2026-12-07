"""1207c (CPU only): initial logit statistics with the same inputs/seeds as step 0 (input gen seed 1, init seed 42, dropout seed 123,
img 112, train mode, 5 queries/class). Usage: logit_stats_1207c.py SHOT TEMPSET(e.g. 2 or 23) HEAD[:TAU] ...   HEAD in {trx,dagg,pure}
Prints one line per head + a JSON line with full-precision per-query range means."""
import argparse, json, math, os, random, sys
os.environ["CUDA_VISIBLE_DEVICES"] = ""
import numpy as np, torch, torch.nn.functional as F
torch.Tensor.cuda = lambda self, *a, **k: self
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from model import CNN_TRX
from utils import loss as trx_loss
def seed(s): random.seed(s); np.random.seed(s); torch.manual_seed(s)
shot = int(sys.argv[1]); ts = [int(c) for c in sys.argv[2]]; specs = sys.argv[3:]
g = torch.Generator().manual_seed(1)
sup = torch.rand(5 * shot * 8, 3, 112, 112, generator=g); tgt = torch.rand(25 * 8, 3, 112, 112, generator=g)
sl = torch.arange(5).repeat_interleave(shot).float(); tl = torch.arange(5).repeat_interleave(5)
res = {}
for spec in specs:
    head, _, tau = spec.partition(":"); tau = float(tau) if tau else 1.0
    a = argparse.Namespace(method="resnet50", trans_linear_in_dim=2048, trans_linear_out_dim=1152, way=5, shot=shot, query_per_class=5,
                           trans_dropout=0.1, seq_len=8, img_size=112, num_gpus=1, temp_set=ts, grad_ckpt=False,
                           delayed_agg=(head == "dagg"), delayed_agg_pure=(head == "pure"), logit_temp=tau)
    seed(42); m = CNN_TRX(a).train()
    seed(123)
    with torch.no_grad():
        lo = m(sup, sl, tgt)["logits"]
    L = lo.squeeze(0); rng = L.max(1).values - L.min(1).values
    p = F.softmax(L, 1); ent = -(p * torch.log(p.clamp_min(1e-45))).sum(1); ce = F.cross_entropy(L, tl, reduction="none")
    res[spec] = rng.mean().item()
    print(f"{shot}-shot temp_set={ts} {spec:>14}: logits mean={L.mean().item():.4f} sd={L.std().item():.4f} | per-query max-min: mean={rng.mean().item():.6f} "
          f"median={rng.median().item():.4f} max={rng.max().item():.4f} | entropy mean={ent.mean().item():.4f} | loss upstream={trx_loss(lo, tl, 'cpu').item():.4f} "
          f"per-query CE={ce.mean().item():.4f}")
    del m
print("JSON", json.dumps(res))
