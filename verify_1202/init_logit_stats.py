"""1207 follow-up step 0 (CPU only): initial logit statistics of the baseline TRX head vs the --delayed_agg head on the SAME random
input (img 112, train mode, temp_set [2,3], 1-shot and 5-shot, 5 queries/class). Same seed -> identical backbone; head init starts
from the same RNG state (RNG alignment in model.py). Dropout masks drawn from the same seed before each forward.
Reports: logits mean / sd, per-query range (max - min over the 5 class logits), mean softmax entropy, initial loss
(upstream loss = sum over queries of CE, as run.py uses it before / tasks_per_batch; also per-query mean CE)."""
import argparse, math, os, random, sys
os.environ["CUDA_VISIBLE_DEVICES"] = ""
import numpy as np, torch, torch.nn.functional as F
torch.Tensor.cuda = lambda self, *a, **k: self          # upstream TRX head hard-codes .cuda(); make it a no-op on CPU
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from model import CNN_TRX
from utils import loss as trx_loss
def seed(s): random.seed(s); np.random.seed(s); torch.manual_seed(s)
print(f"reference: uniform softmax entropy over 5 classes = ln 5 = {math.log(5):.4f}; CE of uniform prediction = {math.log(5):.4f}")
for shot in (1, 5):
    g = torch.Generator().manual_seed(1)
    sup = torch.rand(5 * shot * 8, 3, 112, 112, generator=g); tgt = torch.rand(25 * 8, 3, 112, 112, generator=g)
    sl = torch.arange(5).repeat_interleave(shot).float(); tl = torch.arange(5).repeat_interleave(5)
    for name, dagg in (("baseline (TRX head)", False), ("--delayed_agg (B1 head)", True)):
        a = argparse.Namespace(method="resnet50", trans_linear_in_dim=2048, trans_linear_out_dim=1152, way=5, shot=shot, query_per_class=5,
                               trans_dropout=0.1, seq_len=8, img_size=112, num_gpus=1, temp_set=[2, 3], grad_ckpt=False, delayed_agg=dagg)
        seed(42); m = CNN_TRX(a).train()
        per = {}
        hs = [t.register_forward_hook(lambda mod, i, o, k=k: per.__setitem__(k, o["logits"].detach().clone())) for k, t in enumerate(m.transformers)]
        seed(123)
        with torch.no_grad():
            lo = m(sup, sl, tgt)["logits"]
        for h in hs: h.remove()
        L = lo.squeeze(0)                                       # (25 queries, 5 classes)
        rng = (L.max(1).values - L.min(1).values)
        p = F.softmax(L, dim=1); ent = -(p * torch.log(p.clamp_min(1e-45))).sum(1)
        ce = F.cross_entropy(L, tl, reduction="none")
        up = trx_loss(lo, tl, "cpu").item()
        print(f"{shot}-shot {name}: logits mean={L.mean().item():.4f} sd={L.std().item():.4f} | per-query max-min over classes: "
              f"mean={rng.mean().item():.4f} median={rng.median().item():.4f} max={rng.max().item():.4f} | softmax entropy mean={ent.mean().item():.4f} | "
              f"loss: upstream (sum over 25 queries)={up:.4f}, per-query mean CE={ce.mean().item():.4f}, acc={(L.argmax(1)==tl).float().mean().item():.2f} | "
              f"per head (set size 2/3) logits mean={per[0].mean().item():.3f}/{per[1].mean().item():.3f}, sd={per[0].std().item():.3f}/{per[1].std().item():.3f}")
        del m
