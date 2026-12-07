"""1207 follow-up: with --delayed_agg and temp_set [2,3], zero one cardinality's logits at a time and check the final logits change.
CPU only (CUDA_VISIBLE_DEVICES=""); Tensor.cuda is made a no-op because the discarded upstream TRX heads built during init call .cuda().
Train mode, img 112, random frames. Also reports each head's logit scale and that both heads get gradients."""
import argparse, os, random, sys
os.environ["CUDA_VISIBLE_DEVICES"] = ""
import numpy as np, torch
torch.Tensor.cuda = lambda self, *a, **k: self
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from model import CNN_TRX
from utils import loss as trx_loss
def seed(s): random.seed(s); np.random.seed(s); torch.manual_seed(s)
for shot in (1, 5):
    a = argparse.Namespace(method="resnet50", trans_linear_in_dim=2048, trans_linear_out_dim=1152, way=5, shot=shot, query_per_class=5,
                           trans_dropout=0.1, seq_len=8, img_size=112, num_gpus=1, temp_set=[2, 3], grad_ckpt=False, delayed_agg=True)
    seed(42); m = CNN_TRX(a).train()
    g = torch.Generator().manual_seed(1)
    sup = torch.rand(5 * shot * 8, 3, 112, 112, generator=g); tgt = torch.rand(25 * 8, 3, 112, 112, generator=g)
    sl = torch.arange(5).repeat_interleave(shot).float(); tl = torch.arange(5).repeat_interleave(5)
    per_head = {}
    hooks = [t.register_forward_hook(lambda mod, i, o, k=k: per_head.__setitem__(k, o["logits"].detach().clone())) for k, t in enumerate(m.transformers)]
    def fwd(zero=None):
        hz = None
        if zero is not None:
            hz = m.transformers[zero].register_forward_hook(lambda mod, i, o: {"logits": o["logits"] * 0})
        seed(123)
        with torch.no_grad():
            out = m(sup, sl, tgt)["logits"]
        if hz: hz.remove()
        return out
    base = fwd(); base2 = fwd(); heads = dict(per_head)
    print(f"== {shot}-shot  heads: {[(type(t).__name__, t.temporal_set_size, t.tuples_len) for t in m.transformers]}")
    print(f"   repeatability max|d|={(base - base2).abs().max().item():.3e}")
    for k, t in enumerate(m.transformers):
        z = fwd(k)
        print(f"   zero head {k} (set size {t.temporal_set_size}): final logits max|d|={(base - z).abs().max().item():.4e} changed={not torch.equal(base, z)}; "
              f"this head's own logits: mean={heads[k].mean().item():.3f} std={heads[k].std().item():.3f}")
    print(f"   check final == mean of the two heads: max|d|={(base.squeeze(0) - (heads[0] + heads[1]) / 2).abs().max().item():.3e}")
    for h in hooks: h.remove()
    m.zero_grad(); seed(123)
    (trx_loss(m(sup, sl, tgt)["logits"], tl, "cpu") / 16).backward()
    for k, t in enumerate(m.transformers):
        print(f"   head {k} grads: " + ", ".join(f"{n}={p.grad.abs().sum().item():.4e}" for n, p in t.named_parameters()))
