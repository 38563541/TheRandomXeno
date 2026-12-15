"""1216 W3 (CPU, 2 threads, small tensors only). Old repo (~/Documents/work/trx @ f896d40, read-only) imported by file path.
(a) pool_hausdorff_cosine(q, s) vs old matching/mean_hausdorff.py pool_hausdorff(q, s, mode="bidirectional", distance="cosine") (chunked, chunk_s 64),
    random q (25, 28, 1152) / s (5, 28, 1152) and 5-shot s (25, 28, 1152): max abs and relative difference.
(b) head: our DelayedAggTRX (temp_set 2, dagg_distance cos_temp) vs old models/stage1_model.py TRXSetMatching (distance cosine, set/pool/bidirectional) with
    our head's weights loaded (pe buffer, embed_linear, norm), eval mode, random frame features (seq 8, d_in 2048): logits x exp(log 10) vs old -dist x 10.
(c) CNN_TRX --dagg_distance cos_temp (img 32, 1-shot, train mode): log_logit_scale grad non-zero; init log s == log 10; post-init torch/python/numpy RNG == flag off."""
import argparse, importlib.util, math, os, random, sys, types
os.environ["CUDA_VISIBLE_DEVICES"] = ""
import numpy as np, torch
torch.set_num_threads(2); torch.Tensor.cuda = lambda self, *a, **k: self
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, ROOT)
from model import CNN_TRX, DelayedAggTRX, pool_hausdorff_cosine
from utils import loss as trx_loss
OLD = os.path.expanduser("~/Documents/work/trx")
def imp(name, path):
    sp = importlib.util.spec_from_file_location(name, path); m = importlib.util.module_from_spec(sp); sys.modules[name] = m; sp.loader.exec_module(m); return m
omh = imp("matching.mean_hausdorff", f"{OLD}/matching/mean_hausdorff.py")
g = torch.Generator().manual_seed(3); R = {}
for ns in (5, 25):
    q = torch.randn(25, 28, 1152, generator=g, dtype=torch.float64); s = torch.randn(ns, 28, 1152, generator=g, dtype=torch.float64)
    a = pool_hausdorff_cosine(q, s); b = omh.pool_hausdorff(q, s, mode="bidirectional", distance="cosine", chunk_s=64)
    a32 = pool_hausdorff_cosine(q.float(), s.float()); b32 = omh.pool_hausdorff(q.float(), s.float(), mode="bidirectional", distance="cosine", chunk_s=64)
    R[f"(a) distance, {ns} support videos"] = (float((a - b).abs().max()), float(((a32 - b32).abs().max() / b32.abs().max())))
# (b) old head
pkg = types.ModuleType("models"); pkg.__path__ = [f"{OLD}/models"]; sys.modules["models"] = pkg
sys.modules["matching"] = types.ModuleType("matching"); sys.modules["matching"].__path__ = [f"{OLD}/matching"]
oldS = imp("models.stage1_model", f"{OLD}/models/stage1_model.py")
a = argparse.Namespace(method="resnet50", trans_linear_in_dim=2048, trans_linear_out_dim=1152, way=5, shot=1, query_per_class=5, trans_dropout=0.1, seq_len=8,
                       img_size=32, num_gpus=1, temp_set=[2], grad_ckpt=False, delayed_agg=True, logit_temp=1.0, dagg_distance="cos_temp",
                       tau=0.1, distance="cosine", matching="bidirectional", set_aggregation="pool", head="set")
torch.manual_seed(0); ours = DelayedAggTRX(a, 2).eval(); old = oldS.TRXSetMatching(a, temporal_set_size=2).eval()
osd = old.state_dict(); msd = ours.state_dict()
load = {k: msd[k] for k in osd if k in msd}; missing = [k for k in osd if k not in msd]
old.load_state_dict({**osd, **load}, strict=True)
sf = torch.randn(5, 8, 2048, generator=g); qf = torch.randn(25, 8, 2048, generator=g); sl = torch.arange(5).float()
with torch.no_grad():
    lo = ours(sf, sl, qf)["logits"] * 10.0; lb = old(sf, sl, qf)["logits"] * 10.0
R["(b) head logits x 10 (old keys not in ours: %s)" % missing] = (float((lo - lb).abs().max()), float((lo - lb).abs().max() / lb.abs().max()))
# (c)
def st(**kw):
    b = argparse.Namespace(method="resnet50", trans_linear_in_dim=2048, trans_linear_out_dim=1152, way=5, shot=1, query_per_class=5, trans_dropout=0.1, seq_len=8,
                           img_size=32, num_gpus=1, temp_set=[2], grad_ckpt=False, delayed_agg=True, logit_temp=1.0, **kw)
    random.seed(42); np.random.seed(42); torch.manual_seed(42); m = CNN_TRX(b)
    return m, (torch.get_rng_state().clone(), repr(random.getstate()), repr(np.random.get_state()))
m0, r0 = st(); m1, r1 = st(dagg_distance="cos_temp")
rng_eq = torch.equal(r0[0], r1[0]) and r0[1] == r1[1] and r0[2] == r1[2]
gi = torch.Generator().manual_seed(1); sup = torch.rand(40, 3, 32, 32, generator=gi); tgt = torch.rand(200, 3, 32, 32, generator=gi)
tl = torch.arange(5).repeat_interleave(5)
m1.train(); torch.manual_seed(123); out = m1(sup, sl, tgt)["logits"]; (trx_loss(out, tl, "cpu") / 16).backward()
gs = m1.log_logit_scale.grad
init_ok = torch.equal(m1.log_logit_scale.detach(), torch.tensor(math.log(10.0)))   # float32, as the old repo stores it
keys_extra = [k for k in m1.state_dict() if k not in m0.state_dict()]
print("W3 results:")
for k, (ab, rel) in R.items(): print(f"  {k}: max abs diff {ab:.3e}, relative {rel:.3e}")
print(f"  (c) log_logit_scale init = {float(m1.log_logit_scale)!r} (log 10 = {math.log(10.0)!r}, equal {init_ok}); grad = {float(gs):.6e}; post-init RNG torch/python/numpy == flag off: {rng_eq}; extra state_dict keys {keys_extra}")
ok = all(rel <= 1e-6 for _, rel in R.values()) and init_ok and gs is not None and float(gs) != 0 and rng_eq
print("W3 PASS" if ok else "W3 FAIL")
