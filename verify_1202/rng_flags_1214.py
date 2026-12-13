"""1214: post-init CPU RNG (torch, python, numpy) with --ln_no_affine / --head_scale_ema == flag off (CPU build, same seed 42), 1-shot and 5-shot,
temp_set 2 3 and 2, delayed_agg pooled and position_mean. (Episodes are seeded from the main-process RNG after init.)"""
import argparse, os, random, sys
os.environ["CUDA_VISIBLE_DEVICES"] = ""
import numpy as np, torch
torch.set_num_threads(2); torch.Tensor.cuda = lambda self, *a, **k: self
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from model import CNN_TRX
def st(**kw):
    a = argparse.Namespace(method="resnet50", trans_linear_in_dim=2048, trans_linear_out_dim=1152, way=5, query_per_class=5, trans_dropout=0.1, seq_len=8,
                           img_size=224, num_gpus=1, grad_ckpt=True, delayed_agg=True, logit_temp=8.347884, **kw)
    random.seed(42); np.random.seed(42); torch.manual_seed(42); CNN_TRX(a)
    return torch.get_rng_state().clone(), repr(random.getstate()), repr(np.random.get_state())
ok = True
for shot in (1, 5):
    for ts in ([2, 3], [2]):
        for pool in ("pooled", "position_mean"):
            b = st(shot=shot, temp_set=ts, dagg_pool=pool)
            for fl in ("ln_no_affine", "head_scale_ema"):
                f = st(shot=shot, temp_set=ts, dagg_pool=pool, **{fl: True}); e = torch.equal(b[0], f[0]) and b[1] == f[1] and b[2] == f[2]; ok &= e
                print(f"shot {shot} ts {ts} {pool} --{fl}: post-init RNG (torch/python/numpy) == flag off: {e}")
print("ALL PASS" if ok else "FAIL")
