"""1208b diagnosis (CPU): host-memory growth per training iteration when the loss tensor is kept in a Python list after backward
(upstream run.py:159-161 appends task_loss to `losses` and only clears it every print_freq=1000 iterations) vs kept detached.
Usage: leak_probe_1208.py HEAD(trx|dagg) HYBRID(0|1) KEEP(graph|detached) N"""
import argparse, gc, os, random, sys
os.environ["CUDA_VISIBLE_DEVICES"] = ""
import numpy as np, torch
torch.Tensor.cuda = lambda self, *a, **k: self
torch.set_num_threads(4)
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from model import CNN_TRX
from utils import loss as trx_loss
head, hyb, keep, N = sys.argv[1], sys.argv[2] == "1", sys.argv[3], int(sys.argv[4])
def rss():
    return int([l for l in open("/proc/self/status") if l.startswith("VmRSS")][0].split()[1]) / 1024
a = argparse.Namespace(method="resnet50", trans_linear_in_dim=2048, trans_linear_out_dim=1152, way=5, shot=1, query_per_class=5, trans_dropout=0.1,
                       seq_len=8, img_size=64, num_gpus=1, temp_set=[2, 3], grad_ckpt=False, delayed_agg=(head == "dagg"), delayed_agg_pure=False,
                       logit_temp=(8.347884 if head == "dagg" else 1.0), hybrid_rel=hyb)
torch.manual_seed(0); m = CNN_TRX(a).train()
sup = torch.rand(40, 3, 64, 64); tgt = torch.rand(200, 3, 64, 64); sl = torch.arange(5).float(); tl = torch.arange(5).repeat_interleave(5)
losses, r = [], []
for i in range(N):
    lo = m(sup, sl, tgt)["logits"]; L = trx_loss(lo, tl, "cpu") / 16; L.backward(); m.zero_grad(set_to_none=True)
    losses.append(L if keep == "graph" else L.detach())
    gc.collect(); r.append(rss())
inc = (r[-1] - r[2]) / (N - 3)
print(f"head={head} hybrid_rel={hyb} keep={keep}: RSS after iter 3 = {r[2]:.0f} MB, after iter {N} = {r[-1]:.0f} MB -> {inc:.2f} MB/iter "
      f"(x1000 iterations = {inc * 1000 / 1024:.2f} GB)")
