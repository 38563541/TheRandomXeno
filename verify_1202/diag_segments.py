"""1202 stage 4 diagnosis (does NOT change the committed default of 8 segments): 5-way 5-shot, qpc 5, img 224, temp_set 2 3,
synthetic frames, train mode; peak memory and ms/iter for different checkpoint granularities. Each config in a fresh process."""
import argparse, sys, os, time, json, torch
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from model import CNN_TRX
from utils import loss as trx_loss
seg = int(sys.argv[1]); shot = int(sys.argv[2]) if len(sys.argv) > 2 else 5
a = argparse.Namespace(method="resnet50", trans_linear_in_dim=2048, trans_linear_out_dim=1152, way=5, shot=shot, query_per_class=5,
                       trans_dropout=0.1, seq_len=8, img_size=224, num_gpus=1, temp_set=[2, 3], grad_ckpt=True)
m = CNN_TRX(a).cuda().train(); m.ckpt_segments = seg
sup = torch.rand(5 * shot * 8, 3, 224, 224).cuda(); tgt = torch.rand(25 * 8, 3, 224, 224).cuda()
sl = torch.arange(5).repeat_interleave(shot).float().cuda(); tl = torch.arange(5).repeat_interleave(5).cuda()
nblk = len(m._ckpt_blocks); s = nblk // seg
ts = []
try:
    for i in range(6):
        torch.cuda.synchronize(); t = time.perf_counter()
        (trx_loss(m(sup, sl, tgt)["logits"], tl, "cuda") / 16).backward()
        torch.cuda.synchronize(); ts.append((time.perf_counter() - t) * 1000)
    r = dict(segments=seg, shot=shot, ckpt_modules=s * (seg - 1), last_uncheckpointed=nblk - s * (seg - 1), ok=True,
             alloc_GiB=round(torch.cuda.max_memory_allocated() / 2**30, 2), reserved_GiB=round(torch.cuda.max_memory_reserved() / 2**30, 2),
             fwd_bwd_ms_median=round(sorted(ts[1:])[len(ts[1:]) // 2]))
except torch.OutOfMemoryError:
    r = dict(segments=seg, shot=shot, ok=False, alloc_GiB_at_oom=round(torch.cuda.max_memory_allocated() / 2**30, 2))
print(json.dumps(r))
