"""1202 G4 diagnosis: which BN calls happen in backward recompute, in what order, and do they move running stats."""
import argparse, sys, os, torch, torch.nn as nn
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from model import CNN_TRX
from utils import loss
a = argparse.Namespace(method="resnet50", trans_linear_in_dim=2048, trans_linear_out_dim=1152, way=5, shot=1,
                       query_per_class=5, trans_dropout=0.1, seq_len=8, img_size=64, num_gpus=1, temp_set=[2, 3], grad_ckpt=True)
m = CNN_TRX(a).cuda().train()
log, phase = [], ["fwd"]
watch = {"1": m.resnet[1], "4.0.bn1": m.resnet[4][0].bn1, "6.2.bn3": m.resnet[6][2].bn3, "6.3.bn1(not ckpt)": m.resnet[6][3].bn1}
for name, bn in watch.items():
    def pre(mod, inp, name=name):
        mod._before = mod.running_mean.clone()
        log.append([phase[0], name, inp[0].shape[0], None])
    def post(mod, inp, out, name=name):
        log[-1 - [i for i, r in enumerate(reversed(log)) if r[1] == name][0]][3] = "stats moved" if not torch.equal(mod._before, mod.running_mean) else "stats unchanged"
    bn.register_forward_pre_hook(pre); bn.register_forward_hook(post)
sup = torch.rand(40, 3, 64, 64).cuda(); tgt = torch.rand(200, 3, 64, 64).cuda()
out = m(sup, torch.arange(5).float().cuda(), tgt)["logits"]
phase[0] = "bwd-recompute"
loss(out, torch.arange(5).repeat_interleave(5).cuda(), "cuda").backward()
print("phase, BN, batch (40=context, 200=target), post-hook result (None = forward aborted by early stop before hook)")
for r in log: print("  ", r)
