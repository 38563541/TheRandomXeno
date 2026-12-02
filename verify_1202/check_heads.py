"""1202 stage 1.5: confirm --temp_set 2 3 builds both cardinality heads and both reach the logits.

Run from repo root:  python verify_1202/check_heads.py [--img_size 112]
Uses upstream model.py unchanged. img_size only affects backbone cost (global avgpool -> 2048-d), not the head.
"""
import argparse, random, sys, os
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from model import CNN_TRX
from utils import loss as trx_loss

p = argparse.ArgumentParser()
p.add_argument("--img_size", type=int, default=112)
p.add_argument("--shot", type=int, default=1)
cli = p.parse_args()


class A:  # mirrors run.py args for resnet50
    method = "resnet50"; trans_linear_in_dim = 2048; trans_linear_out_dim = 1152
    way = 5; shot = cli.shot; query_per_class = 5; trans_dropout = 0.1; seq_len = 8
    img_size = cli.img_size; num_gpus = 1; temp_set = [2, 3]


def seed(s=42):
    random.seed(s); np.random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)


args = A()
seed()
model = CNN_TRX(args).cuda().train()
dev = "cuda"
g = torch.Generator().manual_seed(0)
sup = torch.rand(args.way * args.shot * args.seq_len, 3, args.img_size, args.img_size, generator=g).to(dev)
tgt = torch.rand(args.way * args.query_per_class * args.seq_len, 3, args.img_size, args.img_size, generator=g).to(dev)
sup_lab = torch.arange(args.way).repeat_interleave(args.shot).float().to(dev)
tgt_lab = torch.arange(args.way).repeat_interleave(args.query_per_class).long().to(dev)

print("== heads")
for i, t in enumerate(model.transformers):
    n = sum(p.numel() for p in t.parameters())
    print(f"transformer[{i}] temporal_set_size={t.temporal_set_size} tuples_len={t.tuples_len} params={n:,}")
    for name, p_ in t.named_parameters():
        print(f"    {name:20s} {tuple(p_.shape)}")
print(f"backbone params={sum(p.numel() for p in model.resnet.parameters()):,}  total={sum(p.numel() for p in model.parameters()):,}")


def forward(zero_idx=None):
    hooks = []
    if zero_idx is not None:
        def h(mod, inp, out):
            return {"logits": out["logits"] * 0}
        hooks.append(model.transformers[zero_idx].register_forward_hook(h))
    seed(123)
    with torch.no_grad():
        out = model(sup, sup_lab, tgt)["logits"]
    for hk in hooks:
        hk.remove()
    return out


print("== zeroing test (train mode, same seed for dropout)")
base = forward()
base2 = forward()
print(f"repeatability (no zeroing, twice): max|diff|={(base - base2).abs().max().item():.3e}")
for i, t in enumerate(model.transformers):
    z = forward(i)
    print(f"zero transformer[{i}] (set size {t.temporal_set_size}): max|logits diff|={(base - z).abs().max().item():.6e} -> changed={not torch.equal(base, z)}")

print("== gradient test")
model.zero_grad(set_to_none=True)
seed(123)
logits = model(sup, sup_lab, tgt)["logits"]
L = trx_loss(logits, tgt_lab, dev) / 16
L.backward()
for i, t in enumerate(model.transformers):
    for name, p_ in t.named_parameters():
        gs = None if p_.grad is None else p_.grad.abs().sum().item()
        print(f"transformer[{i}].{name:16s} grad_abs_sum={gs}")
print(f"peak mem {torch.cuda.max_memory_allocated()/2**30:.2f} GiB")
