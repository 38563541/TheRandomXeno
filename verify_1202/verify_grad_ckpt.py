"""1202 stage 2: verify --grad_ckpt is mathematically equivalent (G1-G7).

Compared in train() mode WITH gradients (the checkpoint branch only runs there).
Run from repo root:  python verify_1202/verify_grad_ckpt.py [--img_size 112] [--shot 1] [--upstream_ckpt PATH ...]
"""
import argparse, copy, importlib.util, math, os, random, subprocess, sys, tempfile
import numpy as np
import torch
import torch.nn as nn

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from model import CNN_TRX
from utils import loss as trx_loss

p = argparse.ArgumentParser()
p.add_argument("--img_size", type=int, default=112)
p.add_argument("--shot", type=int, default=1)
p.add_argument("--deterministic", type=int, default=1)
p.add_argument("--upstream_ckpt", nargs="*", default=[])
p.add_argument("--double", type=int, default=0)
cli = p.parse_args()

torch.backends.cudnn.deterministic = bool(cli.deterministic)
torch.backends.cudnn.benchmark = False


def mkargs(flag):
    a = argparse.Namespace(method="resnet50", trans_linear_in_dim=2048, trans_linear_out_dim=1152, way=5,
                           shot=cli.shot, query_per_class=5, trans_dropout=0.1, seq_len=8,
                           img_size=cli.img_size, num_gpus=1, temp_set=[2, 3], grad_ckpt=flag)
    return a


def seed(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)


dev = "cuda"
print(f"torch {torch.__version__}  cudnn.deterministic={torch.backends.cudnn.deterministic}  img={cli.img_size} shot={cli.shot}")
seed(0)
m_off = CNN_TRX(mkargs(False)).to(dev).train()
m_on = CNN_TRX(mkargs(True)).to(dev).train()
m_on.load_state_dict(m_off.state_dict(), strict=True)   # identical starting weights/buffers
if cli.double:
    m_off.double(); m_on.double()
init_sd = copy.deepcopy(m_off.state_dict())

print(f"checkpointed blocks: {len(m_on._ckpt_blocks)} flat modules, segments={m_on.ckpt_segments}; "
      f"BN momenta on-model: {sorted({m.momentum for m in m_on._ckpt_bns})} ({len(m_on._ckpt_bns)} BNs)")
print(f"ReLU inplace in on-model: {sorted({m.inplace for m in m_on.resnet.modules() if isinstance(m, nn.ReLU)})}; "
      f"off-model: {sorted({m.inplace for m in m_off.resnet.modules() if isinstance(m, nn.ReLU)})}")

# one episode (random frames; identical for both models)
g = torch.Generator().manual_seed(1)
a = mkargs(False)
sup = torch.rand(a.way * a.shot * a.seq_len, 3, a.img_size, a.img_size, generator=g).to(dev)
tgt = torch.rand(a.way * a.query_per_class * a.seq_len, 3, a.img_size, a.img_size, generator=g).to(dev)
sup_lab = torch.arange(a.way).repeat_interleave(a.shot).float().to(dev)
perm = torch.randperm(len(sup_lab), generator=g)
sup = sup.view(len(sup_lab), a.seq_len, *sup.shape[1:])[perm].reshape_as(sup); sup_lab = sup_lab[perm]
if cli.double:
    sup, tgt = sup.double(), tgt.double()
tgt_lab = torch.arange(a.way).repeat_interleave(a.query_per_class).long().to(dev)


def step(model):
    conv1_calls = [0]
    h = model.resnet[0].register_forward_hook(lambda *_: conv1_calls.__setitem__(0, conv1_calls[0] + 1))
    model.zero_grad(set_to_none=True)
    model.ckpt_calls = 0; model.ckpt_recomputes = 0
    torch.cuda.reset_peak_memory_stats()
    seed(123)
    logits = model(sup, sup_lab, tgt)["logits"]
    L = trx_loss(logits, tgt_lab, dev) / 16
    L.backward()
    h.remove()
    grads = {n: (None if q.grad is None else q.grad.detach().clone()) for n, q in model.named_parameters()}
    bn = {n: (m.running_mean.clone(), m.running_var.clone(), int(m.num_batches_tracked))
          for n, m in model.resnet.named_modules() if isinstance(m, nn.BatchNorm2d)}
    moms = sorted({m.momentum for m in model.resnet.modules() if isinstance(m, nn.BatchNorm2d)})
    return dict(logits=logits.detach().clone(), loss=L.item(), grads=grads, bn=bn, ckpt_calls=model.ckpt_calls,
                recomputes=model.ckpt_recomputes, moms=moms,
                conv1_calls=conv1_calls[0], peak=torch.cuda.max_memory_allocated() / 2**30)


def maxdiff_grads(ga, gb):
    worst, wname, none_mismatch = 0.0, None, []
    for n in ga:
        if (ga[n] is None) != (gb[n] is None):
            none_mismatch.append(n); continue
        if ga[n] is None:
            continue
        d = (ga[n] - gb[n]).abs().max().item()
        if d > worst:
            worst, wname = d, n
    return worst, wname, none_mismatch


r_off = step(m_off)
m_off.load_state_dict(init_sd)                 # reset BN stats for a repeatability reference
r_off2 = step(m_off)
r_on = step(m_on)

print("\n== noise floor: off vs off (same seed, same weights)")
print(f"logits max|d|={(r_off['logits'] - r_off2['logits']).abs().max().item():.3e}  "
      f"grads max|d|={maxdiff_grads(r_off['grads'], r_off2['grads'])[0]:.3e}")

res = {}
d = (r_off["logits"] - r_on["logits"]).abs().max().item()
res["G1"] = (d <= 1e-6, f"logits max|on-off|={d:.3e} (loss off={r_off['loss']:.6f} on={r_on['loss']:.6f})")
w, wn, nm = maxdiff_grads(r_off["grads"], r_on["grads"])
n_params = sum(1 for _ in m_on.parameters())
n_none = sum(1 for v in r_on["grads"].values() if v is None)
res["G2"] = (w <= 1e-6 and not nm, f"all {n_params} param grads: max|on-off|={w:.3e} (at {wn}); None-mismatch={nm}; "
                                   f"None in both={n_none} ({[k for k, v in r_on['grads'].items() if v is None]})")
g0 = r_on["grads"]["resnet.0.weight"]
res["G3"] = (g0 is not None and g0.abs().sum().item() > 0,
             f"resnet.0.weight grad abs().sum() on={None if g0 is None else g0.abs().sum().item():.6e} "
             f"off={r_off['grads']['resnet.0.weight'].abs().sum().item():.6e}")
bw, bwn, nbt = 0.0, None, []
for n in r_off["bn"]:
    mo, vo, to = r_off["bn"][n]; mn, vn, tn = r_on["bn"][n]
    dd = max((mo - mn).abs().max().item(), (vo - vn).abs().max().item())
    if dd > bw: bw, bwn = dd, n
    if to != tn: nbt.append((n, to, tn))
nbt_vals = sorted({(t, u) for _, t, u in nbt})
res["G4"] = (bw <= 1e-6, f"{len(r_off['bn'])} BNs running_mean/var max|on-off|={bw:.3e}"
                         f"{'' if bwn is None else ' (at ' + bwn + ')'}; num_batches_tracked differs on {len(nbt)}/{len(r_off['bn'])} BNs, "
                         f"(off, on) values={nbt_vals} (recompute increments it; unused because momentum is not None)")
res["G4b"] = (r_on["moms"] == [0.1] and r_off["moms"] == [0.1],
              f"BN momentum after the step: on={r_on['moms']} off={r_off['moms']} (restored after recompute)")
res["G5"] = (r_on["ckpt_calls"] == 2 and r_off["ckpt_calls"] == 0 and r_on["conv1_calls"] == 4 and r_off["conv1_calls"] == 2
             and r_on["recomputes"] > 0 and r_off["recomputes"] == 0,
             f"checkpoint-branch counter on={r_on['ckpt_calls']} off={r_off['ckpt_calls']}; recompute(BN-frozen) passes "
             f"on={r_on['recomputes']} off={r_off['recomputes']}; conv1 forward calls on={r_on['conv1_calls']} (2 fwd + 2 recompute) off={r_off['conv1_calls']}")
# eval mode: same weights and (per G4) same BN stats -> outputs must be bit-identical
m_on.eval(); m_off.eval()
with torch.no_grad():
    seed(7); e_on = m_on(sup, sup_lab, tgt)["logits"]; seed(7); e_off = m_off(sup, sup_lab, tgt)["logits"]
res["G8"] = (torch.equal(e_on, e_off), f"eval() + no_grad logits bit-identical={torch.equal(e_on, e_off)} max|d|={(e_on - e_off).abs().max().item():.3e}; "
             f"checkpoint branch in eval: {m_on.ckpt_calls - r_on['ckpt_calls']} calls")
m_on.train(); m_off.train()
# multi-step: 3 tasks with SGD(lr=0.001) steps from identical state
m_off.load_state_dict(init_sd); m_on.load_state_dict(init_sd)
o_off = torch.optim.SGD(m_off.parameters(), lr=0.001); o_on = torch.optim.SGD(m_on.parameters(), lr=0.001)
for i in range(3):
    for m, o in ((m_off, o_off), (m_on, o_on)):
        o.zero_grad(set_to_none=True); seed(1000 + i)
        perm_i = torch.randperm(tgt.shape[0], generator=torch.Generator().manual_seed(i)).to(dev)
        (trx_loss(m(sup, sup_lab, tgt[perm_i])["logits"], tgt_lab, dev) / 16).backward(); o.step()
sd_on, sd_off = m_on.state_dict(), m_off.state_dict()
worst = max(((sd_on[k].float() - sd_off[k].float()).abs().max().item(), k) for k in sd_off if "num_batches_tracked" not in k)
res["G9"] = (worst[0] <= 1e-6, f"after 3 SGD steps: max|on-off| over all params+BN buffers={worst[0]:.3e} (at {worst[1]})")
k_on, k_off = list(m_on.state_dict().keys()), list(m_off.state_dict().keys())
res["G6"] = (k_on == k_off, f"state_dict keys identical (same order)={k_on == k_off}, n={len(k_on)}")

# G7: checkpoints written by the pristine upstream code (commit 390c20a) load into the flag-on model
g7 = []
with tempfile.TemporaryDirectory() as td:
    src = subprocess.check_output(["git", "-C", ROOT, "show", "390c20a:model.py"]).decode()
    path = os.path.join(td, "upstream_model.py"); open(path, "w").write(src)
    spec = importlib.util.spec_from_file_location("upstream_model", path)
    um = importlib.util.module_from_spec(spec); spec.loader.exec_module(um)
    up = um.CNN_TRX(mkargs(False)).to(dev)
    f_sd = os.path.join(td, "fully_trained.pt"); torch.save(up.state_dict(), f_sd)            # run.py:186 format
    f_ck = os.path.join(td, "checkpoint.pt")
    torch.save({"iteration": 1, "model_state_dict": up.state_dict()}, f_ck)                   # run.py:257 format
    for f in [f_sd, f_ck] + cli.upstream_ckpt:
        obj = torch.load(f, map_location=dev, weights_only=False)
        sd = obj["model_state_dict"] if "model_state_dict" in obj else obj
        try:
            r = m_on.load_state_dict(sd, strict=True); ok = not r.missing_keys and not r.unexpected_keys
            same = all(torch.equal(sd[k], v) for k, v in m_on.state_dict().items())
            g7.append((ok and same, f"{'(upstream 390c20a) ' if f in (f_sd, f_ck) else ''}{os.path.basename(os.path.dirname(f)) if f not in (f_sd, f_ck) else ''}/{os.path.basename(f)}: strict load ok, tensors equal after load={same}"))
        except Exception as e:
            g7.append((False, f"{f}: {type(e).__name__}: {e}"))
res["G7"] = (all(x for x, _ in g7), " | ".join(s for _, s in g7))

print("\n== results")
for k in sorted(res):
    print(f"{k}: {'PASS' if res[k][0] else 'FAIL'}  {res[k][1]}")
print(f"\npeak allocated: off={r_off['peak']:.2f} GiB  on={r_on['peak']:.2f} GiB")
print("ALL PASS" if all(v[0] for v in res.values()) else "SOME FAILED")
