"""1215 CPU verification (CUDA hidden, 2 threads). Reference = 11529e0 (exp/headscale-1214 head), loaded with git show.
V1a model: TRX / delayed_agg pooled / position_mean (tau 8.347884), 1-shot & 5-shot, temp_set 2 3, ckpt off & on, img 112 random frames, train mode:
    logits, grads, BN stats bitwise == 11529e0 model.py; post-init CPU RNG equal.
V1b data path (flags off): VideoDataset of this branch vs 11529e0 video_reader.py, real data, same python/numpy/torch seeds, 3 train + 3 test
    tasks (1-shot and 5-shot): all returned tensors bitwise equal.
V3 --query_aug (no norm): same seeds, train task: support tensors bitwise equal to flag off; query tensors differ; labels equal; test task: all equal.
    +P (both flags): support == (off - 0.45) / 0.225 bitwise; test query == (off - 0.45) / 0.225.
V4 --norm_meanstd: per-channel mean / std of the first train task's input clips, off vs on.
S2 step 2.1: 1-shot position_mean vs pooled (tau 8.347884, temp_set 2 and 2 3): logits and grads bitwise equal (CPU)."""
import argparse, gc, importlib.util, os, random, subprocess, sys, tempfile
PART = sys.argv[1] if len(sys.argv) > 1 else "all"   # "model" (no dataset; safe while another run trains) | "data" (each VideoDataset holds the 2 GB zip in RAM)
os.environ["CUDA_VISIBLE_DEVICES"] = ""
import numpy as np, torch, torch.nn as nn
torch.set_num_threads(2); torch.Tensor.cuda = lambda self, *a, **k: self
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, ROOT); os.chdir(ROOT)
from model import CNN_TRX
import video_reader as VR
from utils import loss as trx_loss
def load(mod, commit):
    td = tempfile.mkdtemp(); f = os.path.join(td, f"{mod}_{commit}.py")
    open(f, "w").write(subprocess.check_output(["git", "-C", ROOT, "show", f"{commit}:{mod}.py"]).decode())
    sp = importlib.util.spec_from_file_location(f"{mod}_{commit}", f); m = importlib.util.module_from_spec(sp); sp.loader.exec_module(m); return m
REF = "11529e0"; refM = load("model", REF); refV = load("video_reader", REF)
def seed(s): random.seed(s); np.random.seed(s); torch.manual_seed(s)
R = {}
def mk(shot, **kw):
    d = dict(method="resnet50", trans_linear_in_dim=2048, trans_linear_out_dim=1152, way=5, shot=shot, query_per_class=5, trans_dropout=0.1, seq_len=8,
             img_size=112, num_gpus=1, temp_set=[2, 3], grad_ckpt=False, delayed_agg=False, delayed_agg_pure=False, logit_temp=1.0); d.update(kw); return argparse.Namespace(**d)
def run_step(cls, a, sup, tgt, sl, tl):
    seed(42); m = cls(a).train(); r = torch.get_rng_state().clone(); seed(123); lo = m(sup, sl, tgt)["logits"]; (trx_loss(lo, tl, "cpu") / 16).backward()
    return lo.detach(), {n: (None if q.grad is None else q.grad.clone()) for n, q in m.named_parameters()}, {n: (b.running_mean.clone(), b.running_var.clone()) for n, b in m.resnet.named_modules() if isinstance(b, nn.BatchNorm2d)}, r
def eq(x, y):
    l = torch.equal(x[0], y[0]); g = all((x[1][n] is None and y[1][n] is None) or (x[1][n] is not None and y[1][n] is not None and torch.equal(x[1][n], y[1][n])) for n in x[1])
    b = all(torch.equal(x[2][n][0], y[2][n][0]) and torch.equal(x[2][n][1], y[2][n][1]) for n in x[2]); return l and g and b, f"logits {l} grads {g} BN {b}"
v1 = []
for shot in ((1, 5) if PART in ("model", "all") else ()):
    g = torch.Generator().manual_seed(1)
    sup = torch.rand(5 * shot * 8, 3, 112, 112, generator=g); tgt = torch.rand(25 * 8, 3, 112, 112, generator=g)
    sl = torch.arange(5).repeat_interleave(shot).float(); tl = torch.arange(5).repeat_interleave(5)
    for name, kw in (("TRX", {}), ("pooled", dict(delayed_agg=True, logit_temp=8.347884)), ("position_mean", dict(delayed_agg=True, logit_temp=8.347884, dagg_pool="position_mean"))):
        for ck in (False, True):
            x = run_step(refM.CNN_TRX, mk(shot, grad_ckpt=ck, **kw), sup, tgt, sl, tl); y = run_step(CNN_TRX, mk(shot, grad_ckpt=ck, **kw), sup, tgt, sl, tl)
            ok, s = eq(x, y); ok &= torch.equal(x[3], y[3]); v1.append((ok, f"{shot}-shot {name} ckpt={ck}: {s} RNG {torch.equal(x[3], y[3])}"))
        print(v1[-1][1], flush=True)
    if shot == 1:
        s2 = []
        for ts in ([2], [2, 3]):
            x = run_step(CNN_TRX, mk(1, temp_set=ts, delayed_agg=True, logit_temp=8.347884), sup, tgt, sl, tl)
            y = run_step(CNN_TRX, mk(1, temp_set=ts, delayed_agg=True, logit_temp=8.347884, dagg_pool="position_mean"), sup, tgt, sl, tl)
            ok, s = eq(x, y); s2.append((ok, f"temp_set {ts}: {s}"))
        R["S2 1-shot position_mean == pooled (CPU)"] = (all(o for o, _ in s2), " | ".join(s for _, s in s2)); print(R["S2 1-shot position_mean == pooled (CPU)"], flush=True)
if v1: R["V1a model == 11529e0"] = (all(o for o, _ in v1), " | ".join(s for _, s in v1))
def dargs(shot, **kw):
    d = dict(path=os.path.expanduser("~/trx_data/baseline_1202/video_datasets/data/hmdb51_256q5.zip"), traintestlist=os.path.expanduser("~/trx_data/baseline_1202/video_datasets/splits/hmdb51TrainTestlist"),
             seq_len=8, img_size=224, way=5, shot=shot, query_per_class=5, query_per_class_test=1, split=3, dataset="hmdb", seed=42, debug_loader=False); d.update(kw); return argparse.Namespace(**d)
def tasks(cls, a, n, train):
    ds = cls(a); ds.train = train; out = []
    seed(7)
    for i in range(n): out.append(ds[i])
    del ds; gc.collect()   # at most one 2 GB zip copy alive at a time
    return out
def same_task(x, y): return all(torch.equal(x[k], y[k]) for k in x)
v1b, v3, v4 = [], [], []
for shot in ((1, 5) if PART in ("data", "all") else ()):
    for train in (True, False):
        A = tasks(refV.VideoDataset, dargs(shot), 3, train); B = tasks(VR.VideoDataset, dargs(shot), 3, train)
        v1b.append((all(same_task(a, b) for a, b in zip(A, B)), f"{shot}-shot {'train' if train else 'test'}: 3 tasks all tensors equal {all(same_task(a, b) for a, b in zip(A, B))}"))
        Q = tasks(VR.VideoDataset, dargs(shot, query_aug=True), 3, train); P = tasks(VR.VideoDataset, dargs(shot, query_aug=True, norm_meanstd=True), 3, train)
        sup_eq = all(torch.equal(a["support_set"], q["support_set"]) for a, q in zip(B, Q)); lab_eq = all(torch.equal(a[k], q[k]) for a, q in zip(B, Q) for k in ("support_labels", "target_labels", "real_target_labels", "batch_class_list"))
        q_eq = [torch.equal(a["target_set"], q["target_set"]) for a, q in zip(B, Q)]
        psup = all(torch.equal((a["support_set"] - 0.45) / 0.225, p["support_set"]) for a, p in zip(B, P))
        if train:
            ok = sup_eq and lab_eq and not any(q_eq) and psup
            v3.append((ok, f"{shot}-shot train: support equal {sup_eq}; labels equal {lab_eq}; query changed in {sum(not x for x in q_eq)}/3 tasks (max |d| {max((a['target_set']-q['target_set']).abs().max().item() for a, q in zip(B, Q)):.3f}); +P support == (off-0.45)/0.225 {psup}"))
            if shot == 5:
                for nm, T in (("off", B), ("norm_meanstd on", P)):
                    x = torch.cat([T[0]["support_set"], T[0]["target_set"]]); v4.append(f"{nm}: per-channel mean {[round(v, 4) for v in x.mean((0, 2, 3)).tolist()]} std {[round(v, 4) for v in x.std((0, 2, 3)).tolist()]}")
        else:
            ptgt = all(torch.equal((a["target_set"] - 0.45) / 0.225, p["target_set"]) for a, p in zip(B, P))
            ok = sup_eq and lab_eq and all(q_eq) and psup and ptgt
            v3.append((ok, f"{shot}-shot test: support equal {sup_eq}; labels equal {lab_eq}; query unchanged {all(q_eq)}; +P support/query == (off-0.45)/0.225 {psup and ptgt}"))
        print(v1b[-1][1], "|", v3[-1][1], flush=True)
if v1b:
    R["V1b data path flags off == 11529e0"] = (all(o for o, _ in v1b), " | ".join(s for _, s in v1b))
    R["V3 --query_aug"] = (all(o for o, _ in v3), " | ".join(s for _, s in v3))
    R["V4 --norm_meanstd (first 5-shot train task, support+query)"] = (True, " | ".join(v4))
for k, (ok, s) in R.items(): print(f"{k}: {'PASS' if ok else 'FAIL'}  {s}")
print("ALL PASS" if all(ok for ok, _ in R.values()) else "SOME FAILED (see above)")
