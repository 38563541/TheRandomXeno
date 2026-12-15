"""1216 W2 (CPU, no data, no backbone): run.Learner() built with the recipe flags, with video_reader.VideoDataset and CNN_TRX stubbed out
(tiny Linear model, empty dataset), so the optimizer / scheduler come from this branch's run.py wiring. Replays run.py's loop order
(optimizer.step every 16 tasks, scheduler.step every task) and reports the lr used at tasks 0, 499, 500, 5000, 9999, 10000; compares with the
old repo formula and with the old run's logged lr ('[lr] iter N lr X' = lr after N scheduler steps... checked below)."""
import math, os, re, sys, time
os.environ["CUDA_VISIBLE_DEVICES"] = ""
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, ROOT); os.chdir(ROOT)
import torch, torch.nn as nn
import run
class DS(torch.utils.data.Dataset):
    def __init__(self, a): self.train = True
    def __len__(self): return 0
    def __getitem__(self, i): raise IndexError
run.video_reader.VideoDataset = DS
run.CNN_TRX = lambda args: nn.Sequential(nn.Linear(4, 4), nn.LayerNorm(4))
base = ["--dataset", "hmdb", "--split", "3", "--scratch", "local", "-i", "10020", "--shot", "1", "--seed", "42", "-c", os.path.expanduser(f"~/trx_data/baseline_1202/eval_1216/W2_{time.strftime('%m%d_%H%M%S')}")]
sys.argv = ["run.py"] + base + ["--lr", "3e-4", "--momentum", "0.9", "--weight_decay", "5e-4", "--lr_sched", "cosine", "--warmup", "500", "--sched_total", "10000"]
L = run.Learner()
pg = L.optimizer.param_groups
print(f"optimizer {type(L.optimizer).__name__}, {len(pg)} param group(s): lr0 {pg[0]['initial_lr']}, momentum {pg[0]['momentum']}, weight_decay {pg[0]['weight_decay']}, dampening {pg[0]['dampening']}, nesterov {pg[0]['nesterov']}; scheduler {type(L.scheduler).__name__}")
def old_f(t, w=500, T=10000):   # old repo run.py:241-251
    if w > 0 and t < w: return t / w
    if t >= T: return 0.0
    return 0.5 * (1.0 + math.cos(math.pi * (t - w) / max(1, T - w)))
lr_at = {}
for t in range(10020):           # t = iteration index (0-based) = number of scheduler.step() calls so far
    lr_at[t] = pg[0]["lr"]
    L.scheduler.step()
ok = True
for t in (0, 1, 499, 500, 5000, 9999, 10000, 10019):
    exp = 3e-4 * old_f(t); ok &= math.isclose(lr_at[t], exp, rel_tol=1e-12, abs_tol=1e-18)
    print(f"task {t:>5}: lr {lr_at[t]:.6e}  formula 3e-4 x f({t}) = {exp:.6e}")
print("formula: f(t) = t/500 for t < 500; 0.5(1+cos(pi (t-500)/9500)) for 500 <= t < 10000; 0 for t >= 10000")
log = open(os.path.expanduser("~/trx_data/_archive_pre1202/trx_data_checkpoints/1128_recipe/cos_lr3e-4_s42/hmdb_split3_20261130_011208/log.txt")).read()
for it, v in re.findall(r"\[lr\] iter (\d+) lr ([\d.e+-]+)", log):
    it = int(it); m = math.isclose(float(v), lr_at[it - 1], rel_tol=1e-5); ok &= m
    print(f"old run log '[lr] iter {it} lr {v}' vs this branch lr at task {it - 1} = {lr_at[it - 1]:.6e}: match {m}")
ok &= pg[0]["momentum"] == 0.9 and pg[0]["weight_decay"] == 5e-4 and len(pg) == 1
base[-1] += "_off"; sys.argv = ["run.py"] + base; L0 = run.Learner()
p0 = L0.optimizer.param_groups[0]
print(f"flags off: momentum {p0['momentum']} weight_decay {p0['weight_decay']} scheduler {type(L0.scheduler).__name__} lr {p0['lr']}")
ok &= p0["momentum"] == 0 and p0["weight_decay"] == 0 and type(L0.scheduler).__name__ == "MultiStepLR"
print("W2 PASS" if ok else "W2 FAIL")
os._exit(0)
