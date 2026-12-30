"""1231 step 3 (= 1230b step 1 + pre-softmax score range: max - min over the class's K*T support tuples, per query tuple and class).
1230b step 1: does TRX actually mix across time? Load a finished TRX run (Learner from the run's original args, + --val_every 1000 if the run had no
val, so the vallist is loaded; checkpoint10000.pt), evaluate --val_tasks 2000 VALIDATION tasks exactly as Learner.validate (val_seed 10001 seeded right
before the val iterator; model.eval(); no_grad), and record every class_softmax output of every head (wrapped module, no change to the computation).
Per query tuple and class (columns ordered (support video k, support tuple)): weights renormalised INSIDE each support video -> exp(entropy) = effective
number of mixed tuples (pairs <= 28, triples <= 56); correct class vs wrong classes separately. 5-shot also: mass per support video -> exp(entropy) (<= 5).
Usage: attn_entropy_1230b.py LABEL RUN_STDOUT_LOG CKPT_DIR OUT_JSON"""
import ast, json, os, random, shlex, sys, time
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, ROOT); os.chdir(ROOT)
label, runlog, ckdir, out = sys.argv[1:5]
lines = open(runlog).read().splitlines()
args = shlex.split(lines[2][len("args: "):]); i = args.index("-c"); args[i + 1] = os.path.expanduser(f"~/trx_data/baseline_1202/eval_1231/{label}_{time.strftime('%m%d_%H%M%S')}")
if "--val_every" not in args: args += ["--val_every", "1000", "--val_tasks", "2000"]
sys.argv = ["run.py"] + args
import numpy as np, torch, torch.nn as nn, run
from utils import aggregate_accuracy
L = run.Learner(); it = iter(L.video_loader); del it
sd = torch.load(os.path.join(ckdir, "checkpoint10000.pt"), map_location=L.device, weights_only=False); assert sd["iteration"] == 10000
L.model.load_state_dict(sd["model_state_dict"]); L.model.eval()
REC = {}; RNG_ = {}; SR = {}
class Rec(nn.Module):
    def __init__(self, sm, h): super().__init__(); self.sm, self.h = sm, h
    def forward(self, x):
        y = self.sm(x); REC.setdefault(self.h, []).append(y.detach()); RNG_.setdefault(self.h, []).append((x.max(-1).values - x.min(-1).values).detach().flatten()); return y
heads = L.model.transformers
for h, t in enumerate(heads): t.class_softmax = Rec(t.class_softmax, h)
K = L.args.shot; ACC = []
E = {h: {"correct": [], "wrong": []} for h in range(len(heads))}; V = {h: {"correct": [], "wrong": []} for h in range(len(heads))}
random.seed(L.args.val_seed); np.random.seed(L.args.val_seed); torch.manual_seed(L.args.val_seed); torch.cuda.manual_seed_all(L.args.val_seed)
L.vd.train = False; L.vd.eval_split = "val"
with torch.no_grad():
    for n, td in enumerate(L.val_loader):
        if n >= L.args.val_tasks: break
        REC.clear(); RNG_.clear(); ci, ti, cl, tl, _, _ = L.prepare_task(td); lo = L.model(ci, cl, ti)["logits"]; ACC.append(aggregate_accuracy(lo, tl).item())
        nq = ti.shape[0] // L.args.seq_len; ul = torch.unique(cl)
        for h, t in enumerate(heads):
            SR.setdefault(h, []).append(torch.cat(RNG_[h]).cpu().numpy())
            T = t.tuples_len; w = torch.stack(REC[h], 0).view(len(ul), nq, T, K, T)          # calls: for each class, for each query -> (Tq, K*Ts)
            p = w / w.sum(-1, keepdim=True).clamp_min(1e-30)
            eff = torch.exp(-(p * torch.log(p.clamp_min(1e-30))).sum(-1))                      # (class, q, Tq, K)
            mass = w.sum(-1); mass = mass / mass.sum(-1, keepdim=True)
            effv = torch.exp(-(mass * torch.log(mass.clamp_min(1e-30))).sum(-1))              # (class, q, Tq)
            for c in range(len(ul)):
                for qi in range(nq):
                    key = "correct" if int(tl[qi]) == int(ul[c]) else "wrong"
                    E[h][key].append(eff[c, qi].flatten().cpu().numpy()); V[h][key].append(effv[c, qi].cpu().numpy())
        if n % 500 == 0: print(f"task {n} val acc so far {np.mean(ACC) * 100:.3f}", flush=True)
a = np.array(ACC); R = {"label": label, "shot": K, "val_tasks": len(a), "val_seed": L.args.val_seed, "val_acc": a.mean() * 100, "val_ci95": 196 * a.std() / np.sqrt(len(a)), "heads": {}}
q = lambda x: {"median": float(np.median(x)), "q25": float(np.percentile(x, 25)), "q75": float(np.percentile(x, 75)), "mean": float(np.mean(x)), "n": int(x.size)}
for h, t in enumerate(heads):
    nm = {28: "pairs", 56: "triples"}.get(t.tuples_len, f"T{t.tuples_len}")
    R["heads"][nm] = {"max": t.tuples_len, **{f"within_video_{k}": q(np.concatenate(E[h][k])) for k in ("correct", "wrong")},
                      "within_video_all": q(np.concatenate(E[h]["correct"] + E[h]["wrong"]))}
    R["heads"][nm]["score_range"] = q(np.concatenate(SR[h]))
    if K > 1: R["heads"][nm].update({f"across_videos_{k}": q(np.concatenate(V[h][k])) for k in ("correct", "wrong")})
json.dump(R, open(out, "w"), indent=1)
print(f"RESULT {label} val {R['val_acc']:.3f} ± {R['val_ci95']:.3f} " + " | ".join(f"{nm}: within-video median {d['within_video_all']['median']:.3f} "
      f"(correct {d['within_video_correct']['median']:.3f}, wrong {d['within_video_wrong']['median']:.3f})" for nm, d in R["heads"].items()), flush=True)
os._exit(0)
