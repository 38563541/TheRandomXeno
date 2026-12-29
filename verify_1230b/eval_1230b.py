"""1230b steps 2 / 7: re-run the test of a finished run exactly as 1221 B / 1230 A (Learner from the run's original args, one training iterator created
and discarded, checkpoint10000.pt, test iterator as Learner.test()) with optional changes:
  --crop R      : --support_crop_r R (each support video an independent random contiguous interval, private RNG per task index and slot)
  --ntasks N    : --num_test_tasks N
  --variants    : position_mean model: also (b) shuffled positions (torch.Generator 1230 + task, CPU) and (c) pick-then-average
                  (model.pick_mean_hausdorff, general path) from the head's own inputs (forward pre-hook); (a) = the model's logits.
Reports accuracy ± 95% CI per variant; REPRO check: N = 10000, crop 1.0 -> (a) must equal the run's reported accuracy.
Usage: eval_1230b.py LABEL RUN_STDOUT_LOG CKPT_DIR OUT_NPZ [--crop R] [--ntasks N] [--variants]"""
import ast, os, shlex, sys, time
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, ROOT); os.chdir(ROOT)
label, runlog, ckdir, out = sys.argv[1:5]; opt = sys.argv[5:]
crop = float(opt[opt.index("--crop") + 1]) if "--crop" in opt else 1.0; ntasks = int(opt[opt.index("--ntasks") + 1]) if "--ntasks" in opt else 10000
VAR = "--variants" in opt
lines = open(runlog).read().splitlines()
args = shlex.split(lines[2][len("args: "):]); i = args.index("-c"); args[i + 1] = os.path.expanduser(f"~/trx_data/baseline_1202/eval_1230b/{label}_{time.strftime('%m%d_%H%M%S')}")
j = args.index("--num_test_tasks"); args[j + 1] = str(ntasks)
if crop != 1.0: args += ["--support_crop_r", repr(crop)]
rep = [ast.literal_eval(l)["hmdb"] for l in lines if l.startswith("{'hmdb'")][-1]
sys.argv = ["run.py"] + args
import numpy as np, torch, run, model as M
from utils import aggregate_accuracy
L = run.Learner(); it = iter(L.video_loader); del it
sd = torch.load(os.path.join(ckdir, "checkpoint10000.pt"), map_location=L.device, weights_only=False); assert sd["iteration"] == 10000
L.model.load_state_dict(sd["model_state_dict"]); L.model.eval()
if VAR:
    head = L.model.transformers[0]; tau = getattr(L.args, "logit_temp", 1.0)
    assert isinstance(head, M.DelayedAggTRX) and len(L.model.transformers) == 1 and getattr(L.args, "dagg_pool", "") == "position_mean" and not L.model.cos_temp
    CAP = {}; head.register_forward_pre_hook(lambda mod, inp: CAP.update(s=inp[0], sl=inp[1], q=inp[2]))
    def logits_from(q_set, class_s_fn, ul):
        lo = torch.zeros(q_set.shape[0], L.args.way, device=q_set.device, dtype=q_set.dtype)
        for li, c in enumerate(ul):
            d = class_s_fn(li, c); lo[:, c.long()] = -d if tau == 1.0 else -d / tau
        return lo
A = {"a": [], "b": [], "c": []}; Y = []
with torch.no_grad():
    L.video_loader.dataset.train = False
    for n, td in enumerate(L.video_loader):
        if n >= L.args.num_test_tasks: break
        ci, ti, cl, tl, _, _ = L.prepare_task(td); lo = L.model(ci, cl, ti)["logits"]
        A["a"].append(aggregate_accuracy(lo, tl).item())
        if VAR:
            s, sl, q = CAP["s"], CAP["sl"], CAP["q"]; ul = torch.unique(sl)
            q_set = head._make_tuple_set(q); s_pre = head._embed_tuples(s)
            gr = [M.TemporalCrossTransformer._extract_class_indices(sl, c) for c in ul]
            gen = torch.Generator().manual_seed(1230 + n); T = s_pre.shape[1]
            sp = torch.stack([s_pre[k, torch.randperm(T, generator=gen).to(s_pre.device)] for k in range(s_pre.shape[0])], 0)
            cb = head.norm(torch.stack([torch.index_select(sp, 0, g).mean(0) for g in gr], 0))
            lb = logits_from(q_set, lambda li, c: M.pool_hausdorff_bidirectional(q_set, cb[li:li + 1], chunk_s=head.support_chunk), ul)
            lc = logits_from(q_set, lambda li, c: M.pick_mean_hausdorff(q_set, torch.index_select(s_pre, 0, gr[li]), head.norm, force_general=True), ul)
            A["b"].append(aggregate_accuracy(lb.unsqueeze(0), tl).item()); A["c"].append(aggregate_accuracy(lc.unsqueeze(0), tl).item())
        if n % 1000 == 0: print(f"task {n} acc(a) so far {np.mean(A['a']) * 100:.3f}", flush=True)
res = {k: (np.mean(v) * 100, 196 * np.std(v) / np.sqrt(len(v))) for k, v in A.items() if v}
np.savez_compressed(out, **{k: np.array(v) for k, v in A.items() if v})
repro = "" if (crop != 1.0 or ntasks != 10000) else f" REPRO={'PASS' if (np.mean(A['a']) * 100 == rep['accuracy']) else 'FAIL'} (reported {rep['accuracy']!r})"
print(f"RESULT {label} crop {crop} tasks {len(A['a'])} " + " ".join(f"{k} {m:.3f} ± {c:.3f}" for k, (m, c) in res.items()) + repro, flush=True)
os._exit(0)
