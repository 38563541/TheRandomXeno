"""1231 steps 1 / 3: re-run the iteration-10000 test of a finished run exactly as 1221 B (Learner from the run's original args, one training iterator created
and discarded, checkpoint10000.pt, test iterator as Learner.test()); per task two forwards on the same inputs: (a) as trained (flag off) and (b) with the
inference flag FLAG switched on in the shared args namespace (heads read self.args), e.g. dagg_support_mean (merged) or trx_uniform_attn (uniform attention).
eval mode, no_grad (no RNG use in the forward). REPRO: (a) must equal the run's reported accuracy. Usage: eval_toggle_1231.py LABEL RUN_LOG CKPT_DIR OUT_NPZ FLAG"""
import ast, os, shlex, sys, time
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, ROOT); os.chdir(ROOT)
label, runlog, ckdir, out, flag = sys.argv[1:6]
lines = open(runlog).read().splitlines()
args = shlex.split(lines[2][len("args: "):]); i = args.index("-c"); args[i + 1] = os.path.expanduser(f"~/trx_data/baseline_1202/eval_1231/{label}_{time.strftime('%m%d_%H%M%S')}")
rep = [ast.literal_eval(l)["hmdb"] for l in lines if l.startswith("{'hmdb'")][-1]
sys.argv = ["run.py"] + args
import numpy as np, torch, run
from utils import aggregate_accuracy
L = run.Learner(); it = iter(L.video_loader); del it
sd = torch.load(os.path.join(ckdir, "checkpoint10000.pt"), map_location=L.device, weights_only=False); assert sd["iteration"] == 10000
L.model.load_state_dict(sd["model_state_dict"]); L.model.eval()
assert all(t.args is L.model.args for t in L.model.transformers)
A, B = [], []
with torch.no_grad():
    L.video_loader.dataset.train = False
    for n, td in enumerate(L.video_loader):
        if n >= L.args.num_test_tasks: break
        ci, ti, cl, tl, _, _ = L.prepare_task(td)
        setattr(L.model.args, flag, False); A.append(aggregate_accuracy(L.model(ci, cl, ti)["logits"], tl).item())
        setattr(L.model.args, flag, True); B.append(aggregate_accuracy(L.model(ci, cl, ti)["logits"], tl).item())
        setattr(L.model.args, flag, False)
        if n % 2000 == 0: print(f"task {n} a {np.mean(A) * 100:.3f} b {np.mean(B) * 100:.3f}", flush=True)
a, b = np.array(A), np.array(B); np.savez_compressed(out, a=a, b=b)
print(f"RESULT {label} flag {flag} tasks {len(a)} a {a.mean() * 100:.3f} ± {196 * a.std() / np.sqrt(len(a)):.3f} b {b.mean() * 100:.3f} ± {196 * b.std() / np.sqrt(len(b)):.3f} "
      f"b-a {(b.mean() - a.mean()) * 100:+.3f} REPRO={'PASS' if a.mean() * 100 == rep['accuracy'] else 'FAIL'} (reported {rep['accuracy']!r})", flush=True)
os._exit(0)
