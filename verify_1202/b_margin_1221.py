"""1221 B: re-run the iteration-10000 test of a finished run (as 1213b eval_heads: Learner from the run's original args, one training iterator created and
discarded, checkpoint10000.pt loaded, test iterator as Learner.test()) and save every query's class logits; E1 check: accuracy == the run's reported value.
Usage: python verify_1202/b_margin_1221.py LABEL RUN_STDOUT_LOG CKPT_DIR OUT_NPZ"""
import ast, os, shlex, sys, time
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, ROOT); os.chdir(ROOT)
label, runlog, ckdir, out = sys.argv[1:5]
lines = open(runlog).read().splitlines()
args = shlex.split(lines[2][len("args: "):]); i = args.index("-c"); args[i + 1] = os.path.expanduser(f"~/trx_data/baseline_1202/eval_1221/{label}_{time.strftime('%m%d_%H%M%S')}")
rep = [ast.literal_eval(l)["hmdb"] for l in lines if l.startswith("{'hmdb'")][-1]
sys.argv = ["run.py"] + args
import numpy as np, torch, run
from utils import aggregate_accuracy
L = run.Learner(); it = iter(L.video_loader); del it
sd = torch.load(os.path.join(ckdir, "checkpoint10000.pt"), map_location=L.device, weights_only=False); assert sd["iteration"] == 10000
L.model.load_state_dict(sd["model_state_dict"]); L.model.eval()
LO, Y, A = [], [], []
with torch.no_grad():
    L.video_loader.dataset.train = False
    for n, td in enumerate(L.video_loader):
        if n >= L.args.num_test_tasks: break
        ci, ti, cl, tl, _, _ = L.prepare_task(td); lo = L.model(ci, cl, ti)["logits"]
        A.append(aggregate_accuracy(lo, tl).item()); LO.append(lo[0].float().cpu().numpy()); Y.append(tl.cpu().numpy())
a = np.array(A); acc, ci95 = a.mean() * 100.0, 196.0 * a.std() / np.sqrt(len(a))
np.savez_compressed(out, logits=np.stack(LO), labels=np.stack(Y), acc=a)
print(f"RESULT {label} acc={acc!r} ci={ci95!r} reported={rep['accuracy']!r}/{rep['confidence']!r} E1={'PASS' if (acc == rep['accuracy'] and ci95 == rep['confidence']) else 'FAIL'}", flush=True)
os._exit(0)
