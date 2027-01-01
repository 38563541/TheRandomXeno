"""0101d step E (= 0101 step 1 for any dataset key).
0101 step 1: re-run the iteration-10000 test of a finished 1-shot run exactly as 1221 B (Learner from the run's original args, one training iterator
created and discarded, checkpoint10000.pt, test iterator as Learner.test()); per task two forwards on the same inputs: (a) as trained, (b) each video's 8
frame features randomly permuted before the heads (verify_0101/shuffle_lib_0101.py; private generator 1010101 + task). eval, no_grad.
REPRO: (a) must equal the run's reported accuracy. Usage: eval_shuffle_0101.py LABEL RUN_LOG CKPT_DIR OUT_NPZ"""
import ast, os, shlex, sys, time
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, ROOT); os.chdir(ROOT)
label, runlog, ckdir, out = sys.argv[1:5]
lines = open(runlog).read().splitlines()
args = shlex.split(lines[2][len("args: "):]); i = args.index("-c"); args[i + 1] = os.path.expanduser(f"~/trx_data/baseline_1202/eval_0101d/{label}_{time.strftime('%m%d_%H%M%S')}")
rep = [list(ast.literal_eval(l).values())[0] for l in lines if l.startswith("{'") and "'accuracy'" in l][-1]
sys.argv = ["run.py"] + args
import numpy as np, torch, run
from utils import aggregate_accuracy
from verify_0101.shuffle_lib_0101 import FrameShuffle
L = run.Learner(); it = iter(L.video_loader); del it
sd = torch.load(os.path.join(ckdir, "checkpoint10000.pt"), map_location=L.device, weights_only=False); assert sd["iteration"] == 10000
L.model.load_state_dict(sd["model_state_dict"]); L.model.eval(); FS = FrameShuffle(L.model); T = L.args.seq_len
A, B = [], []
with torch.no_grad():
    L.video_loader.dataset.train = False
    for n, td in enumerate(L.video_loader):
        if n >= L.args.num_test_tasks: break
        ci, ti, cl, tl, _, _ = L.prepare_task(td)
        FS.set_task(0, 0, T, None); A.append(aggregate_accuracy(L.model(ci, cl, ti)["logits"], tl).item())
        FS.set_task(ci.shape[0] // T, ti.shape[0] // T, T, n); B.append(aggregate_accuracy(L.model(ci, cl, ti)["logits"], tl).item())
        FS.set_task(0, 0, T, None)
        if n % 2000 == 0: print(f"task {n} a {np.mean(A) * 100:.3f} b {np.mean(B) * 100:.3f}", flush=True)
a, b = np.array(A), np.array(B); np.savez_compressed(out, a=a, b=b)
print(f"RESULT {label} tasks {len(a)} a {a.mean() * 100:.3f} ± {196 * a.std() / np.sqrt(len(a)):.3f} shuffled {b.mean() * 100:.3f} ± {196 * b.std() / np.sqrt(len(b)):.3f} "
      f"a-shuffled {(a.mean() - b.mean()) * 100:+.3f} REPRO={'PASS' if a.mean() * 100 == rep['accuracy'] else 'FAIL'} (reported {rep['accuracy']!r})", flush=True)
os._exit(0)
