"""1213b (inference only): re-run the iteration-10000 test of a finished run and record, in ONE forward per test task, the pairs-head and
triples-head logits next to the model output. Does not modify run.py / model.py (imports them).
Episode reproduction: run.Learner() is built from the run's original args (log line 3: same seed -> same model-init RNG use, same dataset /
DataLoader); one training DataLoader iterator is created and discarded (in run.py the training loop's iterator draws its worker seed from the
main-process CPU RNG before the test); the run's checkpoint10000.pt (saved at the same point as the iteration-10000 test; fully_trained.pt is
saved after 20 more training iterations) is loaded; then a new iterator is created exactly as Learner.test() does.
Usage: python verify_1202/eval_heads_1213b.py LABEL RUN_STDOUT_LOG CKPT_DIR OUT_NPZ"""
import os, shlex, sys, time
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, ROOT); os.chdir(ROOT)
label, runlog, ckdir, out = sys.argv[1:5]
args = shlex.split(open(runlog).read().splitlines()[2][len("args: "):])
i = args.index("-c"); args[i + 1] = os.path.expanduser(f"~/trx_data/baseline_1202/eval_1213b/{label}_{time.strftime('%m%d_%H%M%S')}")
sys.argv = ["run.py"] + args
import numpy as np, torch, run
from utils import aggregate_accuracy
L = run.Learner()
assert L.args.temp_set == [2, 3], L.args.temp_set
it = iter(L.video_loader); del it                     # = the training loop's iterator creation (worker seed draw)
sd = torch.load(os.path.join(ckdir, "checkpoint10000.pt"), map_location=L.device, weights_only=False)
assert sd["iteration"] == 10000
L.model.load_state_dict(sd["model_state_dict"])
heads = {}
hs = [t.register_forward_hook(lambda m, i_, o, k=k: heads.__setitem__(k, o["logits"].detach().float().cpu())) for k, t in enumerate(L.model.transformers)]
L.model.eval(); acc = {"all": [], "pairs": [], "triples": []}; P, T, A, Y = [], [], [], []
t0 = time.time()
with torch.no_grad():
    L.video_loader.dataset.train = False
    n = 0
    for task_dict in L.video_loader:                   # same as Learner.test()
        if n >= L.args.num_test_tasks: break
        n += 1
        ci, ti, cl, tl, _, _ = L.prepare_task(task_dict)
        lo = L.model(ci, cl, ti)["logits"]
        acc["all"].append(aggregate_accuracy(lo, tl).item())
        acc["pairs"].append(aggregate_accuracy(heads[0].to(lo.device).unsqueeze(0), tl).item())
        acc["triples"].append(aggregate_accuracy(heads[1].to(lo.device).unsqueeze(0), tl).item())
        P.append(heads[0].numpy()); T.append(heads[1].numpy()); A.append(lo[0].float().cpu().numpy()); Y.append(tl.cpu().numpy())
        if n % 1000 == 0: print(f"[{label}] {n} tasks, {time.time()-t0:.0f} s, all={np.mean(acc['all'])*100:.4f}", flush=True)
for h in hs: h.remove()
res = {k: (np.array(v).mean() * 100.0, 196.0 * np.array(v).std() / np.sqrt(len(v))) for k, v in acc.items()}   # same formula as Learner.test()
np.savez_compressed(out, pairs=np.stack(P), triples=np.stack(T), all=np.stack(A), labels=np.stack(Y), **{f"acc_{k}": np.array(v) for k, v in acc.items()})
print(f"RESULT {label} n_tasks={n} " + " ".join(f"{k}={a!r} ci={c!r}" for k, (a, c) in res.items()) + f" eval_s={time.time()-t0:.0f}", flush=True)
os._exit(0)
