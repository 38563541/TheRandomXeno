"""1208b diagnosis (GPU, real data): host RSS of the training process per iteration, replicating run.py's loop
(train_task, optimizer.step every 16, scheduler.step) and its `losses.append(task_loss)` (KEEP=graph) or a detached copy (KEEP=detached).
Usage: leak_probe_gpu_1208.py OUT.json KEEP N -- <run.py args>"""
import json, os, sys, gc
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, ROOT); os.chdir(ROOT)
out, keep, N = sys.argv[1], sys.argv[2], int(sys.argv[3]); sys.argv = ["run.py"] + [a for a in sys.argv[4:] if a != "--"]
import torch, run
def rss(): return int([l for l in open("/proc/self/status") if l.startswith("VmRSS")][0].split()[1]) / 1024
L = run.Learner(); a = L.args; losses, accs, r = [], [], []
it = 0
for task_dict in L.video_loader:
    if it >= N: break
    it += 1
    tl, ta = L.train_task(task_dict)
    losses.append(tl if keep == "graph" else tl.detach()); accs.append(ta)
    if (it + 1) % a.tasks_per_batch == 0: L.optimizer.step(); L.optimizer.zero_grad()
    L.scheduler.step(); r.append(rss())
inc = (r[-1] - r[9]) / (N - 10)
res = dict(args=" ".join(sys.argv[1:]), keep=keep, iters=N, rss_iter10_MB=r[9], rss_last_MB=r[-1], MB_per_iter=inc, rss=r,
           grad_fn_of_kept=str(losses[-1].grad_fn))
json.dump(res, open(out, "w")); print("RESULT", json.dumps({k: v for k, v in res.items() if k != "rss"}), flush=True); os._exit(0)
