"""1202 stage 4: memory / speed probe. Uses upstream run.Learner (model, loader, optimizer, train_task) with real data,
replicating the optimize-every-16 logic of Learner.run() for N iterations; no evaluation.
Usage: python verify_1202/probe_mem.py --iters 300 --out reports/x.json -- <run.py args>
"""
import argparse, json, os, subprocess, sys, threading, time
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.chdir(ROOT)

pp = argparse.ArgumentParser()
pp.add_argument("--iters", type=int, default=300)
pp.add_argument("--out", required=True)
own, rest = pp.parse_known_args()
rest = [r for r in rest if r != "--"]
sys.argv = ["run.py"] + rest

import torch
import run

smi_peak = [0]
stop = threading.Event()


def poll():
    while not stop.is_set():
        try:
            v = int(subprocess.check_output(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"]).decode().split()[0])
            smi_peak[0] = max(smi_peak[0], v)
        except Exception:
            pass
        time.sleep(1.0)


t_smi = threading.Thread(target=poll, daemon=True)
t_smi.start()
L = run.Learner()
a = L.args
print(f"[probe] shot={a.shot} temp_set={a.temp_set} grad_ckpt={a.grad_ckpt} qpc={a.query_per_class} tpb={a.tasks_per_batch} "
      f"num_gpus={a.num_gpus} workers={a.num_workers} path={a.path}", flush=True)
torch.cuda.reset_peak_memory_stats()
times, it = [], 0
t_prev = time.perf_counter()
for task_dict in L.video_loader:
    if it >= own.iters:
        break
    it += 1
    loss, acc = L.train_task(task_dict)
    if ((it + 1) % a.tasks_per_batch == 0) or (it == (a.training_iterations - 1)):
        L.optimizer.step()
        L.optimizer.zero_grad()
    L.scheduler.step()
    torch.cuda.synchronize()
    t = time.perf_counter(); times.append((t - t_prev) * 1000); t_prev = t
    if it % 50 == 0:
        print(f"[probe] it {it} ms/iter(median so far, excl. first 10)={np.median(times[10:]):.0f} "
              f"alloc_peak={torch.cuda.max_memory_allocated()/2**30:.2f} GiB smi_peak={smi_peak[0]} MiB", flush=True)
stop.set(); t_smi.join(timeout=3)
res = dict(shot=a.shot, temp_set=a.temp_set, grad_ckpt=a.grad_ckpt, iters=it,
           max_memory_allocated_GiB=torch.cuda.max_memory_allocated() / 2**30,
           max_memory_reserved_GiB=torch.cuda.max_memory_reserved() / 2**30,
           nvidia_smi_peak_MiB=smi_peak[0], nvidia_smi_peak_GiB=smi_peak[0] / 1024,
           ms_per_iter_median_excl_first10=float(np.median(times[10:])),
           ms_per_iter_mean_excl_first10=float(np.mean(times[10:])), args=" ".join(rest))
json.dump(res, open(own.out, "w"), indent=1)
print("[probe] RESULT", json.dumps(res), flush=True)
os._exit(0)  # don't wait on dataloader workers
