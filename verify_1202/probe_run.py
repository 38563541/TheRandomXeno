"""1202 stage 4b: run the REAL run.py main() (TF session, loader, optimizer steps, evaluation) and report torch peak memory
and ms/iter of train_task. nvidia-smi is polled externally (run_probes2.sh). Usage: python verify_1202/probe_run.py OUT.json -- <run.py args>"""
import json, os, sys, time
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, ROOT); os.chdir(ROOT)
out = sys.argv[1]; sys.argv = ["run.py"] + [a for a in sys.argv[2:] if a != "--"]
import torch, run
times, evals = [], []
orig_train, orig_test = run.Learner.train_task, run.Learner.test
def train_task(self, d):
    torch.cuda.synchronize(); t = time.perf_counter(); r = orig_train(self, d); torch.cuda.synchronize()
    times.append((time.perf_counter() - t) * 1000); return r
def test(self, s):
    t = time.perf_counter(); r = orig_test(self, s); evals.append(dict(sec=time.perf_counter() - t, result=r)); return r
run.Learner.train_task, run.Learner.test = train_task, test
t0 = time.perf_counter(); run.main(); wall = time.perf_counter() - t0
st = sorted(times[1:])
res = dict(args=" ".join(sys.argv[1:]), iters=len(times), alloc_conf=os.environ.get("PYTORCH_CUDA_ALLOC_CONF"),
           max_memory_allocated_GiB=torch.cuda.max_memory_allocated() / 2**30, max_memory_reserved_GiB=torch.cuda.max_memory_reserved() / 2**30,
           train_task_ms_median_excl_first=st[len(st) // 2], eval=[dict(sec=e["sec"], acc={k: dict(accuracy=float(v["accuracy"]), confidence=float(v["confidence"])) for k, v in e["result"].items()}) for e in evals],
           wall_sec=wall)
json.dump(res, open(out, "w"), indent=1); print("[probe] RESULT", json.dumps(res), flush=True)
os._exit(0)
