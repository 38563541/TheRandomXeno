"""1217 U2: run the REAL Learner().run() (args after OUT) and record, per training task, the video IDs (Split.get_rand_vid wrapped in the workers)
and at the end: sha256 of every parameter and buffer (state_dict), and the main-process RNG states (torch CPU, CUDA, python, numpy). Compare runs with
verify_1202/u2_compare_1217.py. Usage: python verify_1202/u2_1217.py OUT.json <run.py args>"""
import hashlib, json, os, random, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, ROOT); os.chdir(ROOT)
out = sys.argv[1]; sys.argv = ["run.py"] + sys.argv[2:]
import numpy as np, torch, run, video_reader as VR
REC = []
_grv = VR.Split.get_rand_vid
def grv(self, label, idx=-1): r = _grv(self, label, idx); REC.append((int(label), int(r[1]))); return r
VR.Split.get_rand_vid = grv
_gi = VR.VideoDataset.__getitem__
def gi(self, i): REC.clear(); d = _gi(self, i); d["ids"] = torch.tensor([v for p in REC for v in p]); return d
VR.VideoDataset.__getitem__ = gi
IDS = []
_tt = run.Learner.train_task
def tt(self, d): IDS.append(d["ids"][0].tolist()); return _tt(self, d)
run.Learner.train_task = tt
L = run.Learner(); L.run()
h = lambda t: hashlib.sha256(t.detach().cpu().contiguous().numpy().tobytes()).hexdigest()[:20]
res = {"state_dict": {k: h(v) for k, v in L.model.state_dict().items()}, "rng_torch": h(torch.get_rng_state()), "rng_cuda": [h(s) for s in torch.cuda.get_rng_state_all()],
       "rng_python": hashlib.sha256(repr(random.getstate()).encode()).hexdigest()[:20], "rng_numpy": hashlib.sha256(repr(np.random.get_state()).encode()).hexdigest()[:20],
       "train_ids": IDS, "n_tasks": len(IDS)}
json.dump(res, open(out, "w")); print(f"U2 done: {len(IDS)} train tasks, {len(res['state_dict'])} state_dict tensors", flush=True)
os._exit(0)
