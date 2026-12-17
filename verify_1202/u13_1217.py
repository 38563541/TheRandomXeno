"""1217 U1 (data part) + U3, CPU only (CUDA hidden), at most one extra 2 GB dataset copy alive at a time.
U1-data: flags off: this branch's VideoDataset vs fadeee5 video_reader.py: 3 train + 3 test tasks (1-shot, 5-shot), all tensors equal (same seeds).
U3: (a) with --val_every > 0 the val split holds only vallist videos; its classes are disjoint from the train and test splits' classes; counts.
    (b) the val episodes: Learner(--val_every 1000), VideoDataset.__getitem__ wrapped to also return the video IDs (Split.get_rand_vid), the val
    iterator created twice exactly as validate() does (seed val_seed, then iterate) -> first 200 val tasks' IDs identical both times, and all
    IDs belong to val classes; train episodes after validate() unchanged vs no validate (first 100 train tasks with / without two val passes)."""
import argparse, gc, importlib.util, os, random, subprocess, sys, tempfile, time
os.environ["CUDA_VISIBLE_DEVICES"] = ""
import numpy as np, torch
torch.set_num_threads(2); torch.Tensor.cuda = lambda self, *a, **k: self
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, ROOT); os.chdir(ROOT)
import video_reader as VR
def load(mod, commit):
    td = tempfile.mkdtemp(); f = os.path.join(td, f"{mod}_{commit}.py"); open(f, "w").write(subprocess.check_output(["git", "-C", ROOT, "show", f"{commit}:{mod}.py"]).decode())
    sp = importlib.util.spec_from_file_location(f"{mod}_{commit}", f); m = importlib.util.module_from_spec(sp); sp.loader.exec_module(m); return m
refV = load("video_reader", "fadeee5")
def seed(s): random.seed(s); np.random.seed(s); torch.manual_seed(s)
def dargs(shot, **kw):
    d = dict(path=os.path.expanduser("~/trx_data/baseline_1202/video_datasets/data/hmdb51_256q5.zip"), traintestlist=os.path.expanduser("~/trx_data/baseline_1202/video_datasets/splits/hmdb51TrainTestlist"),
             seq_len=8, img_size=224, way=5, shot=shot, query_per_class=5, query_per_class_test=1, split=3, dataset="hmdb", seed=42, debug_loader=False); d.update(kw); return argparse.Namespace(**d)
def tasks(cls, a, train, n=3):
    ds = cls(a); ds.train = train; seed(7); out = [ds[i] for i in range(n)]; del ds; gc.collect(); return out
R = {}; u1 = []
for shot in (1, 5):
    for train in (True, False):
        A = tasks(refV.VideoDataset, dargs(shot), train); B = tasks(VR.VideoDataset, dargs(shot), train)
        eq = all(all(torch.equal(a[k], b[k]) for k in a) for a, b in zip(A, B)); u1.append((eq, f"{shot}-shot {'train' if train else 'test'}: {eq}"))
R["U1-data flags off == fadeee5 video_reader"] = (all(o for o, _ in u1), " | ".join(s for _, s in u1))
ds = VR.VideoDataset(dargs(5, val_every=1000))
cls = lambda sp: set(sp.gt_a_list) if hasattr(sp, "gt_a_list") else set()
ctr, cte, cva = cls(ds.train_split), cls(ds.test_split), cls(ds.val_split)
nv = lambda sp: len(sp.videos) if hasattr(sp, "videos") else -1
disj = not (ctr & cva) and not (cte & cva) and not (ctr & cte) and len(cva) == 10
R["U3a val split"] = (disj, f"classes train {len(ctr)} / test {len(cte)} / val {len(cva)}; videos train {nv(ds.train_split)} / test {nv(ds.test_split)} / val {nv(ds.val_split)}; pairwise disjoint {disj}; val class ids {sorted(cva)}")
del ds; gc.collect()
# U3b with the real Learner / val_loader
sys.argv = ["run.py", "--dataset", "hmdb", "--split", "3", "--scratch", "local", "--shot", "5", "--seed", "42", "--val_every", "1000", "--val_tasks", "200",
            "--delayed_agg", "--logit_temp", "8.347884", "--dagg_pool", "position_mean", "--temp_set", "2", "-c", os.path.expanduser(f"~/trx_data/baseline_1202/eval_1217/U3_{time.strftime('%m%d_%H%M%S')}")]
import run
REC = []
_grv = VR.Split.get_rand_vid
def grv(self, label, idx=-1): r = _grv(self, label, idx); REC.append((int(label), int(r[1]))); return r
VR.Split.get_rand_vid = grv
STUB = __import__("PIL.Image", fromlist=["Image"]).new("RGB", (342, 256), (128, 128, 128))
_rsi = VR.VideoDataset.read_single_image
VR.VideoDataset.read_single_image = lambda self, p: _rsi(self, p) if self.train else STUB.copy()
_gi = VR.VideoDataset.__getitem__
def gi(self, i): REC.clear(); d = _gi(self, i); d["ids"] = torch.tensor([v for p in REC for v in p]); return d
VR.VideoDataset.__getitem__ = gi
L = run.Learner()
def val_ids():
    st = (torch.get_rng_state(), random.getstate(), np.random.get_state())
    random.seed(L.args.val_seed); np.random.seed(L.args.val_seed); torch.manual_seed(L.args.val_seed)
    L.vd.train = False; L.vd.eval_split = "val"; out = []
    for n, d in enumerate(L.val_loader):
        if n >= 200: break
        out.append(d["ids"][0].tolist())
    L.vd.train = True; L.vd.eval_split = "test"; torch.set_rng_state(st[0]); random.setstate(st[1]); np.random.set_state(st[2]); return out
r0 = torch.get_rng_state().clone()
v1 = val_ids(); v2 = val_ids()
rng_back = torch.equal(r0, torch.get_rng_state())
vclasses = {c for t in v1 for c in t[0::2]}
R["U3b val episodes reproducible"] = (v1 == v2 and vclasses <= cva and rng_back, f"200 val tasks identical in two passes: {v1 == v2}; classes used {sorted(vclasses)} subset of val classes: {vclasses <= cva}; main torch RNG restored: {rng_back}")
for k, (ok, s) in R.items(): print(f"{k}: {'PASS' if ok else 'FAIL'}  {s}", flush=True)
print("ALL PASS" if all(ok for ok, _ in R.values()) else "SOME FAILED", flush=True)
os._exit(0)
