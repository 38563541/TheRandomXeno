"""1215 V2: episode video IDs with the REAL VideoDataset.__getitem__ (incl. --query_aug / --norm_meanstd when given), CPU only, CUDA hidden.
Video IDs are recorded by wrapping Split.get_rand_vid (called once per support/query video, in sampling order); the returned (shuffled)
labels are kept too. Train: Learner()'s first DataLoader iterator, first 1000 tasks, real images (train transforms use python random).
Test: next iterator (dataset.train False), 10000 tasks; read_single_image is stubbed with a constant 342x256 image in TEST mode only
(test frame choice / transforms / episode sampling use no image content and no RNG from images; --query_aug is train-only).
Usage: python verify_1202/v2_episodes_1215.py LABEL OUT_JSON_GZ <run.py args...>"""
import os, sys, time, gzip, json, hashlib, random
os.environ["CUDA_VISIBLE_DEVICES"] = ""
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, ROOT); os.chdir(ROOT)
label, out = sys.argv[1:3]
sys.argv = ["run.py"] + sys.argv[3:] + ["-c", os.path.expanduser(f"~/trx_data/baseline_1202/eval_1215/V2_{label}_{time.strftime('%m%d_%H%M%S')}")]
import numpy as np, torch
from PIL import Image
torch.set_num_threads(1); torch.Tensor.cuda = lambda self, *a, **k: self
import video_reader, run
REC = []
_grv = video_reader.Split.get_rand_vid
def grv(self, label, idx=-1):
    r = _grv(self, label, idx); REC.append((int(label), int(r[1]))); return r
video_reader.Split.get_rand_vid = grv
_rsi = video_reader.VideoDataset.read_single_image
STUB = Image.new("RGB", (342, 256), (128, 128, 128))
def rsi(self, path): return _rsi(self, path) if self.train else STUB.copy()
video_reader.VideoDataset.read_single_image = rsi
_gi = video_reader.VideoDataset.__getitem__
def gi(self, index):
    REC.clear(); d = _gi(self, index)
    d["ids"] = torch.tensor([v for p in REC for v in p] + d["support_labels"].long().tolist() + d["target_labels"].long().tolist() + d["real_target_labels"].long().tolist())
    return d
video_reader.VideoDataset.__getitem__ = gi
L = run.Learner()
h = lambda b: hashlib.sha256(b).hexdigest()[:16]
res = {"label": label, "args": sys.argv[1:], "post_init_torch_rng": h(torch.get_rng_state().numpy().tobytes()), "query_aug": L.args.query_aug, "norm_meanstd": L.args.norm_meanstd}
t0 = time.time(); tr = []
for n, d in enumerate(L.video_loader):
    if n >= 1000: break
    tr.append(d["ids"][0].tolist())
    if n == 0: res["first_train_task_query_sha"] = h(d["target_set"][0].numpy().tobytes()); res["first_train_task_support_sha"] = h(d["support_set"][0].numpy().tobytes())
L.video_loader.dataset.train = False; te = []
for n, d in enumerate(L.video_loader):
    if n >= 10000: break
    te.append(d["ids"][0].tolist())
res["train_first1000"] = tr; res["test10000"] = te; res["sec"] = time.time() - t0
json.dump(res, gzip.open(out, "wt")); print(f"V2 {label} train {len(tr)} test {len(te)} in {res['sec']:.0f} s; first train task support sha {res['first_train_task_support_sha']} query sha {res['first_train_task_query_sha']}", flush=True)
os._exit(0)
