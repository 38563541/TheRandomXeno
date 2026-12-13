"""1214 A0: rebuild a finished run's episode streams WITHOUT a model forward (CPU only, CUDA hidden) and save the video IDs.
Learner() from the run's original args (log line 3) -> same seed, same model-init RNG use; post-init CPU RNG states (torch / python / numpy) hashed.
Train: the first DataLoader iterator (as run.py's training loop), first 1000 tasks, images loaded for real (train transforms consume python RNG).
Test: then a new iterator as Learner.test() (dataset.train = False), 10000 tasks; test frames/transforms use no RNG, so images are not decoded.
Episode = classes (batch_classes order) + support (class, video index) in final (shuffled) order + query (class, video index) in final order.
VideoDataset.__getitem__ is replaced by a copy that makes the SAME random calls in the same order and also returns the IDs.
Usage: python verify_1202/a0_episodes_1214.py LABEL RUN_STDOUT_LOG OUT_JSON_GZ"""
import os, sys, shlex, time, gzip, json, hashlib, random
os.environ["CUDA_VISIBLE_DEVICES"] = ""
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, ROOT); os.chdir(ROOT)
label, runlog, out = sys.argv[1:4]
args = shlex.split(open(runlog).read().splitlines()[2][len("args: "):])
i = args.index("-c"); args[i + 1] = os.path.expanduser(f"~/trx_data/baseline_1202/eval_1214/A0_{label}_{time.strftime('%m%d_%H%M%S')}")
sys.argv = ["run.py"] + args
import numpy as np, torch
torch.set_num_threads(1)
torch.Tensor.cuda = lambda self, *a, **k: self            # upstream TRX head calls .cuda() in __init__; no RNG involved
import video_reader, run
def getitem(self, index):   # mirrors video_reader.VideoDataset.__getitem__ random-call for random-call
    c = self.get_train_or_test_db(); classes = c.get_unique_classes(); batch_classes = random.sample(classes, self.way)
    n_queries = self.args.query_per_class if self.train else self.args.query_per_class_test
    S, T = [], []
    for bl, bc in enumerate(batch_classes):
        n_total = c.get_num_videos_for_class(bc); idxs = random.sample([i for i in range(n_total)], self.args.shot + n_queries)
        for idx in idxs[0:self.args.shot]:
            vid_id = self.get_seq(bc, idx)[1] if self.train else c.get_rand_vid(bc, idx)[1]; S.append((int(bc), int(vid_id), bl))
        for idx in idxs[self.args.shot:]:
            vid_id = self.get_seq(bc, idx)[1] if self.train else c.get_rand_vid(bc, idx)[1]; T.append((int(bc), int(vid_id), bl))
    random.shuffle(S); random.shuffle(T)
    return {"ep": torch.tensor([[int(x) for x in batch_classes] + [-1] * 0][0] + [v for s in S for v in s[:2]] + [v for t in T for v in t[:2]])}
video_reader.VideoDataset.__getitem__ = getitem
L = run.Learner()
h = lambda b: hashlib.sha256(b).hexdigest()[:16]
rng = {"torch": h(torch.get_rng_state().numpy().tobytes()), "python": h(repr(random.getstate()).encode()), "numpy": h(repr(np.random.get_state()).encode())}
nparams = sum(p.numel() for p in L.model.parameters())
res = {"label": label, "args": args, "post_init_rng_sha": rng, "n_params": nparams}
t0 = time.time(); tr = []
for n, d in enumerate(L.video_loader):                       # = training loop's iterator
    if n >= 1000: break
    tr.append(d["ep"][0].tolist())
res["train_first1000"] = tr; res["torch_rng_after_train_iter"] = h(torch.get_rng_state().numpy().tobytes())
L.video_loader.dataset.train = False; te = []
for n, d in enumerate(L.video_loader):                       # = Learner.test()
    if n >= 10000: break
    te.append(d["ep"][0].tolist())
res["test10000"] = te; res["sec"] = time.time() - t0
json.dump(res, gzip.open(out, "wt")); print(f"A0 {label} params {nparams:,} post-init RNG {rng} train {len(tr)} test {len(te)} in {res['sec']:.0f} s", flush=True)
os._exit(0)
