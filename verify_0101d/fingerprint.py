"""0101d: first N train / val / test tasks a real run.Learner would draw (CPU). Train iterator first, val as Learner.validate (val_seed, RNG restored), then
the test iterator, as in a run (training itself uses no CPU RNG in the main process). Usage: fingerprint.py LABEL N <run.py args>"""
import hashlib, os, random, sys; os.environ["CUDA_VISIBLE_DEVICES"]=""
ROOT=os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0,ROOT); os.chdir(ROOT)
lab,N=sys.argv[1],int(sys.argv[2]); sys.argv=["run.py"]+sys.argv[3:]
import numpy as np, torch, run; torch.set_num_threads(1)
torch.Tensor.cuda=lambda s,*a,**k:s
L=run.Learner(); H=lambda t:hashlib.sha1(b"".join(t[k].numpy().tobytes() for k in ("support_set","target_set","support_labels","target_labels","real_target_labels"))).hexdigest()
def take(loader):
    o=[]
    for i,t in enumerate(loader):
        o.append(H(t))
        if i+1>=N: break
    return hashlib.sha1("".join(o).encode()).hexdigest()[:12]
L.vd.train=True; tr=take(L.video_loader); va="-"
if getattr(L.args,"val_every",0)>0:
    st=(torch.get_rng_state(),random.getstate(),np.random.get_state()); random.seed(L.args.val_seed); np.random.seed(L.args.val_seed); torch.manual_seed(L.args.val_seed)
    L.vd.train=False; L.vd.eval_split="val"; va=take(L.val_loader); L.vd.eval_split="test"; torch.set_rng_state(st[0]); random.setstate(st[1]); np.random.set_state(st[2])
L.vd.train=False; te=take(L.video_loader)
print(f"FP {lab} n={N} train {tr} val {va} test {te}",flush=True); os._exit(0)
