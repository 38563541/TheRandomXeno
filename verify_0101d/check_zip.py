"""0101d step 0.1 (CPU). (A) flag off == 72ed4b9 bitwise on a synthetic zip (in-RAM path, both versions). (B) SSv2 zip: --zip_from_disk == the flag-off
code path, 50 train/val/test tasks, same seed, through a DataLoader with 3 workers. For (B) the flag-off path's zipfile.ZipFile reads the same file via
the io/open shim of 0101c (not loaded into RAM, so the running training keeps its memory). (C) read speed."""
import argparse, hashlib, importlib.util, io, os, random, subprocess, sys, tempfile, time, zipfile, builtins
import numpy as np, torch; from PIL import Image
ROOT=os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0,ROOT); os.chdir(ROOT); torch.set_num_threads(1)
def load(n,src):
    sp=importlib.util.spec_from_file_location(n,src); m=importlib.util.module_from_spec(sp); sys.modules[n]=m; sp.loader.exec_module(m); return m
td=tempfile.mkdtemp(prefix="zip0101d_"); open(f"{td}/ref.py","w").write(subprocess.check_output(["git","show","72ed4b9:video_reader.py"]).decode())
N=load("vr_new",f"{ROOT}/video_reader.py"); O=load("vr_ref",f"{td}/ref.py"); S=load("vr_shim",f"{ROOT}/video_reader.py")
class _F:
    def __init__(s,p): s.p=p
    def read(s): return s.p
class _IO:
    def __getattr__(s,k): return getattr(io,k)
    def BytesIO(s,x=b""): return builtins.open(x,"rb") if isinstance(x,str) else io.BytesIO(x)
S.open=lambda p,m="r",*a,**k: _F(p) if str(p).endswith(".zip") else builtins.open(p,m,*a,**k); S.io=_IO()
def _reopen(wid):   # reference only: a plain ZipFile handle must not be shared between workers (it fails with BadZipFile)
    d=torch.utils.data.get_worker_info().dataset; d.zfile=zipfile.ZipFile(d.data_dir)
def tasks(mod,sp,n,workers,**kw):
    a=argparse.Namespace(**{**dict(seq_len=8,img_size=224,way=5,query_per_class=5,query_per_class_test=1,split=3,debug_loader=False,seed=42,val_every=1000,query_aug=True,norm_meanstd=True,query_aug_no_flip=True,train_no_flip=True),**kw})
    d=mod.VideoDataset(a); d.train=sp=="train"; d.eval_split="val" if sp=="val" else "test"; random.seed(5); np.random.seed(5); torch.manual_seed(5); o=[]
    for i,t in enumerate(torch.utils.data.DataLoader(d,batch_size=1,num_workers=workers,worker_init_fn=_reopen if mod is S else None)):
        if i>=n: break
        o.append([hashlib.sha1(t[k].numpy().tobytes()).hexdigest() for k in ("support_set","target_set","support_labels","target_labels","real_target_labels")])
    return o
R={}; rs=np.random.RandomState(0); zp=f"{td}/mini.zip"; L={"train":[],"test":[],"val":[]}
with zipfile.ZipFile(zp,"w") as z:
    for c in range(18):
        for v in range(8):
            L["train" if c<6 else "test" if c<12 else "val"].append(f"c{c}/v{c}_{v}"); z.writestr(zipfile.ZipInfo(f"r/c{c}/v{c}_{v}/"),b"")
            for f in range(10):
                b=io.BytesIO(); Image.fromarray(rs.randint(0,256,(256,300,3),np.uint8)).save(b,"JPEG"); z.writestr(zipfile.ZipInfo(f"r/c{c}/v{c}_{v}/{f+1:08d}.jpg"),b.getvalue())
for k,l in L.items(): open(f"{td}/{k}list03.txt","w").write("\n".join(l)+"\n")
m=dict(path=zp,traintestlist=td)
for shot in (1,):
    R["A flag off == 72ed4b9 (synthetic, train/test/val)"]=all(tasks(O,s,4,0,shot=shot,**m)==tasks(N,s,4,0,shot=shot,**m) for s in L)
    R["A flag on == flag off in RAM (synthetic)"]=all(tasks(N,s,4,0,shot=shot,**m)==tasks(N,s,4,0,shot=shot,zip_from_disk=True,**m) for s in L)
Z=os.path.expanduser("~/trx_data/ssv2/trx/ssv2small_256q5_fps10.zip"); m=dict(path=Z,traintestlist=os.path.expanduser("~/trx_data/ssv2/trx/splits"))
for s in L: a,b=tasks(S,s,50,3,shot=1,**m),tasks(N,s,50,3,shot=1,zip_from_disk=True,**m); R[f"B SSv2 {s}: {sum(x==y for x,y in zip(a,b))}/50 tasks bitwise identical"]=a==b and len(a)==50
d=N.DiskZip(Z); names=[n for n in d.namelist() if n.endswith(".jpg")]; random.seed(1); pick=random.sample(names,4000); t=time.time(); nb=sum(len(d.open(n).read()) for n in pick); dt=time.time()-t
print(f"C random read: {len(pick)} frames {nb/1e6:.1f} MB in {dt:.2f} s = {len(pick)/dt:.0f} frames/s, {nb/1e6/dt:.0f} MB/s (page cache not dropped)")
for k,v in R.items(): print("PASS" if v else "FAIL",k)
print("ALL PASS" if all(R.values()) else "SOME FAILED")
