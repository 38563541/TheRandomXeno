"""0101c step 5 CPU check on a tiny synthetic zip (8 classes x 8 videos x 12 frames, same layout as the HMDB zip). Reference = 5a918f0 files."""
import argparse, importlib.util, io, os, random, subprocess, sys, tempfile, types, zipfile
import numpy as np, torch
from PIL import Image
ROOT=os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0,ROOT); torch.set_num_threads(2)
td=tempfile.mkdtemp(prefix="flip0101c_"); rs=np.random.RandomState(0); zp=f"{td}/hmdb_mini.zip"; lists={"train":[],"test":[],"val":[]}
with zipfile.ZipFile(zp,"w") as z:
    z.writestr(zipfile.ZipInfo("r/"),b"")
    for c in range(16):
        z.writestr(zipfile.ZipInfo(f"r/c{c:02d}/"),b"")
        for v in range(8):
            n=f"v{c:02d}_{v}"; z.writestr(zipfile.ZipInfo(f"r/c{c:02d}/{n}/"),b""); lists["train" if c<8 else "test"].append(f"c{c:02d}/{n}")
            for f in range(12):
                b=io.BytesIO(); Image.fromarray(np.kron(rs.randint(0,256,(16,20,3)),np.ones((16,16,1))).astype(np.uint8)).save(b,"JPEG"); z.writestr(zipfile.ZipInfo(f"r/c{c:02d}/{n}/{f+1:08d}.jpg"),b.getvalue())
for k,l in lists.items(): open(f"{td}/{k}list03.txt","w").write("\n".join(l)+"\n")
def load(name,src):
    sp=importlib.util.spec_from_file_location(name,src); m=importlib.util.module_from_spec(sp); sp.loader.exec_module(m); return m
for f in ("video_reader.py","hyrsm_aug.py"): open(f"{td}/ref_{f}","w").write(subprocess.check_output(["git","-C",ROOT,"show",f"5a918f0:{f}"]).decode())
aug_new=load("aug_new",f"{ROOT}/hyrsm_aug.py"); aug_ref=load("aug_ref",f"{td}/ref_hyrsm_aug.py"); N=load("vr_new",f"{ROOT}/video_reader.py"); O=load("vr_ref",f"{td}/ref_video_reader.py")
def run(mod,aug,train,**kw):
    sys.modules["hyrsm_aug"]=aug
    a=argparse.Namespace(path=zp,seq_len=8,img_size=224,traintestlist=td,way=5,shot=kw.pop("shot",1),query_per_class=2,query_per_class_test=1,split=3,debug_loader=False,seed=42,**kw)
    random.seed(7); np.random.seed(7); torch.manual_seed(7); d=mod.VideoDataset(a); d.train=train
    o=[d[i] for i in range(6)]; return o, random.random()
def eq(x,y): return x[1]==y[1] and all(torch.equal(torch.as_tensor(a[k]),torch.as_tensor(b[k])) for a,b in zip(x[0],y[0]) for k in a if torch.is_tensor(a[k]))
P=dict(query_aug=True,norm_meanstd=True); R={}
R["flags off == 5a918f0 (train/test, 1-/5-shot, with and without query_aug)"]=all(eq(run(O,aug_ref,t,shot=s,**k),run(N,aug_new,t,shot=s,**k)) for t in (True,False) for s in (1,5) for k in ({},P))
base=run(N,aug_new,True,**P); q=run(N,aug_new,True,query_aug_no_flip=True,**P); b2=run(N,aug_new,True,train_no_flip=True,**P); both=run(N,aug_new,True,train_no_flip=True,query_aug_no_flip=True,**P); plain=run(N,aug_new,True,train_no_flip=True,norm_meanstd=True)
def clips(o,k): return torch.cat([t[k].reshape(-1,8,3,224,224) for t in o[0]])
close=lambda a,b: (a-b).abs().amax(dim=(1,2,3,4))<1e-3
A,B=clips(base,"target_set"),clips(q,"target_set"); s_,f_=close(A,B),close(A.flip(-1),B)
R[f"query_aug_no_flip: support identical; each query == flag-off or its mirror (same {int(s_.sum())}, mirrored {int(f_.sum())} of {len(A)})"]=torch.equal(clips(base,"support_set"),clips(q,"support_set")) and bool((s_|f_).all()) and bool(s_.any()) and bool(f_.any())
R["query_aug_no_flip keeps ColorJitter (differs from no query_aug)"]=not bool(close(clips(both,"target_set"),clips(plain,"target_set")).all())
lab=lambda o:[t["real_target_labels"].tolist() for t in o[0]]
R["same episodes and same global RNG end state for every flag"]=all(lab(base)==lab(o) and base[1]==o[1] for o in (q,b2,both))
# no flip at all: every support clip must be an un-mirrored crop of its source
import zipfile as zf
Z=zf.ZipFile(zp); src={}
def mirrored(clip,img):   # clip 3x224x224 (normalised back), img PIL 320x256
    x=(clip*0.225+0.45); im=torch.from_numpy(np.array(img)).permute(2,0,1).float()/255
    U=im.unfold(1,224,1).unfold(2,224,1); g=lambda c:((U[:,:,:,::16,::16]-c[:,::16,::16][:,None,None])**2).mean(dim=(0,3,4)).min().item()
    return g(x), g(x.flip(-1))
d=N.VideoDataset(argparse.Namespace(path=zp,seq_len=8,img_size=224,traintestlist=td,way=5,shot=1,query_per_class=1,query_per_class_test=1,split=3,debug_loader=False,seed=42,train_no_flip=True,norm_meanstd=True))
ok=[]; flipped_off=[]
for flag in (True,False):
    d.args.train_no_flip=flag; d.setup_transforms(); random.seed(3)
    for i in range(24):
        st=random.getstate(); clip,vid=d.get_seq(list(set(d.train_split.gt_a_list))[i%8],i%8); paths=d.train_split.videos[vid]; random.setstate(st)
        n=len(paths); c=(clip-0.45)/0.225; best=min((mirrored(c[0],Image.open(io.BytesIO(Z.read(p)))) for p in paths[:3]),key=min)
        (ok if flag else flipped_off).append(best[0]<best[1]); random.random(); random.random()
R[f"train_no_flip: {sum(ok)}/{len(ok)} clips un-mirrored (flag off: {sum(flipped_off)}/{len(flipped_off)})"]=all(ok) and not all(flipped_off)
for k,v in R.items(): print("PASS" if v else "FAIL",k)
print("ALL PASS" if all(R.values()) else "SOME FAILED")
