"""0101c step 6 (CPU): TRX VideoDataset on the SSv2-Small zip, 20 train / 20 test / 20 val tasks, 1-/5-shot, with our training flags + the two no-flip
flags. The zip is read from disk instead of into RAM (test only: video_reader's open/io are shimmed) so a running training keeps its memory.
Also saves 3 task montages (local only)."""
import argparse, io, os, random, sys
ROOT=os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0,ROOT); os.chdir(ROOT)
import numpy as np, torch, video_reader as V; torch.set_num_threads(1)
from PIL import Image
class _F:
    def __init__(s,p): s.p=p
    def read(s): return s.p
class _IO:
    def __getattr__(s,k): return getattr(io,k)
    def BytesIO(s,x=b""): return __import__("builtins").open(x,"rb") if isinstance(x,str) else io.BytesIO(x)
V.open=lambda p,m="r",*a,**k: _F(p) if str(p).endswith(".zip") else __import__("builtins").open(p,m,*a,**k); V.io=_IO()
R=os.path.expanduser("~/trx_data/ssv2"); M=f"{R}/montage"; os.makedirs(M,exist_ok=True); ok=True; nm=0
for shot in (1,5):
    a=argparse.Namespace(path=f"{R}/trx/ssv2small_256q5_fps10.zip",traintestlist=f"{R}/trx/splits",seq_len=8,img_size=224,way=5,shot=shot,query_per_class=5,query_per_class_test=1,split=3,debug_loader=False,seed=42,
        val_every=1000,query_aug=True,norm_meanstd=True,query_aug_no_flip=True,train_no_flip=True)
    d=V.VideoDataset(a)
    for sp in ("train","test","val"):
        d.train=sp=="train"; d.eval_split="val" if sp=="val" else "test"; db=d.get_train_or_test_db(); nc=len(db.get_unique_classes()); random.seed(0); good=0; cl=set(); q=5 if sp=="train" else 1
        for i in range(20):
            t=d[i]; s=(tuple(t["support_set"].shape),tuple(t["target_set"].shape)); want=((5*shot*8,3,224,224),(5*q*8,3,224,224))
            good+= s==want and sorted(t["support_labels"].tolist())==sorted([float(c) for c in range(5)]*shot) and len(set(t["real_target_labels"].tolist()))==5 and float(t["support_set"].std())>0.1; cl|=set(t["real_target_labels"].tolist())
            if shot==1 and i==0:
                x=torch.cat([t["support_set"],t["target_set"][:5*8]]).reshape(-1,8,3,224,224)*0.225+0.45; g=x.clamp(0,1).permute(0,3,1,4,2).reshape(x.shape[0]*224,8*224,3)
                Image.fromarray((g.numpy()*255).astype(np.uint8)).resize((8*112,x.shape[0]*112)).save(f"{M}/trx_{sp}_task0.jpg"); nm+=1
        ok&=good==20 and nc=={"train":64,"test":24,"val":12}[sp] and len(db)=={"train":6400,"test":2400,"val":1200}[sp]
        print(f"TRX {shot}-shot {sp}: {good}/20 tasks OK, support {s[0]} query {s[1]}, classes in split {nc}, videos {len(db)}, classes seen {len(cl)}",flush=True)
print("montages",nm,M); print("TRX LOADER","PASS" if ok else "FAIL")
