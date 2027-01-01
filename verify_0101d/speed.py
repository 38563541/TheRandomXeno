import os,sys,random,time; sys.path.insert(0,os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import video_reader as V
d=V.DiskZip(os.path.expanduser("~/trx_data/ssv2/trx/ssv2small_256q5_fps10.zip")); n=[x for x in d.namelist() if x.endswith(".jpg")]; random.seed(2); p=random.sample(n,20000); t=time.time(); b=sum(len(d.open(x).read()) for x in p); t=time.time()-t
print(f"warm random read: {len(p)/t:.0f} frames/s, {b/1e6/t:.0f} MB/s")
