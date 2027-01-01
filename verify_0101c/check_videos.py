"""0101c step 3: decord check of every extracted video (the HyRSM reader): open, frame count >= 8, decode 8 evenly spaced frames + the last one."""
import concurrent.futures as cf, json, os, sys, collections, time
import numpy as np
R=os.path.expanduser("~/trx_data/ssv2"); ids=[l.strip() for l in open(f"{R}/small_ids.txt")]
def chk(i):
    import decord
    p=f"{R}/small_videos/{i}.webm"
    try:
        v=decord.VideoReader(p,num_threads=1); n=len(v)
        b=v.get_batch(sorted(set(np.linspace(0,n-1,8).astype(int).tolist()))).asnumpy(); return i,n,float(v.get_avg_fps()),b.shape[1],b.shape[2],os.path.getsize(p),""
    except Exception as e: return i,0,0,0,0,(os.path.getsize(p) if os.path.exists(p) else -1),repr(e)[:150]
with cf.ProcessPoolExecutor(3) as ex: r=list(ex.map(chk,ids,chunksize=50))
bad=[x for x in r if x[1]<8 or x[6]]; n=[x[1] for x in r]
json.dump(r,open(f"{R}/logs/video_check.json","w"))
print(f"CHECK videos {len(r)}; files {len(os.listdir(R+'/small_videos'))}; total {sum(x[5] for x in r)/1e9:.2f} GB; frames mean {np.mean(n):.1f} min {min(n)} max {max(n)}; fps {collections.Counter(round(x[2],2) for x in r).most_common(3)}; height {collections.Counter(x[3] for x in r).most_common(3)}; problems {len(bad)} {bad[:5]}")
