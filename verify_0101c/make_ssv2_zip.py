"""0101c steps 3-4: decode check + TRX zip for SSv2-Small. Same ffmpeg command as the HMDB zip (trx/make_hmdb_trx_zip.py keep_aspect size 256 fps 10:
scale then fps, -q:v 5); < 8 frames at fps 10 -> native fps (as patch_short_videos.py). JPEGs come through a pipe (no temp files); --selftest checks
they are byte-identical to ffmpeg's image2 files. Layout ssv2small/<class>/<video id>/%08d.jpg, ZIP_STORED, directory entries.
Usage: make_ssv2_zip.py {selftest|estimate|build}"""
import collections, concurrent.futures as cf, glob, json, os, re, random, shutil, subprocess, sys, tempfile, time, zipfile
R=os.path.expanduser("~/trx_data/ssv2"); V=f"{R}/small_videos"; OUT=f"{R}/trx/ssv2small_256q5_fps10.zip"; SPL=os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),"splits/ssv2_CMN")
VF="scale='if(gt(iw,ih),-2,256)':'if(gt(iw,ih),256,-2)'"
def cmd(v,fps,out): return ["ffmpeg","-hide_banner","-loglevel","error","-threads","1","-i",v,"-vf",VF+(",fps=10" if fps else ""),"-q:v","5"]+out
def split_jpgs(b):
    o=[]; i=0
    while i<len(b):
        assert b[i:i+2]==b"\xff\xd8"; j=b.find(b"\xff\xd9\xff\xd8",i); j=len(b) if j<0 else j+2; o.append(b[i:j]); i=j
    return o
def grab(v,fps):
    r=subprocess.run(cmd(v,fps,["-c:v","mjpeg","-f","image2pipe","-"]),capture_output=True); return split_jpgs(r.stdout), r.returncode, r.stderr.decode()[:300]
def work(i):
    v=f"{V}/{i}.webm"
    f,rc,e=grab(v,True); nat=False; n10=len(f)
    if len(f)<8: f,rc,e2=grab(v,False); e+=e2; nat=True
    return i,f,rc,e,nat,n10
def free(): return shutil.disk_usage(R).free/1e9
def ram(): return int(next(l for l in open("/proc/meminfo") if l.startswith("MemAvailable")).split()[1])/1024
def wait_ram():
    if ram()<4096:
        print(time.strftime("%F %T"),"PAUSE RAM",int(ram()),flush=True)
        while ram()<6144: time.sleep(10)
        print(time.strftime("%F %T"),"RESUME",flush=True)
items=[]
for s in ("train","val","test"):
    for l in open(f"{SPL}/{s}list03.txt"):
        c,i=l.strip().rsplit("/",1); items.append((i,re.sub(r"[^0-9A-Za-z]+","_",c).strip("_"),s))
assert len({c for _,c,_ in items})==100
mode=sys.argv[1]; random.seed(0)
if mode=="selftest":
    for i,_,_ in random.sample(items,12):
        with tempfile.TemporaryDirectory() as t:
            subprocess.run(cmd(f"{V}/{i}.webm",True,[f"{t}/%08d.jpg"]),check=True); a=[open(p,"rb").read() for p in sorted(glob.glob(t+"/*.jpg"))]
        b,_,_=grab(f"{V}/{i}.webm",True); assert a==b,(i,len(a),len(b))
    print("SELFTEST PASS: pipe JPEGs byte-identical to files (12 videos)")
elif mode=="estimate":
    L=random.sample(items,100)
    with cf.ThreadPoolExecutor(4) as ex: r=list(ex.map(work,[x[0] for x in L]))
    b=sum(len(j) for x in r for j in x[1]); n=[len(x[1]) for x in r]
    print(f"ESTIMATE 100 videos: {b/1e6:.1f} MB, frames mean {sum(n)/100:.1f} min {min(n)}; full 10,000 ~ {b/1e9*100:.2f} GB; free {free():.1f} GB -> after {free()-b/1e9*100:.1f} GB"); assert free()-b/1e9*100>12
else:
    assert not os.path.exists(OUT); os.makedirs(os.path.dirname(OUT),exist_ok=True); items.sort(key=lambda x:(x[1],x[0])); T=(2027,1,1,0,0,0); bad=[]; rep=[]; nf=collections.Counter()
    with zipfile.ZipFile(OUT,"w",zipfile.ZIP_STORED,allowZip64=True) as z, cf.ThreadPoolExecutor(4) as ex:
        z.writestr(zipfile.ZipInfo("ssv2small/",T),b""); [z.writestr(zipfile.ZipInfo(f"ssv2small/{c}/",T),b"") for c in sorted({x[1] for x in items})]
        for k in range(0,len(items),40):
            wait_ram()
            if free()<12: sys.exit("STOP free disk < 12 GB")
            for (i,c,s),(_,f,rc,e,nat,n10) in zip(items[k:k+40],ex.map(work,[x[0] for x in items[k:k+40]])):
                if rc or e or len(f)<8: bad.append(dict(id=i,split=s,rc=rc,err=e,frames=len(f)))
                if nat: rep.append(dict(id=i,split=s,fps10=n10,native=len(f)))
                nf[len(f)]+=1; z.writestr(zipfile.ZipInfo(f"ssv2small/{c}/{i}/",T),b"")
                for q,j in enumerate(f,1): z.writestr(zipfile.ZipInfo(f"ssv2small/{c}/{i}/{q:08d}.jpg",T),j)
            if k%1000==0: print(time.strftime("%F %T"),k,f"{os.path.getsize(OUT)/1e9:.2f} GB free {free():.0f} RAM {ram():.0f}",flush=True)
    tot=sum(a*b for a,b in nf.items()); json.dump(dict(bad=bad,native=rep,frames_hist=dict(nf)),open(f"{R}/logs/zip_report.json","w"),indent=0)
    print(f"BUILD DONE videos {sum(nf.values())} frames {tot} mean {tot/sum(nf.values()):.1f} min {min(nf)} max {max(nf)}; native-fps {len(rep)}; problems {len(bad)}; zip {os.path.getsize(OUT)/1e9:.2f} GB; free {free():.1f} GB",flush=True)
