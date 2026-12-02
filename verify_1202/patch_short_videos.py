"""1202 stage 3b: re-extract at NATIVE fps only the split videos that have < 8 frames in the fps10 zip, and rebuild the zip
(same layout/naming: hmdb51/class/video/%08d.jpg, ZIP_STORED, dir entries). ffmpeg command = old make_hmdb_trx_zip.py
(keep_aspect scale, short side 256, -q:v 5) without the fps filter. All other videos' JPEG bytes are copied unchanged.
Usage: python verify_1202/patch_short_videos.py SRC_ZIP DST_ZIP RAW_VIDEO_ROOT WORKDIR"""
import sys, os, zipfile, collections, re, glob, subprocess, hashlib, json
src, dst, raw, work = sys.argv[1:5]
SPL = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "splits/hmdb_ARN")
zi = zipfile.ZipFile(src)
jpgs = [i for i in zi.infolist() if i.filename.endswith(".jpg")]
frames = collections.defaultdict(list)
for i in jpgs:
    frames[i.filename.rsplit("/", 1)[0]].append(i)          # key: hmdb51/class/video
split = {}
for nm in ("train", "test", "val"):
    for l in open(f"{SPL}/{nm}list03.txt"):
        split[os.path.splitext(os.path.split(l.replace(" ", "_").lower().strip())[1])[0]] = nm
short = sorted(k for k, v in frames.items() if len(v) < 8 and k.split("/")[-1].lower() in split)
norm = lambda s: re.sub(r"[^0-9a-z]", "_", s.lower())
idx = {(f.split("/")[-2], norm(os.path.basename(f)[:-4])): f for f in glob.glob(f"{raw}/*/*.avi")}
new = {}
report = []
for k in short:
    _, cls, vid = k.split("/")
    avi = idx[(cls, norm(vid))]
    od = os.path.join(work, cls, vid); os.makedirs(od, exist_ok=True)
    for f in glob.glob(f"{od}/*.jpg"): os.remove(f)
    subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-i", avi,
                    "-vf", "scale='if(gt(iw,ih),-2,256)':'if(gt(iw,ih),256,-2)'", "-q:v", "5", f"{od}/%08d.jpg"], check=True)
    fs = sorted(glob.glob(f"{od}/*.jpg"))
    new[k] = fs
    report.append(dict(video=k, split=split[vid.lower()], fps10_frames=len(frames[k]), native_frames=len(fs), avi=avi))
dirs = sorted({k.split("/")[0] + "/"} | {"/".join(k.split("/")[:2]) + "/" for k in frames} | {k + "/" for k in frames})
with zipfile.ZipFile(dst, "w", compression=zipfile.ZIP_STORED, allowZip64=True) as zo:
    for d in dirs:
        zo.writestr(zipfile.ZipInfo(d, date_time=(2026, 12, 2, 0, 0, 0)), b"")
    for k in sorted(frames):
        if k in new:
            for f in new[k]:
                zo.write(f, f"{k}/{os.path.basename(f)}", compress_type=zipfile.ZIP_STORED)
        else:
            for i in sorted(frames[k], key=lambda i: i.filename):
                zo.writestr(zipfile.ZipInfo(i.filename, date_time=i.date_time), zi.read(i), compress_type=zipfile.ZIP_STORED)
# verify: untouched videos byte-identical
zc = zipfile.ZipFile(dst)
h1, h2 = hashlib.sha256(), hashlib.sha256()
for k in sorted(frames):
    if k in new: continue
    for i in sorted(frames[k], key=lambda i: i.filename):
        h1.update(zi.read(i)); h2.update(zc.read(i.filename))
print(json.dumps(report, indent=0))
print(f"replaced {len(new)} videos ({collections.Counter(r['split'] for r in report)}); native frames min/max "
      f"{min(r['native_frames'] for r in report)}/{max(r['native_frames'] for r in report)}; "
      f"other {len(frames)-len(new)} videos byte-identical={h1.digest()==h2.digest()}; dst jpgs={sum(1 for n in zc.namelist() if n.endswith('.jpg'))}")
