"""1202 stage 3: repack an existing class/video/%08d.jpg zip into the layout upstream video_reader.py expects
(README l.29: dataset/class/video/%08d.jpg, uncompressed, with directory entries). JPEG bytes are copied unchanged."""
import sys, zipfile, hashlib
src, dst, top = sys.argv[1], sys.argv[2], (sys.argv[3] if len(sys.argv) > 3 else "hmdb51")
zi = zipfile.ZipFile(src)
files = [i for i in zi.infolist() if i.filename.endswith(".jpg")]
files = sorted(files, key=lambda i: i.filename)
dirs = sorted({f"{top}/"} | {f"{top}/{i.filename.split('/')[0]}/" for i in files} | {f"{top}/{i.filename.rsplit('/', 1)[0]}/" for i in files})
h_src, h_dst = hashlib.sha256(), hashlib.sha256()
with zipfile.ZipFile(dst, "w", compression=zipfile.ZIP_STORED, allowZip64=True) as zo:
    for d in dirs:
        zo.writestr(zipfile.ZipInfo(d, date_time=(2026, 12, 2, 0, 0, 0)), b"")
    for i in files:
        b = zi.read(i); h_src.update(b)
        zo.writestr(zipfile.ZipInfo(f"{top}/{i.filename}", date_time=i.date_time), b, compress_type=zipfile.ZIP_STORED)
zc = zipfile.ZipFile(dst)
for n in sorted(n for n in zc.namelist() if n.endswith(".jpg")):
    h_dst.update(zc.read(n))
print(f"{len(files)} jpgs, {len(dirs)} dir entries; sha256 of all jpg bytes src={h_src.hexdigest()[:16]} dst={h_dst.hexdigest()[:16]} equal={h_src.digest()==h_dst.digest()}")
