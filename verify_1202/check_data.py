"""1202 stage 3: load HMDB through the UNMODIFIED upstream VideoDataset (zip mode) exactly as run.py --scratch local --dataset hmdb --split 3
would, then check split coverage, frame counts and RAM."""
import argparse, os, sys, resource, re, collections
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import video_reader
S = os.path.expanduser("~/trx_data/baseline_1202")
a = argparse.Namespace(path=os.path.join(S, "video_datasets/data/hmdb51_256q5.zip"),
                       traintestlist=os.path.join(S, "video_datasets/splits/hmdb51TrainTestlist"),
                       seq_len=8, img_size=224, way=5, shot=5, query_per_class=5, query_per_class_test=1, split=3, debug_loader=False)
def rss():
    for l in open('/proc/self/status'):
        if l.startswith('VmRSS:'): return int(l.split()[1]) * 1024
rss0 = rss()
vd = video_reader.VideoDataset(a)
rss1 = rss()
print(f"zip on disk {os.path.getsize(os.path.realpath(a.path))/2**30:.2f} GiB; process RSS before {rss0/2**30:.2f} GiB, after loading {rss1/2**30:.2f} GiB (+{(rss1-rss0)/2**30:.2f}); peak RSS {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/2**20:.2f} GiB")
def names(split):
    loaded = set()
    for vid in split.videos:
        loaded.add(vid[0].split('/')[-2].lower())
    return loaded
lists = vd.train_test_lists
for nm, split in (("train", vd.train_split), ("test", vd.test_split)):
    want = set(lists[nm]); got = names(split)
    cls = len(set(split.gt_a_list))
    lens = sorted(len(v) for v in split.videos)
    print(f"{nm}: split file {len(lists[nm])} lines ({len(want)} unique) -> loaded {len(split)} videos, {cls} classes; missing {len(want-got)} {sorted(want-got)[:5]}; "
          f"frames min/med/max {lens[0]}/{lens[len(lens)//2]}/{lens[-1]}")
# val list is not read by upstream (_select_fold only reads train/test); check it is present in the zip anyway
val = [os.path.splitext(os.path.split(x.replace(' ', '_').lower().strip())[1])[0] for x in open(os.path.join(a.traintestlist, "vallist03.txt"))]
zipvids = {n.split('/')[-2].lower() for n in vd.zfile.namelist() if n.endswith('.jpg')}
print(f"val (unused by upstream): {len(val)} lines, present in zip {len(set(val) & zipvids)}")
print(f"videos dropped for having < seq_len frames: {sum(1 for v in zipvids if v in set(lists['train'])|set(lists['test']))} in-split videos in zip vs {len(vd.train_split)+len(vd.test_split)} loaded")
# directory mode diagnosis (no fix): it calls get_train_or_test_db(video_folder) WITHOUT .lower(), while split names are lowercased
raw = {n.split('/')[-2] for n in vd.zfile.namelist() if n.endswith('.jpg')}
allsplit = set(lists['train']) | set(lists['test'])
print(f"directory-mode diagnosis: {len(raw)} video folders; exact-case match to (lowercased) split names: {len(raw & allsplit)}; "
      f"after .lower(): {len({r.lower() for r in raw} & allsplit)}; folders with any uppercase letter: {sum(1 for r in raw if r != r.lower())}")
