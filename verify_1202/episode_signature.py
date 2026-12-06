"""1207: print a signature of the first training episodes and first test tasks seen by run.Learner (real data, real
DataLoader workers), to check that --delayed_agg with the same --seed sees the same episodes as the baseline.
Usage: python verify_1202/episode_signature.py OUT.json -- <run.py args>"""
import hashlib, json, os, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, ROOT); os.chdir(ROOT)
out = sys.argv[1]; sys.argv = ["run.py"] + [a for a in sys.argv[2:] if a != "--"]
import torch, run
L = run.Learner()
def sig(d):
    h = hashlib.sha256()
    for k in ("support_set", "target_set", "support_labels", "target_labels", "real_target_labels", "batch_class_list"):
        h.update(d[k].numpy().tobytes())
    return d["batch_class_list"][0].tolist(), h.hexdigest()[:16]
train = []
for i, d in enumerate(L.video_loader):
    train.append(sig(d))
    if i == 4: break
L.video_loader.dataset.train = False
test = []
for i, d in enumerate(L.video_loader):
    test.append(sig(d))
    if i == 4: break
json.dump(dict(train=train, test=test, delayed_agg=L.args.delayed_agg), open(out, "w"))
print(json.dumps(dict(train=train, test=test)))
os._exit(0)
