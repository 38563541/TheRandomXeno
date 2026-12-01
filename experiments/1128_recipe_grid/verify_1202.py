"""1202 報告數字的獨立核對：不用 night_1202 的統計函數，直接讀 npz／resolved_config／log。"""
import glob, os, re, yaml, numpy as np
C = os.path.expanduser("~/trx_data/checkpoints/1128_recipe")
Z = os.path.expanduser("~/Documents/work/trx/trx_data/video_datasets/data/hmdb51_256c_fps10.zip")
I = range(1000, 10001, 1000)
K = ("support_names", "query_names", "batch_class_list")
def rd(n): return [d for d in glob.glob(f"{C}/{n}/hmdb*") if os.path.exists(d + "/eval_val_10000.npz")][-1]
def L(p): return np.load(p)
def ref(s): return rd(f"cos_lr3e-4_s{s}")
def best(d):
    v = [L(f"{d}/eval_val_{i}.npz")["accuracy"].mean() for i in I]
    return list(I)[int(np.argmax(v))], max(v) * 100
G = [("cos_lr3e-4_s42_aux2.5", 42, 3e-4, 2.5), ("cos_lr3e-4_s43_aux2.5", 43, 3e-4, 2.5), ("cos_lr3e-4_s44_aux2.5", 44, 3e-4, 2.5),
     ("cos_lr3e-4_s42_aux7.5", 42, 3e-4, 7.5), ("cos_lr1e-4_s42", 42, 1e-4, 0.0)]
q0 = [L(f"{ref(42)}/eval_val_1000.npz")[k] for k in K]
ok = True
for n, s, lr, aux in G:
    d, r = rd(n), ref(s)
    c = yaml.safe_load(open(d + "/resolved_config.yaml")); c0 = yaml.safe_load(open(r + "/resolved_config.yaml"))
    cfg = c["path"] == Z and c["learning_rate"] == lr and c["seed"] == s and c["aux_cls_weight"] == aux
    dif = {k: (c0.get(k), c.get(k)) for k in set(c) | set(c0) if c.get(k) != c0.get(k) and k not in ("checkpoint_dir",)}
    vq = all(all(np.array_equal(a, L(f"{d}/eval_val_{i}.npz")[k]) for a, k in zip(q0, K)) for i in I)
    (it, bv), (ri, rv) = best(d), best(r)
    p = glob.glob(f"{C}/{n}_puretest/*/eval_test_{it}.npz"); t = L(p[-1]); rt = L(f"{r}/eval_test_{ri}.npz")
    tq = all(np.array_equal(t[k], rt[k]) for k in K)
    x = (t["accuracy"] - rt["accuracy"]) * 100
    g = open(d + "/log.txt").read()
    print(f"{n}: best {bv:.2f}@{it} ref {rv:.2f}@{ri} val差 {bv - rv:+.2f} | test {t['accuracy'].mean()*100:.2f} ref {rt['accuracy'].mean()*100:.2f} 配對 {x.mean():+.2f}±{1.96*x.std()/100:.2f} n={len(x)}"
          f" | cfg {cfg} val題目 {vq} test題目 {tq} 純評估目錄數 {len(p)} 差異 {dif}")
    ok &= cfg and vq and tq
    # 同一固定檢查點（10000 步）的 val 差，避免取最高值的選擇偏差
    a = L(f"{d}/eval_val_10000.npz")["accuracy"]; b = L(f"{r}/eval_val_10000.npz")["accuracy"]
    m = np.mean([L(f"{d}/eval_val_{i}.npz")["accuracy"].mean() - L(f"{r}/eval_val_{i}.npz")["accuracy"].mean() for i in range(6000, 10001, 1000)]) * 100
    y = (a - b) * 100
    print(f"    第 10000 步 val 配對 {y.mean():+.2f}±{1.96*y.std()/np.sqrt(len(y)):.2f}；第 6000–10000 步 5 點平均 val 差 {m:+.2f}")
    print("    train loss/acc @10000:", re.findall(r"Task \[10000/10000\], Train Loss: (\S+), Train Accuracy: (\S+)", g), "ref", re.findall(r"Task \[10000/10000\], Train Loss: (\S+), Train Accuracy: (\S+)", open(r + "/log.txt").read()))
print("全部檢查", ok)
