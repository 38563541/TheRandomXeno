"""1128 配方網格分析（丁）：只從各組 checkpoint 目錄讀，不讀 results.csv。可在跑到一半時執行（只分析已完成的組）。
用法：python analyze.py > ~/Documents/work/trx_lab_notes/notes/1128/analysis.md
CI 一律 1.96·std(ddof=0)/√n，單位 %／pp。選擇只看 val；test 只供參考。"""
import os
import re
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from run_grid import ITERS, STAGE1, group, integrity, load_state, name_of, train_log  # noqa: E402

st = load_state()
ok = {n: r for n, r in st["groups"].items() if r["status"] == "ok"}
CACHE = {}


def npz(n, split, it):
    k = (n, split, it)
    if k not in CACHE:
        d = np.load(os.path.join(ok[n]["run_dir"], f"eval_{split}_{it}.npz"))
        CACHE[k] = {f: d[f] for f in ("accuracy", "support_names", "query_names", "batch_class_list")}
    return CACHE[k]


def ci(x):
    x = np.asarray(x, float) * 100
    return x.mean(), 1.96 * x.std() / np.sqrt(len(x))


def fmt(x, sign=False):
    m, c = ci(x)
    return f"{m:+.2f} ± {c:.2f}" if sign else f"{m:.2f} ± {c:.2f}"


def best(n):
    """（步, val acc 陣列）；同分取較早"""
    it = max(ITERS, key=lambda i: (npz(n, "val", i)["accuracy"].mean(), -i))
    return it, npz(n, "val", it)["accuracy"]


print("# 1128 分析\n")
print("## 1. 檢查\n")
same = {"val": True, "test": True}
ref = {}
for n, r in ok.items():
    bad = integrity(r["g"], r["run_dir"])
    for split in ("val", "test"):
        for it in ITERS:
            e = npz(n, split, it)
            cur = [e[k] for k in ("support_names", "query_names", "batch_class_list")]
            if split not in ref:
                ref[split] = cur
            elif not all(np.array_equal(a, b) for a, b in zip(ref[split], cur)):
                same[split] = False
                bad.append(f"{split} {it} 題目和參考不同")
            for k in ("support_names", "query_names", "batch_class_list"):
                e.pop(k, None)
    print(f"- {n}：{'OK' if not bad else bad}")
print(f"\n所有組、所有檢查點的題目相同：val {same['val']}、test {same['test']}\n")
for n, r in st["groups"].items():
    if r["status"] != "ok":
        print(f"- **{n}：{r['status']}** {r['attempts'][-1].get('reason', '') if r['attempts'] else ''}")

print("\n## 2. 各組檢查點\n")
for n, r in ok.items():
    b, _ = best(n)
    a = r["attempts"][-1]
    print(f"### {n}（{r.get('start')} → {r.get('end')}，{a['seconds'] / 3600:.2f} h，顯存峰值 {a['gpu_peak_used_mib']} MiB）\n")
    tl = {x[0]: x for x in train_log(r["run_dir"])}
    temp = {int(i): float(v) for i, v in re.findall(r"\[logit_scale\] iter (\d+) value (\S+)",
                                                  open(os.path.join(r["run_dir"], "log.txt")).read())}
    print("| 步 | val | test | train loss | train acc |" + (" logit_scale |" if temp else ""))
    print("|---|---|---|---|---|" + ("---|" if temp else ""))
    for it in ITERS:
        t = tl.get(it)
        print(f"| {it}{' ★' if it == b else ''} | {fmt(npz(n, 'val', it)['accuracy'])} | {fmt(npz(n, 'test', it)['accuracy'])} | "
              + (f"{t[1]:.4f} | {t[2]:.4f} |" if t else "— | — |") + (f" {temp.get(it, float('nan')):.4f} |" if temp else ""))
    print()

print("## 3. 每組最高 val 的檢查點\n\n| 組 | 步 | val | 該點 test（只供參考） |\n|---|---|---|---|")
for n in ok:
    b, v = best(n)
    print(f"| {n} | {b} | {fmt(v)} | {fmt(npz(n, 'test', b)['accuracy'])} |")

print("\n## 4. 排名（只看 val）\n")
s1 = [name_of(group(d, lr, 42)) for d, lr in STAGE1 if name_of(group(d, lr, 42)) in ok]
s1.sort(key=lambda n: -best(n)[1].mean())
print("第一段（seed 42）：\n")
for i, n in enumerate(s1, 1):
    print(f"{i}. {n}：{best(n)[1].mean() * 100:.4f}（{best(n)[0]} 步）")


def three(d, lr, aux="0"):
    ns = [name_of(group(d, lr, s, aux)) for s in (42, 43, 44)]
    return ns if all(n in ok for n in ns) else None


recipes = []
for d, lr in STAGE1:
    for aux in ("0", "0.1", "0.3"):
        ns = three(d, lr, aux)
        if ns:
            v = [best(n)[1].mean() * 100 for n in ns]
            recipes.append((d, lr, aux, v))
print("\n第二、三段（3 seed 都完成的配方）：\n\n| 配方 | aux | s42 | s43 | s44 | 平均 | seed 間標準差（ddof=1） |\n|---|---|---|---|---|---|---|")
for d, lr, aux, v in recipes:
    print(f"| {d}_lr{lr} | {aux} | " + " | ".join(f"{x:.2f}" for x in v) + f" | {np.mean(v):.4f} | {np.std(v, ddof=1):.2f} |")
print("\ndriver 記錄的選擇：", st["stages"])

print("\n## 5. test 配對比較（只供參考，不參與選擇）\n")
if not same["test"]:
    print("題目不完全相同，停止配對比較。")
    sys.exit(0)
R = "sq_lr1e-3_s42"
if R in ok:
    tr = npz(R, "test", best(R)[0])["accuracy"]
    print(f"第一段：各自 val 最高的檢查點，對 {R}：\n\n| 組 | 差（pp） |\n|---|---|")
    for n in s1:
        if n != R:
            print(f"| {n}@{best(n)[0]} − {R}@{best(R)[0]} | {fmt(npz(n, 'test', best(n)[0])['accuracy'] - tr, True)} |")


def paired(a, b, la, lb):
    """a、b：各 3 個組名；第 10000 步逐題差，分 seed 再平均"""
    ds = [npz(x, "test", 10000)["accuracy"] - npz(y, "test", 10000)["accuracy"] for x, y in zip(a, b)]
    print(f"\n{la} − {lb}（第 10000 步）：\n")
    for s, d in zip((42, 43, 44), ds):
        print(f"- seed {s}：{fmt(d, True)}")
    m = [d.mean() * 100 for d in ds]
    print(f"- 3 seed 平均：{fmt(np.mean(ds, axis=0), True)}（CI 只含題目抽樣、不含 seed 變異；"
          f"seed 間標準差 {np.std(m, ddof=1):.2f} pp）")


base = [(d, lr) for d, lr, aux, _ in recipes if aux == "0"]
if len(base) == 2:
    paired(three(*base[0]), three(*base[1]), "%s_lr%s" % base[0], "%s_lr%s" % base[1])
for d, lr, aux, _ in recipes:
    if aux != "0" and three(d, lr):
        paired(three(d, lr, aux), three(d, lr), f"{d}_lr{lr} aux {aux}", "aux 0")
