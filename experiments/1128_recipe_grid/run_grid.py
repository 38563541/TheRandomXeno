"""1128 配方網格：依序執行三段實驗（選擇只看 val）。

  python run_grid.py smoke     冒煙（60 步，產出寫 /tmp，跑完刪掉；results.csv 還原成冒煙前）
  python run_grid.py run       三段依序跑，不需要人介入；可中斷後重新執行（做完的組會略過）
  python run_grid.py dry       只印出第一段的指令

和任務文字不同的一處：--test_iters 補上 10000。run.py 的 --eval_at_end 只是「允許」評估最後一步，
最後一步仍要列在 --test_iters 裡才會評估；任務要 10 個檢查點。

發散的判定：非有限 loss（run.py exit 97）且發生在前 2000 步；或 log 裡第 1000、2000 步兩個視窗的 train accuracy
都 <= 0.23（隨機是 0.20）→ 停掉這一組，標記「發散」，不重跑。其他失敗：重跑一次，再失敗就跳過。
"""
import csv
import glob
import json
import math
import os
import re
import shutil
import signal
import subprocess
import sys
import time

import numpy as np
import yaml

H = os.path.expanduser
REPO = H("~/Documents/work/trx")
C = H("~/trx_data/checkpoints/1128_recipe")
Z = H("~/Documents/work/trx/trx_data/video_datasets/data/hmdb51_256c_fps10.zip")
NOTES = H("~/Documents/work/trx_lab_notes/notes")
LOGS = os.path.join(NOTES, "1128")
STATE = os.path.join(LOGS, "state.json")
PROGRESS = os.path.join(NOTES, "進度_1128.md")
CSV = os.path.join(REPO, "experiments/results/results.csv")
BASE_COMMIT = "513264fbcf40afcc9f94ba275a772a7767ec1ce7"
PY = sys.executable
ITERS = list(range(1000, 10001, 1000))
N_VAL, N_TEST = 5000, 10000
DIVERGE_ACC = 0.23

COMMON = ["--config", "configs/stage1_bidirectional.yaml", "--dataset", "hmdb", "--split", "3",
          "--scratch", H("~/Documents/work/trx/trx_data"), "--data_path", Z,
          "--opt", "sgd", "--momentum", "0.9", "--weight_decay", "5e-4",
          "--lr_schedule", "cosine", "--warmup_iters", "500"]
FORMAL = ["--training_iterations", "10000", "--test_iters", *map(str, ITERS), "--eval_at_end",
          "--num_val_tasks", str(N_VAL), "--num_test_tasks", str(N_TEST), "--save_freq", "1000"]
DIST = {"sq": ["--distance", "sqeuclid"],
        "cos": ["--distance", "cosine", "--logit_scale", "10", "--logit_scale_learnable", "true"]}
STAGE1 = [("sq", "1e-3"), ("cos", "1e-3"), ("sq", "3e-4"), ("cos", "3e-4"), ("sq", "3e-3"), ("cos", "3e-3")]


def name_of(g):
    n = f"{g['dist']}_lr{g['lr']}_s{g['seed']}"
    return n + (f"_aux{g['aux']}" if g["aux"] != "0" else "")


def group(dist, lr, seed, aux="0"):
    return {"dist": dist, "lr": lr, "seed": seed, "aux": aux}


def extra(g):
    e = [*DIST[g["dist"]], "-lr", g["lr"], "--seed", str(g["seed"])]
    if g["aux"] != "0":
        e += ["--aux_cls_weight", g["aux"]]
    return e


def now():
    return time.strftime("%Y-%m-%d %H:%M:%S")


def load_state():
    if os.path.exists(STATE):
        return json.load(open(STATE))
    return {"groups": {}, "events": [], "stages": {}, "started": now()}


def save_state(st):
    os.makedirs(LOGS, exist_ok=True)
    tmp = STATE + ".tmp"
    json.dump(st, open(tmp, "w"), ensure_ascii=False, indent=1)
    os.replace(tmp, STATE)


def event(st, msg):
    st["events"].append(f"{now()} {msg}")
    print(st["events"][-1], flush=True)
    save_state(st)


def sh(*cmd):
    return subprocess.run(cmd, cwd=REPO, capture_output=True, text=True).stdout.strip()


def resources():
    return {"time": now(), "free_g": sh("free", "-g"),
            "gpu_mem": sh("nvidia-smi", "--query-gpu=memory.used,memory.total", "--format=csv,noheader")}


def guard_code():
    """程式本體必須和 513264f 相同（只允許 experiments/1128_recipe_grid/ 有差異）。"""
    d = sh("git", "-c", "core.quotepath=off", "diff", "--name-only", BASE_COMMIT)
    bad = [f for f in d.splitlines() if not f.startswith("experiments/1128_recipe_grid/")]
    new = sh("git", "-c", "core.quotepath=off", "ls-files", "--others", "--exclude-standard", "--", "*.py", "*.yaml")
    bad += [f for f in new.splitlines() if not f.startswith("experiments/1128_recipe_grid/")]
    if bad:
        raise SystemExit(f"[ABORT] 程式本體和 513264f 不同：{bad}")


def wait_gpu(st):
    first = True
    while True:
        apps = sh("nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader")
        procs = subprocess.run("ps -eo pid,args | grep -E 'run\\.py|reselect|probe' | grep python | grep -v grep "
                               "| grep -v run_grid", shell=True, capture_output=True, text=True).stdout.strip()
        if not apps and not procs:
            return
        if first:
            event(st, f"等待其他 job 結束：apps={apps!r} procs={procs!r}")
            first = False
        time.sleep(60)


def newest_run_dir(name, t0):
    ds = [d for d in glob.glob(os.path.join(C, name, "*")) if os.path.isdir(d) and os.path.getmtime(d) >= t0 - 5]
    return max(ds, key=os.path.getmtime) if ds else None


def train_log(run_dir):
    """[(步, loss, acc)]"""
    try:
        txt = open(os.path.join(run_dir, "log.txt")).read()
    except OSError:
        return []
    return [(int(a), float(b), float(c)) for a, b, c in
            re.findall(r"Task \[(\d+)/\d+\], Train Loss: (\S+), Train Accuracy: (\S+)", txt)]


def npz_acc(run_dir, split, it):
    return np.load(os.path.join(run_dir, f"eval_{split}_{it}.npz"))["accuracy"]


def integrity(g, run_dir):
    """丁1 的單組檢查；回傳問題清單。"""
    bad = []
    rc = yaml.safe_load(open(os.path.join(run_dir, "resolved_config.yaml")))
    want = {"path": Z, "learning_rate": float(g["lr"]), "seed": g["seed"], "aux_cls_weight": float(g["aux"]),
            "distance": "cosine" if g["dist"] == "cos" else "sqeuclid",
            "logit_scale": 10.0 if g["dist"] == "cos" else None, "logit_scale_learnable": g["dist"] == "cos",
            "momentum": 0.9, "weight_decay": 5e-4, "lr_schedule": "cosine", "warmup_iters": 500,
            "training_iterations": 10000, "opt": "sgd", "use_intra_relation": False, "use_inter_relation": False,
            "head": "set", "val_seed": 10001, "test_seed": 20001}
    bad += [f"{k}: {rc.get(k)!r} != {v!r}" for k, v in want.items() if rc.get(k) != v]
    for it in ITERS:
        for split, n in (("val", N_VAL), ("test", N_TEST)):
            try:
                m = len(npz_acc(run_dir, split, it))
                if m != n:
                    bad.append(f"eval_{split}_{it}: {m} 題 != {n}")
            except Exception as e:
                bad.append(f"eval_{split}_{it}: {e!r}")
    return bad


def timing(run_dir):
    """用檔案時間算：訓練 1000 步（test_1000 寫完 → checkpoint2000）、一次評估（checkpoint2000 → test_2000 寫完）。"""
    try:
        m = lambda f: os.path.getmtime(os.path.join(run_dir, f))
        return {"train_1000_s": m("checkpoint2000.pt") - m("eval_test_1000.npz"),
                "eval_s": m("eval_test_2000.npz") - m("checkpoint2000.pt")}
    except OSError:
        return None


def run_once(st, g, attempt):
    """回傳 (status, run_dir)；status ∈ ok／diverged／failed。"""
    name = name_of(g)
    rec = st["groups"][name]
    wait_gpu(st)
    guard_code()
    a = {"attempt": attempt, "before": resources()}
    rec["attempts"].append(a)
    stdout = os.path.join(LOGS, f"{name}.try{attempt}.stdout")
    cmd = [PY, "-u", "run.py", *COMMON, *FORMAL, *extra(g), "-c", os.path.join(C, name)]
    a["cmd"] = " ".join(cmd)
    a["stdout"] = stdout
    t0 = time.time()
    event(st, f"START {name} try{attempt}")
    p = subprocess.Popen(cmd, cwd=REPO, stdout=open(stdout, "w"), stderr=subprocess.STDOUT, start_new_session=True)
    run_dir, diverged, peak = None, None, 0
    while p.poll() is None:
        time.sleep(20)
        run_dir = run_dir or newest_run_dir(name, t0)
        u = sh("nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits").splitlines()
        peak = max([peak] + [int(x) for x in u if x.strip().isdigit()])
        if not run_dir:
            continue
        early = [x for x in train_log(run_dir) if x[0] in (1000, 2000)]
        if len(early) == 2 and all(x[2] <= DIVERGE_ACC for x in early):
            diverged = f"第 1000、2000 步 train acc = {[round(x[2], 4) for x in early]}（<= {DIVERGE_ACC}）"
            os.killpg(p.pid, signal.SIGTERM)
            p.wait()
            break
        if "timing" not in st:
            t = timing(run_dir)
            if t:
                st["timing"] = t
                event(st, f"實測（{name}）：1000 步訓練 {t['train_1000_s']:.0f}s、一次評估（val+test）{t['eval_s']:.0f}s")
                progress(st, name)
    run_dir = run_dir or newest_run_dir(name, t0)
    a.update(rc=p.returncode, end=now(), seconds=round(time.time() - t0), run_dir=run_dir,
             gpu_peak_used_mib=peak, after=resources())
    if p.returncode == 97 and not diverged:
        m = re.search(r"non-finite loss at iteration (\d+)", open(stdout).read())
        if m and int(m.group(1)) <= 2000:
            diverged = f"第 {m.group(1)} 步 loss 非有限"
    if diverged:
        a["reason"] = diverged
        return "diverged", run_dir
    problems = []
    if p.returncode == 0 and run_dir:
        try:
            problems = integrity(g, run_dir)
        except Exception as e:
            problems = [repr(e)]
        if not problems:
            return "ok", run_dir
    a["reason"] = f"exit {p.returncode}；檢查：{problems[:10]}"
    a["tail"] = open(stdout).read().splitlines()[-30:]
    return "failed", run_dir


def run_group(st, g):
    name = name_of(g)
    rec = st["groups"].setdefault(name, {"g": g, "status": None, "attempts": []})
    if rec["status"] in ("ok", "diverged", "failed"):
        return
    rec.setdefault("start", now())
    for attempt in (len(rec["attempts"]) + 1, len(rec["attempts"]) + 2):
        progress(st, name)
        status, run_dir = run_once(st, g, attempt)
        rec.update(status=status, run_dir=run_dir, end=now())
        event(st, f"END {name} try{attempt} → {status} {rec['attempts'][-1].get('reason', '')}")
        if status != "failed":
            break
        if attempt % 2 == 1:
            rec["status"] = None
    if status == "ok":
        rec["val"] = {str(i): float(npz_acc(run_dir, "val", i).mean() * 100) for i in ITERS}
        best = max(ITERS, key=lambda i: (rec["val"][str(i)], -i))
        rec["best_iter"], rec["best_val"] = best, rec["val"][str(best)]
    save_state(st)
    progress(st, None)


def recipe_score(st, dist, lr, aux="0"):
    v = []
    for s in (42, 43, 44):
        r = st["groups"].get(name_of(group(dist, lr, s, aux)))
        if not r or r["status"] != "ok":
            return None, v
        v.append(r["best_val"])
    return sum(v) / 3, v


def remaining_groups(st):
    done = sum(r["status"] in ("ok", "diverged", "failed") for r in st["groups"].values())
    return 16 - done


def progress(st, running):
    L = [f"# 進度 1128 配方網格（最後更新 {now()}）", ""]
    L += [f"- 分支 exp/1128-recipe-grid，HEAD {sh('git', 'rev-parse', '--short', 'HEAD')}；開始 {st['started']}",
          f"- 正在跑：{running or '（兩組之間／已結束）'}"]
    t = st.get("timing")
    ds = [a["seconds"] for r in st["groups"].values() if r["status"] == "ok" for a in r["attempts"] if a.get("rc") == 0]
    per = sum(ds) / len(ds) if ds else (10 * (t["train_1000_s"] + t["eval_s"]) if t else None)
    if t:
        L.append(f"- 實測：1000 步訓練 {t['train_1000_s']:.0f}s、一次評估（val 5000＋test 10000）{t['eval_s']:.0f}s")
    if per:
        left = remaining_groups(st) * per
        if running and st["groups"].get(running, {}).get("attempts"):
            s0 = st["groups"][running]["attempts"][-1]["before"]["time"]
            left -= min(per, time.time() - time.mktime(time.strptime(s0, "%Y-%m-%d %H:%M:%S")))
        L.append(f"- 每組約 {per / 3600:.2f} h；剩 {remaining_groups(st)} 組（含正在跑的），"
                 f"預估結束 {time.strftime('%m-%d %H:%M', time.localtime(time.time() + left))}")
    L += ["", "| 組 | 狀態 | 開始 | 結束 | 最高 val（步） | 說明 |", "|---|---|---|---|---|---|"]
    for n, r in st["groups"].items():
        b = f"{r['best_val']:.2f}（{r['best_iter']}）" if "best_val" in r else ""
        why = r["attempts"][-1].get("reason", "") if r["attempts"] else ""
        L.append(f"| {n} | {r['status'] or '進行中'} | {r.get('start', '')} | {r.get('end', '')} | {b} | {why[:120]} |")
    L += ["", "## 各段的選擇（只看 val）", ""] + [f"- {k}：{v}" for k, v in st["stages"].items()]
    L += ["", "## 要留意", "",
          "- `--test_iters` 補了 10000：`--eval_at_end` 只允許評估最後一步，最後一步要列在 test_iters 裡才會評估。",
          "- 輔助 loss 尺度：主 loss 對 25 個 query 加總，輔助 CE 對影片取平均，所以權重 0.1／0.3 相對主 loss 很小"
          "（約等於每 query 0.004／0.012）。程式沒有改。",
          f"- 發散判定：前 2000 步 loss 非有限，或第 1000、2000 步的 train acc 都 <= {DIVERGE_ACC}。",
          "", "## 事件", ""] + [f"- {e}" for e in st["events"][-40:]]
    open(PROGRESS, "w").write("\n".join(L) + "\n")


def stop(st, msg):
    event(st, f"STOP {msg}")
    st["stages"]["停止"] = msg
    save_state(st)
    progress(st, None)
    sys.exit(1)


def run_all():
    guard_code()
    st = load_state()
    event(st, f"driver 啟動 HEAD={sh('git', 'rev-parse', 'HEAD')}")
    # 第一段
    for d, lr in STAGE1:
        run_group(st, group(d, lr, 42))
    rank = []
    for d, lr in STAGE1:
        r = st["groups"][name_of(group(d, lr, 42))]
        if r["status"] == "ok":
            rank.append((r["best_val"], d, lr))
    rank.sort(key=lambda x: -x[0])          # 穩定排序：同分時維持執行順序
    st["stages"]["第一段排名"] = [f"{d}_lr{lr} {v:.4f}" for v, d, lr in rank]
    event(st, f"第一段結束 {st['stages']['第一段排名']}")
    if len(rank) < 2:
        stop(st, "第一段可用的組不到 2 個，無法進第二段")
    top2 = [(d, lr) for _, d, lr in rank[:2]]
    # 第二段
    for d, lr in top2:
        for s in (43, 44):
            run_group(st, group(d, lr, s))
    sc = [(recipe_score(st, d, lr), d, lr) for d, lr in top2]
    st["stages"]["第二段"] = [f"{d}_lr{lr} 平均 {s[0]} seeds {s[1]}" for s, d, lr in sc]
    sc = [x for x in sc if x[0][0] is not None]
    if not sc:
        stop(st, "第二段兩個配方都沒有湊滿 3 個 seed")
    best = max(sc, key=lambda x: x[0][0])
    d, lr = best[1], best[2]
    st["stages"]["選定距離＋學習率"] = f"{d}_lr{lr}（3 seed 平均最高 val {best[0][0]:.4f}）"
    event(st, f"第二段結束 → 選定 {d}_lr{lr}")
    # 第三段
    for w in ("0.1", "0.3"):
        for s in (42, 43, 44):
            run_group(st, group(d, lr, s, w))
    sc = {w: recipe_score(st, d, lr, w) for w in ("0", "0.1", "0.3")}
    st["stages"]["第三段"] = {w: f"平均 {v[0]} seeds {v[1]}" for w, v in sc.items()}
    ok = {w: v[0] for w, v in sc.items() if v[0] is not None}
    w = max(ok, key=ok.get)
    st["stages"]["最終配方"] = f"{d}_lr{lr} aux={w}（3 seed 平均最高 val {ok[w]:.4f}）"
    event(st, f"全部結束 → 最終配方 {st['stages']['最終配方']}")
    progress(st, None)


def smoke():
    guard_code()
    out = "/tmp/trx1128_smoke"
    shutil.rmtree(out, ignore_errors=True)
    os.makedirs(out)
    os.makedirs(LOGS, exist_ok=True)
    bk = os.path.join(NOTES, "results_backup_1128_presmoke.csv")
    shutil.copy2(CSV, bk)
    fails = 0

    def check(name, ok, detail=""):
        nonlocal fails
        fails += not ok
        print(f"  [{'PASS' if ok else 'FAIL'}] {name}  {detail}", flush=True)

    try:
        for d in ("sq", "cos"):
            g = group(d, "1e-3", 42)
            lc = os.path.join(out, f"{d}_loss.csv")
            cmd = [PY, "-u", "run.py", *COMMON, "--training_iterations", "60", "--test_iters", "30", "--eval_at_end",
                   "--num_val_tasks", "20", "--num_test_tasks", "20", "--save_freq", "30", *extra(g),
                   "--loss_csv", lc, "-c", os.path.join(out, d)]
            print(f"== {d}: {' '.join(cmd)}", flush=True)
            t0 = time.time()
            p = subprocess.run(cmd, cwd=REPO, capture_output=True, text=True)
            log = p.stdout + p.stderr
            open(os.path.join(LOGS, f"smoke_{d}.stdout"), "w").write(log)
            check("exit 0", p.returncode == 0, f"{time.time() - t0:.0f}s" if p.returncode == 0
                  else "\n".join(log.splitlines()[-30:]))
            if p.returncode:
                continue
            ls = [float(r["loss"]) for r in csv.DictReader(open(lc))]
            check("60 步 loss 有限", len(ls) == 60 and all(map(math.isfinite, ls)), f"首 {ls[0]:.4f} 末 {ls[-1]:.4f}")
            rd = glob.glob(os.path.join(out, d, "*"))[0]
            rc = yaml.safe_load(open(os.path.join(rd, "resolved_config.yaml")))
            want = {"path": Z, "distance": "cosine" if d == "cos" else "sqeuclid",
                    "logit_scale": 10.0 if d == "cos" else None, "logit_scale_learnable": d == "cos", "momentum": 0.9,
                    "weight_decay": 5e-4, "lr_schedule": "cosine", "warmup_iters": 500, "learning_rate": 1e-3, "seed": 42}
            check("resolved_config.yaml", all(rc.get(k) == v for k, v in want.items()), str({k: rc.get(k) for k in want}))
            m = re.search(r"train: (\d+), test: (\d+)\s+val: (\d+)", log)
            check("影片數 train/val/test = 4269/1190/1276", bool(m) and m.groups() == ("4269", "1276", "1190"),
                  str(m.groups() if m else None))
            print("  eval npz：", sorted(os.path.basename(f) for f in glob.glob(rd + "/eval_*.npz")),
                  "（test_iters 只有 30：第 60 步沒有評估就代表 eval_at_end 不會自動加上最後一步）", flush=True)
    finally:
        old, new = open(bk).read(), open(CSV).read()
        if new.startswith(old):
            added = new[len(old):].splitlines()
            shutil.copy2(bk, CSV)
            print(f"results.csv：刪掉冒煙寫入的 {len(added)} 列並還原（備份 {bk}）")
            for a in added:
                print("  刪除：", a)
        else:
            print("[WARN] results.csv 不是在原內容後面附加，沒有還原")
        shutil.rmtree(out, ignore_errors=True)
    print(f"結果：FAIL {fails}")
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    {"smoke": smoke, "run": run_all,
     "dry": lambda: [print(name_of(group(d, lr, 42)), *COMMON, *FORMAL, *extra(group(d, lr, 42))) for d, lr in STAGE1]
     }[sys.argv[1]]()
