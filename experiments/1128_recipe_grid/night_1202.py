"""1128 夜間加跑（2026-12-01 夜 → 12-02 早）：Q1 輔助 loss 權重 2.5／7.5、Q2 學習率 1e-4、Q3 溫度。

  nohup setsid python -u night_1202.py run     依序跑（可重入；已完成的組略過），每組後更新進度與報告
  python night_1202.py report                  只重新產生報告

訓練中只評 val（--num_test_tasks 0）；訓練完在 val 最高的檢查點用純評估（-m，--num_val_tasks 0）評 10000 題 test。
第 10000 步沒有完整 checkpoint（run.py 最後一步只存 fully_trained.pt 純 state_dict），若 val 最高是 10000，就把 state_dict
包成 checkpoint10000.pt 再評；參數相同，但 fully_trained.pt 多跑 1 個 episode 的 forward，BN running stats 略有不同，
所以同時重評 val 5000 題來量這個差異。

補 seed 規則（看到結果前定好）：
  先跑 aux2.5、aux7.5、lr1e-4 的 seed 42；之後每次選下一個（seed 43 → 44）：
  (1) 「可能較好」（現有 seed 平均差 >= +1.0 pp）的條件優先，已跑 seed 少的先，同數取平均差大的；
  (2) 沒有的話，取「看不出差別」裡平均差離 +1.0 最近的；
  (3) 「較差」（<= −1.0）不補；失敗／發散／未完成的不補。
時間：開跑前若 現在 + 已完成組中最長耗時（沒有就用 7300 s）× 1.03 > 07:20，就不開始，列為待做。
"""
import glob
import json
import os
import re
import signal
import subprocess
import sys
import time

import numpy as np
import torch

import run_grid as R
from publish_1202 import publish
from run_grid import COMMON, ITERS, LOGS, NOTES, REPO, Z, event, now, resources, save_state, sh, train_log

NC = os.path.join(R.H("~/trx_data/checkpoints"), "1128_recipe")
NSTATE = os.path.join(LOGS, "night_state.json")
REPORT = os.path.join(NOTES, "1202_階段結論.md")
LIMIT = time.mktime(time.strptime("2026-12-02 07:20:00", "%Y-%m-%d %H:%M:%S"))
KILL_TRAIN = time.mktime(time.strptime("2026-12-02 07:00:00", "%Y-%m-%d %H:%M:%S"))
DEFAULT_EST = 7300
CONDS = {"aux2.5": ("3e-4", "2.5"), "aux7.5": ("3e-4", "7.5"), "lr1e-4": ("1e-4", "0")}
REF = {s: f"cos_lr3e-4_s{s}" for s in (42, 43, 44)}
TRAIN = ["--training_iterations", "10000", "--test_iters", *map(str, ITERS), "--eval_at_end",
         "--num_val_tasks", "5000", "--num_test_tasks", "0", "--save_freq", "1000"]


def gname(cond, seed):
    lr, aux = CONDS[cond]
    return R.name_of(R.group("cos", lr, seed, aux))


def gextra(cond, seed):
    lr, aux = CONDS[cond]
    return R.extra(R.group("cos", lr, seed, aux))


def load():
    if os.path.exists(NSTATE):
        return json.load(open(NSTATE))
    return {"groups": {}, "events": [], "started": now(), "todo": []}


def save(st):
    tmp = NSTATE + ".tmp"
    json.dump(st, open(tmp, "w"), ensure_ascii=False, indent=1)
    os.replace(tmp, NSTATE)


def ev(st, msg):
    st["events"].append(f"{now()} {msg}")
    print(st["events"][-1], flush=True)
    save(st)


def vals(run_dir):
    out = {}
    for it in ITERS:
        f = os.path.join(run_dir, f"eval_val_{it}.npz")
        if os.path.exists(f):
            a = np.load(f)["accuracy"]
            if len(a) == 5000:
                out[it] = a
    return out


def best_of(v):
    it = max(v, key=lambda i: (v[i].mean(), -i))
    return it, float(v[it].mean() * 100)


def ref_run(seed):
    return R.load_state()["groups"][REF[seed]]["run_dir"]


def ref_best(seed):
    return best_of(vals(ref_run(seed)))


def popen(cmd, out):
    return subprocess.Popen(cmd, cwd=REPO, stdout=open(out, "w"), stderr=subprocess.STDOUT, start_new_session=True)


class Adopted:
    """接手前一個 driver 啟動、還在跑的 run.py（不是自己的子行程，拿不到 exit code；成敗由輸出檔案判斷）。"""
    def __init__(self, pid):
        self.pid, self.returncode = pid, None

    def poll(self):
        try:
            if open(f"/proc/{self.pid}/stat").read().rsplit(")", 1)[1].split()[0] != "Z":
                return None
        except OSError:
            pass
        self.returncode = 0
        return 0

    def wait(self):
        while self.poll() is None:
            time.sleep(1)


def find_running(n):
    """-c <NC>/<n> 的 run.py 主行程（session leader：pid == pgid）；沒有回傳 None"""
    for l in sh("ps", "-eo", "pid,pgid,args").splitlines():
        f = l.split(None, 2)
        if len(f) == 3 and f[0] == f[1] and " run.py " in f[2] and (f[2] + " ").count(f" -c {os.path.join(NC, n)} "):
            return int(f[0])
    return None


def train(st, cond, seed):
    n = gname(cond, seed)
    rec = st["groups"].setdefault(n, {"cond": cond, "seed": seed, "attempts": [], "status": None})
    pid = find_running(n) if rec["attempts"] and "train_s" not in rec["attempts"][-1] else None
    if pid:
        a = rec["attempts"][-1]
        t0 = time.mktime(time.strptime(a["before"]["time"], "%Y-%m-%d %H:%M:%S"))
        a["adopted_pid"] = pid
        ev(st, f"接手正在跑的 {n}（pid {pid}）")
        return watch(st, n, rec, a, Adopted(pid), t0)
    R.wait_gpu(R.load_state())
    R.guard_code()
    k = len(rec["attempts"]) + 1
    a = {"before": resources(), "stdout": os.path.join(LOGS, f"{n}.try{k}.stdout")}
    rec["attempts"].append(a)
    cmd = [sys.executable, "-u", "run.py", *COMMON, *TRAIN, *gextra(cond, seed), "-c", os.path.join(NC, n)]
    a["cmd"], t0 = " ".join(cmd), time.time()
    ev(st, f"START {n} try{k}")
    return watch(st, n, rec, a, popen(cmd, a["stdout"]), t0)


def watch(st, n, rec, a, p, t0):
    run_dir, why, peak = None, None, 0
    while p.poll() is None:
        time.sleep(20)
        run_dir = run_dir or R.newest_run_dir(n, t0)
        u = sh("nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits").splitlines()
        peak = max([peak] + [int(x) for x in u if x.strip().isdigit()])
        early = [x for x in train_log(run_dir) if x[0] in (1000, 2000)] if run_dir else []
        if len(early) == 2 and all(x[2] <= R.DIVERGE_ACC for x in early):
            why = "diverged"
        elif time.time() > KILL_TRAIN:
            why = "timeout"
        if why:
            os.killpg(p.pid, signal.SIGTERM)
            p.wait()
            break
    run_dir = run_dir or R.newest_run_dir(n, t0)
    a.update(rc=p.returncode, train_s=round(time.time() - t0), gpu_peak_used_mib=peak, run_dir=run_dir, after=resources())
    rec["run_dir"] = run_dir
    if why:
        rec["status"] = why
        return rec
    if p.returncode != 0 or not run_dir or len(vals(run_dir)) != 10 \
            or not os.path.exists(os.path.join(run_dir, "fully_trained.pt")):
        a["tail"] = open(a["stdout"]).read().splitlines()[-30:]
        m = re.search(r"non-finite loss at iteration (\d+)", open(a["stdout"]).read())
        rec["status"] = "diverged" if m and int(m.group(1)) <= 2000 else "failed"
        return rec
    rec["status"] = "trained"
    return rec


def pure_test(st, cond, seed):
    n = gname(cond, seed)
    rec = st["groups"][n]
    it, bv = best_of(vals(rec["run_dir"]))
    rec.update(best_iter=it, best_val=bv)
    ck = os.path.join(rec["run_dir"], f"checkpoint{it}.pt")
    nval = "0"
    if it == 10000:
        tmp = os.path.join(NC, f"{n}_wrap")
        os.makedirs(tmp, exist_ok=True)
        ck = os.path.join(tmp, "checkpoint10000.pt")
        torch.save({"model_state_dict": torch.load(os.path.join(rec["run_dir"], "fully_trained.pt"), map_location="cpu",
                                                  weights_only=False)}, ck)
        nval = "5000"
    evd = os.path.join(NC, f"{n}_puretest")
    out = os.path.join(LOGS, f"{n}.puretest.stdout")
    t0 = time.time()
    ev(st, f"純評估 {n} checkpoint {it}")
    p = popen([sys.executable, "-u", "run.py", *COMMON, *TRAIN[:0], "--training_iterations", "10000",
               "--num_val_tasks", nval, "--num_test_tasks", "10000", *gextra(cond, seed), "-m", ck, "-c", evd], out)
    while p.poll() is None:
        time.sleep(10)
        if time.time() > LIMIT + 600:
            os.killpg(p.pid, signal.SIGTERM)
            p.wait()
    rec["eval_s"] = round(time.time() - t0)
    f = sorted(glob.glob(os.path.join(evd, "*", f"eval_test_{it}.npz")), key=os.path.getmtime)
    if p.returncode != 0 or not f or len(np.load(f[-1])["accuracy"]) != 10000:
        rec["test_error"] = f"exit {p.returncode}"
        return
    rec["test_npz"] = f[-1]
    if it == 10000:
        g = glob.glob(os.path.join(os.path.dirname(f[-1]), "eval_val_10000.npz"))
        if g:
            rec["rewrap_val"] = float(np.load(g[0])["accuracy"].mean() * 100)


def run_group(st, cond, seed):
    n = gname(cond, seed)
    rec = train(st, cond, seed)
    if rec["status"] == "failed" and time.time() + DEFAULT_EST < LIMIT:
        ev(st, f"{n} 失敗，重跑一次")
        rec = train(st, cond, seed)
    if rec["status"] == "trained":
        save(st)
        pure_test(st, cond, seed)
        rec["status"] = "ok"
    rec["end"] = now()
    ev(st, f"END {n} → {rec['status']} best_val={rec.get('best_val')}@{rec.get('best_iter')} test={'ok' if rec.get('test_npz') else rec.get('test_error')}")


def done(st, cond):
    """{seed: best_val − 同 seed 參照 best_val}"""
    out = {}
    for s in (42, 43, 44):
        r = st["groups"].get(gname(cond, s))
        if r and r["status"] == "ok":
            out[s] = r["best_val"] - ref_best(s)[1]
    return out


def rule(d):
    return "可能較好" if d >= 1.0 else "較差" if d <= -1.0 else "看不出差別"


def est(st):
    ds = [r["attempts"][-1]["train_s"] + r.get("eval_s", 0) for r in st["groups"].values() if r["status"] == "ok"]
    return max(ds) if ds else DEFAULT_EST


def next_job(st):
    started = {n for n, r in st["groups"].items() if r["status"]}     # 中途中斷（status None）視為未開始
    for c in CONDS:
        if gname(c, 42) not in started:
            return c, 42
    cand = []
    for c in CONDS:
        d = done(st, c)
        if 42 not in d:
            continue
        m = float(np.mean(list(d.values())))
        todo = [s for s in (43, 44) if gname(c, s) not in started]
        if todo and rule(m) != "較差":
            cand.append((c, len(d), m, todo[0]))
    better = [x for x in cand if rule(x[2]) == "可能較好"]
    if better:
        c = min(better, key=lambda x: (x[1], -x[2]))
        return c[0], c[3]
    if cand:
        c = min(cand, key=lambda x: abs(1.0 - x[2]))
        return c[0], c[3]
    return None


def fmt(x):
    x = np.asarray(x, float) * 100
    return f"{x.mean():.2f} ± {1.96 * x.std() / np.sqrt(len(x)):.2f}"


def fmtd(x):
    x = np.asarray(x, float) * 100
    return f"{x.mean():+.2f} ± {1.96 * x.std() / np.sqrt(len(x)):.2f}"


def temps():
    rows = []
    for d in sorted(glob.glob(os.path.join(NC, "cos_*"))):
        if d.endswith(("_wrap", "_puretest")):
            continue
        for rd in sorted(glob.glob(d + "/*")):
            t = {int(i): float(v) for i, v in re.findall(r"\[logit_scale\] iter (\d+) value (\S+)",
                                                        open(os.path.join(rd, "log.txt")).read())}
            rows.append((os.path.basename(d), [t.get(i) for i in (1000, 5000, 10000)]))
    return rows


def report(st):
    try:
        _report(st)
    except Exception:               # 報告出錯不能讓訓練停掉
        import traceback
        traceback.print_exc()


def _report(st):
    L = ["# 1202 階段結論（由 night_1202.py 自動產生；最後更新 %s）" % now(), "", "## 1. 結論（Q1–Q3）", ""]

    def line(c, label):
        d = done(st, c)
        if not d:
            r = [x for x in st["groups"].values() if x["cond"] == c]
            return f"{label}：沒有完成的組（{[x['status'] for x in r] or '未開始'}），無結論。"
        m = float(np.mean(list(d.values())))
        pre = "初步（1 個 seed）" if len(d) == 1 else f"{len(d)} 個 seed"
        return (f"{label}：和 cos_lr3e-4 同 seed 的最高 val 差 = " + "、".join(f"s{s} {x:+.2f}" for s, x in d.items()) +
                f" pp，平均 **{m:+.2f} pp** → 規則「**{rule(m)}**」（{pre}）。")
    L += ["- **Q1 輔助 loss**：" + line("aux2.5", "aux 2.5"), "  " + line("aux7.5", "aux 7.5"),
          "- **Q2 學習率 1e-4**：" + line("lr1e-4", "lr 1e-4"),
          "- **Q3 可學溫度**：有持續改變。初始 10；cos 3e-4 三個 seed 第 1000／5000／10000 步約 13.4／22.5／24.8，"
          "cos 1e-3 約 15.9／28.8／32.8。開跑前已完成的 cosine 組，這三個時間點全部單調上升；讀自 log，沒有為此訓練新組。",
          "", "（判斷規則：同 seed 最高 val 差 >= +1.0 pp 可能較好；<= −1.0 較差；其間看不出差別。只有 1 個 seed 一律為初步。）", ""]
    L += ["## 2. 這一輪跑了哪些組", "", "| 組 | 狀態 | 最高 val（步） | 訓練時間 | 純評估時間 | 顯存峰值 |", "|---|---|---|---|---|---|"]
    for n, r in st["groups"].items():
        a = r["attempts"][-1] if r["attempts"] else {}
        L.append(f"| {n} | {r['status'] or '進行中'} | " + (f"{r['best_val']:.2f}（{r['best_iter']}）" if "best_val" in r else "") +
                 f" | {a.get('train_s', '')} s | {r.get('eval_s', '')} s | {a.get('gpu_peak_used_mib', '')} MiB |")
    L += ["", "待做（時間不夠或依規則未跑）：" + (("；".join(st["todo"])) if st["todo"] else "（無）"), ""]
    L += ["## 3. 各組結果與同 seed 配對（test 只供參考，不參與判斷）", "",
          "| 組 | 最高 val | 檢查點 | 參照 cos_lr3e-4 最高 val（步） | val 差 | 純評估 test | 參照 test（自己最高 val 點） | test 逐題配對差 |",
          "|---|---|---|---|---|---|---|---|"]
    for n, r in st["groups"].items():
        if r["status"] != "ok":
            continue
        s = r["seed"]
        ri, rv = ref_best(s)
        ref = np.load(os.path.join(ref_run(s), f"eval_test_{ri}.npz"))
        t, pd, extra = "—", "—", ""
        if r.get("test_npz"):
            z = np.load(r["test_npz"])
            t = fmt(z["accuracy"])
            same = all(np.array_equal(z[k], ref[k]) for k in ("support_names", "query_names", "batch_class_list"))
            pd = fmtd(z["accuracy"] - ref["accuracy"]) if same else "題目不同，不配對"
        if "rewrap_val" in r:
            extra = f"（用 fully_trained.pt 重評 val {r['rewrap_val']:.2f}）"
        vv = vals(r["run_dir"])[r["best_iter"]]
        L.append(f"| {n} | {fmt(vv)} | {r['best_iter']}{extra} | {rv:.2f}（{ri}） | {r['best_val'] - rv:+.2f} | {t} | {fmt(ref['accuracy'])} | {pd} |")
    L += ["", "### 各組 val（每 1000 步）", "", "| 組 | " + " | ".join(map(str, ITERS)) + " |", "|---|" + "---|" * 10]
    st0 = R.load_state()["groups"]
    for n, rd in [(REF[s], ref_run(s)) for s in (42, 43, 44)] + [(n, r["run_dir"]) for n, r in st["groups"].items() if r.get("run_dir")]:
        v = vals(rd)
        L.append(f"| {n} | " + " | ".join(f"{v[i].mean() * 100:.2f}" if i in v else "—" for i in ITERS) + " |")
    L += ["", "先前用錯誤比例跑的 aux 組（保留、照實記錄，不能回答「輔助 loss 有沒有用」）：",
          "", "| 組 | 最高 val（步） | 同 seed cos_lr3e-4 最高 val | 差 |", "|---|---|---|---|"]
    for s in (42, 43, 44):
        for w in ("0.1", "0.3"):
            g = st0.get(f"cos_lr3e-4_s{s}_aux{w}")
            if g and g["status"] == "ok":
                L.append(f"| cos_lr3e-4_s{s}_aux{w} | {g['best_val']:.2f}（{g['best_iter']}） | {ref_best(s)[1]:.2f} | {g['best_val'] - ref_best(s)[1]:+.2f} |")
    L += ["", "## 4. Q3 溫度（exp(log_logit_scale)，讀自 log；初始 10）", "", "| 組 | 1000 | 5000 | 10000 |", "|---|---|---|---|"]
    for n, t in temps():
        L.append(f"| {n} | " + " | ".join("—" if x is None else f"{x:.2f}" for x in t) + " |")
    L += ["", "## 5. 事件", ""] + [f"- {e}" for e in st["events"]]
    open(REPORT, "w").write("\n".join(L) + "\n")
    p = os.path.join(NOTES, "進度_1128.md")
    s = open(p).read().split("\n# 夜間加跑")[0].rstrip() if os.path.exists(p) else ""
    run = [n for n, r in st["groups"].items() if r["status"] is None]
    s += "\n\n# 夜間加跑（night_1202.py，最後更新 %s）\n\n" % now()
    s += f"- 正在跑：{run or '無'}；每組估 {est(st) / 3600:.2f} h；最晚 07:20 前要能做完才開始下一組\n"
    s += "- 已完成：" + "、".join(f"{n}({r['status']})" for n, r in st["groups"].items() if r["status"]) + "\n"
    s += f"- 報告：{REPORT}\n" + "\n".join(f"- {e}" for e in st["events"][-12:]) + "\n"
    open(p, "w").write(s)


def push(st, tail=""):
    k = sum(r["status"] == "ok" for r in st["groups"].values())
    bad = sum(r["status"] in ("failed", "diverged", "timeout") for r in st["groups"].values())
    ok = publish(f"夜間自動更新，已完成 {k} 組" + (f"，另 {bad} 組失敗／發散／逾時" if bad else "") + tail)
    ev(st, "報告已推到 GitHub" if ok else "報告推送失敗（已記錄，下一組結束時再試）")


def main():
    st = load()
    for n, r in st["groups"].items():          # 前一個 driver 停在訓練完、純評估之前
        if r["status"] == "trained":
            pure_test(st, r["cond"], r["seed"])
            r["status"], r["end"] = "ok", now()
            report(st)
            push(st)
    ev(st, f"夜間 driver 啟動 HEAD={sh('git', 'rev-parse', 'HEAD')}")
    while True:
        j = next_job(st)
        if not j:
            ev(st, "沒有依規則需要再跑的組")
            break
        if time.time() + est(st) * 1.03 > LIMIT:
            st["todo"] = [f"{gname(*j)}（時間不夠，預估 {est(st) / 3600:.2f} h）"]
            ev(st, f"時間不夠，不開始 {gname(*j)}")
            break
        st["groups"].setdefault(gname(*j), {"cond": j[0], "seed": j[1], "attempts": [], "status": None})
        report(st)
        run_group(st, *j)
        report(st)
        push(st)
    ev(st, "夜間 driver 結束")
    report(st)
    push(st, "，driver 已結束")


if __name__ == "__main__":
    {"run": main, "report": lambda: report(load())}[sys.argv[1]]()
