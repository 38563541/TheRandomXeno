"""把 1202_階段結論.md 加上產生時間、複製進 repo、在 exp/1128-recipe-grid 上 commit 並 push（不 force、不合併）。
  python publish_1202.py            立即發布
  python publish_1202.py --fallback 等到 12-02 07:50；遠端還沒有這個檔案才發布（收尾沒有人處理時的保險）
push 失敗：錯誤訊息附加到報告所在資料夾的 1128/publish_error.log，報告本身不動。"""
import os, re, shutil, subprocess, sys, time
REPO = os.path.expanduser("~/Documents/work/trx")
SRC = os.path.expanduser("~/Documents/work/trx_lab_notes/notes/1202_階段結論.md")
REL = "experiments/1128_recipe_grid/1202_階段結論.md"
ERR = os.path.expanduser("~/Documents/work/trx_lab_notes/notes/1128/publish_error.log")
BR = "exp/1128-recipe-grid"


def git(*a):
    return subprocess.run(["git", *a], cwd=REPO, capture_output=True, text=True)


def fail(msg):
    open(ERR, "a").write(f"{time.strftime('%F %T')} {msg}\n")
    raise SystemExit("[FAIL] " + msg)


if "--fallback" in sys.argv:
    time.sleep(max(0, time.mktime(time.strptime("2026-12-02 07:50:00", "%Y-%m-%d %H:%M:%S")) - time.time()))
    git("fetch", "origin", BR)
    if git("cat-file", "-e", f"origin/{BR}:{REL}").returncode == 0:
        print("已經發布過")
        sys.exit(0)
if git("branch", "--show-current").stdout.strip() != BR:
    fail("目前不在 " + BR)
s = re.sub(r"\A產生時間：.*\n+", "", open(SRC).read())
open(SRC, "w").write(f"產生時間：{time.strftime('%Y-%m-%d %H:%M')}\n\n" + s)
shutil.copy2(SRC, os.path.join(REPO, REL))
git("add", "--", REL)
c = git("commit", "-m", "1128: 1202 階段結論報告\n\nCo-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>", "--", REL)
if c.returncode:
    fail("commit: " + c.stdout + c.stderr)
for i in range(4):
    p = git("push", "origin", BR)
    if p.returncode == 0:
        print("pushed", git("rev-parse", "HEAD").stdout.strip())
        sys.exit(0)
    time.sleep(2 ** (i + 1))
fail("push: " + p.stderr)
