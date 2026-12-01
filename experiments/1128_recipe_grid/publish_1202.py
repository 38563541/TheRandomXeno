"""發布 1202_階段結論.md：第一行寫產生時間與狀態 → 複製進 repo → 在 exp/1128-recipe-grid commit 並 push（不 force、不合併）。
  publish(status)                   給 night_1202.py 每組結束後呼叫；任何錯誤只記錄、回傳 False，不丟例外、有 timeout
  python publish_1202.py --final    最終版
  python publish_1202.py --fallback 等到 12-02 07:50；遠端的第一行還不是「最終版」就發布當時的版本並註明未經人工核對
失敗訊息：trx_lab_notes/notes/1128/publish_error.log；之後任何一次 push 成功都會一併送出先前沒推成的 commit。"""
import os
import re
import shutil
import subprocess
import sys
import time

REPO = os.path.expanduser("~/Documents/work/trx")
SRC = os.path.expanduser("~/Documents/work/trx_lab_notes/notes/1202_階段結論.md")
REL = "experiments/1128_recipe_grid/1202_階段結論.md"
ERR = os.path.expanduser("~/Documents/work/trx_lab_notes/notes/1128/publish_error.log")
BR = "exp/1128-recipe-grid"


def git(*a, timeout=60):
    env = dict(os.environ, GIT_TERMINAL_PROMPT="0", GIT_SSH_COMMAND="ssh -o BatchMode=yes -o ConnectTimeout=20")
    return subprocess.run(["git", *a], cwd=REPO, capture_output=True, text=True, timeout=timeout, env=env)


def _publish(status):
    if git("branch", "--show-current").stdout.strip() != BR:
        raise RuntimeError("目前不在 " + BR)
    s = re.sub(r"\A產生時間：.*\n+", "", open(SRC).read())
    open(SRC, "w").write(f"產生時間：{time.strftime('%Y-%m-%d %H:%M')}（{status}）\n\n" + s)
    shutil.copy2(SRC, os.path.join(REPO, REL))
    git("add", "--", REL)
    if git("diff", "--cached", "--quiet", "--", REL).returncode:
        c = git("commit", "-m", f"1128: 1202 階段結論（{status}）\n\nCo-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>",
                "--", REL)
        if c.returncode:
            raise RuntimeError("commit: " + c.stdout + c.stderr)
    err = ""
    for i in range(3):
        p = git("push", "origin", f"{BR}:{BR}", timeout=90)
        if p.returncode == 0:
            return git("rev-parse", "--short", "HEAD").stdout.strip()
        err = p.stderr
        time.sleep(3 * (i + 1))
    raise RuntimeError("push: " + err)


def publish(status):
    try:
        h = _publish(status)
        print(f"{time.strftime('%F %T')} 已發布 {h}（{status}）", flush=True)
        return True
    except Exception as e:
        try:
            open(ERR, "a").write(f"{time.strftime('%F %T')} {status}：{e!r}\n")
        except OSError:
            pass
        print(f"{time.strftime('%F %T')} 發布失敗：{e!r}", flush=True)
        return False


if __name__ == "__main__":
    if "--fallback" in sys.argv:
        time.sleep(max(0, time.mktime(time.strptime("2026-12-02 07:50:00", "%Y-%m-%d %H:%M:%S")) - time.time()))
        git("fetch", "origin", BR)
        if "最終版" in git("show", f"origin/{BR}:{REL}").stdout.split("\n")[0]:
            print("最終版已發布")
            sys.exit(0)
        ok = publish("07:50 自動發布，未經人工核對")
    elif "--final" in sys.argv:
        ok = publish("最終版")
    else:
        raise SystemExit(__doc__)
    sys.exit(0 if ok else 1)
