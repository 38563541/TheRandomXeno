"""0101d: judgments (rules fixed beforehand, |diff| >= 1.0; s42 only = preliminary). Paired 95% CI over the 10,000 identical test tasks."""
import glob, os, re, shlex, sys, numpy as np, ast
os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); sel=dict(l.split() for l in open("reports/0101d_selected_lr.txt")) if os.path.exists("reports/0101d_selected_lr.txt") else {}
R={}
for f in sorted(glob.glob("logs/0101d_ssv2_*.log")):
    L=open(f).read().splitlines(); r=[(i,list(ast.literal_eval(l).values())[0]) for i,l in enumerate(L,1) if l.startswith("{'") and "'accuracy'" in l]
    if not r: continue
    a=shlex.split(L[2][6:]); ck=a[a.index("-c")+1]; v={int(m[1]):(float(m[2]),i) for i,l in enumerate(L,1) if (m:=re.match(r"Val \[(\d+)/\d+\]: ([\d.]+)",l))}
    p=f"{ck}/test_task_acc_10000.npy"; R[os.path.basename(f)[11:-4]]=dict(acc=r[-1][1]["accuracy"],ci=r[-1][1]["confidence"],line=r[-1][0],val=v,t=np.load(p) if os.path.exists(p) else None,f=f)
def name(c,sh):
    lr=sel.get("M" if c=="M" else "O"); return f"{c}_{sh}shot_lr{lr}_s42"
for k,d in R.items():
    v=d["val"]; x=f"; val@10000 {v[10000][0]:.2f} (line {v[10000][1]}), val@8000 {v[8000][0]:.2f}, rise {v[10000][0]-v[8000][0]:+.2f}{'  **可能沒訓練夠**' if v[10000][0]-v[8000][0]>=1 else ''}" if 10000 in v and 8000 in v else ""
    print(f"- {k}: test {d['acc']:.3f} ± {d['ci']:.3f} (`{d['f']}` line {d['line']}){x}")
print("selected lr:",sel)
def diff(a,b,txt,yes,no):
    if a not in R or b not in R: return
    x,y=R[a],R[b]; d=x["acc"]-y["acc"]; c=""
    if x["t"] is not None and y["t"] is not None: q=x["t"]-y["t"]; c=f", paired 95% CI ±{196*q.std()/np.sqrt(len(q)):.3f}"
    print(f"- {txt}: {d:+.3f}{c} -> {(yes if d>=1 else no) if yes else '只報告'}")
for sh in (1,5):
    print(f"## {sh}-shot"); diff(name("O",sh),name("M",sh),"O − M","時間資訊有用（初步）","看不出時間資訊有用（初步）"); diff(name("O",sh),name("T",sh),"O − T","我們的比對方式比 TRX 換距離更好（初步）","沒有達到 +1.0"); diff(name("T",sh),name("M",sh),"T − M","","")
    if sh==1: diff(name("O",1),name("G",1),"O − G","保留 support 片段有用（初步）","沒有達到 +1.0")
for k,d in R.items():
    if k.startswith("D_"): print(f"D 重現：{d['acc']:.3f} vs 36.0，差 {d['acc']-36.0:+.3f} -> {'重現' if abs(d['acc']-36)<=1.5 else '沒有重現（差距 > 1.5）'}")
for f in sorted(glob.glob("logs/0101d_shuffle_*.log")):
    for i,l in enumerate(open(f),1):
        if l.startswith("RESULT"): x=float(re.search(r"a-shuffled (\S+)",l)[1]); print(f"- {l.strip()} (`{f}` line {i}) -> {'模型有用到順序' if x>=1 else '沒有達到 +1.0'}")
