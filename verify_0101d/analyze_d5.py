"""0101d supplement: D5 (original TRX settings, SSv2-Small 5-shot, s42). Rules fixed beforehand: D5 >= 57.6 (59.1 - 1.5) = paper reproduced;
D5 - T(5-shot, TRX distance only): >= +1.0 our training conditions or distance hurt, <= -1.0 they help, else no visible difference.
Error of the difference: two independent samples (episodes not assumed equal)."""
import ast, glob, math, os, sys
os.chdir(sys.argv[1] if len(sys.argv)>1 else os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
def get(p):
    for f in glob.glob(p):
        r=[(i,list(ast.literal_eval(l).values())[0]) for i,l in enumerate(open(f),1) if l.startswith("{'") and "'accuracy'" in l]
        if r: return r[-1][1]["accuracy"],r[-1][1]["confidence"],f,r[-1][0]
d,t=get("logs/0101d_ssv2_D5_*.log"),get("logs/0101d_ssv2_T_5shot_*.log")
if not d: print("D5: 沒有結果 -> 未量測"); sys.exit()
print(f"- D5: test {d[0]:.3f} ± {d[1]:.3f} (`{d[2]}` line {d[3]}); vs 論文 59.1：{d[0]-59.1:+.3f} -> {'重現論文' if d[0]>=57.6 else '沒有重現論文（< 57.6）'}")
if not t: print("- T 5-shot 沒有結果 -> D5 − T 未量測"); sys.exit()
x=d[0]-t[0]; print(f"- D5 − T = {d[0]:.3f} − {t[0]:.3f} = {x:+.3f}, 95% CI ±{math.hypot(d[1],t[1]):.3f}（獨立樣本）-> {'我們的訓練條件或距離算法在 SSv2 5-shot 上有害' if x>=1 else '我們的訓練條件或距離算法有幫助' if x<=-1 else '看不出差別'}（初步，單 seed）")
