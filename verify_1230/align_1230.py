"""1230 A: re-run the iteration-10000 test of a finished 5-shot ts 2 run exactly as 1221 B (verify_1202/b_margin_1221.py: Learner from the run's original
args, one training iterator created and discarded, checkpoint10000.pt loaded, test iterator as Learner.test()) and, via a forward pre-hook on the head
(transformers[0], the only head for --temp_set 2), save per query: model logits, task-local label, real class id; per task: the 5 real class ids.
A0: accuracy must equal the run's reported value (and, for position_mean, the re-computed variant (a) must equal the model's logits bitwise).
For a position_mean model (--dagg_pool position_mean) it also computes, from the PRE-LayerNorm support tuples (the tensor that is averaged):
  per class: S_same = mean over the 10 video pairs of the mean cosine at the same tuple position (28 diagonal entries);
             S_diff = mean over the 10 video pairs of the mean cosine at different positions (28*27 off-diagonal entries); align = S_same - S_diff;
  A2 logits: (a) position mean (= model), (b) each support video's 28 positions randomly permuted (torch.Generator seed 1230 + task, CPU) then
             averaged, (c) align-then-average: reference video = argmax_i mean_{j!=i} sim(i, j), sim(i, j) = mean_p max_q cos(v_i[p], v_j[q]);
             for each reference position p, from every other video the tuple with the highest cosine to v_ref[p]; mean of the 5 -> LayerNorm.
  The distance and tau are the model's own (pool_hausdorff_bidirectional, -d / logit_temp).
Usage: python verify_1230/align_1230.py LABEL RUN_STDOUT_LOG CKPT_DIR OUT_NPZ"""
import ast, os, shlex, sys, time
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, ROOT); os.chdir(ROOT)
label, runlog, ckdir, out = sys.argv[1:5]
lines = open(runlog).read().splitlines()
args = shlex.split(lines[2][len("args: "):]); i = args.index("-c"); args[i + 1] = os.path.expanduser(f"~/trx_data/baseline_1202/eval_1230/{label}_{time.strftime('%m%d_%H%M%S')}")
rep = [ast.literal_eval(l)["hmdb"] for l in lines if l.startswith("{'hmdb'")][-1]
sys.argv = ["run.py"] + args
import numpy as np, torch, run, model as M
from utils import aggregate_accuracy
L = run.Learner(); it = iter(L.video_loader); del it
sd = torch.load(os.path.join(ckdir, "checkpoint10000.pt"), map_location=L.device, weights_only=False); assert sd["iteration"] == 10000
L.model.load_state_dict(sd["model_state_dict"]); L.model.eval()
head = L.model.transformers[0]; assert isinstance(head, M.DelayedAggTRX) and len(L.model.transformers) == 1 and not L.model.cos_temp and not L.model.head_scale_ema
POS = getattr(L.args, "dagg_pool", "pooled") == "position_mean"; tau = getattr(L.args, "logit_temp", 1.0)
CAP = {}
head.register_forward_pre_hook(lambda mod, inp: CAP.update(s=inp[0], sl=inp[1], q=inp[2]))
from verify_1230.align_lib_1230 import task_variants
LO, Y, RY, BC, A = [], [], [], [], []
VA, VB, VC, AL, SS, SD, MAXD = [], [], [], [], [], [], 0.0
with torch.no_grad():
    L.video_loader.dataset.train = False
    for n, td in enumerate(L.video_loader):
        if n >= L.args.num_test_tasks: break
        ci, ti, cl, tl, rtl, bcl = L.prepare_task(td); lo = L.model(ci, cl, ti)["logits"]
        A.append(aggregate_accuracy(lo, tl).item()); LO.append(lo[0].float().cpu().numpy()); Y.append(tl.cpu().numpy())
        RY.append(np.array([int(x) for x in rtl])); BC.append(np.array([int(x) for x in bcl]))
        if POS:
            la, lb, lc, al, ssame, sdiff = task_variants(head, CAP["s"], CAP["sl"], CAP["q"], n, L.args.way, tau)
            MAXD = max(MAXD, float((la - lo[0]).abs().max()))
            VA.append(la.float().cpu().numpy()); VB.append(lb.float().cpu().numpy()); VC.append(lc.float().cpu().numpy())
            AL.append(np.array(al)); SS.append(np.array(ssame)); SD.append(np.array(sdiff))
        if n % 1000 == 0: print(f"task {n} running acc {np.mean(A) * 100:.3f}", flush=True)
a = np.array(A); acc, ci95 = a.mean() * 100.0, 196.0 * a.std() / np.sqrt(len(a))
kw = dict(logits=np.stack(LO), labels=np.stack(Y), real_labels=np.stack(RY), batch_classes=np.stack(BC), acc=a)
if POS: kw.update(la=np.stack(VA), lb=np.stack(VB), lc=np.stack(VC), align=np.stack(AL), s_same=np.stack(SS), s_diff=np.stack(SD))
np.savez_compressed(out, **kw)
e1 = acc == rep["accuracy"] and ci95 == rep["confidence"]
print(f"RESULT {label} acc={acc!r} ci={ci95!r} reported={rep['accuracy']!r}/{rep['confidence']!r} A0={'PASS' if e1 and (not POS or MAXD == 0.0) else 'FAIL'}"
      + (f" variant(a) max|diff| vs model {MAXD!r}" if POS else ""), flush=True)
os._exit(0)
