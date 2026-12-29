"""1230 A CPU check (synthetic backbone features, no data): (1) variant (a) == DelayedAggTRX.forward (position_mean) bitwise; (2) S_same / S_diff
and variant (c) vs naive per-element float64 loops; (3) variant (b) with the permutation replaced by identity == (a); (4) global torch RNG untouched."""
import os, sys, types, itertools; sys.path.insert(0, os.getcwd())
import numpy as np, torch, torch.nn.functional as F
torch.set_num_threads(4)
import model as M
from verify_1230 import align_lib_1230 as AL
args = types.SimpleNamespace(trans_linear_in_dim=2048, trans_linear_out_dim=1152, seq_len=8, trans_dropout=0.1, way=5, logit_temp=8.347884,
                             dagg_pool="position_mean", dagg_distance="l2_tau")
torch.manual_seed(0); head = M.DelayedAggTRX(args, 2).eval()
with torch.no_grad(): head.norm.weight.normal_(1, 0.1); head.norm.bias.normal_(0, 0.1)
g = torch.Generator().manual_seed(1)
lab = torch.arange(5).repeat(5)[torch.randperm(25, generator=g)].float()
s = torch.relu(torch.randn(25, 8, 2048, generator=g)); q = torch.relu(torch.randn(5, 8, 2048, generator=g))
ok = True
with torch.no_grad():
    ref = head(s, lab, q)["logits"]
    st = torch.get_rng_state()
    la, lb, lc, al, ss, sd = AL.task_variants(head, s, lab, q, 0, 5, args.logit_temp)
    c4 = torch.equal(st, torch.get_rng_state())
    c1 = torch.equal(la, ref)
    s_pre = head._embed_tuples(s).double(); q_set = head._make_tuple_set(q)
    e_ss = e_sd = 0.0; cms = []
    for ci, c in enumerate(torch.unique(lab)):
        v = s_pre[lab == c]; K, T, _ = v.shape
        def cos(a, b): return float((a @ b) / (a.norm() * b.norm()))
        sm = np.mean([np.mean([cos(v[a][p], v[b][p]) for p in range(T)]) for a, b in itertools.combinations(range(K), 2)])
        sdf = np.mean([np.mean([cos(v[a][p], v[b][r]) for p in range(T) for r in range(T) if p != r]) for a, b in itertools.combinations(range(K), 2)])
        e_ss = max(e_ss, abs(sm - ss[ci])); e_sd = max(e_sd, abs(sdf - sd[ci]))
        cm = torch.tensor([[cos(v[i][p], v[j][r]) for r in range(T)] for i in range(K) for j in range(K) for p in range(T)]).view(K, K, T, T)
        sim = cm.max(-1).values.mean(-1); score = [np.mean([float(sim[i, j]) for j in range(K) if j != i]) for i in range(K)]
        r = int(np.argmax(score)); parts = [v[r]] + [v[j][cm[r, j].argmax(-1)] for j in range(K) if j != r]
        cms.append(torch.stack(parts).mean(0))
    lc_ref = AL.dist_logits(head, q_set, torch.stack(cms).float(), torch.unique(lab), 5, args.logit_temp)
    e_c = float((lc - lc_ref).abs().max())
    # identity permutation -> (b) == (a)
    orig = torch.randperm; torch.randperm = lambda n, generator=None: torch.arange(n)
    lb_id = AL.task_variants(head, s, lab, q, 0, 5, args.logit_temp)[1]; torch.randperm = orig
    c3 = torch.equal(lb_id, la)
print(f"(1) (a) == model forward bitwise: {c1}; (2) S_same max|diff| {e_ss:.2e}, S_diff {e_sd:.2e}, (c) logits max|diff| {e_c:.2e}; (3) identity-perm (b) == (a): {c3}; (4) global RNG untouched: {c4}")
print(f"align values {np.round(al, 4).tolist()}; (b) != (a): {not torch.equal(lb, la)}; (c) != (a): {not torch.equal(lc, la)}")
print("ALIGN CHECK PASS" if (c1 and c3 and c4 and e_ss < 1e-5 and e_sd < 1e-5 and e_c < 1e-3) else "ALIGN CHECK FAIL")
