"""1230 A: per-task computations shared by align_1230.py (GPU run) and align_check_1230.py (CPU check). See align_1230.py for definitions."""
import numpy as np, torch, torch.nn.functional as F
import model as M

def dist_logits(head, q_set, class_pre, ul, way, tau):
    ct = head.norm(class_pre)
    lo = torch.zeros(q_set.shape[0], way, device=q_set.device, dtype=q_set.dtype)
    for li, c in enumerate(ul):
        d = M.pool_hausdorff_bidirectional(q_set, ct[li:li + 1], chunk_s=head.support_chunk)
        lo[:, c.long()] = -d if tau == 1.0 else -d / tau
    return lo

def task_variants(head, s, sl, q, task_idx, way, tau):
    """-> la, lb, lc (nq, way) and per-class (in torch.unique(sl) order) align, s_same, s_diff lists."""
    ul = torch.unique(sl)
    q_set = head._make_tuple_set(q); s_pre = head._embed_tuples(s)
    groups = [M.TemporalCrossTransformer._extract_class_indices(sl, c) for c in ul]
    la = dist_logits(head, q_set, torch.stack([torch.index_select(s_pre, 0, g).mean(0) for g in groups], 0), ul, way, tau)
    gen = torch.Generator().manual_seed(1230 + task_idx); T = s_pre.shape[1]
    sp = torch.stack([s_pre[k, torch.randperm(T, generator=gen).to(s_pre.device)] for k in range(s_pre.shape[0])], 0)
    lb = dist_logits(head, q_set, torch.stack([torch.index_select(sp, 0, g).mean(0) for g in groups], 0), ul, way, tau)
    cm, al, ssame, sdiff = [], [], [], []
    for g in groups:
        v = torch.index_select(s_pre, 0, g); vn = F.normalize(v, dim=-1); K = v.shape[0]
        C = torch.einsum("ipd,jqd->ijpq", vn, vn)                                   # (K, K, T, T)
        iu = [(a, b) for a in range(K) for b in range(a + 1, K)]
        diag = torch.stack([torch.diagonal(C[a, b]).mean() for a, b in iu]).mean()
        offm = ~torch.eye(T, dtype=torch.bool, device=C.device)
        off = torch.stack([C[a, b][offm].mean() for a, b in iu]).mean()
        ssame.append(float(diag)); sdiff.append(float(off)); al.append(float(diag - off))
        sim = C.max(-1).values.mean(-1)                                             # (K, K): sim(i, j) = mean_p max_q cos
        score = torch.stack([torch.cat([sim[i_, :i_], sim[i_, i_ + 1:]]).mean() for i_ in range(K)])
        r = int(score.argmax()); parts = [v[r]]
        for j in range(K):
            if j != r: parts.append(v[j][C[r, j].argmax(-1)])
        cm.append(torch.stack(parts, 0).mean(0))
    lc = dist_logits(head, q_set, torch.stack(cm, 0), ul, way, tau)
    return la, lb, lc, al, ssame, sdiff
