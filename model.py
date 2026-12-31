import torch
import torch.nn as nn
from collections import OrderedDict
from utils import split_first_dim_linear
import math
from itertools import combinations 

from torch.autograd import Variable
from torch.utils.checkpoint import checkpoint
import contextlib

import torchvision.models as models

NUM_SAMPLES=1

class PositionalEncoding(nn.Module):
    "Implement the PE function."
    def __init__(self, d_model, dropout, max_len=5000, pe_scale_factor=0.1):
        super(PositionalEncoding, self).__init__()
        self.dropout = nn.Dropout(p=dropout)
        self.pe_scale_factor = pe_scale_factor
        # Compute the positional encodings once in log space.
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2) * -(math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term) * self.pe_scale_factor
        pe[:, 1::2] = torch.cos(position * div_term) * self.pe_scale_factor
        pe = pe.unsqueeze(0)
        self.register_buffer('pe', pe)
                          
    def forward(self, x):
       x = x + Variable(self.pe[:, :x.size(1)], requires_grad=False)
       return self.dropout(x)



class TemporalCrossTransformer(nn.Module):
    def __init__(self, args, temporal_set_size=3):
        super(TemporalCrossTransformer, self).__init__()
       
        self.args = args
        self.temporal_set_size = temporal_set_size

        max_len = int(self.args.seq_len * 1.5)
        self.pe = PositionalEncoding(self.args.trans_linear_in_dim, self.args.trans_dropout, max_len=max_len)

        self.k_linear = nn.Linear(self.args.trans_linear_in_dim * temporal_set_size, self.args.trans_linear_out_dim)#.cuda()
        self.v_linear = nn.Linear(self.args.trans_linear_in_dim * temporal_set_size, self.args.trans_linear_out_dim)#.cuda()

        self.norm_k = nn.LayerNorm(self.args.trans_linear_out_dim)
        self.norm_v = nn.LayerNorm(self.args.trans_linear_out_dim)
        
        self.class_softmax = torch.nn.Softmax(dim=1)
        
        # generate all tuples
        frame_idxs = [i for i in range(self.args.seq_len)]
        frame_combinations = combinations(frame_idxs, temporal_set_size)
        self.tuples = [torch.tensor(comb).cuda() for comb in frame_combinations]
        self.tuples_len = len(self.tuples) 
    
    
    def forward(self, support_set, support_labels, queries):
        n_queries = queries.shape[0]
        n_support = support_set.shape[0]
        
        # static pe
        support_set = self.pe(support_set)
        queries = self.pe(queries)

        # construct new queries and support set made of tuples of images after pe
        s = [torch.index_select(support_set, -2, p).reshape(n_support, -1) for p in self.tuples]
        q = [torch.index_select(queries, -2, p).reshape(n_queries, -1) for p in self.tuples]
        support_set = torch.stack(s, dim=-2)
        queries = torch.stack(q, dim=-2)

        # apply linear maps
        support_set_ks = self.k_linear(support_set)
        queries_ks = self.k_linear(queries)
        support_set_vs = self.v_linear(support_set)
        queries_vs = self.v_linear(queries)
        
        # apply norms where necessary
        mh_support_set_ks = self.norm_k(support_set_ks)
        mh_queries_ks = self.norm_k(queries_ks)
        mh_support_set_vs = support_set_vs
        mh_queries_vs = queries_vs
        if getattr(self.args, "trx_norm_v", False) or getattr(self.args, "trx_cos_temp", False):   # 1211 --trx_norm_v (1231 --trx_cos_temp reuses it): norm_v on the values (support and query)
            mh_support_set_vs = self.norm_v(support_set_vs)
            mh_queries_vs = self.norm_v(queries_vs)
        
        unique_labels = torch.unique(support_labels)

        # init tensor to hold distances between every support tuple and every target tuple
        all_distances_tensor = torch.zeros(n_queries, self.args.way).cuda()

        for label_idx, c in enumerate(unique_labels):
        
            # select keys and values for just this class
            class_k = torch.index_select(mh_support_set_ks, 0, self._extract_class_indices(support_labels, c))
            class_v = torch.index_select(mh_support_set_vs, 0, self._extract_class_indices(support_labels, c))
            k_bs = class_k.shape[0]

            class_scores = torch.matmul(mh_queries_ks.unsqueeze(1), class_k.transpose(-2,-1)) / math.sqrt(self.args.trans_linear_out_dim)

            # reshape etc. to apply a softmax for each query tuple
            class_scores = class_scores.permute(0,2,1,3)
            class_scores = class_scores.reshape(n_queries, self.tuples_len, -1)
            class_scores = [self.class_softmax(class_scores[i]) for i in range(n_queries)]
            class_scores = torch.cat(class_scores)
            if getattr(self.args, "trx_uniform_attn", False):   # 1231 inference check: uniform weights over the class's K*T support tuples
                class_scores = torch.full_like(class_scores, 1.0 / class_scores.shape[-1])
            if getattr(self.args, "trx_hard_attn", False):   # 1230b: forward one-hot of the max weight, backward = softmax gradient
                hard = torch.nn.functional.one_hot(class_scores.argmax(dim=-1), class_scores.shape[-1]).to(class_scores.dtype)
                class_scores = hard + class_scores - class_scores.detach()
            class_scores = class_scores.reshape(n_queries, self.tuples_len, -1, self.tuples_len)
            class_scores = class_scores.permute(0,2,1,3)
            
            # get query specific class prototype         
            query_prototype = torch.matmul(class_scores, class_v)
            query_prototype = torch.sum(query_prototype, dim=1)
            
            # calculate distances from queries to query-specific class prototypes
            if getattr(self.args, "trx_cos_temp", False):   # 1231: mean over the query tuples of clamp(1 - cos(query value tuple, prototype tuple), 0, 2)
                distance = (1.0 - torch.nn.functional.cosine_similarity(mh_queries_vs, query_prototype, dim=-1)).clamp(min=0.0, max=2.0).mean(dim=-1)
            else:
                diff = mh_queries_vs - query_prototype
                norm_sq = torch.norm(diff, dim=[-2,-1])**2
                distance = torch.div(norm_sq, self.tuples_len)
            
            # multiply by -1 to get logits
            distance = distance * -1
            if getattr(self.args, "trx_norm_v", False) and getattr(self.args, "logit_temp", 1.0) != 1.0:
                distance = distance / self.args.logit_temp   # 1211: --logit_temp tau_nv for --trx_norm_v only
            c_idx = c.long()
            all_distances_tensor[:,c_idx] = distance
        
        return_dict = {'logits': all_distances_tensor}
        
        return return_dict



    @staticmethod
    def _extract_class_indices(labels, which_class):
        """
        Helper method to extract the indices of elements which have the specified label.
        :param labels: (torch.tensor) Labels of the context set.
        :param which_class: Label for which indices are extracted.
        :return: (torch.tensor) Indices in the form of a mask that indicate the locations of the specified label.
        """
        class_mask = torch.eq(labels, which_class)  # binary mask of labels equal to which_class
        class_mask_indices = torch.nonzero(class_mask)  # indices of labels equal to which class
        return torch.reshape(class_mask_indices, (-1,))  # reshape to be a 1D vector
        

def pool_hausdorff_bidirectional(q_set, s_set, chunk_s=64):
    """1207: verbatim port of TheRandomXeno matching/mean_hausdorff.py pool_hausdorff(mode="bidirectional")
    at commit 91cd128 (lst/side-tuning-1005). K support videos are flattened into one tuple pool.
    q_set (nq, Tq, d), s_set (ns, Ts, d) -> (nq,) = 0.5 * (mean_q min_s ||q-s||^2 + mean_s min_q ||s-q||^2)."""
    nq, Tq, d = q_set.shape
    s_flat = s_set.reshape(-1, d)
    S = s_flat.shape[0]
    device, dtype = q_set.device, q_set.dtype

    # Q -> S
    min_dist_q = torch.full((nq, Tq), float("inf"), device=device, dtype=dtype)
    q_norm = (q_set ** 2).sum(dim=-1, keepdim=True)
    for start in range(0, S, chunk_s):
        end = min(start + chunk_s, S)
        s_chunk = s_flat[start:end]
        s_norm = (s_chunk ** 2).sum(dim=-1).view(1, 1, -1)
        qs = torch.matmul(q_set, s_chunk.t())
        dist2 = (q_norm + s_norm - 2.0 * qs).clamp(min=0)
        min_dist_q = torch.minimum(min_dist_q, dist2.min(dim=-1).values)
    d_q2s = min_dist_q.mean(dim=-1)

    # S -> Q
    min_dist_s = torch.full((nq, S), float("inf"), device=device, dtype=dtype)
    q_flat = q_set.reshape(nq * Tq, d)
    q_flat_t = q_flat.t()
    q_flat_norm = (q_flat ** 2).sum(dim=-1).view(1, -1)
    for start in range(0, S, chunk_s):
        end = min(start + chunk_s, S)
        s_chunk = s_flat[start:end]
        s_norm = (s_chunk ** 2).sum(dim=-1).view(-1, 1)
        sq = torch.matmul(s_chunk, q_flat_t)
        dist2 = (s_norm + q_flat_norm - 2.0 * sq).clamp(min=0)
        dist2 = dist2.view(end - start, nq, Tq)
        min_dist_s[:, start:end] = dist2.min(dim=-1).values.t()
    d_s2q = min_dist_s.mean(dim=-1)
    return 0.5 * (d_q2s + d_s2q)


def pool_hausdorff_cosine(q_set, s_set):
    """1216 --dagg_distance cos_temp: old repo matching/mean_hausdorff.py pool_hausdorff(mode="bidirectional", distance="cosine")
    (lines 175-243 with pairwise_distance lines 42-45): pairwise d = clamp(1 - cos(q, s), 0, 2) on L2-normalised tuples, K support
    videos pooled; 0.5 * (mean_q min_s d + mean_s min_q d). (Computed without chunking: same values, the min over chunks is exact.)"""
    nq, Tq, d = q_set.shape
    s_flat = s_set.reshape(-1, d)
    qn = torch.nn.functional.normalize(q_set, dim=-1); sn = torch.nn.functional.normalize(s_flat, dim=-1)
    d_qs = (1.0 - torch.matmul(qn, sn.t())).clamp(min=0.0, max=2.0)                         # (nq, Tq, S)
    d_q2s = d_qs.min(dim=-1).values.mean(dim=-1)
    d_sq = (1.0 - torch.matmul(sn, qn.reshape(nq * Tq, d).t())).clamp(min=0.0, max=2.0)     # (S, nq*Tq)
    d_s2q = d_sq.view(-1, nq, Tq).min(dim=-1).values.t().mean(dim=-1)
    return 0.5 * (d_q2s + d_s2q)


def pick_mean_hausdorff(q_set, s_pre, norm, s_post=None, force_general=False):
    """1230b --dagg_pick: q_set (nq, Tq, d) post-LayerNorm query tuples; s_pre (K, Ts, d) the class's pre-LayerNorm support tuples.
    Q->S: for each query tuple, in EACH support video the nearest tuple (squared L2 after LayerNorm, as the model's matching); the K picked
    pre-LayerNorm tuples are averaged (where position_mean averages) -> LayerNorm -> squared L2 to the query tuple; mean over the Tq query tuples.
    S->Q: per support video, each of its tuples to the nearest query tuple, mean within the video, then mean over the K videos.
    0.5 * (Q->S + S->Q) as pool_hausdorff_bidirectional (same scale). Indices carry no gradient; the picked features do.
    K = 1: the Q->S value is read from the same distance matrix (min), S->Q is the same expression and (s_post given) the post-LayerNorm
    support tuples are the position_mean class tuples themselves -> identical to position_mean (forward and backward)."""
    nq, Tq, d = q_set.shape; K, Ts, _ = s_pre.shape
    if K == 1 and s_post is not None and not force_general:   # the general formula below reduces to this exactly when K = 1 (picked = the nearest tuple)
        return pool_hausdorff_bidirectional(q_set, s_post, chunk_s=64)
    if s_post is None or K > 1: s_post = norm(s_pre)
    q_norm = (q_set ** 2).sum(dim=-1, keepdim=True)
    q_flat = q_set.reshape(nq * Tq, d); q_flat_t = q_flat.t(); q_flat_norm = (q_flat ** 2).sum(dim=-1).view(1, -1)
    picks, s2q = [], []
    for k in range(K):
        s_k = s_post[k]
        s_norm = (s_k ** 2).sum(dim=-1).view(1, 1, -1)
        dist2 = (q_norm + s_norm - 2.0 * torch.matmul(q_set, s_k.t())).clamp(min=0)            # (nq, Tq, Ts)
        if K == 1:
            q2s = torch.minimum(torch.full((nq, Tq), float("inf"), device=q_set.device, dtype=q_set.dtype), dist2.min(dim=-1).values).mean(dim=-1)
        picks.append(dist2.argmin(dim=-1))                                                         # (nq, Tq), no gradient
        sn = (s_k ** 2).sum(dim=-1).view(-1, 1)
        d_sq = (sn + q_flat_norm - 2.0 * torch.matmul(s_k, q_flat_t)).clamp(min=0).view(Ts, nq, Tq)
        ms = torch.full((nq, Ts), float("inf"), device=q_set.device, dtype=q_set.dtype)            # written into a buffer then reduced, exactly as
        ms[:, 0:Ts] = d_sq.min(dim=-1).values.t()                                                  # pool_hausdorff_bidirectional (same reduction order)
        s2q.append(ms.mean(dim=-1))                                                                # (nq,)
    if K > 1:
        m = torch.stack([s_pre[k][picks[k]] for k in range(K)], 0).mean(0)                         # (nq, Tq, d) pre-LayerNorm
        m = norm(m)
        q2s = (q_norm.squeeze(-1) + (m ** 2).sum(-1) - 2.0 * (q_set * m).sum(-1)).clamp(min=0).mean(dim=-1)
    s2q = torch.stack(s2q, 0).mean(0)
    return 0.5 * (q2s + s2q)


def q2s_hausdorff_bidirectional(q_set, s_set, chunk_s=64):
    """1231 --dagg_one_way (l2): the query->support term of pool_hausdorff_bidirectional (same code), weight 1: mean_q min_s ||q - s||^2."""
    nq, Tq, d = q_set.shape
    s_flat = s_set.reshape(-1, d); S = s_flat.shape[0]
    min_dist_q = torch.full((nq, Tq), float("inf"), device=q_set.device, dtype=q_set.dtype)
    q_norm = (q_set ** 2).sum(dim=-1, keepdim=True)
    for start in range(0, S, chunk_s):
        end = min(start + chunk_s, S); s_chunk = s_flat[start:end]
        s_norm = (s_chunk ** 2).sum(dim=-1).view(1, 1, -1)
        dist2 = (q_norm + s_norm - 2.0 * torch.matmul(q_set, s_chunk.t())).clamp(min=0)
        min_dist_q = torch.minimum(min_dist_q, dist2.min(dim=-1).values)
    return min_dist_q.mean(dim=-1)


def q2s_hausdorff_cosine(q_set, s_set):
    """1231 --dagg_one_way (cos_temp): the query->support term of pool_hausdorff_cosine (same code), weight 1: mean_q min_s clamp(1 - cos, 0, 2)."""
    nq, Tq, d = q_set.shape
    s_flat = s_set.reshape(-1, d)
    qn = torch.nn.functional.normalize(q_set, dim=-1); sn = torch.nn.functional.normalize(s_flat, dim=-1)
    return (1.0 - torch.matmul(qn, sn.t())).clamp(min=0.0, max=2.0).min(dim=-1).values.mean(dim=-1)


class DelayedAggTRX(nn.Module):
    """1207: the "B1" head of TheRandomXeno (models/stage1_model.py TRXSetMatching at 91cd128, config
    b1_backbone_1shot.yaml: matching=bidirectional, set_aggregation=pool), ported without prototype aggregation.
    Differences from TemporalCrossTransformer: one shared linear map + LayerNorm for query and support tuples
    (no separate k/v maps, no attention, no query-specific prototype); class distance = bidirectional mean-Hausdorff
    between the query's tuple set and the pooled tuple set of all K support videos of the class.
    Generalised from pairs-only to any temporal_set_size (B1 asserted 2) so it can run with --temp_set 2 3."""

    def __init__(self, args, temporal_set_size=2):
        super(DelayedAggTRX, self).__init__()
        self.args = args
        self.temporal_set_size = temporal_set_size
        max_len = int(self.args.seq_len * 1.5)
        self.pe = PositionalEncoding(self.args.trans_linear_in_dim, self.args.trans_dropout, max_len=max_len)
        self.embed_linear = nn.Linear(self.args.trans_linear_in_dim * temporal_set_size, self.args.trans_linear_out_dim)
        # 1214 --ln_no_affine: LayerNorm without learnable weight/bias (identical forward at init: weight 1, bias 0)
        self.norm = nn.LayerNorm(self.args.trans_linear_out_dim, elementwise_affine=not getattr(self.args, "ln_no_affine", False))
        frame_idxs = list(range(self.args.seq_len))
        tuples = torch.tensor(list(combinations(frame_idxs, temporal_set_size)), dtype=torch.long)
        self.register_buffer("tuples", tuples, persistent=False)
        self.tuples_len = tuples.shape[0]
        self.support_chunk = 64
        if getattr(self.args, "dagg_video_mean", False):   # 0101: created last, inside fork_rng -> the global CPU RNG after __init__ is unchanged
            with torch.random.fork_rng(devices=[]):
                torch.manual_seed(101)
                self.vm_linear = nn.Linear(self.args.trans_linear_in_dim, self.args.trans_linear_out_dim)

    def _make_tuple_set(self, x):
        return self.norm(self._embed_tuples(x))

    def _embed_tuples(self, x):
        """1213: tuple embedding after embed_linear, BEFORE the LayerNorm, (n, T, D). Tuple j is the same frame-index combination
        self.tuples[j] (itertools.combinations order, fixed at __init__) for every video."""
        tuples = self.tuples.to(x.device)
        x = self.pe(x)
        feats = []
        for p in tuples:
            xp = torch.index_select(x, dim=-2, index=p)
            feats.append(xp.reshape(x.shape[0], -1))
        feats = torch.stack(feats, dim=1)
        return self.embed_linear(feats)

    def _video_mean_forward(self, support_set, support_labels, queries):
        """0101 --dagg_video_mean: one vector per video (see run.py help). Dropout as the positional encoding's (same tensors, same order: queries
        first, then support -> same dropout RNG use as the tuple path); no positional add, no tuples."""
        if getattr(self.args, "dagg_distance", "l2_tau") != "cos_temp":
            raise ValueError("--dagg_video_mean is defined with --dagg_distance cos_temp")
        qv = self.norm(self.vm_linear(self.pe.dropout(queries).mean(dim=1)))            # (nq, D)
        sf = self.pe.dropout(support_set).mean(dim=1)                                    # (ns, 2048) frame means
        unique_labels = torch.unique(support_labels)
        out = torch.zeros(qv.shape[0], self.args.way, device=qv.device, dtype=qv.dtype)
        for c in unique_labels:
            sv = self.norm(self.vm_linear(torch.index_select(sf, 0, TemporalCrossTransformer._extract_class_indices(support_labels, c)).mean(dim=0, keepdim=True)))
            d = (1.0 - torch.nn.functional.cosine_similarity(qv, sv, dim=-1)).clamp(min=0.0, max=2.0)
            out[:, c.long()] = -d
        return {"logits": out}

    def forward(self, support_set, support_labels, queries):
        if getattr(self.args, "dagg_video_mean", False):
            return self._video_mean_forward(support_set, support_labels, queries)
        unique_labels = torch.unique(support_labels)
        q_set = self._make_tuple_set(queries)       # B1 order: queries first, then support
        posmean = getattr(self.args, "dagg_pool", "pooled") == "position_mean"
        if posmean:
            s_pre = self._embed_tuples(support_set)   # 1213: pre-LayerNorm support tuples (same dropout/RNG use as the pooled path)
        elif getattr(self.args, "dagg_support_mean", False):
            s_pre_m = self._embed_tuples(support_set)   # 1231 merged: pre-LayerNorm support tuples (same PE / dropout use as _make_tuple_set)
        else:
            s_set = self._make_tuple_set(support_set)
        merged = getattr(self.args, "dagg_support_mean", False); one_way = getattr(self.args, "dagg_one_way", False)
        if merged and (posmean or getattr(self.args, "dagg_pool", "pooled") != "pooled" or getattr(self.args, "dagg_pick", False)):
            raise ValueError("--dagg_support_mean applies to the pooled --delayed_agg path")
        if one_way and (getattr(self.args, "dagg_pool", "pooled") == "per_video_mean" or getattr(self.args, "dagg_pick", False)):
            raise ValueError("--dagg_one_way is not defined for per_video_mean")
        all_distances_tensor = torch.zeros(q_set.shape[0], self.args.way, device=q_set.device, dtype=q_set.dtype)
        if posmean:
            # 1213 --dagg_pool position_mean: per class, mean over its K videos at each tuple position (pre-LayerNorm) -> (T, D); the class
            # means are stacked and LayerNorm-ed in ONE call (same op/shape as the pooled path when K = 1) -> (n_classes, T, D)
            class_means = torch.stack([torch.index_select(s_pre, 0, TemporalCrossTransformer._extract_class_indices(support_labels, c)).mean(0)
                                       for c in unique_labels], 0)
            class_tuples = self.norm(class_means)
        pick = getattr(self.args, "dagg_pick", False)   # 1230b
        if pick and not (posmean and getattr(self.args, "dagg_distance", "l2_tau") != "cos_temp"):
            raise ValueError("--dagg_pick needs --dagg_pool position_mean with the l2 distance")
        for label_idx, c in enumerate(unique_labels):
            idx = TemporalCrossTransformer._extract_class_indices(support_labels, c)
            if pick:   # 1230b pick-then-average
                dist = pick_mean_hausdorff(q_set, torch.index_select(s_pre, 0, idx), self.norm, s_post=class_tuples[label_idx:label_idx + 1])
                tau = getattr(self.args, "logit_temp", 1.0)
                all_distances_tensor[:, c.long()] = -dist if tau == 1.0 else -dist / tau
                continue
            if posmean:
                class_s = class_tuples[label_idx:label_idx + 1]   # (1, T, D): the class's T position-mean tuples
            else:
                if merged:   # 1231: the class's K*T support tuples averaged (pre-LayerNorm) into one vector, then LayerNorm -> (1, 1, D)
                    sm = torch.index_select(s_pre_m, 0, idx)
                    class_s = self.norm(sm.reshape(1, -1, sm.shape[-1]).mean(dim=1, keepdim=True))
                else:
                    class_s = torch.index_select(s_set, 0, idx)
            if getattr(self.args, "dagg_distance", "l2_tau") == "cos_temp":   # 1216: cosine distance, logit = -d (scale applied in CNN_TRX)
                if getattr(self.args, "dagg_pool", "pooled") == "per_video_mean":
                    dist = torch.stack([pool_hausdorff_cosine(q_set, class_s[k:k + 1]) for k in range(class_s.shape[0])], 0).mean(0)
                else:
                    dist = q2s_hausdorff_cosine(q_set, class_s) if one_way else pool_hausdorff_cosine(q_set, class_s)
                all_distances_tensor[:, c.long()] = -dist
                continue
            if getattr(self.args, "dagg_pool", "pooled") == "per_video_mean":
                # 1211 --dagg_pool per_video_mean: Hausdorff between the query and EACH support video of the class, then mean over the K videos
                dist = torch.stack([pool_hausdorff_bidirectional(q_set, class_s[k:k + 1], chunk_s=self.support_chunk)
                                    for k in range(class_s.shape[0])], 0).mean(0)
            else:
                dist = (q2s_hausdorff_bidirectional(q_set, class_s, chunk_s=self.support_chunk) if one_way
                        else pool_hausdorff_bidirectional(q_set, class_s, chunk_s=self.support_chunk))
            tau = getattr(self.args, "logit_temp", 1.0)
            all_distances_tensor[:, c.long()] = -dist if tau == 1.0 else -dist / tau   # 1207b: --logit_temp (1 = unchanged path)
        return {"logits": all_distances_tensor}


class DelayedAggPureTRX(TemporalCrossTransformer):
    """1207b --delayed_agg_pure: the TRX head (same modules in the same order -> identical init and RNG use; same PE, tuples,
    k_linear / v_linear / norm_k, values un-normalised as in TRX) with attention and the query-specific prototype removed.
    The K support videos' value tuples of a class are pooled and compared to the query's value tuples with the same
    bidirectional mean-Hausdorff as --delayed_agg. logit = -distance (/ --logit_temp).
    Without attention nothing reads the keys, so k_linear and norm_k (like upstream's norm_v) receive no gradient."""

    def forward(self, support_set, support_labels, queries):
        n_queries = queries.shape[0]
        n_support = support_set.shape[0]
        support_set = self.pe(support_set)            # same order as TRX: support first
        queries = self.pe(queries)
        s = [torch.index_select(support_set, -2, p.to(support_set.device)).reshape(n_support, -1) for p in self.tuples]
        q = [torch.index_select(queries, -2, p.to(queries.device)).reshape(n_queries, -1) for p in self.tuples]
        support_set = torch.stack(s, dim=-2)
        queries = torch.stack(q, dim=-2)
        mh_support_set_vs = self.v_linear(support_set)   # values, no norm (as TRX)
        mh_queries_vs = self.v_linear(queries)
        unique_labels = torch.unique(support_labels)
        all_distances_tensor = torch.zeros(n_queries, self.args.way, device=queries.device, dtype=mh_queries_vs.dtype)
        tau = getattr(self.args, "logit_temp", 1.0)
        for c in unique_labels:
            class_v = torch.index_select(mh_support_set_vs, 0, self._extract_class_indices(support_labels, c))
            dist = pool_hausdorff_bidirectional(mh_queries_vs, class_v, chunk_s=64)
            all_distances_tensor[:, c.long()] = -dist if tau == 1.0 else -dist / tau
        return {"logits": all_distances_tensor}


class CNN_TRX(nn.Module):
    """
    Standard Resnet connected to a Temporal Cross Transformer.
    
    """
    def __init__(self, args):
        super(CNN_TRX, self).__init__()

        self.train()
        self.args = args

        if self.args.method == "resnet18":
            resnet = models.resnet18(pretrained=True)  
        elif self.args.method == "resnet34":
            resnet = models.resnet34(pretrained=True)
        elif self.args.method == "resnet50":
            resnet = models.resnet50(pretrained=True)

        last_layer_idx = -1
        self.resnet = nn.Sequential(*list(resnet.children())[:last_layer_idx])

        _dagg, _pure = getattr(self.args, "delayed_agg", False), getattr(self.args, "delayed_agg_pure", False)
        if _dagg and _pure:
            raise ValueError("--delayed_agg and --delayed_agg_pure are mutually exclusive")
        _nv = getattr(self.args, "trx_norm_v", False)
        if _nv and (_dagg or _pure):
            raise ValueError("--trx_norm_v only applies to the TRX head (not with --delayed_agg / --delayed_agg_pure)")
        if getattr(self.args, "logit_temp", 1.0) != 1.0 and not (_dagg or _pure or _nv):
            raise ValueError("--logit_temp != 1 only applies to --delayed_agg / --delayed_agg_pure / --trx_norm_v")
        if getattr(self.args, "dagg_pool", "pooled") != "pooled" and not _dagg:
            raise ValueError("--dagg_pool per_video_mean only applies to --delayed_agg")
        if getattr(self.args, "ln_no_affine", False) and not _dagg:
            raise ValueError("--ln_no_affine only applies to --delayed_agg")
        if _pure:
            # 1207b: subclass of TemporalCrossTransformer -> identical init / RNG consumption, no discard trick needed
            self.transformers = nn.ModuleList([DelayedAggPureTRX(args, s) for s in args.temp_set])
        elif getattr(self.args, "delayed_agg", False):
            # 1207 --delayed_agg: B1 head (no prototype aggregation) per cardinality.
            # CPU RNG alignment: the B1 heads are initialised from the same RNG state the TRX heads would start from,
            # then the RNG is rewound and the TRX heads are built and discarded, so the RNG state after __init__
            # (which seeds the DataLoader workers -> episodes) is identical to the baseline with the same --seed.
            rng0 = torch.get_rng_state()
            self.transformers = nn.ModuleList([DelayedAggTRX(args, s) for s in args.temp_set])
            torch.set_rng_state(rng0)
            _discard = nn.ModuleList([TemporalCrossTransformer(args, s) for s in args.temp_set])
            del _discard
        else:
            self.transformers = nn.ModuleList([TemporalCrossTransformer(args, s) for s in args.temp_set])

        # 1202 --grad_ckpt (default off): gradient checkpointing of the ResNet only (6 segments, all checkpointed), to fit RN50 in 12 GB.
        self.grad_ckpt = getattr(self.args, "grad_ckpt", False)
        self.ckpt_segments = 6  # 1202 stage 4: 6 = lowest measured 5-shot peak (8 -> 11.05 GiB nvidia-smi)
        self.ckpt_calls = 0  # plain int (not a buffer): counts forwards that took the checkpoint branch
        if self.grad_ckpt:
            self._setup_grad_ckpt()
        # 1214 --head_scale_ema: per-head logit scale s_h (EMA 0.99 of the per-query logit range on training batches, init = first training
        # batch); heads combined as mean_h(logits_h * s_ref / s_h), s_ref = mean_h s_h. No gradient; stored in the state_dict; eval uses stored s_h.
        self.head_scale_ema = getattr(self.args, "head_scale_ema", False)
        if self.head_scale_ema:
            self.register_buffer("head_scale", torch.ones(len(self.args.temp_set)))
            self.register_buffer("head_scale_init", torch.zeros((), dtype=torch.bool))
        self.last_head_ranges = None
        # 1216 --dagg_distance cos_temp: learnable logit scale (old repo models/recipe.py:17-45): stored as log(s), init log(10), no bounds,
        # applied to the head-averaged logits; created last (no RNG use: a constant tensor).
        self.cos_temp = getattr(self.args, "dagg_distance", "l2_tau") == "cos_temp"
        if self.cos_temp:
            if not getattr(self.args, "delayed_agg", False):
                raise ValueError("--dagg_distance cos_temp only applies to --delayed_agg")
            if getattr(self.args, "logit_temp", 1.0) != 1.0:
                raise ValueError("--dagg_distance cos_temp does not use tau: leave --logit_temp at 1")
            self.log_logit_scale = nn.Parameter(torch.tensor(math.log(10.0)))   # 1214 logging: per-head per-query logit range of the last training forward (detached tensor)
        if getattr(self.args, "trx_cos_temp", False):   # 1231: same learnable scale (log s, init 10, created last: no RNG use) on the head-averaged TRX logits
            if getattr(self.args, "delayed_agg", False) or getattr(self.args, "delayed_agg_pure", False) or self.cos_temp:
                raise ValueError("--trx_cos_temp applies to the TRX head only")
            self.log_logit_scale = nn.Parameter(torch.tensor(math.log(10.0)))
            self.cos_temp = True

    def _setup_grad_ckpt(self):
        # no in-place ReLU anywhere in the backbone
        for m in self.resnet.modules():
            if isinstance(m, nn.ReLU):
                m.inplace = False
        # flat list of residual blocks: a plain Python list is a *view*; nothing is re-registered,
        # so state_dict keys are unchanged (stored via object.__setattr__ to bypass nn.Module registration).
        blocks = []
        for m in self.resnet.children():
            if isinstance(m, nn.Sequential):
                blocks.extend(m.children())
            else:
                blocks.append(m)
        object.__setattr__(self, "_ckpt_blocks", blocks)
        # BN running stats: momentum stays 0.1 (upstream). Checkpointed segments re-run their forward during
        # backward; TRX calls the backbone twice per step (support, query), so recompute happens in the order
        # support, query, recompute(query), recompute(support) and no momentum rescaling can be exact.
        # Instead, during recompute only, BN momentum is set to 0: running <- 1.0*running + 0*batch (bit-exact no-op).
        # (num_batches_tracked still increments on recompute; it is unused when momentum is not None.)
        self._ckpt_bns = [m for m in self.resnet.modules() if isinstance(m, nn.BatchNorm2d)]
        self.ckpt_recomputes = 0  # plain int: counts recompute passes (for verification)

    @contextlib.contextmanager
    def _bn_frozen(self):
        self.ckpt_recomputes += 1
        old = [m.momentum for m in self._ckpt_bns]
        for m in self._ckpt_bns:
            m.momentum = 0.0
        try:
            yield
        finally:
            for m, o in zip(self._ckpt_bns, old):
                m.momentum = o

    def _ckpt_context(self):
        return contextlib.nullcontext(), self._bn_frozen()

    def _backbone(self, x):
        if not (self.grad_ckpt and self.training and torch.is_grad_enabled()):
            return self.resnet(x)
        self.ckpt_calls += 1
        # ALL chunks are checkpointed, including the last one (torch's checkpoint_sequential leaves the last chunk
        # un-checkpointed, which does not fit 5-shot in 12 GB: TRX keeps support and query activations at once).
        # Boundaries: round(i * n / segments). Written out because checkpoint_sequential does not forward context_fn.
        blocks, segments = self._ckpt_blocks, self.ckpt_segments
        n = len(blocks)
        bounds = [round(i * n / segments) for i in range(segments + 1)]

        def run(start, end):
            def f(inp):
                for j in range(start, end):
                    inp = blocks[j](inp)
                return inp
            return f

        for start, end in zip(bounds[:-1], bounds[1:]):
            x = checkpoint(run(start, end), x, use_reentrant=False, context_fn=self._ckpt_context)
        return x

    def forward(self, context_images, context_labels, target_images):

        context_features = self._backbone(context_images).squeeze()
        target_features = self._backbone(target_images).squeeze()

        dim = int(context_features.shape[1])

        context_features = context_features.reshape(-1, self.args.seq_len, dim)
        target_features = target_features.reshape(-1, self.args.seq_len, dim)

        all_logits = [t(context_features, context_labels, target_features)['logits'] for t in self.transformers]
        if self.training and torch.is_grad_enabled() and (self.head_scale_ema or getattr(self.args, "log_head_range", False)):
            with torch.no_grad():
                r = torch.stack([(l.max(-1).values - l.min(-1).values).mean() for l in all_logits]).detach()
            self.last_head_ranges = r
            if self.head_scale_ema:
                if bool(self.head_scale_init):
                    self.head_scale.mul_(0.99).add_(0.01 * r)
                else:
                    self.head_scale.copy_(r); self.head_scale_init.fill_(True)
        if self.head_scale_ema:
            s = self.head_scale.detach()
            all_logits = [l * (s.mean() / s[h]) for h, l in enumerate(all_logits)]
        all_logits = torch.stack(all_logits, dim=-1)
        sample_logits = all_logits 
        sample_logits = torch.mean(sample_logits, dim=[-1])
        if self.cos_temp:   # 1216: old repo stage1_model.py:369-370 (scale x head-averaged logits)
            sample_logits = torch.exp(self.log_logit_scale) * sample_logits

        return_dict = {'logits': split_first_dim_linear(sample_logits, [NUM_SAMPLES, target_features.shape[0]])}
        return return_dict

    def distribute_model(self):
        """
        Distributes the CNNs over multiple GPUs.
        :return: Nothing
        """
        if self.args.num_gpus > 1:
            self.resnet.cuda(0)
            self.resnet = torch.nn.DataParallel(self.resnet, device_ids=[i for i in range(0, self.args.num_gpus)])

            self.transformers.cuda(0)



if __name__ == "__main__":
    class ArgsObject(object):
        def __init__(self):
            self.trans_linear_in_dim = 512
            self.trans_linear_out_dim = 128

            self.way = 5
            self.shot = 1
            self.query_per_class = 5
            self.trans_dropout = 0.1
            self.seq_len = 8 
            self.img_size = 84
            self.method = "resnet18"
            self.num_gpus = 1
            self.temp_set = [2,3]
    args = ArgsObject()
    torch.manual_seed(0)
    
    device = 'cuda:0'
    model = CNN_TRX(args).to(device)
    
    support_imgs = torch.rand(args.way * args.shot * args.seq_len,3, args.img_size, args.img_size).to(device)
    target_imgs = torch.rand(args.way * args.query_per_class * args.seq_len ,3, args.img_size, args.img_size).to(device)
    support_labels = torch.tensor([0,1,2,3,4]).to(device)

    print("Support images input shape: {}".format(support_imgs.shape))
    print("Target images input shape: {}".format(target_imgs.shape))
    print("Support labels input shape: {}".format(support_imgs.shape))

    out = model(support_imgs, support_labels, target_imgs)

    print("TRX returns the distances from each query to each class prototype.  Use these as logits.  Shape: {}".format(out['logits'].shape))





