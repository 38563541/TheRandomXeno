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
        s_vs_per_query = None
        if getattr(self, "intra", None) is not None:   # 1208/1224 --hybrid_rel: relation on the values only (keys untouched)
            queries_vs = self.intra(queries_vs)
            support_set_vs = self.intra(support_set_vs)
            queries_vs, s_vs_per_query = self.inter(queries_vs, support_set_vs)   # (nq,T,d), (nq,ns,T,d)
        
        # apply norms where necessary
        mh_support_set_ks = self.norm_k(support_set_ks)
        mh_queries_ks = self.norm_k(queries_ks)
        mh_support_set_vs = support_set_vs
        mh_queries_vs = queries_vs
        if getattr(self.args, "trx_norm_v", False):   # 1211 --trx_norm_v: use the defined-but-unused norm_v on the values (support and query)
            mh_support_set_vs = self.norm_v(support_set_vs)
            mh_queries_vs = self.norm_v(queries_vs)
        
        unique_labels = torch.unique(support_labels)

        # init tensor to hold distances between every support tuple and every target tuple
        all_distances_tensor = torch.zeros(n_queries, self.args.way).cuda()

        for label_idx, c in enumerate(unique_labels):
        
            # select keys and values for just this class
            class_k = torch.index_select(mh_support_set_ks, 0, self._extract_class_indices(support_labels, c))
            class_v = torch.index_select(mh_support_set_vs, 0, self._extract_class_indices(support_labels, c))
            if s_vs_per_query is not None:   # 1208: per-query support values (nq,k,T,d); matmul below broadcasts over nq
                class_v = s_vs_per_query[:, self._extract_class_indices(support_labels, c)]
            k_bs = class_k.shape[0]

            class_scores = torch.matmul(mh_queries_ks.unsqueeze(1), class_k.transpose(-2,-1)) / math.sqrt(self.args.trans_linear_out_dim)

            # reshape etc. to apply a softmax for each query tuple
            class_scores = class_scores.permute(0,2,1,3)
            class_scores = class_scores.reshape(n_queries, self.tuples_len, -1)
            class_scores = [self.class_softmax(class_scores[i]) for i in range(n_queries)]
            class_scores = torch.cat(class_scores)
            class_scores = class_scores.reshape(n_queries, self.tuples_len, -1, self.tuples_len)
            class_scores = class_scores.permute(0,2,1,3)
            
            # get query specific class prototype         
            query_prototype = torch.matmul(class_scores, class_v)
            query_prototype = torch.sum(query_prototype, dim=1)
            
            # calculate distances from queries to query-specific class prototypes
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

    def forward(self, support_set, support_labels, queries):
        unique_labels = torch.unique(support_labels)
        q_set = self._make_tuple_set(queries)       # B1 order: queries first, then support
        posmean = getattr(self.args, "dagg_pool", "pooled") == "position_mean"
        if posmean:
            s_pre = self._embed_tuples(support_set)   # 1213: pre-LayerNorm support tuples (same dropout/RNG use as the pooled path)
        else:
            s_set = self._make_tuple_set(support_set)
        all_distances_tensor = torch.zeros(q_set.shape[0], self.args.way, device=q_set.device, dtype=q_set.dtype)
        if posmean:
            # 1213 --dagg_pool position_mean: per class, mean over its K videos at each tuple position (pre-LayerNorm) -> (T, D); the class
            # means are stacked and LayerNorm-ed in ONE call (same op/shape as the pooled path when K = 1) -> (n_classes, T, D)
            class_means = torch.stack([torch.index_select(s_pre, 0, TemporalCrossTransformer._extract_class_indices(support_labels, c)).mean(0)
                                       for c in unique_labels], 0)
            class_tuples = self.norm(class_means)
        if getattr(self, "intra", None) is not None:   # 1208/1224 --hybrid_rel: B4 (stage2_model.py @ 91cd128, relation_level=tuple); pooled only
            if posmean:
                raise ValueError("--hybrid_rel is not supported with --dagg_pool position_mean")
            q_set = self.intra(q_set)
            s_set = self.intra(s_set)
            q_set, s_set_per_query = self.inter(q_set, s_set)   # (nq,T,d), (nq,ns,T,d)
            tau = getattr(self.args, "logit_temp", 1.0); cos = getattr(self.args, "dagg_distance", "l2_tau") == "cos_temp"
            for c in unique_labels:
                idx = TemporalCrossTransformer._extract_class_indices(support_labels, c)
                class_s_pq = s_set_per_query[:, idx, :, :]
                for qi in range(q_set.shape[0]):           # B4 loops over queries (support differs per query)
                    if cos:   # 1224: cos_temp (logit = -d; the learnable scale is applied in CNN_TRX)
                        d = pool_hausdorff_cosine(q_set[qi].unsqueeze(0), class_s_pq[qi])
                        all_distances_tensor[qi, c.long()] = (-d)[0]
                    else:
                        d = pool_hausdorff_bidirectional(q_set[qi].unsqueeze(0), class_s_pq[qi], chunk_s=self.support_chunk)
                        all_distances_tensor[qi, c.long()] = (-d if tau == 1.0 else -d / tau)[0]
            return {"logits": all_distances_tensor}
        for label_idx, c in enumerate(unique_labels):
            idx = TemporalCrossTransformer._extract_class_indices(support_labels, c)
            if posmean:
                class_s = class_tuples[label_idx:label_idx + 1]   # (1, T, D): the class's T position-mean tuples
            else:
                class_s = torch.index_select(s_set, 0, idx)
            if getattr(self.args, "dagg_distance", "l2_tau") == "cos_temp":   # 1216: cosine distance, logit = -d (scale applied in CNN_TRX)
                if getattr(self.args, "dagg_pool", "pooled") == "per_video_mean":
                    dist = torch.stack([pool_hausdorff_cosine(q_set, class_s[k:k + 1]) for k in range(class_s.shape[0])], 0).mean(0)
                else:
                    dist = pool_hausdorff_cosine(q_set, class_s)
                all_distances_tensor[:, c.long()] = -dist
                continue
            if getattr(self.args, "dagg_pool", "pooled") == "per_video_mean":
                # 1211 --dagg_pool per_video_mean: Hausdorff between the query and EACH support video of the class, then mean over the K videos
                dist = torch.stack([pool_hausdorff_bidirectional(q_set, class_s[k:k + 1], chunk_s=self.support_chunk)
                                    for k in range(class_s.shape[0])], 0).mean(0)
            else:
                dist = pool_hausdorff_bidirectional(q_set, class_s, chunk_s=self.support_chunk)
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


class IntraRelation(nn.Module):
    """1208 --hybrid_rel: verbatim from TheRandomXeno relation/intra_relation.py @ 91cd128 (B4, intra_depth 1).
    One Transformer encoder block over each video's tuple sequence: MHSA -> Add&Norm -> FFN(4x, GELU) -> Add&Norm."""

    def __init__(self, dim, num_heads=8):
        super().__init__()
        assert dim % num_heads == 0, f"IntraRelation: dim ({dim}) must be divisible by num_heads ({num_heads})"
        self.attn = nn.MultiheadAttention(dim, num_heads, batch_first=True)
        self.norm1 = nn.LayerNorm(dim)
        self.ffn = nn.Sequential(nn.Linear(dim, dim * 4), nn.GELU(), nn.Linear(dim * 4, dim))
        self.norm2 = nn.LayerNorm(dim)

    def forward(self, x):
        attn_out, _ = self.attn(x, x, x)
        x = self.norm1(x + attn_out)
        x = self.norm2(x + self.ffn(x))
        return x


class TrueHyRSMInterRelation(nn.Module):
    """1208 --hybrid_rel: verbatim from TheRandomXeno relation/true_hyrsm_inter_relation.py @ 91cd128 (B4 inter_style=true_hyrsm).
    Per query: mean-pool every video over its tuples -> self-attention over [all supports + this query] -> ReLU ->
    expand-concat with the tuple features -> 1x1 Conv1d (2d -> d). Returns query (nq,T,d) and per-query support (nq,ns,T,d)."""

    def __init__(self, dim, num_heads=8):
        super().__init__()
        assert dim % num_heads == 0
        self.attn = nn.MultiheadAttention(dim, num_heads, dropout=0.05, batch_first=True)
        self.conv = nn.Conv1d(dim * 2, dim, kernel_size=1)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, query_x, support_x):
        nq, T, dim = query_x.shape
        ns = support_x.shape[0]
        q_pooled = query_x.mean(dim=1)
        s_pooled = support_x.mean(dim=1)
        s_pooled_exp = s_pooled.unsqueeze(0).expand(nq, -1, -1)
        q_pooled_exp = q_pooled.unsqueeze(1)
        feature_in = torch.cat([s_pooled_exp, q_pooled_exp], dim=1)
        attended, _ = self.attn(feature_in, feature_in, feature_in)
        feature_in = self.relu(attended)
        s_inter = feature_in[:, :ns, :]
        q_inter = feature_in[:, -1, :]
        q_inter_exp = q_inter.unsqueeze(1).expand(-1, T, -1)
        query_cat = torch.cat([query_x, q_inter_exp], dim=2)
        enhanced_query = self.conv(query_cat.permute(0, 2, 1)).permute(0, 2, 1)
        s_x_exp = support_x.unsqueeze(0).expand(nq, -1, -1, -1)
        s_inter_exp = s_inter.unsqueeze(2).expand(-1, -1, T, -1)
        support_cat = torch.cat([s_x_exp, s_inter_exp], dim=3)
        support_flat = support_cat.reshape(nq * ns, T, dim * 2)
        enhanced_s_flat = self.conv(support_flat.permute(0, 2, 1)).permute(0, 2, 1)
        enhanced_support = enhanced_s_flat.reshape(nq, ns, T, dim)
        return enhanced_query, enhanced_support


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

        if getattr(self.args, "hybrid_rel", False):
            # 1208 --hybrid_rel: one B4 relation (intra + true_hyrsm inter) per cardinality head, dim = trans_linear_out_dim.
            # Built inside fork_rng so the CPU RNG after __init__ (-> DataLoader episodes) equals the no-relation model.
            if _pure:
                raise ValueError("--hybrid_rel is not supported with --delayed_agg_pure")
            with torch.random.fork_rng(devices=[]):
                for t in self.transformers:
                    t.intra = IntraRelation(self.args.trans_linear_out_dim, 8)
                    t.inter = TrueHyRSMInterRelation(self.args.trans_linear_out_dim, 8)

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





