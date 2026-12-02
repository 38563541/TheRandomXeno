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

        self.transformers = nn.ModuleList([TemporalCrossTransformer(args, s) for s in args.temp_set])

        # 1202 --grad_ckpt (default off): gradient checkpointing of the ResNet only (6 segments, all checkpointed), to fit RN50 in 12 GB.
        self.grad_ckpt = getattr(self.args, "grad_ckpt", False)
        self.ckpt_segments = 6  # 1202 stage 4: 6 = lowest measured 5-shot peak (8 -> 11.05 GiB nvidia-smi)
        self.ckpt_calls = 0  # plain int (not a buffer): counts forwards that took the checkpoint branch
        if self.grad_ckpt:
            self._setup_grad_ckpt()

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
        all_logits = torch.stack(all_logits, dim=-1)
        sample_logits = all_logits 
        sample_logits = torch.mean(sample_logits, dim=[-1])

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





