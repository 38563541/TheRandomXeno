"""0101 step 1: frame-order shuffle at inference. A forward pre-hook on every head permutes each video's 8 frame features (support and query
independently) BEFORE the head's positional encoding / tuples. Permutations come from a private torch.Generator (seed 1010101 + task index, CPU), so
task sampling and model RNG are untouched; all heads of one forward use the same permutations. set(None) = off."""
import torch

class FrameShuffle:
    def __init__(self, model):
        self.ps = self.pq = None
        for t in model.transformers: t.register_forward_pre_hook(self._hook)
    def set_task(self, n_support, n_query, seq_len, task_idx, identity=False):
        if task_idx is None: self.ps = self.pq = None; return
        g = torch.Generator().manual_seed(1010101 + task_idx)
        mk = (lambda: torch.arange(seq_len)) if identity else (lambda: torch.randperm(seq_len, generator=g))
        self.ps = torch.stack([mk() for _ in range(n_support)]); self.pq = torch.stack([mk() for _ in range(n_query)])
    def _hook(self, mod, inp):
        if self.ps is None: return None
        s, sl, q = inp
        ps, pq = self.ps.to(s.device), self.pq.to(q.device)
        return (s[torch.arange(s.shape[0], device=s.device)[:, None], ps], sl, q[torch.arange(q.shape[0], device=q.device)[:, None], pq])
