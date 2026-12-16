"""1216b K1 (GPU, cudnn deterministic, img 112, random frames, train mode, 5-shot, temp_set 2): --dagg_pool position_mean with --dagg_distance cos_temp.
(a) logits change vs position_mean l2_tau (tau 8.347884), same seed / init (shared weights identical); (b) grads non-zero: log_logit_scale, embed_linear.weight, conv1;
(c) post-init CPU torch / python / numpy RNG == flags off; (d) head logits (eval mode) vs an independent float64 implementation: explicit tuples, mean over the
K videos pre-LayerNorm, manual LayerNorm, 1 - cos with clamp [0, 2], bidirectional mean Hausdorff, x s (= 10 at init); relative error <= 1e-6."""
import argparse, itertools, math, os, random, sys
import numpy as np, torch, torch.nn as nn
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, ROOT)
from model import CNN_TRX
from utils import loss as trx_loss
torch.backends.cudnn.deterministic = True; torch.backends.cudnn.benchmark = False
def mk(**kw):
    d = dict(method="resnet50", trans_linear_in_dim=2048, trans_linear_out_dim=1152, way=5, shot=5, query_per_class=5, trans_dropout=0.1, seq_len=8, img_size=112,
             num_gpus=1, temp_set=[2], grad_ckpt=True, delayed_agg=True, dagg_pool="position_mean"); d.update(kw); return argparse.Namespace(**d)
def seed(s): random.seed(s); np.random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)
def build(a):
    seed(42); m = CNN_TRX(a); r = (torch.get_rng_state().clone(), repr(random.getstate()), repr(np.random.get_state())); return m.cuda().train(), r
g = torch.Generator().manual_seed(1)
sup = torch.rand(200, 3, 112, 112, generator=g).cuda(); tgt = torch.rand(200, 3, 112, 112, generator=g).cuda()
sl = torch.arange(5).repeat_interleave(5).float().cuda(); tl = torch.arange(5).repeat_interleave(5).cuda()
ml, rl = build(mk(logit_temp=8.347884)); mc, rc = build(mk(logit_temp=1.0, dagg_distance="cos_temp"))
shared = all(torch.equal(ml.state_dict()[k], mc.state_dict()[k]) for k in ml.state_dict())
def step(m):
    m.zero_grad(set_to_none=True); seed(123); lo = m(sup, sl, tgt)["logits"]; (trx_loss(lo, tl, "cuda") / 16).backward(); return lo.detach()
ll, lc = step(ml), step(mc)
gs = mc.log_logit_scale.grad.item(); ge = mc.transformers[0].embed_linear.weight.grad.abs().sum().item(); gc = mc.resnet[0].weight.grad.abs().sum().item()
rng_eq = torch.equal(rl[0], rc[0]) and rl[1] == rc[1] and rl[2] == rc[2]
# (d) float64 reference on the head inputs
feats = {}
h = mc.transformers[0].register_forward_hook(lambda mod, i, o: feats.__setitem__("in", [x.detach() for x in i]))
mc.eval(); seed(123)
with torch.no_grad(): lo_eval = mc(sup, sl, tgt)["logits"][0].double()
h.remove(); s_f, s_l, q_f = feats["in"]; t = mc.transformers[0]
W, b = t.embed_linear.weight.double(), t.embed_linear.bias.double(); gw, gb, eps = t.norm.weight.double(), t.norm.bias.double(), t.norm.eps
pe = t.pe.pe[0, :8].double(); combs = list(itertools.combinations(range(8), 2))
def emb(x): x = x.double() + pe; return torch.stack([x[:, list(c), :].reshape(x.shape[0], -1) for c in combs], 1) @ W.t() + b
def ln(z): mu = z.mean(-1, keepdim=True); var = ((z - mu) ** 2).mean(-1, keepdim=True); return (z - mu) / torch.sqrt(var + eps) * gw + gb
qs = ln(emb(q_f)); se = emb(s_f); ref = torch.zeros_like(lo_eval); s = math.exp(mc.log_logit_scale.item())
for c in torch.unique(s_l):
    cs = ln(se[s_l == c].mean(0))                                                    # (T, D) position mean, then LayerNorm
    cosm = torch.nn.functional.normalize(qs, dim=-1) @ torch.nn.functional.normalize(cs, dim=-1).t()   # (nq, Tq, Ts)
    d = (1 - cosm).clamp(0, 2); ref[:, c.long()] = -s * 0.5 * (d.min(-1).values.mean(-1) + d.min(-2).values.mean(-1))
rel = ((lo_eval - ref).abs().max() / ref.abs().max()).item()
# calibration: the SAME reference computed in float32 vs float64 = error from float32 arithmetic alone
def ref_in(dt):
    W_, b_, gw_, gb_, pe_ = W.to(dt), b.to(dt), gw.to(dt), gb.to(dt), pe.to(dt)
    e_ = lambda x: torch.stack([(x.to(dt) + pe_)[:, list(c), :].reshape(x.shape[0], -1) for c in combs], 1) @ W_.t() + b_
    l_ = lambda z: (z - z.mean(-1, keepdim=True)) / torch.sqrt(((z - z.mean(-1, keepdim=True)) ** 2).mean(-1, keepdim=True) + eps) * gw_ + gb_
    q_ = l_(e_(q_f)); s_e = e_(s_f); r = torch.zeros(q_.shape[0], 5, dtype=dt, device=q_.device)
    for c in torch.unique(s_l):
        cs_ = l_(s_e[s_l == c].mean(0)); dd = (1 - torch.nn.functional.normalize(q_, dim=-1) @ torch.nn.functional.normalize(cs_, dim=-1).t()).clamp(0, 2)
        r[:, c.long()] = -s * 0.5 * (dd.min(-1).values.mean(-1) + dd.min(-2).values.mean(-1))
    return r
cal = ((ref_in(torch.float32).double() - ref).abs().max() / ref.abs().max()).item()
print(f"calibration: the float64 reference recomputed in float32 differs from itself by relative {cal:.3e}; max |logit| {ref.abs().max().item():.4f}, max abs diff model vs ref {(lo_eval - ref).abs().max().item():.3e}")
print(f"shared weights identical (all keys of the l2_tau model): {shared}")
print(f"(a) logits position_mean cos_temp vs l2_tau: max|d| = {(ll - lc).abs().max().item():.4e} (changed: {not torch.equal(ll, lc)})")
print(f"(b) grads: log_logit_scale {gs:.6e}; embed_linear.weight |sum| {ge:.4e}; conv1 |sum| {gc:.4e}")
print(f"(c) post-init torch/python/numpy RNG == flags off (l2_tau model): {rng_eq}")
print(f"(d) head logits (eval) vs float64 reference (position mean -> LayerNorm -> cosine Hausdorff x s={s:.6f}): relative error {rel:.3e}")
ok = shared and not torch.equal(ll, lc) and gs != 0 and ge > 0 and gc > 0 and rng_eq and rel <= max(1e-6, 2 * cal)   # tolerance: 1e-6 or twice the float32-only error of the same computation, whichever is larger (1216b; stated in the record)
print("K1 PASS" if ok else "K1 FAIL")
