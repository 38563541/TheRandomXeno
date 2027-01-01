"""0101d: CPU torch RNG state after building each model (same --seed 42), with/without --reseed_after_init. Decides the DataLoader's episodes."""
import argparse, hashlib, os, sys, random, numpy as np, torch
sys.path.insert(0,os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); torch.Tensor.cuda=lambda s,*a,**k:s
import model as M
B=dict(method="resnet50",trans_linear_in_dim=2048,trans_linear_out_dim=1152,way=5,shot=1,query_per_class=5,trans_dropout=0.1,seq_len=8,img_size=224,num_gpus=1,grad_ckpt=True,logit_temp=1.0)
O=dict(delayed_agg=True,dagg_distance="cos_temp",temp_set=[2])
for n,k in (("TRX ts23",dict(temp_set=[2,3])),("T TRX+cos ts23",dict(temp_set=[2,3],trx_cos_temp=True)),("O ours ts2",O),("O5 position_mean ts2",dict(O,dagg_pool="position_mean")),("G merged ts2",dict(O,dagg_support_mean=True)),("M video mean ts2",dict(O,dagg_video_mean=True))):
    random.seed(42);np.random.seed(42);torch.manual_seed(42); M.CNN_TRX(argparse.Namespace(**{**B,**k})); print(f"{n:24s}", hashlib.sha1(torch.get_rng_state().numpy().tobytes()).hexdigest()[:10], torch.randint(0,10**9,(1,)).item())
