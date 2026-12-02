"""1202 G4 diagnosis: one BN, same input; momentum 0.1 applied once vs 1-sqrt(0.9) applied twice. fp32 vs fp64."""
import math, torch, torch.nn as nn
torch.manual_seed(0)
for dt in (torch.float32, torch.float64):
    x = (torch.randn(64, 256, 28, 28) * 3 + 1).cuda().to(dt)
    worst = []
    for trial in range(5):
        a = nn.BatchNorm2d(256, momentum=0.1).cuda().to(dt).train()
        b = nn.BatchNorm2d(256, momentum=1 - math.sqrt(0.9)).cuda().to(dt).train()
        init_m = torch.randn(256).cuda().to(dt) * 2; init_v = torch.rand(256).cuda().to(dt) * 50 + 1
        for m in (a, b):
            m.running_mean.copy_(init_m); m.running_var.copy_(init_v)
        xi = x * (trial + 1)
        a(xi); b(xi); b(xi)
        worst.append(max((a.running_mean - b.running_mean).abs().max().item(), (a.running_var - b.running_var).abs().max().item()))
        scale = max(a.running_mean.abs().max().item(), a.running_var.abs().max().item())
    print(f"{dt}: max|once(0.1) - twice(0.0513)| over 5 trials = {max(worst):.3e}; value scale up to {scale:.1f}; eps*scale={torch.finfo(dt).eps*scale:.3e}")
