# -*- coding: utf-8 -*-
"""SXPL ChebRational HIP vs Triton 数值对拍与 microbench。"""
import os, sys, torch
CPP = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [CPP, "K:/ai/2026-12-01-16-45-03/release_flash/code",
                "K:/ComfyUI-rocm/ComfyUI",
                "K:/ai/_engines/_bridge/pyragate/tools", "K:/ai/_engines/_bridge/pyragate"]
os.environ["PYRAGATE_UAM_FUSED"] = "0"; os.environ["PYRAGATE_MODGUID"] = "0"
import sxpl_rational_hip as SH
import sxpl_native_fusion as NF

D = torch.device("cuda", 0); DT = torch.bfloat16
torch.manual_seed(0)

# 构造一个合法的 rat 对象（形状与生产一致）
class Rat:
    def __init__(self, n_layers=30, G=8):
        self.n_layers = n_layers
        self.a = torch.nn.Parameter(torch.randn(n_layers, G, 6, device=D) * 0.2)
        self.b = torch.nn.Parameter(torch.randn(n_layers, G, 3, device=D) * 0.2)
        self.mu = torch.nn.Parameter(torch.randn(n_layers, G, device=D) * 0.1)
        self.sigma = torch.nn.Parameter(torch.ones(n_layers, G, device=D) * 2.0 + 1.0)
        self.eps = 1e-5
        self.u_clamp = torch.tensor(6.0, device=D)
        self.tscale = torch.ones(n_layers, G, 1, device=D)
rat = Rat()
triton_act = NF.NativeRationalActivator(rat, clenshaw=True)
hip_act = SH.HipRationalActivator(rat, clenshaw=True)
assert hip_act._coefs == triton_act._coefs

B, N, G, DG = 1, 4096, 8, 1600
z = torch.randn(B, N, G, DG, device=D, dtype=DT)
bias = torch.randn(G, DG, device=D, dtype=DT) * 0.05

zt = triton_act(z.clone(), bias.view(1, 1, G, DG), 0, N, inplace=True)
zh = hip_act(z.clone(), bias.view(1, 1, G, DG), 0, N, inplace=True)
d = (zt.float() - zh.float()).abs()
print("[RAT no-bias-free] maxdiff", d.max().item(), "rms", float(torch.sqrt(d.pow(2).mean()).item()),
      "equal", torch.equal(zt, zh), flush=True)

# microbench
for name, fn in [
    ("triton rat", lambda: triton_act(z.clone(), bias.view(1, 1, G, DG), 0, N, inplace=True)),
    ("hip rat", lambda: hip_act(z.clone(), bias.view(1, 1, G, DG), 0, N, inplace=True)),
]:
    for _ in range(3): fn()
    torch.cuda.synchronize()
    e0 = torch.cuda.Event(True); e1 = torch.cuda.Event(True); e0.record()
    for _ in range(20): fn()
    e1.record(); e1.synchronize()
    print(f"[BENCH] {name:14s} {e0.elapsed_time(e1)/20:.4f} ms/call", flush=True)
