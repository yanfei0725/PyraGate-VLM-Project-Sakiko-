# -*- coding: utf-8 -*-
"""BDLR HIP 对拍 + microbench（生产形状）。"""
import sys, time, torch
from pathlib import Path
sys.path.insert(0, "K:/ai/2026-12-01-16-45-03/release_flash/code")
sys.path.insert(0, str(Path(__file__).resolve().parent))
import bdlr_fused_hip as BH
from sxplcore_rational import BlockDiagLowRankLinear

torch.manual_seed(0)
D, NB, BS, R, M = 3072, 24, 128, 64, 4096
dev, dt = "cuda", torch.bfloat16
x = torch.randn(1, M, D, device=dev, dtype=dt)
mod = BlockDiagLowRankLinear(D=D, n_blocks=NB, rank=R, dtype=dt).to(dev)
with torch.no_grad():
    mod.B.normal_(0, 0.02); mod.U.normal_(0, 0.02); mod.V.normal_(0, 0.02)
ref = mod(x)
got = BH.forward(x, mod.B, mod.U, mod.V)
d = (ref.float() - got.float()).abs()
print("[BDLR] equal", torch.equal(ref, got), "max", d.max().item(),
      "rms", torch.sqrt(d.pow(2).mean()).item(), flush=True)

for name, fn in [("torch", lambda: mod(x)),
                 ("hip", lambda: BH.forward(x, mod.B, mod.U, mod.V))]:
    for _ in range(3): fn()
    torch.cuda.synchronize()
    e0, e1 = torch.cuda.Event(True), torch.cuda.Event(True)
    e0.record()
    for _ in range(20): fn()
    e1.record(); e1.synchronize()
    print(f"[BENCH] {name} {e0.elapsed_time(e1)/20:.4f} ms/call", flush=True)
