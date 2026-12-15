#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""RouteREPA 首步逐位等价验证：开/关两条路径在同一权重下对比 v 输出。

需两次独立进程（因为 router 初始化在 __init__ 时按 env 决定），这里用
「开 RouteREPA 建模型后手动把 router 支路清零」模拟旧路径，逐位比。
"""
import os, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("HIP_VISIBLE_DEVICES", "1")
os.environ["PYRAGATE_NG_ROUTEREP"] = "1"
os.environ["PYRAGATE_NG_ROUTEREP_LAYERS"] = "18,27"
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "model"))
import torch
from nextgen.config import NextGenConfig
from nextgen.p5.model import NextGenDualStrand
from nextgen.train import straight_path

print("[rr] load ckpt", flush=True)
ck = torch.load(str(ROOT / "outputs/scratch_lr1e5_20261215/ckpt/backbone_step11100.pt"),
                map_location="cpu", weights_only=False)
cfg = NextGenConfig(**(ck.get("config") or {}))
cfg.in_channels = 48; cfg.patch_t, cfg.patch_h, cfg.patch_w = 1, 2, 2
cfg.grad_checkpoint = False; cfg.selective_checkpoint = False
m = NextGenDualStrand(cfg).to("cuda", torch.bfloat16).eval()
incompat = m.load_state_dict(ck["model"], strict=False)
print("[rr] missing(unexpected in new model)=%d unexpected=%d" % (
    len(incompat.missing_keys), len(incompat.unexpected_keys)), flush=True)
del ck; torch.cuda.empty_cache()

x0 = torch.load(str(ROOT / "model/latents_pool_b2_20261203/b2_000029.pt"),
                map_location="cpu", weights_only=False)["latent"].to("cuda", torch.bfloat16)
txt = torch.load(str(ROOT / "model/text_emb_umt5_4096_2200_ssc/b2_000029.pt"),
                 map_location="cpu", weights_only=False)["text_emb"].to("cuda", torch.bfloat16)
txt = txt.view(1, 1, -1).expand(1, 4, -1).contiguous()
sig = torch.full((1,), 0.95, device="cuda")
xt, _ = straight_path(x0, torch.randn_like(x0), sig)

print("[rr] router layers", m.router_layers, "rank", m.router_rank, flush=True)
for k, seq in m.routers.items():
    b = seq[1].bias.detach().float()
    print("[rr] router[%s] bias mean=%.4f -> g=%.6f" % (
        k, float(b.mean()), float(torch.sigmoid(b.mean()))), flush=True)

with torch.inference_mode():
    v_on, info_on = m(xt, sig, text_emb=txt, return_info=True)
    ra = info_on["isara_tap_router"]
    print("[rr] router_align norm=%.6e absmax=%.6e" % (
        float(ra.float().norm()), float(ra.float().abs().max())), flush=True)
    # 手动 route off：把 router 输出全置 0（g=1）来模拟旧路径
    saved = {k: [p.detach().clone() for p in seq.parameters()] for k, seq in m.routers.items()}
    m.routerep_on = False
    v_off, info_off = m(xt, sig, text_emb=txt, return_info=True)
    m.routerep_on = True
    d = (v_on.float() - v_off.float())
    print("[rr] v diff: max_abs=%.6e mean_abs=%.6e rel=%.6e" % (
        float(d.abs().max()), float(d.abs().mean()),
        float(d.norm() / (v_off.float().norm() + 1e-12))), flush=True)
    print("[rr] DONE", flush=True)
