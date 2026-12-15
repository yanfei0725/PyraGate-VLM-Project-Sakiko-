#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""精简版：验证 align_tokens 网格修复是否让学生特征不再塌成常数。

只跑两条路径、每条一次梯度，不做 retain_graph 累积，输出直接 flush。
"""
import os, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("HIP_VISIBLE_DEVICES", "1")
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "model"))
import torch
from nextgen.config import NextGenConfig
from nextgen.p5.model import NextGenDualStrand
from nextgen.train import straight_path
from nextgen.training.isara_native import NextGenISARA
from isara.dataset_repa import load_target
from isara.irepa_proj import subsample_grid, align_tokens, spatial_zscore
from isara.combined_loss import trd_loss


def stat(tag, x):
    d = x.detach().float()
    print("[v2] %-14s shape=%s tok_std=%.6e glob_std=%.6e" % (
        tag, tuple(x.shape), float(d.std(dim=1).mean()), float(d.std())), flush=True)


print("[v2] load ckpt", flush=True)
ck = torch.load(str(ROOT / "outputs/scratch_lr1e5_20261215/ckpt/backbone_step11100.pt"),
                map_location="cpu", weights_only=False)
cfg = NextGenConfig(**(ck.get("config") or {}))
cfg.in_channels = 48
cfg.patch_t, cfg.patch_h, cfg.patch_w = 1, 2, 2
cfg.grad_checkpoint = False; cfg.selective_checkpoint = False
m = NextGenDualStrand(cfg).to("cuda", torch.bfloat16).train()
m.load_state_dict(ck["model"], strict=True)
isa = NextGenISARA(d_model=cfg.hidden_dim, d_repa=384, text_dim=cfg.text_dim,
                   patch_size=(1, 2, 2)).to("cuda", torch.bfloat16)
isa.load_state_dict(ck["isara"], strict=True)
del ck; torch.cuda.empty_cache()

x0 = torch.load(str(ROOT / "model/latents_pool_b2_20261203/b2_000029.pt"),
                map_location="cpu", weights_only=False)["latent"].to("cuda", torch.bfloat16)
txt = torch.load(str(ROOT / "model/text_emb_umt5_4096_2200_ssc/b2_000029.pt"),
                 map_location="cpu", weights_only=False)["text_emb"].to("cuda", torch.bfloat16)
txt = txt.view(1, 1, -1).expand(1, 4, -1).contiguous()
sigma = torch.full((1,), 0.95, device="cuda")
xt, _ = straight_path(x0, torch.randn_like(x0), sigma)
v, info = m(xt, sigma, text_emb=txt, return_info=True)
tap = info["isara_tap_mid"]
stat("tap", tap)

T0, H0, W0 = int(x0.shape[2]), int(x0.shape[3]), int(x0.shape[4])
Hg, Wg = H0 // 2, W0 // 2
Tg = tap.shape[1] // (Hg * Wg)
print("[v2] x0T=%d N=%d Tg=%d T0*Hg*Wg=%d (mismatch=%s)" % (
    T0, tap.shape[1], Tg, T0 * Hg * Wg, tap.shape[1] != T0 * Hg * Wg), flush=True)

tea = load_target(str(ROOT / "cache/repa_dino_b2_20261204/b2_000029.pt"), "cuda", 384)[0:1]
tap_s, grid = subsample_grid(tap, (Tg, Hg, Wg), cap=336)
print("[v2] subsampled grid=%s N=%d" % (grid, tap_s.shape[1]), flush=True)
stu_c, _ = isa.conv_project(tap_s, grid)
stat("stu_conv", stu_c)

# 路径 A：修复后（传真实 grid）
stu_a, tea_a = align_tokens(stu_c, tea, x0, (1, 2, 2), grid=grid)
stat("stu_aligned_NEW", stu_a)
ss_a = spatial_zscore(stu_a)
stat("ss_NEW", ss_a)

# 路径 B：回滚（PYRAGATE_NG_ISARA_GRID_ALIGN=0）
os.environ["PYRAGATE_NG_ISARA_GRID_ALIGN"] = "0"
stu_b, tea_b = align_tokens(stu_c, tea, x0, (1, 2, 2), grid=grid)
os.environ["PYRAGATE_NG_ISARA_GRID_ALIGN"] = "1"
stat("stu_aligned_OLD", stu_b)
ss_b = spatial_zscore(stu_b)
stat("ss_OLD", ss_b)

# 各算一次 trd + 一次梯度（不 retain）
for tag, ss in [("NEW", ss_a), ("OLD", ss_b)]:
    t = spatial_zscore(tea_a if tag == "NEW" else tea_b).detach()
    n = ss.shape[1]
    W = torch.ones(1, n, n, device="cuda")
    loss = trd_loss(ss, t, W)
    g = torch.autograd.grad(loss, [tap], allow_unused=True)[0]
    print("[v2] trd[%s] N=%d loss=%.9e grad->tap=%s" % (
        tag, n, float(loss.detach()),
        "None" if g is None else "%.9e" % float(g.float().norm())), flush=True)
print("[v2] DONE", flush=True)
