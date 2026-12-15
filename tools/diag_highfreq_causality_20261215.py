#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""决定性因果验证（2026-12-15）：patch 内高频方差是否是 rollout 彩噪的充分原因。

背景：B7 诊断显示模型预测 x0hat 的 patch 内方差是真值 3.5x、
但通道均值/低频 cos 0.95-0.99（布局学到了）。B8 用 PatchVarLoss 压
这个比值无效（稳态仍 3.5x、rollout 仍彩噪）。

本实验不做任何训练，直接对**真实 latent x0** 注入高频扰动：
    x_noisy = patch_mean(x0) + k * (x0 - patch_mean(x0))
即保持每个 (1,2,2) patch 的均值（低频布局）不变，只把 patch 内残差
（高频）按 k 放大。k = 1（原图）、2、3.5（匹配模型预测偏差）。

然后 VAE 解码成拼图 + 真图对照，人工看：
  - 若 k=3.5 复现彩噪/条纹，而 k=1 清晰 → 高频污染确为成像杀手，
    之前 PatchVarLoss 没压住是权重/梯度问题，应继续在该方向修。
  - 若 k=3.5 仍清晰可辨 → 高频方差不是根因，彩噪另有来源
    （如 VAE 解码对特定分布敏感、latent 通道相关结构被破坏等），
    应立即停止在高频方向调参。

用法：
  HIP_VISIBLE_DEVICES=1 python -u tools/diag_highfreq_causality_20261215.py \
    --out outputs/auto_loop_20261215/diag_highfreq/collage.png
"""
from __future__ import annotations
import argparse, os, sys
from pathlib import Path

os.environ.setdefault("HIP_VISIBLE_DEVICES", "1")
os.environ.setdefault("PYTORCH_HIP_ALLOC_CONF", "expandable_segments:True")
os.environ.setdefault("SAKIKO_SKIP_TEXT_CROSS_INIT", "1")

import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "model"))

PF, PH, PW = 1, 2, 2
KS = [1.0, 2.0, 3.5, 5.0]


def patch_decompose(x: torch.Tensor):
    """x [B,C,F,H,W] -> (mean 同 shape, residual 同 shape)，patch (PF,PH,PW)。"""
    b, c, f, h, w = x.shape
    nf, nh, nw = f // PF, h // PH, w // PW
    p = x.reshape(b, c, nf, PF, nh, PH, nw, PW)
    mean = p.mean(dim=(3, 4, 5, 7), keepdim=True).expand_as(p)
    mean = mean.reshape(b, c, f, h, w)
    return mean, x - mean


def to_pixels(lat_cpu, P):
    import torch as _t
    vae = P.load_vae("cuda")
    with _t.inference_mode():
        dec = vae.decode_tiled_3d(
            lat_cpu.to("cuda", dtype=vae.vae_dtype), tile_t=int(lat_cpu.shape[2]),
            tile_x=16, tile_y=16, overlap=(0, 4, 4))
        px = vae.process_output(dec.float()).detach().cpu()
    del vae
    _t.cuda.empty_cache()
    return px


def frame_to_img(px, idx):
    """px [B,C,T,H,W] 或 [C,T,H,W] -> 取第 idx 帧 -> PIL。"""
    if px.dim() == 5:
        px = px[0]           # [C,T,H,W]
    t = px[:, idx]           # [C,H,W]
    t = (t - t.min()) / (t.max() - t.min() + 1e-8)
    return Image.fromarray((t.permute(1, 2, 0).mul(255).to(torch.uint8)).numpy())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="outputs/diag_highfreq/collage.png")
    ap.add_argument("--stem", default="b2_000029")
    a = ap.parse_args()

    import preencode_latent as P
    ds = ROOT / "model" / "latents_pool_b2_20261203"
    obj = torch.load(ds / f"{a.stem}.pt", map_location="cpu", weights_only=False)
    x0 = obj["latent"].float()  # [1,48,4,28,48]
    mean, resid = patch_decompose(x0)
    print(f"[hf] x0={tuple(x0.shape)} patch_resid_rms={resid.pow(2).mean().sqrt():.4f} "
          f"mean_rms={mean.pow(2).mean().sqrt():.4f}", flush=True)

    rows = []  # [(label, [pixels per frame])]
    for k in KS:
        xk = (mean + k * resid).clamp(-3, 3).to(torch.bfloat16)
        px = to_pixels(xk, P)
        rows.append((f"k={k:.1f}", px))
        print(f"[hf] decoded k={k:.1f}", flush=True)
    # 真图对照（k=1 已是真图，额外放原图精度对照）
    px_true = to_pixels(x0.clamp(-3, 3).to(torch.bfloat16), P)
    rows.append(("true fp32", px_true))

    # 拼图：每行一个 k，每行取首/中/末 3 帧
    fw, fh = 160, 120
    ncol = 3
    canvas = Image.new("RGB", (ncol * fw, len(rows) * (fh + 18)), (20, 20, 20))
    d = ImageDraw.Draw(canvas)
    for r, (label, px) in enumerate(rows):
        d.text((4, r * (fh + 18) + 2), label, fill=(255, 255, 255))
        T = px.shape[1] if px.dim() == 4 else px.shape[2]
        for c, fi in enumerate([0, T // 2, T - 1]):
            im = frame_to_img(px, fi).resize((fw, fh))
            canvas.paste(im, (c * fw, r * (fh + 18) + 18))
    out = ROOT / a.out
    out.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out)
    print(f"[hf] out={out}", flush=True)


if __name__ == "__main__":
    main()
