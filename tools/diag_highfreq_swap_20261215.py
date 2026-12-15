#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""因果闭合验证（2026-12-15）：把预测 x0hat 的高频换成真图高频，能否恢复清晰成像。

若恢复 → 证明"高频空间结构缺失"是彩噪的充分原因，值得加梯度一致性损失训练。
行列设计（每行首/中/末 3 帧）：
  row1 pred        : 模型预测 x0hat（彩噪）
  row2 true        : 真图 x0（清晰）
  row3 pred_low+true_high : 预测的低频(patch均值) + 真图的高频(patch内残差)
  row4 pred_high+true_low : 预测的高频 + 真图的低频（对照，定位是谁决定成像）
"""
from __future__ import annotations
import argparse, os, sys
from pathlib import Path

os.environ.setdefault("HIP_VISIBLE_DEVICES", "1")
os.environ.setdefault("PYTORCH_HIP_ALLOC_CONF", "expandable_segments:True")
os.environ.setdefault("SAKIKO_SKIP_TEXT_CROSS_INIT", "1")

import torch
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "model"))
PF, PH, PW = 1, 2, 2


def patch_mean(x):
    b, c, f, h, w = x.shape
    nf, nh, nw = f // PF, h // PH, w // PW
    p = x.reshape(b, c, nf, PF, nh, PH, nw, PW)
    m = p.mean(dim=(3, 4, 5, 7), keepdim=True).expand_as(p)
    return m.reshape(b, c, f, h, w)


def frame_to_img(t):
    t = (t - t.min()) / (t.max() - t.min() + 1e-8)
    return Image.fromarray((t.permute(1, 2, 0).mul(255).to(torch.uint8)).numpy())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="outputs/auto_loop_20261215/B8/ckpt/backbone_step14272.pt")
    ap.add_argument("--stem", default="b2_000029")
    ap.add_argument("--out", default="outputs/diag_highfreq/swap.png")
    ap.add_argument("--gpu-frac", type=float, default=0.78)
    a = ap.parse_args()

    import preencode_latent as P
    from nextgen.p5.model import NextGenDualStrand
    from nextgen.config import NextGenConfig

    torch.cuda.set_per_process_memory_fraction(a.gpu_frac, 0)
    ck = torch.load(ROOT / a.ckpt, map_location="cpu", weights_only=False, mmap=True)
    cfg = NextGenConfig(**(ck.get("config") or {}))
    cfg.in_channels = 48
    cfg.patch_t, cfg.patch_h, cfg.patch_w = 1, 2, 2
    cfg.grad_checkpoint = False
    cfg.selective_checkpoint = False
    model = NextGenDualStrand(cfg).to(device="cuda", dtype=torch.bfloat16).eval()
    model.load_state_dict(ck["model"], strict=True)
    del ck
    print("[swap] model loaded", flush=True)

    ds = ROOT / "model/latents_pool_b2_20261203"
    td = ROOT / "model/text_emb_umt5_4096_2200_ssc"
    obj = torch.load(ds / f"{a.stem}.pt", map_location="cpu", weights_only=False)
    tobj = torch.load(td / f"{a.stem}.pt", map_location="cpu", weights_only=False)
    x0 = obj["latent"].to("cuda", dtype=torch.bfloat16)
    text = tobj["text_emb"].to("cuda", dtype=torch.bfloat16).view(1, 1, -1).expand(1, 4, -1).contiguous()

    # 用 no_grad 而非 inference_mode：否则 x0hat 是 inference tensor，
    # 传进 VAE 后其内部 process_output 的 inplace add_ 会报错。
    with torch.no_grad():
        s = 0.85
        g = torch.Generator(device="cuda").manual_seed(11)
        noise = torch.randn(x0.shape, generator=g, device="cuda", dtype=torch.bfloat16)
        xt = (1 - s) * x0 + s * noise
        sig = torch.full((1,), float(s), device="cuda", dtype=torch.float32)
        v = model(xt, sig, text_emb=text, return_info=False)
        x0hat = (xt.float() - s * v.float()).clamp(-3, 3).clone()

    xtf = x0.float()
    mt, mp = patch_mean(xtf), patch_mean(x0hat)
    ht, hp = xtf - mt, x0hat - mp  # 真/预测高频残差
    variants = [
        ("pred", x0hat),
        ("true", xtf),
        ("pred_low+true_high", (mp + ht).clamp(-3, 3)),
        ("true_low+pred_high", (mt + hp).clamp(-3, 3)),
    ]

    vae = P.load_vae("cuda")
    rows = []
    # VAE 的 process_output 内部是 inplace add_/div_，必须在 InferenceMode 内调用，
    # 否则报 "Inplace update to inference tensor outside InferenceMode"。
    with torch.inference_mode():
        for label, lat in variants:
            dec = vae.decode_tiled_3d(
                lat.to("cuda", dtype=vae.vae_dtype), tile_t=int(lat.shape[2]),
                tile_x=16, tile_y=16, overlap=(0, 4, 4))
            px = vae.process_output(dec.float()).detach().cpu()
            rows.append((label, px))
            print(f"[swap] decoded {label}", flush=True)
    del vae
    torch.cuda.empty_cache()

    fw, fh, ncol = 192, 112, 3
    canvas = Image.new("RGB", (ncol * fw, len(rows) * (fh + 18)), (20, 20, 20))
    d = ImageDraw.Draw(canvas)
    for r, (label, px) in enumerate(rows):
        d.text((4, r * (fh + 18) + 2), label, fill=(255, 255, 0))
        if px.dim() == 5:
            px = px[0]
        T = px.shape[1]
        for c, fi in enumerate([0, T // 2, T - 1]):
            canvas.paste(frame_to_img(px[:, fi]).resize((fw, fh)), (c * fw, r * (fh + 18) + 18))
    out = ROOT / a.out
    out.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out)
    print(f"[swap] out={out}", flush=True)


if __name__ == "__main__":
    main()
