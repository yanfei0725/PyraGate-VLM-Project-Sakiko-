#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""决定性因果验证 2（2026-12-15）：高频污染的"空间相关性"而非幅度。

上一实验证伪了"方差幅度 3.5x 造成彩噪"——真图高频放大 5x 仍清晰。
本实验验证：模型预测的高频是否是空间随机噪声（低自相关），
而真图高频是边缘/纹理（高自相关）。VAE 对前者才解出彩噪。

方法：teacher-forcing σ=0.85，x0hat = xt - σ·v，比较：
  resid_true = x0 - patch_mean(x0)
  resid_pred = x0hat - patch_mean(x0hat)
的空间自相关（相邻像素/帧的归一化相关），以及相对 patch_mean 的信噪比。
纯 inference_mode，不做 backward（避免 3.49B 参数 grad OOM）。
"""
from __future__ import annotations
import argparse, os, sys, json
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


def spatial_autocorr(r):
    """高频残差 r [B,C,F,H,W] 的空间自相关：相邻(H/W)像素相关的均值。"""
    # H 方向、W 方向相邻相关
    a = r[..., :-1, :]
    b = r[..., 1:, :]
    corr_h = F_corr(a, b)
    a = r[..., :, :-1]
    b = r[..., :, 1:]
    corr_w = F_corr(a, b)
    return float(corr_h), float(corr_w)


def F_corr(a, b):
    a = a - a.mean(dim=(-2, -1), keepdim=True)
    b = b - b.mean(dim=(-2, -1), keepdim=True)
    num = (a * b).mean(dim=(-2, -1))
    den = (a.pow(2).mean(dim=(-2, -1)) * b.pow(2).mean(dim=(-2, -1))).clamp_min(1e-12).sqrt()
    return float((num / den).mean())


def frame_to_img(t):
    t = (t - t.min()) / (t.max() - t.min() + 1e-8)
    return Image.fromarray((t.permute(1, 2, 0).mul(255).to(torch.uint8)).numpy())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="outputs/auto_loop_20261215/B8/ckpt/backbone_step14272.pt")
    ap.add_argument("--stem", default="b2_000029")
    ap.add_argument("--out", default="outputs/diag_highfreq/collage_spatial.png")
    ap.add_argument("--gpu-frac", type=float, default=0.75)
    a = ap.parse_args()

    from nextgen.p5.model import NextGenDualStrand
    from nextgen.config import NextGenConfig

    dev = "cuda"
    frac = a.gpu_frac
    torch.cuda.set_per_process_memory_fraction(frac, 0)
    ck = torch.load(ROOT / a.ckpt, map_location="cpu", weights_only=False, mmap=True)
    cfg = NextGenConfig(**(ck.get("config") or {}))
    cfg.in_channels = 48
    cfg.patch_t, cfg.patch_h, cfg.patch_w = 1, 2, 2
    cfg.grad_checkpoint = False
    cfg.selective_checkpoint = False
    model = NextGenDualStrand(cfg).to(device="cuda", dtype=torch.bfloat16).eval()
    model.load_state_dict(ck["model"], strict=True)
    del ck
    print(f"[sp] loaded params={sum(p.numel() for p in model.parameters()):,}", flush=True)

    ds = ROOT / "model" / "latents_pool_b2_20261203"
    td = ROOT / "model" / "text_emb_umt5_4096_2200_ssc"
    obj = torch.load(ds / f"{a.stem}.pt", map_location="cpu", weights_only=False)
    tobj = torch.load(td / f"{a.stem}.pt", map_location="cpu", weights_only=False)
    x0 = obj["latent"].to(dev, dtype=torch.bfloat16)
    text = tobj["text_emb"].to(dev, dtype=torch.bfloat16).view(1, 1, -1).expand(1, 4, -1).contiguous()

    res = {}
    with torch.inference_mode():
        for s in [0.85]:
            g = torch.Generator(device=dev).manual_seed(11)
            noise = torch.randn(x0.shape, generator=g, device=dev, dtype=torch.bfloat16)
            xt = (1 - s) * x0 + s * noise
            sig = torch.full((1,), float(s), device=dev, dtype=torch.float32)
            v = model(xt, sig, text_emb=text, return_info=False)
            x0hat = (xt.float() - s * v.float()).clamp(-3, 3)

            rt = x0.float() - patch_mean(x0.float())
            rp = x0hat - patch_mean(x0hat)
            mt = patch_mean(x0.float())
            mp = patch_mean(x0hat)

            out = {}
            out["resid_var_true"] = float(rt.pow(2).mean())
            out["resid_var_pred"] = float(rp.pow(2).mean())
            out["resid_var_ratio"] = out["resid_var_pred"] / max(1e-12, out["resid_var_true"])
            out["autocorr_h_true"], out["autocorr_w_true"] = spatial_autocorr(rt)
            out["autocorr_h_pred"], out["autocorr_w_pred"] = spatial_autocorr(rp)
            out["autocorr_true_mean"] = (out["autocorr_h_true"] + out["autocorr_w_true"]) / 2
            out["autocorr_pred_mean"] = (out["autocorr_h_pred"] + out["autocorr_w_pred"]) / 2
            # 布局和高频各自的 cos
            out["cos_mean_layout"] = F_corr(mt.flatten(1), mp.flatten(1))
            out["cos_resid_highfreq"] = F_corr(rt.flatten(1), rp.flatten(1))
            res[f"sigma_{s}"] = out
            print(f"[sp] sigma={s} " + " ".join(f"{k}={v:.4f}" for k, v in out.items()), flush=True)

            # 可视化：真图 / 预测 / 真高频 / 预测高频
            ims = []
            for label, t in [("true", x0.float()), ("pred", x0hat),
                             ("true_highfreq", rt), ("pred_highfreq", rp)]:
                t = t[0]  # [C,F,H,W]
                ims.append((label, t[:, 2]))  # 取第2帧
            fw, fh = 192, 112
            canvas = Image.new("RGB", (4 * fw, fh + 18), (20, 20, 20))
            d = ImageDraw.Draw(canvas)
            for i, (label, t) in enumerate(ims):
                d.text((i * fw + 4, 2), label, fill=(255, 255, 0))
                canvas.paste(frame_to_img(t).resize((fw, fh)), (i * fw, 18))
            outp = ROOT / a.out
            outp.parent.mkdir(parents=True, exist_ok=True)
            canvas.save(outp)
            print(f"[sp] out={outp}", flush=True)

    jp = (ROOT / a.out).with_suffix(".json")
    jp.write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[sp] json={jp}", flush=True)
    del model
    torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
