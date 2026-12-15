#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""决定性诊断：真值低频骨架作为采样起点（2026-12-16）。

背景：BandAC（训练侧高频损失）与 MGS 桥（通用几何结构）A/B 均无效；
唯一有效迹象是 FreeInit 起点注入（1/4 样本出人形）。本实验直接问：
「若起点携带目标样本自身的低频布局骨架，模型能否补出人形？」

- 真值 latent x0 做 2x2 Haar → LL 低频骨架 → resize 回原网格。
- 起点 z = w_ll * LL_norm + w_hf * randn，std 归一。
- w_ll=0（纯噪基线）vs w_ll>0（含真值低频）。
- 从 sigma=1 采样到 0.15，VAE 解码真看图。多样本（默认 6）。

若 w_ll>0 多数样本出人形 → 根因在起点布局，应设计 training-free 低频来源；
若仍全彩噪 → 主干生成能力本身不足，回到结构生成能力排查。
复用 ng_eval 的模型加载 / VAE decode / collage 口径。
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import os
os.environ.setdefault("HIP_VISIBLE_DEVICES", "1")
os.environ.setdefault("PYTORCH_HIP_ALLOC_CONF", "expandable_segments:True")
os.environ.setdefault("SAKIKO_SKIP_TEXT_CROSS_INIT", "1")

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT, ROOT / "model", ROOT / "tools"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from ng_eval_acceptance import decode_vae, make_collage  # 复用已验证口径

STEMS = ["b2_000029", "b2_000000", "b2_000003", "b2_000007", "b2_000012", "b2_000020"]


def haar_ll(x: torch.Tensor) -> torch.Tensor:
    """[1,48,T,H,W] -> [1,48,T,H/2,W/2] 正交 Haar LL。"""
    b, c, t, h, w = x.shape
    p = x.reshape(b, c, t, h // 2, 2, w // 2, 2).float()
    a = p[..., 0, :, 0]; bb = p[..., 0, :, 1]; cc = p[..., 1, :, 0]; dd = p[..., 1, :, 1]
    return (a + bb + cc + dd) * 0.5


def build_start(x0: torch.Tensor, w_ll: float, seed: int) -> torch.Tensor:
    """真值低频骨架 + 高频随机噪声；w_ll=0 退化为纯噪基线。"""
    ll = haar_ll(x0)                                        # [1,48,T,14,24]
    ll_up = F.interpolate(ll.reshape(1, 48, x0.shape[2], ll.shape[-2], ll.shape[-1])
                          .reshape(1, 48 * x0.shape[2], ll.shape[-2], ll.shape[-1]),
                          size=(x0.shape[-2], x0.shape[-1]), mode="bilinear",
                          align_corners=False)
    ll_up = ll_up.reshape(1, 48, x0.shape[2], x0.shape[-2], x0.shape[-1])
    ll_up = ll_up / ll_up.std().clamp_min(1e-6)
    g = torch.Generator(device="cpu").manual_seed(seed)
    noise = torch.randn(x0.shape, generator=g).to(x0.device, dtype=torch.float32)
    z = w_ll * ll_up + 1.0 * noise
    z = z / z.std().clamp_min(1e-6)
    return z.to(torch.bfloat16)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--step", type=int, required=True)
    ap.add_argument("--w-ll", type=float, default=0.7, help="真值低频权重；0=纯噪基线")
    ap.add_argument("--full-init-sigma", type=float, default=-1.0,
                    help=">=0 时起点=真值latent+sigma噪声（高频骨架也提供）；"
                         "用于区分高频丢失是起点缺高频还是模型/VAE保不住")
    ap.add_argument("--sample-steps", type=int, default=16)
    ap.add_argument("--stop", type=float, default=0.15)
    ap.add_argument("--guidance", type=float, default=1.0)
    ap.add_argument("--gpu-frac", type=float, default=0.80)
    ap.add_argument("--stems", default=",".join(STEMS))
    ap.add_argument("--out-dir", required=True)
    a = ap.parse_args()

    outdir = Path(a.out_dir); outdir.mkdir(parents=True, exist_ok=True)
    torch.cuda.set_per_process_memory_fraction(a.gpu_frac, device=0)
    from nextgen.config import NextGenConfig
    from nextgen.p5.model import NextGenDualStrand

    ck = torch.load(a.ckpt, map_location="cpu", weights_only=False)
    cfg = NextGenConfig(**(ck.get("config") or {}))
    cfg.in_channels = 48; cfg.patch_t, cfg.patch_h, cfg.patch_w = 1, 2, 2
    cfg.grad_checkpoint = False; cfg.selective_checkpoint = False
    model = NextGenDualStrand(cfg).to(device="cuda", dtype=torch.bfloat16).eval()
    model.load_state_dict(ck["model"], strict=True)
    print(f"[tli] model loaded step={ck.get('step')} w_ll={a.w_ll}", flush=True)

    ds = ROOT / "model" / "latents_pool_b2_20261203"
    txt_dir = ROOT / "model" / "text_emb_umt5_4096_2200_ssc"
    stems = [s.strip() for s in a.stems.split(",") if s.strip()]
    preds, refs = [], []
    with torch.inference_mode():
        for si, stem in enumerate(stems):
            x0 = torch.load(ds / f"{stem}.pt", map_location="cpu", weights_only=False)["latent"]
            x0 = x0.float()
            tobj = torch.load(txt_dir / f"{stem}.pt", map_location="cpu", weights_only=False)
            text = tobj["text_emb"].to(device="cuda", dtype=torch.bfloat16).view(1, 1, -1).expand(1, 4, -1).contiguous()
            if a.full_init_sigma >= 0:
                g = torch.Generator(device="cpu").manual_seed(11 + si)
                noise = torch.randn(x0.shape, generator=g).to(device="cuda", dtype=torch.float32)
                z = x0.to(device="cuda", dtype=torch.float32) + a.full_init_sigma * noise
                z = (z / z.std().clamp_min(1e-6)).to(torch.bfloat16)
            else:
                z = build_start(x0.cuda(), a.w_ll, seed=11 + si)
            x = z.clone()
            sig = torch.ones(1, device="cuda", dtype=torch.float32)
            n = max(1, int(a.sample_steps))
            for j in range(n):
                s_cur = 1.0 - (1.0 - a.stop) * j / max(1, n)
                s_next = 1.0 - (1.0 - a.stop) * (j + 1) / max(1, n)
                sig.fill_(s_cur)
                v, _ = model(x, sig, text_emb=text, return_info=True)
                x = x + float(s_next - s_cur) * v * a.guidance
            sig.fill_(a.stop)
            v, _ = model(x, sig, text_emb=text, return_info=True)
            x0hat = (x - a.stop * v * a.guidance).float().clamp(-3, 3).cpu()
            preds.append(x0hat)
            refs.append(x0)
            print(f"[tli] {stem} finite={bool(torch.isfinite(x0hat).all())}", flush=True)

    del model
    torch.cuda.empty_cache()
    px = decode_vae(preds + refs)
    rows = [[px[i]] for i in range(len(stems))] + [[px[len(stems) + i]] for i in range(len(stems))]
    # make_collage 只取每行第0样本并按 names 命名；这里逐样本单独出拼图
    per_sample = []
    for i, stem in enumerate(stems):
        sample_out = outdir / stem
        c = make_collage([[px[i]], [px[len(stems) + i]]], sample_out, a.step)
        per_sample.append(c)
    metrics = {"w_ll": a.w_ll, "stems": stems, "stop": a.stop,
               "start_note": "true lowfreq skeleton + noise" if a.w_ll > 0 else "pure noise baseline"}
    (outdir / "metrics.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[tli] done, {len(per_sample)} samples decoded", flush=True)


if __name__ == "__main__":
    main()
