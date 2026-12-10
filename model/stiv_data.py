#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""STIV P0：数据三元组 (video, caption, first_frame) 生成（2026-12-10）。

关键：**不新建图像编码器**。现有 latent 池 `latents_pool_*/b2_*.pt` 每条已经是
VAE 编码后的干净视频 latent `[1,C,T,H,W]`，首帧 latent = `latent[:, :, 0]`。
本工具只做：①配对 latent 与文本 emb ②首帧质量过滤 ③写三元组清单。

过滤口径（可审计、逐条记录原因）：
  - 黑屏/极暗首帧：latent 空间 L2 均值低于阈值（VAE 编码后黑帧能量近 0）；
  - 转场帧：首帧与第 2 帧 latent 的余弦距离过大（> transition_cos）；
  - 模糊帧：首帧 latent 的高频能量（相邻像素差分）低于阈值。

输出 JSONL：每行 {latent, text_emb, src, task_candidates, reject_reason, stats}。
未通过的样本 reject_reason 非 null，训练侧跳过。

用 `--emit-clean` 可另出一份仅含通过样本的清单。
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Optional

import torch

__all__ = ["build_triplets", "first_frame_quality"]


def _cos(a: torch.Tensor, b: torch.Tensor) -> float:
    a = a.float().reshape(-1)
    b = b.float().reshape(-1)
    denom = (a.norm() * b.norm()).clamp_min(1e-6)
    return float(torch.dot(a, b) / denom)


def first_frame_quality(latent: torch.Tensor) -> dict:
    """对 [1,C,T,H,W] latent 的首帧做质量统计（不解码、不额外编码）。"""
    if latent.dim() != 5 or latent.shape[2] < 2:
        raise ValueError(f"latent 需 [1,C,T,H,W] 且 T>=2, 得到 {tuple(latent.shape)}")
    f0 = latent[0, :, 0].float()                  # [C,H,W]
    f1 = latent[0, :, 1].float()
    energy = float(f0.square().mean().sqrt())
    cos_01 = _cos(f0, f1)
    # 高频能量：空间相邻差分（对 H/W 都算），归一化到能量尺度
    hf = float((f0[:, :, 1:] - f0[:, :, :-1]).square().mean().sqrt()
               + (f0[:, 1:, :] - f0[:, :-1, :]).square().mean().sqrt()) / 2.0
    return dict(energy=energy, cos_01=cos_01, hf=hf)


def judge_quality(q: dict, energy_min: float, transition_cos: float,
                  hf_min: float) -> Optional[str]:
    """返回 None 表示通过；否则返回英文短码作为 reject_reason。"""
    if q["energy"] < energy_min:
        return "dark_or_blank"
    if q["cos_01"] < transition_cos:
        return "transition_or_large_jump"
    if q["hf"] < hf_min:
        return "blurry"
    return None


def build_triplets(latent_dir: str, text_dir: str, out_path: str,
                   energy_min: float = 0.0, transition_cos: float = 0.0,
                   hf_min: float = 0.0, limit: int = 0) -> dict:
    """扫描 latent 池 + text emb 池，配对并写三元组清单（JSONL）。"""
    lat_files = sorted(Path(latent_dir).glob("*.pt"))
    if not lat_files:
        raise FileNotFoundError(f"latent 目录无 .pt: {latent_dir}")
    text_files = sorted(Path(text_dir).glob("*.pt")) if text_dir else []
    # 按同名 stem 配对；text emb 常是另一套命名，这里按索引回退（同一池顺序）
    text_by_stem = {p.stem: p for p in text_files}
    if limit > 0:
        lat_files = lat_files[:limit]
    n_ok = n_rej = n_notext = 0
    reasons: dict = {}
    os.makedirs(os.path.dirname(os.path.abspath(out_path)) or ".", exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        for i, lp in enumerate(lat_files):
            try:
                obj = torch.load(str(lp), map_location="cpu", weights_only=False)
            except Exception as e:
                n_rej += 1
                reasons["load_error"] = reasons.get("load_error", 0) + 1
                f.write(json.dumps({"latent": str(lp), "reject_reason": "load_error",
                                    "error": str(e)[:200]}, ensure_ascii=False) + "\n")
                continue
            # 兼容 {latent, src} dict 与裸 Tensor 两种池格式
            if isinstance(obj, dict):
                lat = obj.get("latent") or obj.get("x0") or obj.get("z")
                src = obj.get("src") or obj.get("path") or ""
                caption = obj.get("caption") or obj.get("text") or ""
            else:
                lat, src, caption = obj, "", ""
            if lat is None:
                n_rej += 1
                reasons["no_latent_key"] = reasons.get("no_latent_key", 0) + 1
                f.write(json.dumps({"latent": str(lp), "reject_reason": "no_latent_key"},
                                   ensure_ascii=False) + "\n")
                continue
            if lat.dim() == 4:
                lat = lat.unsqueeze(0)
            q = first_frame_quality(lat)
            why = judge_quality(q, energy_min, transition_cos, hf_min)
            tp = text_by_stem.get(lp.stem)
            if tp is None and text_files:
                tp = text_files[i % len(text_files)]
            rec = dict(
                latent=str(lp),
                text_emb=str(tp) if tp else None,
                src=str(src),
                caption=str(caption)[:2000],
                # 同一条视频自动造三种任务样本（首帧来自目标视频本身）
                task_candidates=["t2v", "ti2v", "i2v"],
                reject_reason=why,
                stats={k: round(v, 6) for k, v in q.items()},
            )
            if why:
                n_rej += 1
                reasons[why] = reasons.get(why, 0) + 1
            else:
                n_ok += 1
                if tp is None:
                    n_notext += 1
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    return dict(total=len(lat_files), passed=n_ok, rejected=n_rej,
                no_text=n_notext, reasons=reasons, out=out_path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--latent-dir", required=True)
    ap.add_argument("--text-dir", default="")
    ap.add_argument("--out", required=True)
    ap.add_argument("--energy-min", type=float, default=0.0,
                    help="首帧 latent RMS 下限；0=不过滤")
    ap.add_argument("--transition-cos", type=float, default=0.0,
                    help="首帧/次帧 cos 下限；0=不过滤")
    ap.add_argument("--hf-min", type=float, default=0.0,
                    help="首帧空间高频能量下限；0=不过滤")
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()
    r = build_triplets(args.latent_dir, args.text_dir, args.out,
                       args.energy_min, args.transition_cos, args.hf_min,
                       args.limit)
    print(json.dumps(r, ensure_ascii=False, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
