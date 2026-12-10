"""离线 VFM 特征读取：CPU 加载 + detach 双保险。

优化器永远看不到 DINOv2 参数：这里只读磁盘上的 .pt，不构造 VFM，
返回的张量由调用方 detach 后作为固定 target。
"""
from __future__ import annotations

import os

import torch


def target_path(cache_dir: str, fpath: str) -> str | None:
    if not cache_dir or not fpath:
        return None
    return os.path.join(str(cache_dir), os.path.basename(str(fpath)))


def load_target(path: str, device, dim: int) -> torch.Tensor:
    """返回 [F,P,D] fp32；支持 [P,D]/[F,P,D]/[B,F,P,D]。"""
    obj = torch.load(path, map_location="cpu", weights_only=False)
    feat = obj["feature"] if isinstance(obj, dict) and "feature" in obj else obj
    if not torch.is_tensor(feat):
        raise TypeError(f"repa cache {path}: feature 非张量 {type(feat)}")
    feat = feat.to(torch.float32)
    if feat.ndim == 2:
        feat = feat.unsqueeze(0)
    if feat.ndim == 4:
        feat = feat[0]
    if feat.ndim != 3:
        raise ValueError(f"repa cache {path}: feature 维数 {feat.ndim} != 3")
    if int(feat.shape[-1]) != int(dim):
        raise ValueError(
            f"repa cache {path}: dim {int(feat.shape[-1])} != expected {int(dim)}")
    return feat.to(device=device).detach()
