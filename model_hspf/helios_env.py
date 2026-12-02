#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""HELIOS-X 启动环境 bootstrap —— 必须在任何 torch import 之前执行。

本模块只使用标准库，不 import torch、不初始化 ROCm context。
由 h2_entry.py / sample_video.py 在进程最早期导入，解决此前
train_staged.py 的环境变量设置被 ftoe_attn / wired_runtime 抢先
import torch 绕过的 P0 问题。
"""
from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MODEL_DIR = ROOT / "model"
CACHE_ROOT = ROOT / "cache"
MIOPEN_DB = MODEL_DIR / "miopen_cache"


def _mkdir(path: Path) -> str:
    path.mkdir(parents=True, exist_ok=True)
    return str(path)


def apply() -> dict:
    values = {
        # ROCm / MIOpen
        "PYTORCH_HIP_ALLOC_CONF": "expandable_segments:True",
        "PYTORCH_ALLOC_CONF": "expandable_segments:True",
        "MIOpenFindDbPath": _mkdir(MIOPEN_DB),
        "MIOpen_FIND_DB": "1",
        "MIOpen_CACHE_MODE": "Normal",
        "AMD_LOG_LEVEL": "0",
        "HSA_ENABLE_SDMA": "1",
        "ROCM_USE_FLUSH_DEFER": "1",
        # 缓存目录：避免 C 盘被 Triton / Inductor 写满
        "TRITON_CACHE_DIR": _mkdir(CACHE_ROOT / "triton"),
        "TORCHINDUCTOR_CACHE_DIR": _mkdir(CACHE_ROOT / "torchinductor"),
        "TORCH_EXTENSIONS_DIR": _mkdir(CACHE_ROOT / "torch_extensions"),
        "TEMP": _mkdir(CACHE_ROOT / "tmp"),
        "TMP": _mkdir(CACHE_ROOT / "tmp"),
        # 采样端已知会触发 19G safetensors + .item() 崩溃，训练端也统一跳过
        "SAKIKO_SKIP_TEXT_CROSS_INIT": "1",
    }
    for key, value in values.items():
        os.environ.setdefault(key, value)
    return {k: os.environ.get(k) for k in values}


ENV = apply()

__all__ = ["ENV", "apply", "ROOT"]
