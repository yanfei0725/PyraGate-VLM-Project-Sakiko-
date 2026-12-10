#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""torch.compile 统一接入层（2026-12-07）。

硬规则：
  1. 默认开启（default ON）；
  2. 必须可回滚：--no-torch-compile / PYRAGATE_TORCH_COMPILE=0 / mode=none；
  3. 训练与采样同源透传，日志必须打印实际状态；
  4. 失败自动回退 eager，绝不因为加速把训练/采样弄死。

注意：
  - 不使用 fullgraph=True。本项目有大量自定义 autograd.Function、动态 sigma 分支、
    有状态 SCF 缓存，整图捕获大概率 graph break。
  - reduce-overhead 在采样侧已知会踩「CUDAGraphs 输出被后续运行覆盖」（模型内缓存的
    频带掩码是图输出）；训练侧 2026-12-07 受控探针实测 ROCm + forward graph break
    （band_cond diag float()）+ complex 算子不支持 codegen，540s 内不进有效步。
    因此训练与采样默认 mode 均为 default（Inductor 融合），reduce-overhead 仅作
    显式实验选项：--compile-mode reduce-overhead。
"""
from __future__ import annotations

import os

import torch

_FALSE = {"0", "false", "no", "off", "none", ""}


def env_enabled(name: str = "PYRAGATE_TORCH_COMPILE", default: bool = True) -> bool:
    v = os.environ.get(name)
    if v is None:
        return default
    return str(v).strip().lower() not in _FALSE


def resolve_mode(explicit: str | None = None, default: str = "default") -> str:
    if explicit:
        return str(explicit).strip().lower()
    return str(os.environ.get("PYRAGATE_COMPILE_MODE") or default).strip().lower()


def maybe_compile(model, enabled: bool = True, mode: str = "default",
                  tag: str = "model", cache_size_limit: int = 64):
    """返回 (model_or_compiled, applied_bool)。不改原模型权重/状态。"""
    mode = str(mode or "default").strip().lower()
    if not enabled or mode in ("none", "off", "false", "0"):
        print(f"[speed] torch.compile=OFF tag={tag} mode={mode} rollback=ok", flush=True)
        return model, False
    if not hasattr(torch, "compile"):
        print(f"[speed] torch.compile unavailable tag={tag} -> eager fallback", flush=True)
        return model, False
    try:
        import torch._dynamo as _dyn

        _dyn.config.cache_size_limit = max(int(_dyn.config.cache_size_limit),
                                           int(cache_size_limit))
        _dyn.config.accumulated_cache_size_limit = max(
            int(_dyn.config.accumulated_cache_size_limit), int(cache_size_limit) * 4)
        compiled = torch.compile(
            model, dynamic=False,
            mode=(None if mode == "default" else mode),
            fullgraph=False,
        )
        print(f"[speed] torch.compile=ON tag={tag} mode={mode} dynamic=False "
              f"fullgraph=False cache={cache_size_limit}/{cache_size_limit * 4}", flush=True)
        return compiled, True
    except Exception as e:  # 编译本身失败不能炸训练
        print(f"[speed] torch.compile FAILED tag={tag}: {type(e).__name__}: {e} "
              "-> eager fallback", flush=True)
        return model, False
