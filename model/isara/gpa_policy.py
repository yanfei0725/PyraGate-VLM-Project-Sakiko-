"""GPA 生成路径代理对齐的可调度策略。

设计
----
对齐路径由三个维度协同决定，构成框架"控制平面"的一个可调度维度：

  1. alignment_path: forward | generative | both
     - forward    : 对齐信号施加在编码/前向 tap（现状）。
     - generative : 只在去噪后期（sigma 低、生成性强）施加对齐。
     - both       : 两者按比例混合。
  2. proxy_sigma_max: generative 路径的激活上限（默认 0.3）。
  3. BSA 稀疏门控: 通过共享的 "生成性强度" 语义协同 —— sigma 低的步
     同时是 BSA 更容易被自适应门控选中的步（因为序列不变但语义更关键）。

梯度局部化
----------
代理 teacher 特征来自离线 detach 缓存；本模块提供的 cache_proxy()
把学生代理特征也 detach 后缓存，确保对齐梯度不回传到代理分支。
"""
from __future__ import annotations

import os

import torch


def alignment_path() -> str:
    p = str(os.environ.get("ISARA_ALIGN_PATH", "forward")).strip().lower()
    return p if p in ("forward", "generative", "both") else "forward"


def proxy_sigma_max() -> float:
    return float(os.environ.get("ISARA_PROXY_SIGMA_MAX", "0.3"))


def proxy_mix() -> float:
    return min(1.0, max(0.0, float(os.environ.get("ISARA_PROXY_MIX", "0.5"))))


def sigma_scalar(sigma) -> float:
    """把 [B,1] 或标量的 sigma 变成标量 float。"""
    if sigma is None:
        return 0.0
    if isinstance(sigma, (int, float)):
        return float(sigma)
    try:
        return float(sigma.detach().float().mean().item())
    except Exception:
        return 0.0


def generative_strength(sigma) -> float:
    """生成性强度：sigma 越低越强。0=纯噪声，1=接近干净。"""
    s = sigma_scalar(sigma)
    hi = max(1e-6, proxy_sigma_max())
    return float(max(0.0, 1.0 - min(1.0, s / hi)))


def path_weights(sigma) -> tuple[float, float]:
    """返回 (forward_weight, generative_weight)。"""
    path = alignment_path()
    if path == "forward":
        return 1.0, 0.0
    g = generative_strength(sigma)
    if path == "generative":
        return 0.0, g
    mix = proxy_mix()
    return (1.0 - mix), (mix * g)


class ProxyCache:
    """detach 缓存学生代理特征；对齐梯度只走当前学生步。"""

    def __init__(self):
        self._feat: torch.Tensor | None = None
        self._sigma: float | None = None

    def put(self, feat: torch.Tensor, sigma) -> None:
        self._feat = feat.detach()
        self._sigma = sigma_scalar(sigma)

    def get(self) -> torch.Tensor | None:
        return self._feat

    def clear(self) -> None:
        self._feat = None
        self._sigma = None
