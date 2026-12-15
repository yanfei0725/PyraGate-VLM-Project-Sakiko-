"""Nyquist–Shannon 时间带宽约束（设计稿 §4.3）。

在**轨迹编译期**删掉当前帧率无法表达的频率分量，不在渲染期加滤波器。
    f_max ≤ f_s / 2
8 FPS 草稿 → 4 Hz 上限；但动作要留余量，默认取 safety·f_s/2（safety=0.5 → 2 Hz）。

★ 边界（§4.3 原文）：Nyquist 只解决带限信号的采样混叠，**不保证动作自然**。
  语义与动力学仍由事件结构控制。
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Sequence, Tuple

import numpy as np

EPS = 1e-8


@dataclass
class BandLimitResult:
    keep: np.ndarray            # bool mask
    f_max: float
    dropped: int
    kept: int

    def as_dict(self) -> Dict[str, float]:
        return dict(f_max=self.f_max, dropped=int(self.dropped), kept=int(self.kept))


def safe_fmax(fps: float, safety: float = 0.5) -> float:
    """f_safe = safety · f_s / 2。safety=1.0 恰为 Nyquist 界（不留余量）。"""
    if fps <= 0:
        raise ValueError("fps 必须 > 0")
    if not (0.0 < safety <= 1.0):
        raise ValueError("safety 必须在 (0,1]")
    return float(safety * fps / 2.0)


def bandlimit_mask(freqs: Sequence[float], fps: float,
                   safety: float = 0.5) -> BandLimitResult:
    f = np.abs(np.asarray(freqs, dtype=np.float64).reshape(-1))
    lim = safe_fmax(fps, safety)
    keep = f <= lim + EPS
    return BandLimitResult(keep=keep, f_max=lim,
                           dropped=int((~keep).sum()), kept=int(keep.sum()))


def bandlimit_coefficients(freqs: Sequence[float], coeffs: np.ndarray,
                           fps: float, safety: float = 0.5
                           ) -> Tuple[np.ndarray, np.ndarray, BandLimitResult]:
    """返回 (保留的频率, 保留的系数, 统计)。系数形状 (R,) 或 (R,3)。"""
    r = bandlimit_mask(freqs, fps, safety)
    A = np.asarray(coeffs, dtype=np.float64)
    if A.shape[0] != len(r.keep):
        raise ValueError(f"系数行数 {A.shape[0]} 与频率数 {len(r.keep)} 不匹配")
    return (np.asarray(freqs, float)[r.keep], A[r.keep], r)


def basis_band_energy(freqs: Sequence[float], coeffs: np.ndarray,
                      fps: float, safety: float = 0.5) -> float:
    """**连续域**超带能量占比——这才是能抓到"高于 Nyquist"的判据。

    ★ 为什么必须有这个函数（实测踩到的坑）：
      对**采样后**的序列做 rFFT，只能看到 [0, f_s/2] 的 bin。6 Hz 在 8 fps 下
      混叠成 2 Hz，恰好落在安全带内，`aliasing_score` 读到 0.000 —— 完全测不到。
      所以超 Nyquist 的内容**必须在系数阶段**（采样之前）拦掉，
      这也正是设计稿把带限放在编译期的原因。
    """
    f = np.abs(np.asarray(freqs, dtype=np.float64).reshape(-1))
    A = np.asarray(coeffs, dtype=np.float64)
    if A.ndim == 1:
        A = A[:, None]
    e = (A ** 2).sum(axis=1)
    tot = float(e.sum())
    if tot <= EPS:
        return 0.0
    lim = safe_fmax(fps, safety)
    return float(e[f > lim + EPS].sum() / tot)


def aliasing_score(signal: np.ndarray, fps: float, safety: float = 0.5) -> float:
    """时间混叠探针：**采样序列**里 f ∈ (f_safe, f_s/2] 的能量占比。

    只对"安全带上沿到 Nyquist 之间"的内容有效。高于 Nyquist 的内容会混叠回
    带内，本探针测不到 —— 那部分请用 `basis_band_energy` 在系数阶段判。
    """
    X = np.asarray(signal, dtype=np.float64)
    if X.ndim == 1:
        X = X[:, None]
    T = X.shape[0]
    if T < 4:
        return 0.0
    F = np.fft.rfft(X, axis=0)
    freqs = np.fft.rfftfreq(T, d=1.0 / fps)
    lim = safe_fmax(fps, safety)
    hi = (np.abs(freqs) > lim + EPS) & (np.abs(freqs) <= fps / 2.0 + EPS)
    e = np.abs(F) ** 2
    tot = float(e.sum())
    if tot <= EPS:
        return 0.0
    return float(e[hi].sum() / tot)
