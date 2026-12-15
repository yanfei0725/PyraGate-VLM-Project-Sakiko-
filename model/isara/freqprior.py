"""FreqPrior — 频域噪声先验（ICLR 2025, arXiv 2502.03496），ICRSARA-GAP 采样侧组件。

来源与边界
----------
算法从 tools/diag_freqprior_20261216.py 抽出为可复用生产模块，验证口径不变。
核心：频域细化 z = M·x + sqrt(1-M^2)·y（两组噪声 + 虚部保留，严格保持标准高斯）。
方差补偿 M^2 + (sqrt(1-M^2))^2 = 1，修掉 FreeInit 的 M^2+(1-M)^2<1 方差衰减。

适配 rectified flow（本项目 sigma: 1->0, x_sigma=(1-sigma)x0+sigma*eps）：
  扩回纯噪 x_noise = sigma_mid*x_mid + sqrt(1-sigma_mid^2)*eps

honesty note（2026-12-16 实测，必须读）
---------------------------------------
四样本（人物/车辆/室内/复杂物体）对照：Gaussian 29.1s / FreeInit 55.8s /
FreqPrior 55.3s。FreqPrior 相对 Gaussian 无稳定视觉收益，速度也无明显优势。
用户已明确停止继续优化 FreeInit/FreqPrior。因此本模块**默认关闭**
（PYRAGATE_NG_ICRSARA_FREQPRIOR=0），只在显式开启时做采样侧噪声整形，
不改变训练、不改变 ckpt、不影响默认 rollout。并入 ICRSARA-GAP 仅为统一命名与
可复用实现，不代表质量修复。禁止用单样本人形图作为启用依据。
"""
from __future__ import annotations

import math
import os

import torch


def _on(name: str, default: str = "0") -> bool:
    return os.environ.get(name, default).strip().lower() in {"1", "true", "yes", "on"}


# ---------------------------------------------------------------------------
# 配置（环境变量向后兼容：沿用诊断脚本语义，新增 ICRSARA 前缀门控）
# ---------------------------------------------------------------------------
def enabled() -> bool:
    return _on("PYRAGATE_NG_ICRSARA_FREQPRIOR", "0")


def cos_theta() -> float:
    return float(os.environ.get("PYRAGATE_NG_ICRSARA_FP_COS", "0.5"))


def cutoff() -> float:
    return float(os.environ.get("PYRAGATE_NG_ICRSARA_FP_CUTOFF", "0.25"))


def order() -> int:
    return max(1, int(os.environ.get("PYRAGATE_NG_ICRSARA_FP_ORDER", "4")))


def sigma_mid() -> float:
    return min(1.0, max(0.0, float(os.environ.get("PYRAGATE_NG_ICRSARA_FP_SIGMA_MID", "0.7"))))


def n_refine() -> int:
    return max(0, int(os.environ.get("PYRAGATE_NG_ICRSARA_FP_N_REFINE", "2")))


def config_snapshot() -> dict:
    return {
        "enabled": enabled(),
        "cos_theta": cos_theta(),
        "cutoff": cutoff(),
        "order": order(),
        "sigma_mid": sigma_mid(),
        "n_refine": n_refine(),
    }


# ---------------------------------------------------------------------------
# 核心算法（与诊断脚本逐行等价，batch 维安全）
# ---------------------------------------------------------------------------
def lowpass_butterworth(T: int, H: int, W: int, cutoff_freq: float,
                        order_n: int = 4, device=None) -> torch.Tensor:
    """3D Butterworth 低通，归一化频率 cutoff。返回 M∈[0,1]，形状 [T,H,W]。"""
    ft = torch.fft.fftfreq(T, device=device).view(T, 1, 1)
    fh = torch.fft.fftfreq(H, device=device).view(1, H, 1)
    fw = torch.fft.fftfreq(W, device=device).view(1, 1, W)
    r2 = ft.pow(2) + fh.pow(2) + fw.pow(2)
    r = torch.sqrt(r2 + 1e-12) / 0.5  # 归一化到 [0,1]，Nyquist=0.5
    return (1.0 / (1.0 + (r / max(float(cutoff_freq), 1e-6)).pow(2 * int(order_n)))).float()


def _refine_single(z4: torch.Tensor, seed: int, cos_val: float | None,
                   cutoff_freq: float | None, order_n: int | None) -> torch.Tensor:
    """单样本 4D [C,T,H,W] 细化；与诊断脚本逐行等价。"""
    C, T, H, W = z4.shape
    dev = z4.device
    g = torch.Generator(device="cpu").manual_seed(int(seed))

    c = float(cos_theta() if cos_val is None else cos_val)
    s = math.sqrt(max(0.0, 1.0 - c * c))
    norm = 1.0 / math.sqrt(1.0 + c * c)

    eta1 = torch.randn(z4.shape, generator=g, dtype=torch.float32).to(dev)
    eta2 = torch.randn(z4.shape, generator=g, dtype=torch.float32).to(dev)
    y1 = torch.randn(z4.shape, generator=g, dtype=torch.float32).to(dev)
    y2 = torch.randn(z4.shape, generator=g, dtype=torch.float32).to(dev)

    zn = z4.float()
    x1 = norm * (c * zn + s * eta1)
    x2 = norm * (c * zn + s * eta2)

    cf = float(cutoff() if cutoff_freq is None else cutoff_freq)
    on = int(order() if order_n is None else order_n)
    M = lowpass_butterworth(T, H, W, cf, on, device=dev)   # [T,H,W]
    sqrt_inv = torch.sqrt((1.0 - M.pow(2)).clamp_min(0.0))

    F1 = torch.fft.fftn(x1, dim=(-3, -2, -1))
    F2 = torch.fft.fftn(x2, dim=(-3, -2, -1))
    Y1 = torch.fft.fftn(y1, dim=(-3, -2, -1))
    Y2 = torch.fft.fftn(y2, dim=(-3, -2, -1))
    Z1 = M * F1 + sqrt_inv * Y1
    Z2 = M * F2 + sqrt_inv * Y2
    z1 = torch.fft.ifftn(Z1, dim=(-3, -2, -1))
    z2 = torch.fft.ifftn(Z2, dim=(-3, -2, -1))
    zr = (z1.real + z1.imag + z2.real - z2.imag) / math.sqrt(2)
    zr = zr / zr.std().clamp_min(1e-6)
    return zr.to(z4.dtype)


def freqprior_refine(z_noise: torch.Tensor, seed: int, cos_val: float | None = None,
                     cutoff_freq: float | None = None, order_n: int | None = None,
                     return_4d: bool = True) -> torch.Tensor:
    """FreqPrior 频域细化：z = M·x + sqrt(1-M^2)·y，两组噪声 + 虚部保留。

    z_noise: [C,T,H,W] 或 [B,C,T,H,W]（已归一 std~1），最后三维固定为 (T,H,W)。
    输出与输入**同形状**。return_4d 仅为兼容诊断脚本旧签名保留，不影响输出维数。

    2026-12-16 修复（两处 batch bug）：
      1. 旧实现 `z = z_noise[0] if had_batch` 只处理 batch 第 0 个样本，5D 返回
         [1,...] 丢 batch 维；
      2. 四个噪声张量共用同一 generator 顺序消耗随机流，batch 模式每个张量多
         消耗 B 倍，eta2/y1/y2 起点错位，batch 与单样本不等价。
    现改为逐样本独立 generator（样本 i 用 seed+i），既保 batch 维、又保证
    样本 i 与「单样本 seed+i」逐位等价；4D 单样本路径与原诊断脚本完全一致。
    """
    if z_noise.dim() == 5:
        outs = [_refine_single(z_noise[i], int(seed) + i, cos_val,
                               cutoff_freq, order_n)
                for i in range(z_noise.shape[0])]
        return torch.stack(outs, dim=0)
    if z_noise.dim() != 4:
        raise ValueError(f"[freqprior] 需要 [C,T,H,W] 或 [B,C,T,H,W]，got {tuple(z_noise.shape)}")
    return _refine_single(z_noise, int(seed), cos_val, cutoff_freq, order_n)


def refine_if_enabled(z_noise: torch.Tensor, seed: int) -> torch.Tensor:
    """ICRSARA-GAP 采样侧统一入口：默认关（恒等），显式开才做频域细化。"""
    if not enabled():
        return z_noise
    return freqprior_refine(z_noise, seed, return_4d=False)


__all__ = [
    "enabled", "config_snapshot", "lowpass_butterworth",
    "freqprior_refine", "refine_if_enabled",
]
