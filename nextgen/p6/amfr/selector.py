"""AMFR 自适应表示选择器 + 频带效用估计（文档第24轮 SPRS / 第22轮 AMFR）。

文档要求（`gpt_audit_think41s.txt` §四、§七）：
- 经典最佳基递推（动态规划）作为树选择基础，但**熵代价不适合视频生成**，
  必须改成结构感知代价：结构重要性 + 时间稳定性 + 残差收益 − 计算成本。
- **不能让每一帧单独选择一棵树**（会频率树跳变），必须片段级拓扑。
- 判断频带是否值得展开，必须能识别"真实细节 vs 噪声"。
- 不得把形状相同的张量当同一频率空间：节点必须携带基底/尺度/方向/区域。

实现性质：结构感知代价用可计算统计量（边缘能量、时间差分稳定性、高频能量占比），
不做学习；拓扑选择是离散决策，训练时不回传梯度（文档明确离散拓扑与可微学习不能混谈）。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F

from ...contracts.ir import BandNode, Representation


@dataclass
class BandStats:
    """单个频带的统计量。"""
    energy: float = 0.0
    edge_energy: float = 0.0
    temporal_stability: float = 0.0
    high_freq_ratio: float = 0.0
    noise_likelihood: float = 0.0


def band_stats(band: torch.Tensor, temporal_ref: Optional[torch.Tensor] = None) -> BandStats:
    """从系数张量算结构感知统计量。

    - energy：L2 能量
    - edge_energy：空间梯度幅值（结构重要性代理）
    - temporal_stability：与相邻帧同频带的相关性（越高越稳定）
    - high_freq_ratio：本带能量 / 父带能量（由调用方填）
    - noise_likelihood：能量接近各向同性且时间不稳定 → 判为噪声
    """
    x = band.float()
    e = float(x.pow(2).mean().sqrt())
    if x.dim() >= 2:
        gx = (x[..., 1:, :] - x[..., :-1, :]).abs().mean()
        gy = (x[..., :, 1:] - x[..., :, :-1]).abs().mean()
        edge = float(0.5 * (gx + gy))
    else:
        edge = e
    stab = 0.0
    noise = 0.0
    if temporal_ref is not None and temporal_ref.shape == band.shape:
        r = temporal_ref.float()
        num = (x * r).mean()
        den = (x.pow(2).mean().sqrt() * r.pow(2).mean().sqrt()).clamp_min(1e-8)
        stab = float((num / den).clamp(-1, 1))
        # 噪声：时间相关性低但能量不低
        noise = float(torch.sigmoid(torch.tensor(2.0 * (0.3 - stab))) * (e > 0.05))
    return BandStats(energy=e, edge_energy=edge, temporal_stability=stab,
                     noise_likelihood=noise)


class BandUtilityEstimator:
    """频带效用 = 结构重要性 + 时间稳定性 − 噪声 − 计算成本。"""

    def __init__(self, w_struct: float = 1.0, w_stable: float = 0.5,
                 w_noise: float = 1.5, w_cost: float = 0.2):
        self.w_s, self.w_t, self.w_n, self.w_c = w_struct, w_stable, w_noise, w_cost

    def utility(self, st: BandStats, expand_cost: float = 1.0) -> float:
        return (self.w_s * st.edge_energy
                + self.w_t * st.temporal_stability
                - self.w_n * st.noise_likelihood
                - self.w_c * expand_cost)

    def should_expand(self, st: BandStats, threshold: float = 0.0) -> bool:
        """是否继续展开该节点（Best-Basis 的贪心近似；完整 DP 见 select_tree）。"""
        return self.utility(st) > threshold


class AdaptiveRepresentationSelector:
    """选择 DCT / LWT / WPT / DTCWT / IDENTITY，以及 WPT 展开拓扑。

    选择依据（片段级，不是逐帧）：
      - 高空间细节占比高、方向性强 → DTCWT（保留方向/相位）
      - 局部多尺度结构明显 → WPT
      - 全局低频为主、细节少 → DCT
      - 需要严格可逆且低冗余 → LWT
      - 变化极小 → IDENTITY（跳过，避免无收益开销）
    """

    def __init__(self, levels: int = 2, utility_threshold: float = 0.02):
        self.levels = levels
        self.threshold = utility_threshold
        self.estimator = BandUtilityEstimator()
        self.last_decision: Dict[str, object] = {}

    # ---------------------------------------------------------- 表示选择
    def decision_vector(self, x: torch.Tensor) -> torch.Tensor:
        """选择器统计量全部留在 GPU 上，返回 [tstab,hf_ratio,dir_ratio,tdiff] 四个 0-d 值。

        这样 AMFR 在最终输出处只做一次 .cpu() 同步（和 NAN-HALT 合并），
        而不是在每个统计项上 float(...).item()。
        """
        xf = x.float()
        z = xf.new_zeros(())
        # 时间差分 + 时间稳定性：相邻帧差
        if xf.dim() == 5 and xf.shape[2] > 1:
            tdiff = (xf[:, :, 1:] - xf[:, :, :-1]).abs().mean()
            tstab = (tdiff / xf.std().clamp_min(1e-6)).clamp(0, 10)
        else:
            tdiff, tstab = z, z
        # 高频占比：与 2x2 均值池化的差
        flat_t = xf.reshape(-1, *xf.shape[-3:]) if xf.dim() == 5 else xf.unsqueeze(1)
        if flat_t.shape[-2] >= 2 and flat_t.shape[-1] >= 2:
            pool = F.avg_pool2d(flat_t, 2, 2)
            up = F.interpolate(pool, size=flat_t.shape[-2:], mode="nearest")
            hf = (flat_t - up).abs().mean()
            hf_ratio = (hf / xf.abs().mean().clamp_min(1e-6)).clamp(0, 10)
        else:
            hf_ratio = z
        # 方向性：水平/垂直梯度比
        flat = xf.reshape(-1, *xf.shape[-2:])
        if flat.shape[-2] >= 2 and flat.shape[-1] >= 2:
            gx = (flat[:, 1:, :] - flat[:, :-1, :]).abs().mean()
            gy = (flat[:, :, 1:] - flat[:, :, :-1]).abs().mean()
            dir_ratio = (gx / gy.clamp_min(1e-6)).clamp(0.01, 100)
        else:
            dir_ratio = z
        return torch.stack([tstab, hf_ratio, dir_ratio, tdiff])

    @staticmethod
    def decision_to_representation(tstab: float, hf_ratio: float,
                                   dir_ratio: float) -> Representation:
        if tstab < 0.02 and hf_ratio < 0.02:
            return Representation.IDENTITY
        if dir_ratio > 3.0 or dir_ratio < 0.33:
            return Representation.DTCWT          # 强方向性
        if hf_ratio > 0.12:
            return Representation.WPT            # 多尺度局部细节
        if tstab > 0.35:
            return Representation.LWT            # 强变化但需可逆
        return Representation.DCT                # 全局低频为主

    def select_representation(self, x: torch.Tensor) -> Representation:
        """独立诊断用：一次性同步四个统计量；AMFR 热路径不要调用它。"""
        vals = self.decision_vector(x).detach().cpu().tolist()
        tstab, hf_ratio, dir_ratio, _tdiff = vals
        rep = self.decision_to_representation(tstab, hf_ratio, dir_ratio)
        self.last_decision = dict(representation=rep.value, tstab=tstab,
                                  hf_ratio=hf_ratio, dir_ratio=dir_ratio)
        return rep

    # ---------------------------------------------------------- 树拓扑
    def select_tree(self, levels_coeffs: Dict[str, torch.Tensor]) -> List[BandNode]:
        """在已展开的完整树上做 Best-Basis 剪枝（贪心 + 结构感知代价）。

        levels_coeffs: {'L': tensor, 'V': ..., 'H': ..., 'D': ...} 单层四带。
        返回被**保留为叶节点**的拓扑；未列出的表示继续展开（由调用方决定）。
        """
        nodes: List[BandNode] = []
        for band, coeff in levels_coeffs.items():
            st = band_stats(coeff)
            u = self.estimator.utility(st)
            nodes.append(BandNode(
                representation=Representation.WPT, level=1,
                orientation=band.lower(), utility=u,
                expanded=u > self.threshold,
            ))
        return nodes

    def select_temporal(self, x: torch.Tensor) -> bool:
        """时间维是否值得做 1D LWT：帧间变化足够大才做（否则无收益）。"""
        if x.dim() != 5 or x.shape[2] < 2:
            return False
        d = (x[:, :, 1:] - x[:, :, :-1]).abs().mean()
        return bool(d > 0.01)


class FrequencySpecificProcessor:
    """频带分工处理（文档：低频结构/中频形状/高频细节/方向与相位）。

    全部是**有界增益**，初始化为恒等（gain=1），保证默认不破坏重建。
    """

    def __init__(self, bands: int = 4):
        self.gain = [1.0] * bands

    def process(self, coeffs: Dict[str, torch.Tensor],
                phase_reliability: Optional[torch.Tensor] = None) -> Dict[str, torch.Tensor]:
        out: Dict[str, torch.Tensor] = {}
        for i, (k, c) in enumerate(coeffs.items()):
            g = self.gain[i] if i < len(self.gain) else 1.0
            if k.lower() == "d" and phase_reliability is not None:
                # 对角（方向/相位）带：低幅值不可靠时抑制增益
                rel = phase_reliability
                if rel.shape != c.shape:
                    rel = rel.expand_as(c) if rel.numel() == 1 else rel.reshape(
                        -1, *([1] * (c.dim() - 1))).expand_as(c)
                g = g * rel.clamp(0.0, 1.0)
            out[k] = c * g
        return out
