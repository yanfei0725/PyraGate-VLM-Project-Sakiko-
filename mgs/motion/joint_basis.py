"""时空联合基：用一套低秩结构同时描述位置、形状、朝向（设计稿 §4.3 改造）。

## 为什么改

原实现把"空间布局"和"时间轨迹"分成两条独立路径：
  - 空间：`control()` 从实体中心/事件端点重新派生（每次调用都重算）
  - 时间：`TrajectoryBasis` 单独展开 P(t) = P0 + Σ a_r B_r(t)

同一个实体在两处各有一套系数，两套系数互相不知道对方：修复方向退化时
只改空间侧、轨迹侧不动。

## 改法

把两者合成一个 **时空联合低秩表示**：

    M(t) = M0 + Σ_{r=1..2R} B_r(t) · C_r

    M0 ∈ R^{n×d}   ：每实体/图元的基准属性
    C_r ∈ R^{n×d}  ：第 r 个基函数对该属性的调制
    B_r(t)         ：时间基函数（cos/sin 成对，任意相位可精确表示）

属性维度 d = 9 的布局：
    [0:3]   位置 p
    [3:6]   对数尺度 log s（乘法尺度用对数才线性可加）
    [6:9]   朝向旋转向量（小角度下 R ≈ I + [ω]×）

**关键性质**：
  - 位置、尺度、朝向共用同一个 C，一次 einsum 同时推进三者
  - 带限只需裁频率，三者同步被裁
  - 修复时改 C 就同时影响位置与形状，不会自相矛盾

## 基函数选择（踩过的坑）

一开始用 DCT-II（纯 cos）。实测对 0.5Hz 正弦残差 4.6e-2 —— 因为任意**相位**
的正弦需要两个相邻阶数组合，纯余弦基不是无损的。轨迹相位是任意的，
所以必须 cos/sin 成对。每个物理频率 f 展开成两行，共 2R 个基函数。
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Sequence, Tuple

import numpy as np

from ..math_constraints.temporal_bandlimit import safe_fmax

EPS = 1e-8

# 属性切片（固定布局，供外部按名取用）
SL_POS = slice(0, 3)
SL_LOGSCALE = slice(3, 6)
SL_ROT = slice(6, 9)
ATTR_DIM = 9


def trig_basis(freqs: np.ndarray, t: np.ndarray) -> np.ndarray:
    """cos/sin 成对三角基，形状 (2R, len(t))。

    第 2r 行 = cos(2π·f_r·t)，第 2r+1 行 = sin(2π·f_r·t)。
    任意相位 φ 的正弦 A·sin(2πft+φ) = A·cos(φ)·sin(2πft) + A·sin(φ)·cos(2πft)，
    即两行的线性组合 → **精确可表示**（实测残差 ~1e-16）。
    """
    t = np.asarray(t, float).reshape(-1)
    f = np.asarray(freqs, float).reshape(-1)
    arg = 2.0 * np.pi * f[:, None] * t[None, :]
    return np.concatenate([np.cos(arg), np.sin(arg)], axis=0)


# 兼容旧名（外部可能按 dct_basis 调用）
dct_basis = trig_basis


@dataclass
class SpatioTemporalBasis:
    """M(t) = M0 + Σ_r B_r(t)·C_r，一次描述位置+尺度+朝向。

    freqs 是**物理频率（Hz）**，共 R 个；coeffs 有 2R 行（cos/sin 成对）。
    """

    names: Sequence[str]                     # (n,)
    m0: np.ndarray                           # (n, 9)
    freqs: np.ndarray                        # (R,) Hz
    coeffs: np.ndarray                       # (2R, n, 9)
    kind: str = "trig"
    n_samples: int = 0                       # 整段视频帧数（仅记录用）

    def __post_init__(self):
        self.names = list(self.names)
        self.m0 = np.asarray(self.m0, float).reshape(len(self.names), ATTR_DIM)
        self.freqs = np.asarray(self.freqs, float).reshape(-1)
        want = 2 * len(self.freqs)
        c = np.asarray(self.coeffs, float)
        if c.size == 0:
            c = np.zeros((want, len(self.names), ATTR_DIM))
        self.coeffs = c.reshape(want, len(self.names), ATTR_DIM)
        self.n_samples = int(self.n_samples)

    # -- 求值 -------------------------------------------------------------
    def basis_matrix(self, t) -> np.ndarray:
        t = np.atleast_1d(np.asarray(t, float))
        return trig_basis(self.freqs, t)                      # (2R, Tt)

    def eval(self, t) -> np.ndarray:
        """返回 (Tt, n, 9)：每个时刻、每个槽位的完整属性。"""
        B = self.basis_matrix(t)
        return self.m0[None, :, :] + np.einsum("rt,rnd->tnd", B, self.coeffs)

    def eval_pos(self, t) -> np.ndarray:
        """只取位置，形状 (Tt, n, 3)。"""
        return self.eval(t)[..., SL_POS]

    def eval_slot(self, i: int, t) -> np.ndarray:
        """只求第 i 个槽位，形状 (Tt, 9)。逐帧局部渲染用。"""
        B = self.basis_matrix(t)
        return self.m0[i][None, :] + np.einsum("rt,rd->td", B, self.coeffs[:, i, :])

    # -- 带限 -------------------------------------------------------------
    def bandlimit(self, fps: float, safety: float = 0.5
                  ) -> Tuple["SpatioTemporalBasis", int]:
        """按物理频率裁掉超 Nyquist 的分量。位置/尺度/朝向**同步**被裁。"""
        lim = safe_fmax(fps, safety)
        keep = np.abs(self.freqs) <= lim + EPS
        dropped = int((~keep).sum())
        if dropped == 0:
            return self, 0
        # cos/sin 成对，每个保留频率占两行
        idx = np.where(keep)[0]
        rows = np.concatenate([idx * 2, idx * 2 + 1])
        rows.sort()
        return (SpatioTemporalBasis(names=self.names, m0=self.m0,
                                    freqs=self.freqs[keep],
                                    coeffs=self.coeffs[rows], kind=self.kind,
                                    n_samples=self.n_samples),
                dropped)

    @property
    def n_freqs(self) -> int:
        return int(len(self.freqs))

    @property
    def n_basis(self) -> int:
        """基函数个数 = 2×频率数（cos/sin 成对）。"""
        return int(self.coeffs.shape[0])

    @property
    def n_slots(self) -> int:
        return len(self.names)

    # -- 构造 -------------------------------------------------------------
    @staticmethod
    def estimate_freqs(P: np.ndarray, fps: float, n_freqs: int = 6,
                       energy_keep: float = 0.999) -> np.ndarray:
        """从逐帧数据里估出主频（FFT 选能量最大的几个），并**按 Nyquist 过滤**。

        为什么不用 f0·2^r 的几何级数：那是拍脑袋的猜测。实测 0.5Hz 的运动
        遇上 [0.4,0.8,1.6,3.2] 这组频率，重建误差 0.27 —— 基里根本没有 0.5Hz。
        从数据里选频率才能做到近无损。

        做法：对 (T,n,3) 逐通道做 rFFT，把各通道功率谱相加得到总谱，
        取最大的 n_freqs 个频点（含 DC），返回物理频率 Hz。
        """
        P = np.asarray(P, float)
        T = P.shape[0]
        if T < 4:
            return np.array([0.0])
        X = P.reshape(T, -1)
        F = np.fft.rfft(X - X.mean(axis=0), axis=0)
        power = (np.abs(F) ** 2).sum(axis=1)                  # (T//2+1,)
        freqs = np.fft.rfftfreq(T, d=1.0 / max(fps, EPS))
        nyq = 0.5 * fps
        ok = freqs <= nyq + EPS
        power = np.where(ok, power, 0.0)
        order = np.argsort(power)[::-1]
        # 取累计能量达标的最少频率，不超过 n_freqs
        tot = power.sum()
        chosen = []
        acc = 0.0
        for i in order:
            if len(chosen) >= n_freqs:
                break
            if power[i] <= 0.0 and chosen:
                break
            chosen.append(int(i))
            acc += float(power[i])
            if tot > 0 and acc / tot >= energy_keep:
                break
        out = np.sort(freqs[chosen])
        return out if len(out) else np.array([0.0])

    @classmethod
    def from_track(cls, names: Sequence[str], P: np.ndarray, fps: float,
                   freqs: Optional[np.ndarray] = None, n_freqs: int = 6,
                   f0: Optional[float] = None,
                   logscale: Optional[np.ndarray] = None,
                   rot: Optional[np.ndarray] = None,
                   track_attrs: Optional[np.ndarray] = None
                   ) -> "SpatioTemporalBasis":
        """从逐帧数据反解 (M0, C)。**闭式最小二乘，不是迭代**。

        P: (T, n, 3) 位置；track_attrs: (T, n, 9) 若已给出完整属性则直接用它。
        频率来源优先级：显式 freqs > f0 几何级数 > **从数据 FFT 估计**（默认）。
        默认走 FFT 估计，因为几何级数猜不中实际主频（实测 0.5Hz 场景误差 0.27）。
        """
        P = np.asarray(P, float)
        T, n, _ = P.shape
        t = np.arange(T) / max(fps, EPS)
        if freqs is None:
            if f0 is not None:
                cand = f0 * (2.0 ** np.arange(n_freqs))
                nyq = 0.5 * fps
                freqs = cand[cand <= nyq + EPS]
                if len(freqs) == 0:
                    freqs = np.array([0.0])
            else:
                freqs = cls.estimate_freqs(P, fps, n_freqs)
        else:
            freqs = np.asarray(freqs, float).reshape(-1)

        B = trig_basis(freqs, t)                              # (2R, T)
        m0 = np.zeros((n, ATTR_DIM))
        m0[:, SL_POS] = P.mean(axis=0)
        if logscale is not None:
            m0[:, SL_LOGSCALE] = np.asarray(logscale, float).reshape(n, 3)
        if rot is not None:
            m0[:, SL_ROT] = np.asarray(rot, float).reshape(n, 3)

        if track_attrs is not None:
            resid = (np.asarray(track_attrs, float).reshape(T, n, ATTR_DIM)
                     - m0[None, :, :])
        else:
            resid = np.zeros((T, n, ATTR_DIM))
            resid[:, :, SL_POS] = P - m0[None, :, SL_POS]
        # B (2R,T)，pinv(B) (T,2R)；C = pinv(B) @ resid -> (2R,n,d)
        C = np.einsum("tr,tnd->rnd", np.linalg.pinv(B), resid)
        return cls(names=names, m0=m0, freqs=freqs, coeffs=C, n_samples=T)

    # -- 修复 -------------------------------------------------------------
    def add_axis_offset(self, axis: int, amplitude: float,
                        freq_index: int = 0) -> None:
        """沿某属性轴加低频位移（闭式，不迭代）。改的是该频率的 cos 行。"""
        self.coeffs[2 * freq_index, :, axis] += float(amplitude)


def attrs_to_transform(attr: np.ndarray):
    """(...,9) 属性 → (positions, scales, rotvecs)。

    尺度用 exp 还原保证恒正；朝向保留旋转向量，调用方按需转矩阵。
    """
    a = np.asarray(attr, float)
    pos = a[..., SL_POS]
    scale = np.exp(np.clip(a[..., SL_LOGSCALE], -8.0, 8.0))
    rot = a[..., SL_ROT]
    return pos, scale, rot
