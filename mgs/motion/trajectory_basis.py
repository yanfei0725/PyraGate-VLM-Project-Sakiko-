"""低秩运动基底（设计稿 §4.3 的 P(t) 展开）。

    P(t) = P0 + Σ_{r=1..R} a_r B_r(t),   f_r ≤ f_safe

频率在**编译期**就被裁掉，渲染期不做滤波、不额外采样。
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional, Sequence, Tuple

import numpy as np

from ..math_constraints.temporal_bandlimit import safe_fmax

EPS = 1e-8


@dataclass
class TrajectoryBasis:
    p0: np.ndarray
    freqs: np.ndarray                  # (R,)
    coeffs: np.ndarray                 # (R,3)
    phase: Optional[np.ndarray] = None # (R,)
    kinds: Optional[Sequence[str]] = None   # sin | cos

    def __post_init__(self):
        self.p0 = np.asarray(self.p0, float).reshape(3)
        self.freqs = np.asarray(self.freqs, float).reshape(-1)
        self.coeffs = np.asarray(self.coeffs, float).reshape(-1, 3)
        if len(self.freqs) != len(self.coeffs):
            raise ValueError("freqs 与 coeffs 长度不一致")
        if self.phase is None:
            self.phase = np.zeros(len(self.freqs))
        else:
            self.phase = np.asarray(self.phase, float).reshape(-1)
        if self.kinds is None:
            self.kinds = ["sin"] * len(self.freqs)

    def eval(self, t) -> np.ndarray:
        t = np.asarray(t, dtype=np.float64)
        out = np.broadcast_to(self.p0, t.shape + (3,)).copy()
        for r in range(len(self.freqs)):
            arg = 2.0 * np.pi * self.freqs[r] * t + self.phase[r]
            B = np.sin(arg) if self.kinds[r] == "sin" else np.cos(arg)
            out = out + B[..., None] * self.coeffs[r]
        return out

    def bandlimit(self, fps: float, safety: float = 0.5) -> Tuple["TrajectoryBasis", int]:
        """删掉 f > safety·f_s/2 的分量（编译期一次性）。"""
        lim = safe_fmax(fps, safety)
        keep = np.abs(self.freqs) <= lim + EPS
        dropped = int((~keep).sum())
        if dropped == 0:
            return self, 0
        return (TrajectoryBasis(p0=self.p0, freqs=self.freqs[keep],
                                coeffs=self.coeffs[keep],
                                phase=self.phase[keep],
                                kinds=[self.kinds[i] for i in np.where(keep)[0]]),
                dropped)

    @property
    def n_basis(self) -> int:
        return int(len(self.freqs))


def make_basis(p0, freqs, coeffs, kinds=None, phase=None) -> TrajectoryBasis:
    return TrajectoryBasis(p0=np.asarray(p0, float), freqs=freqs, coeffs=coeffs,
                           phase=phase, kinds=kinds)


def default_basis(p0, n_basis: int = 6, f0: float = 0.4,
                  amps: Optional[Sequence[float]] = None,
                  seed: int = 0) -> TrajectoryBasis:
    """确定性基底：f_r = f0·2^r（r=0..R-1），幅度按 1/(r+1) 衰减。

    默认 R=6、f0=0.4Hz —— 与设计稿 §1 的"每实体运动基底 6"一致。
    """
    rng = np.random.default_rng(seed)
    freqs = f0 * (2.0 ** np.arange(n_basis))
    if amps is None:
        amps = 0.1 / (1.0 + np.arange(n_basis))
    A = np.zeros((n_basis, 3))
    for r in range(n_basis):
        d = rng.normal(size=3)
        d /= (np.linalg.norm(d) + EPS)
        A[r] = float(amps[r]) * d
    return TrajectoryBasis(p0=np.asarray(p0, float), freqs=freqs, coeffs=A)
