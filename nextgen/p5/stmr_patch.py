"""STMR-Patch Stage 1: 频率坐标变换（正交 Haar），函数等价 warm-start。

用户 2026-12-16 方案「STMR-Patch: Spatio-Temporal Multi-Resolution Patch
Representation」阶段 1：
  对现有 PatchEmbed（Linear D_in -> d，D_in = C*pt*ph*pw）做可逆频率坐标变换，
  验证**函数等价 warm-start**，再为后续阶段 2（多频 Slot）/3（跨频带双向交换）
  铺路。本文件只做阶段 1，不引入新参数、不改主干宽度/深度、不改 VAE。

数学
----
对每个通道的 (ph, pw)=(2,2) patch 做 2D 正交 Haar：
  LL = (a+b+c+d)/2
  LH = (a-b+c-d)/2
  HL = (a+b-c-d)/2
  HH = (a-b-c+d)/2
Q 是 4x4 正交矩阵，逐通道块对角堆成 Q_full [D_in, D_in] 正交。

坐标变换：u = x @ Q^T（行向量），即 u = Q x（列向量）。
要让新线性层保持函数等价：
  y = x W^T + b = u W'^T + b  =>  W' = W Q^T
  (验证：u W'^T = x Q^T (W Q^T)^T = x Q^T Q W^T = x W^T)

因此 warm-start 是**精确等价**（仅正交变换，不丢信息），不需要重训即可切换；
后续阶段 2 可把 u 的 LL/LH/HL/HH 子带分别送不同槽位。

开关：PYRAGATE_NG_STMR_PATCH=1 开启，默认 0 保持旧路径逐位不变。
D_in 结构不是 (pt=1, ph=2, pw=2) 时自动退化为恒等（记录 basis="identity"），
避免对非预期配置静默改数学。
"""
from __future__ import annotations

import os

import torch


def stmr_enabled() -> bool:
    return str(os.environ.get("PYRAGATE_NG_STMR_PATCH", "0")).strip().lower() in {
        "1", "true", "yes", "on"}


def haar_4x4() -> torch.Tensor:
    """2D 2x2 正交 Haar 矩阵（行=LL,LH,HL,HH；列=(a,b,c,d) 行主序）。"""
    h = torch.tensor([
        [1.0,  1.0,  1.0,  1.0],
        [1.0, -1.0,  1.0, -1.0],
        [1.0,  1.0, -1.0, -1.0],
        [1.0, -1.0, -1.0,  1.0],
    ], dtype=torch.float32) * 0.5
    return h


def build_transform(in_channels: int, pt: int, ph: int, pw: int) -> tuple[torch.Tensor, str]:
    """返回 (Q_full [D_in,D_in] 正交, basis 名)。

    仅支持 pt==1 且 ph==pw==2 的 2D Haar；其他形状返回单位阵 + "identity"，
    保证不静默改错数学。token 末维顺序与 _patch_tokens 一致：(c, pf, ph, pw)。
    """
    D = int(in_channels) * int(pt) * int(ph) * int(pw)
    if not (int(pt) == 1 and int(ph) == 2 and int(pw) == 2):
        return torch.eye(D, dtype=torch.float32), "identity"
    H = haar_4x4()
    Q = torch.zeros(D, D, dtype=torch.float32)
    for c in range(int(in_channels)):
        s = c * 4
        Q[s:s + 4, s:s + 4] = H
    return Q, "haar2d_2x2"


def forward_equiv(x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor | None,
                  Q: torch.Tensor) -> torch.Tensor:
    """等价实现：u = x @ Q^T; W' = W @ Q^T; y = u @ W'^T + b。

    x: [..., D_in]（任意前导维）；weight: [d, D_in]；Q: [D_in, D_in] 正交。
    """
    Qd = Q.to(device=x.device, dtype=x.dtype)
    u = x @ Qd.t()
    w2 = weight @ Qd.t().to(device=weight.device, dtype=weight.dtype)
    if bias is None:
        return u @ w2.t()
    return u @ w2.t() + bias


def apply_coords(x: torch.Tensor, Q: torch.Tensor) -> torch.Tensor:
    """仅把输入切到频率坐标（阶段 2 用）：u = x @ Q^T。"""
    return x @ Q.to(device=x.device, dtype=x.dtype).t()
