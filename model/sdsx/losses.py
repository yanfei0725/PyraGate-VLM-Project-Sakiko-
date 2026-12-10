"""SDS-X 三项辅助损失（2026-12-06 用户拍板：口径直接定型、不跑消融，接线主 loss）。

审计备忘 ``audit_todo5_recon_20261206.md`` §10/§13.5。三项 target 全部来自**真实 x0 派生量**
（真值侧 ``detach``），不是伪监督、不引入孤儿参数：

  * ``structure_gradient_loss``：空间梯度（边缘）对齐。与 ``x0_hp_loss`` 不同——
    hp 罚 2×2 patch 内去均值残差幅值，这里罚横向/纵向梯度的方向与幅值偏差。
  * ``causal_loss``：**相邻帧 latent 差代理**。真实因果三元组 ``(s_t,a_t,s_{t+1})``
    无标注，故用「真实相邻帧差」当 target，罚预测相邻帧差与之偏差。
    这是**代理口径**，不等同真因果；``action`` 参数保留供将来接标注，当前忽略。
  * ``redundancy_loss``：**latent 通道去相关代理**。SCF 四类包张量未暴露到训练侧，
    故用 x0hat 的通道余弦 off-diagonal 平方罚冗余；这是**通道级代理**，
    不是真实包间冗余（真实包间需 SCF 前向取四类包复核）。

不传必需张量时返回 ``None``（兼容阶段 A 旧单测）；调用方据此跳过。
所有函数纯 CPU/张量可测，不持有可学习参数。
"""
from __future__ import annotations

from typing import Optional

import torch


def _spatial_grad(x: torch.Tensor):
    """[B,C,T,H,W] -> 横向 / 纵向空间差分（边缘响应）。"""
    gx = x[..., 1:] - x[..., :-1]
    gy = x[..., 1:, :] - x[..., :-1, :]
    return gx, gy


def structure_gradient_loss(
    pred: torch.Tensor,
    ref: torch.Tensor,
    frame_valid: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """空间梯度对齐损失（自监督，ref 侧 detach）。

    Args:
        pred: 预测 x0hat，形状 ``[B, C, T, H, W]``。
        ref: 真实 x0，形状与 ``pred`` 一致；函数内部 ``detach``，梯度只回 pred。
        frame_valid: 可选 ``[B, T]`` 帧有效掩码；全 False 时返回 0，避免除零。

    Returns:
        标量损失（横向 + 纵向梯度 MSE）。
    """
    if pred.shape != ref.shape:
        raise ValueError(f"shape 不一致: pred={pred.shape} ref={ref.shape}")

    ref = ref.detach()
    gxp, gyp = _spatial_grad(pred)
    gxr, gyr = _spatial_grad(ref)

    se_x = (gxp - gxr).pow(2)
    se_y = (gyp - gyr).pow(2)

    if frame_valid is not None:
        # 2026-12-06 接线修复：分母必须按 se 的完整形状广播统计，
        # 否则只除帧数会把 loss 放大 C*H*W 倍（真实训练实测 ~858 vs 应 ~2）。
        def _masked_mean(se, fv):
            w = fv.to(device=se.device, dtype=se.dtype).reshape(
                se.shape[0], 1, se.shape[2], 1, 1)
            return (se * w).sum() / w.expand_as(se).sum().clamp_min(1.0)
        # gx 差在 W 轴、gy 差在 H 轴，两者时间维都仍是 T，共用完整 frame_valid。
        return (_masked_mean(se_x, frame_valid)
                + _masked_mean(se_y, frame_valid)) * 0.5

    return (se_x.mean() + se_y.mean()) * 0.5


def structure_gradient_cauchy_loss(
    pred: torch.Tensor,
    ref: torch.Tensor,
    frame_valid: Optional[torch.Tensor] = None,
    cauchy_c: float = 0.1,
) -> torch.Tensor:
    """2026-12-07 新增：一阶空间梯度对齐的 Cauchy 鲁棒版。

    MSE 对大残差梯度线性增长，易被 latent 异常值主导；Cauchy
    ``c²·log1p((r/c)²)`` 对极端残差梯度饱和，保留小残差的灵敏度。
    真值侧 detach，梯度只回 pred。cauchy_c<=0 时退化为原 MSE 口径。
    """
    if pred.shape != ref.shape:
        raise ValueError(f"shape 不一致: pred={pred.shape} ref={ref.shape}")
    ref = ref.detach()
    gxp, gyp = _spatial_grad(pred)
    gxr, gyr = _spatial_grad(ref)

    def _robust(se: torch.Tensor) -> torch.Tensor:
        if float(cauchy_c) <= 0:
            return se
        c2 = float(cauchy_c) ** 2
        return c2 * torch.log1p(se / c2)

    se_x = _robust((gxp - gxr).pow(2))
    se_y = _robust((gyp - gyr).pow(2))

    if frame_valid is not None:
        def _masked_mean(se, fv):
            w = fv.to(device=se.device, dtype=se.dtype).reshape(
                se.shape[0], 1, se.shape[2], 1, 1)
            return (se * w).sum() / w.expand_as(se).sum().clamp_min(1.0)
        return (_masked_mean(se_x, frame_valid)
                + _masked_mean(se_y, frame_valid)) * 0.5
    return (se_x.mean() + se_y.mean()) * 0.5


def second_order_diff_loss(
    pred: torch.Tensor,
    ref: torch.Tensor,
    frame_valid: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """2026-12-07 新增：二阶差分（拉普拉斯）对齐，补局部形状过渡。

    ΔX = X[i+1,j]+X[i-1,j]+X[i,j+1]+X[i,j-1]-4X[i,j]（H/W 两维）。
    一阶梯度只约束边缘幅值，二阶差分约束"变化趋势"，对轮廓连续性敏感。
    真值侧 detach；L1 口径（对异常残差比 L2 更稳）。
    """
    if pred.shape != ref.shape:
        raise ValueError(f"shape 不一致: pred={pred.shape} ref={ref.shape}")
    ref = ref.detach()

    def _lap(x: torch.Tensor) -> torch.Tensor:
        # [B,C,T,H,W]，H/W 至少 3 才有意义；边界用 replicate 补齐避免尺寸变化。
        # 5D 张量的 replicate pad 必须给 3 对 (T,W,H) → size=6，只 pad 后三维。
        xp = torch.nn.functional.pad(x, (1, 1, 1, 1, 0, 0), mode="replicate")
        return (xp[..., 1:-1, 2:] + xp[..., 1:-1, :-2]
                + xp[..., 2:, 1:-1] + xp[..., :-2, 1:-1]
                - 4.0 * x)

    d_pred = _lap(pred)
    d_ref = _lap(ref)
    ad = (d_pred - d_ref).abs()
    if frame_valid is not None:
        w = frame_valid.to(device=ad.device, dtype=ad.dtype).reshape(
            ad.shape[0], 1, ad.shape[2], 1, 1)
        return (ad * w).sum() / w.expand_as(ad).sum().clamp_min(1.0)
    return ad.mean()


def causal_loss(
    pred_state: Optional[torch.Tensor] = None,
    action: Optional[torch.Tensor] = None,
    next_state: Optional[torch.Tensor] = None,
    frame_valid: Optional[torch.Tensor] = None,
) -> Optional[torch.Tensor]:
    """相邻帧差代理损失（自监督，真值侧 detach）。

    真因果三元组无标注，故以「真实 x0 的相邻帧差」为 target：
        pred_diff = pred[..., t+1] - pred[..., t]
        ref_diff  = (ref[..., t+1] - ref[..., t]).detach()
        loss = MSE(pred_diff, ref_diff)
    这罚的是**时间方向上的变化率对齐**，与 ``structure_gradient_loss`` 的空间
    梯度正交，不重复统计。``action`` 仅作签名兼容（将来接三元组标注时用），当前忽略。

    Args:
        pred_state: 预测 x0hat ``[B,C,T,H,W]``。
        action: 预留，忽略。
        next_state: 真实 x0 ``[B,C,T,H,W]``，内部 detach。
        frame_valid: 可选 ``[B,T]``；只对相邻两帧都有效的差分计数。

    Returns:
        标量损失；缺必需张量或 T<2 时返回 ``None``。
    """
    if pred_state is None or next_state is None:
        return None
    if pred_state.shape != next_state.shape:
        raise ValueError(f"shape 不一致: pred={pred_state.shape} ref={next_state.shape}")
    if pred_state.shape[2] < 2:
        return None

    pd = pred_state[..., 1:, :, :] - pred_state[..., :-1, :, :]
    rd = (next_state[..., 1:, :, :] - next_state[..., :-1, :, :]).detach()
    se = (pd - rd).pow(2)

    if frame_valid is not None:
        w = (frame_valid[:, 1:] * frame_valid[:, :-1]).to(
            device=se.device, dtype=se.dtype).reshape(
                se.shape[0], 1, se.shape[2], 1, 1)
        return (se * w).sum() / w.expand_as(se).sum().clamp_min(1.0)
    return se.mean()


def redundancy_loss(
    packets: Optional[torch.Tensor] = None,
) -> Optional[torch.Tensor]:
    """通道去相关（冗余代理）损失。

    SCF 四类包张量未暴露到训练侧，故以 latent 通道余弦 off-diagonal 平方为代理：
        x = packets.reshape(B, C, -1)；逐通道去均值 + L2 归一化
        g = x @ xᵀ / N  （通道相关矩阵）
        loss = mean(g[i,j]², i≠j)
    压低通道间线性冗余；真值侧不参与（纯自监督、无 detach 需求）。
    **这是 latent 通道级代理，不是 SCF 包级冗余**；包级复核需 SCF 前向取四类包。

    Args:
        packets: ``[B,C,T,H,W]``（或更高维）latent 张量。

    Returns:
        标量损失；缺张量或 C<2 时返回 ``None``。
    """
    if packets is None:
        return None
    if packets.ndim < 3:
        return None
    B, C = packets.shape[0], packets.shape[1]
    if C < 2:
        return None

    x = packets.reshape(B, C, -1)
    x = x - x.mean(dim=-1, keepdim=True)
    x = torch.nn.functional.normalize(x, p=2, dim=-1, eps=1e-6)
    g = torch.bmm(x, x.transpose(1, 2))  # 已 L2 归一化，内积即余弦，勿再除 N
    eye = torch.eye(C, device=g.device, dtype=g.dtype)
    off = g.pow(2) * (1.0 - eye)
    return off.sum() / (B * C * (C - 1))
