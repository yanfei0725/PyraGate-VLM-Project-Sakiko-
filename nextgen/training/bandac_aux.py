"""高频子带空间自相关损失 BandAutocorr（2026-12-16，默认关，PYRAGATE_NG_BANDAC=1 开）。

因果证据（STMR 阶段 2 四频带诊断，6 样本一致，step14272）：
  含噪输入 xt → 预测 x0hat → 真图 x0 的子带空间自相关（LL/LH/HL）：
    LL: 0.014 → 0.602 → 0.695   恢复率 ~87%
    LH: 0.001 → 0.003 → 0.127   恢复率 ~1.6%
    HL: 0.002 → 0.003 → 0.125   恢复率 ~1.6%
  即模型学会了低频结构，但高频空间结构几乎没学到。高频因果交换实验证明
  高频空间结构（非幅度）决定清晰/彩噪。PatchVar 压幅度、GradStruct 对齐
  像素梯度都失败——都没约束子带空间自相关。

本损失对 x0hat 与真图 x0 各做 2×2 正交 Haar，约束 LH/HL 子带的空间自相关
一致（真图侧 stopgrad）。HH 不约束：真图 HH 自相关为负（棋盘交替），强制
对齐无意义且易引入伪影。零新增参数、零 buffer；高噪声区 mask（u>=u_min）。

注意：自相关是全局标量，梯度信号比逐 token TRD 弱；本损失作为针对性
修正，须经多样本 rollout + 真看图验收，不能单凭 loss 下降宣称成功。
回滚：PYRAGATE_NG_BANDAC=0 完全等价旧路径。
"""
from __future__ import annotations

import os

import torch


def bandac_enabled() -> bool:
    return os.environ.get("PYRAGATE_NG_BANDAC", "0").strip().lower() in {
        "1", "true", "yes", "on"}


def haar_bands(x: torch.Tensor) -> dict[str, torch.Tensor]:
    """[B,C,T,H,W] -> {LL,LH,HL,HH: [B,C,T,H/2,W/2]} 正交 2x2 Haar。"""
    b, c, t, h, w = x.shape
    # patch (pt=1,ph=2,pw=2)；T 不变，空间 2x2
    p = x.reshape(b, c, t, h // 2, 2, w // 2, 2)
    a = p[..., 0, :, 0].float()
    bb = p[..., 0, :, 1].float()
    cc = p[..., 1, :, 0].float()
    dd = p[..., 1, :, 1].float()
    return {
        "LL": (a + bb + cc + dd) * 0.5,
        "LH": (a - bb + cc - dd) * 0.5,
        "HL": (a + bb - cc - dd) * 0.5,
        "HH": (a - bb - cc + dd) * 0.5,
    }


def _autocorr_per_sample(x: torch.Tensor, dim: int, eps: float = 1e-6) -> torch.Tensor:
    """子带图沿空间维的相邻 token 自相关，返回 [B]。

    x: [B,C,T,Hs,Ws]；dim=-2 沿 H，-1 沿 W。分子分母各自去均值，
    分母 clamp 到 eps 再 sqrt，避免全零子带除零；无 .item()/同步。
    """
    if dim == -2:
        a, b = x[..., :-1, :], x[..., 1:, :]
    else:
        a, b = x[..., :, :-1], x[..., :, 1:]
    a = a - a.mean(dim=(-2, -1), keepdim=True)
    b = b - b.mean(dim=(-2, -1), keepdim=True)
    num = (a * b).mean(dim=(-2, -1))                       # [B,C,T]
    den = (a.pow(2).mean(dim=(-2, -1)) *
           b.pow(2).mean(dim=(-2, -1))).clamp_min(eps).sqrt()
    return (num / den).mean(dim=(1, 2))                     # [B]


class BandAutocorrAux:
    def __init__(self):
        self.on = bandac_enabled()
        self.u_min = float(os.environ.get("PYRAGATE_NG_BANDAC_U_MIN", "0.6") or 0.6)
        self.weight = float(os.environ.get("PYRAGATE_NG_BANDAC_W", "0.5") or 0.5)
        self.eps = float(os.environ.get("PYRAGATE_NG_BANDAC_EPS", "1e-6") or 1e-6)
        _bands = os.environ.get("PYRAGATE_NG_BANDAC_BANDS", "LH,HL")
        self.bands = [s.strip() for s in _bands.split(",") if s.strip() in {"LH", "HL"}]

    def __call__(self, v_pred: torch.Tensor, x_u: torch.Tensor, x0: torch.Tensor,
                 sigma: torch.Tensor, want_detail: bool = False):
        if not self.on or not self.bands:
            return None, {}
        v = v_pred.float()
        u = sigma.float().reshape(-1)
        mask = (u >= self.u_min)
        if not bool(mask.any()):
            return None, {}
        uf = u.view(-1, *([1] * (v.dim() - 1)))
        x0hat = x_u.float() - uf * v
        x0f = x0.float()

        pb = haar_bands(x0hat)
        tb = haar_bands(x0f)
        per_sample = None
        detail_ac = {}
        for band in self.bands:
            p, t = pb[band], tb[band].detach()
            for dim, tag in ((-2, "h"), (-1, "w")):
                ac_p = _autocorr_per_sample(p, dim, self.eps)
                ac_t = _autocorr_per_sample(t, dim, self.eps)
                term = (ac_p - ac_t).pow(2)
                per_sample = term if per_sample is None else per_sample + term
                if want_detail:
                    detail_ac[f"{band}_{tag}_pred"] = round(float(ac_p.detach().mean()), 4)
                    detail_ac[f"{band}_{tag}_true"] = round(float(ac_t.detach().mean()), 4)
        n_terms = 2 * len(self.bands)
        per_sample = per_sample / max(1, n_terms)
        loss = ((per_sample * mask.float()).sum() /
                mask.float().sum().clamp_min(1.0)) * self.weight
        loss = torch.nan_to_num(loss, nan=0.0, posinf=0.0, neginf=0.0)
        detail = {}
        if want_detail:
            detail = {
                "bandac_loss": float(loss.detach()),
                "bandac_n": int(mask.sum()),
                **detail_ac,
            }
        return loss, detail
