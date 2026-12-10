"""FSDTCWPT: Fused Selective Dual-Tree Complex Wavelet Packet Transform

定位：**特征分析与路由算子**，不是新的生成主干，不新增输出头。

对现有 DTCWPT 的三项升级（2026-12-02）：

  1. 双树实数能量直算
     只保留 |z|^2 = a^2 + b^2，不构造复数张量、不保留相位中间量。
     （现有 dtcwpt_opt.pyramid_fused 已是这个思路，这里统一为 streaming 归约版本。）

  2. 选择性小波包分解树
     完整 WPT 3 级的子带数是 4+16+64=84 个，逐级全展开在 4B 主干上不划算。
     本实现固定为「低频链选择性展开」：
       L1 完整 4 子带（L/H/V/D）
       L2 只展开 L
       L3 只展开 L2 的 L
     共 12 个子带（双树各 4×3），信息覆盖低频结构链 + L1 全部细节方向。
     说明：**不做运行期动态剪枝**。动态剪枝需要在 GPU 上取标量做分支判断，
     引入 host-device 同步，实测收益被同步开销吃掉；固定选择性树在结构上
     就把 84 降到 12，且完全静态、可融合、无同步。

  3. 方向描述 + 跨尺度一致性
     现有 Haar 双树的细节子带只有三个方向近似（LH=水平、HL=垂直、HH=对角），
     不是 DTCWT 的 6 方向。这里如实按三方向做统计，不冒充 6 方向：
       方向熵 H = -sum p_k log p_k / log 3         （归一化到 [0,1]）
       方向向量 (dom_x, dom_y) = sum p_k (cos, sin)(theta_k)，theta = 0/90/45
       集中度 conc = max p_k
     跨尺度一致性用相邻层细节能量比的对数差（越小越一致）：
       cons = 1 / (1 + |log(E_mid/E_low)| + |log(E_high/E_mid)|)

输出（9 维紧凑条件，给 HAFB-HG 的条件路由器）：
  [dir_entropy, dom_x, dom_y, conc,
   low_ratio, mid_ratio, high_ratio, scale_cons, structure_conf]

约束：
  * 无可学习参数 -> 不进 state_dict，不影响 ckpt，可零风险默认开启；
  * 内部 fp32 累积（能量平方/求和/归一化），最后 cast 回主 dtype；
  * 只对「通道 RMS 降维后的单通道能量场」做分解，不做逐通道 48 次分解。
"""

import math
import os
from typing import Dict, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

_S = 1.0 / math.sqrt(2.0)

OUT_DIM = 9

# G3/OP_028：严格等价执行层优化。置 0 一键回滚到逐点切片/roll 原始写法；默认 1。
#   (a) 预计算正交 Haar 1D 基（按 (n,device,dtype) 缓存），2D 分解用两次批量
#       matmul 替代多级 Python 切片运算；
#   (b) Tree B 的相对平移预计算为 gather 索引，避免每级生成 roll 临时量。
_G3_FUSED = os.environ.get("G3_FSDTCWPT_FUSED", "1") != "0"
_HAAR_BASIS = {}
_ROLL_IDX = {}


# ----------------------------------------------------------------------
# 底层：可分离 Haar（与 wavelet_loss.lwt2 同一口径，不复用 import 以保持
# 本模块零外部依赖；数值由 verify 脚本与 lwt2 逐点比对）
# ----------------------------------------------------------------------
def _haar4(x: torch.Tensor):
    """[..., H, W] -> (LL, LH, HL, HH)，每个 [..., H/2, W/2]。纯切片，可分离。"""
    ev = x[..., 0::2, :]
    od = x[..., 1::2, :]
    l1 = (ev + od) * _S
    h1 = (ev - od) * _S
    a = l1[..., :, 0::2]
    b = l1[..., :, 1::2]
    c = h1[..., :, 0::2]
    d = h1[..., :, 1::2]
    return ((a + b) * _S, (a - b) * _S, (c + d) * _S, (c - d) * _S)


def _roll2(v: torch.Tensor, sh: int, sw: int) -> torch.Tensor:
    return torch.roll(v, shifts=(int(sh), int(sw)), dims=(-2, -1))


def _pad_to_levels(x: torch.Tensor, levels: int) -> torch.Tensor:
    f = 2 ** int(levels)
    h, w = x.shape[-2], x.shape[-1]
    ph, pw = (f - h % f) % f, (f - w % f) % f
    if ph or pw:
        x = F.pad(x, (0, pw, 0, ph), mode="replicate")
    return x


# ----------------------------------------------------------------------
# G3：预计算常量 + 批量矩阵乘的 Haar 分解（与 _haar4 逐点等价）
# ----------------------------------------------------------------------
def _haar_basis(n: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    """正交 Haar 1D 分析基 [n,n]；前 n/2 行为低通，后 n/2 行为高通。

    行 i (i<n/2)：B[i,2i]=B[i,2i+1]=1/sqrt(2)；
    行 n/2+i：B[n/2+i,2i]=1/sqrt(2), B[n/2+i,2i+1]=-1/sqrt(2)。
    与 _haar4 的 even/odd 切片口径逐点一致。缓存避免每帧重建。
    """
    key = (int(n), str(device), str(dtype))
    b = _HAAR_BASIS.get(key)
    if b is None:
        with torch.inference_mode(False), torch.no_grad():
            m = int(n) // 2
            bb = torch.zeros(int(n), int(n), device=device, dtype=torch.float64)
            i = torch.arange(m, device=device, dtype=torch.long)
            bb[i, 2 * i] = _S
            bb[i, 2 * i + 1] = _S
            bb[m + i, 2 * i] = _S
            bb[m + i, 2 * i + 1] = -_S
            b = bb.to(dtype)
            if b.is_inference():
                b = b.clone()
        _HAAR_BASIS[key] = b
    return b


def _haar4_gemm(x: torch.Tensor):
    """[..., H, W] -> (LL, LH, HL, HH)，两次批量 matmul，逐点等价 _haar4。"""
    h, w = x.shape[-2], x.shape[-1]
    bh = _haar_basis(h, x.device, x.dtype)
    bw = _haar_basis(w, x.device, x.dtype)
    y = torch.matmul(torch.matmul(bh, x), bw.transpose(-2, -1))
    hh, hw = h // 2, w // 2
    return (y[..., :hh, :hw], y[..., :hh, hw:],
            y[..., hh:, :hw], y[..., hh:, hw:])


def _roll_idx(n: int, shift: int, device: torch.device) -> torch.Tensor:
    """torch.roll(v, shift) 的 gather 索引：out[i]=x[(i-shift)%n]。缓存。"""
    key = (int(n), int(shift), str(device))
    idx = _ROLL_IDX.get(key)
    if idx is None:
        i = torch.arange(int(n), device=device)
        idx = (i - (int(shift) % int(n))) % int(n)
        _ROLL_IDX[key] = idx
    return idx


def _roll2_gemm(v: torch.Tensor, sh: int, sw: int) -> torch.Tensor:
    return v.index_select(-2, _roll_idx(v.shape[-2], sh, v.device)) \
            .index_select(-1, _roll_idx(v.shape[-1], sw, v.device))


class FSDTCWPT(nn.Module):
    """融合・选择性・双树实能量小波包统计。

    Args:
        levels: 分解级数（默认 3；>3 时低频链继续展开）。
        shift: Tree B 的相对平移，与现有 DTCWPT 默认一致（1）。
        channel_reduce: 多通道 -> 单通道能量场的降维方式，'rms' | 'mean'。
        eps: 数值保护。
    """

    def __init__(self, levels: int = 3, shift: int = 1,
                 channel_reduce: str = "rms", eps: float = 1e-6):
        super().__init__()
        self.levels = max(1, int(levels))
        self.shift = int(shift)
        self.channel_reduce = str(channel_reduce)
        self.eps = float(eps)
        self.out_dim = OUT_DIM

    def extra_repr(self) -> str:
        return f"levels={self.levels} shift={self.shift} out_dim={self.out_dim}"

    # ------------------------------------------------------------------
    def _field(self, x: torch.Tensor) -> torch.Tensor:
        """[B,C,T,H,W] / [B,C,H,W] -> [B,T,H,W] / [B,H,W] 单通道能量场（fp32）。"""
        xf = x.float()
        if xf.dim() == 5:
            cdim = 1
        elif xf.dim() == 4:
            cdim = 1
        else:
            raise ValueError(f"FSDTCWPT 期望 4D/5D 输入，得到 {tuple(x.shape)}")
        if self.channel_reduce == "mean":
            f = xf.pow(2).mean(dim=cdim)
        else:  # rms：保持能量量纲
            f = xf.pow(2).mean(dim=cdim).clamp_min(0).sqrt()
        return f

    def _dt_split(self, a: torch.Tensor, b: torch.Tensor):
        """双树一次分解：返回 (a_LL, b_LL, [E_LL, E_LH, E_HL, E_HH])。

        实数能量直算 a^2+b^2，不构造复数张量。
        """
        if _G3_FUSED:
            aa = _haar4_gemm(a)
            bb = _haar4_gemm(_roll2_gemm(b, self.shift, self.shift))
        else:
            aa = _haar4(a)
            bb = _haar4(_roll2(b, self.shift, self.shift))
        e = [ca.pow(2) + cb.pow(2) for ca, cb in zip(aa, bb)]
        return aa[0], bb[0], e

    @staticmethod
    def _sum2d(t: torch.Tensor) -> torch.Tensor:
        """空间求和 -> 每帧一个标量（streaming 归约，立即丢弃大张量）。"""
        return t.sum(dim=(-2, -1))

    # ------------------------------------------------------------------
    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        """返回 {'cond': [B,T,9] 或 [B,9], 'ratios': ..., 'levels': ...}。"""
        orig_dim = x.dim()
        dt = x.dtype
        field = self._field(x)                       # fp32

        squeeze_t = False
        if field.dim() == 3:                         # [B,H,W]
            field = field.unsqueeze(1)               # [B,1,H,W]
            squeeze_t = True

        B, T, H, W = field.shape
        field = _pad_to_levels(field.reshape(B * T, H, W), self.levels)

        # ---- 选择性双树树：L1 全展开，L2/L3 只沿 L 链 ----
        # 与 dtcwpt_pyramid_coeffs 一致：根节点 Tree B 共 roll 2 次
        b_root = (_roll2_gemm(field, self.shift, self.shift) if _G3_FUSED
                  else _roll2(field, self.shift, self.shift))
        a_ll, b_ll, e1 = self._dt_split(field, b_root)      # L1: L,H,V,D
        lvl_e = [e1]
        a_cur, b_cur = a_ll, b_ll
        for _ in range(1, self.levels):
            a_cur, b_cur, e = self._dt_split(a_cur, b_cur)  # 只展开低频
            lvl_e.append(e)

        # ---- 命中归约：三级能量标量（[BT]） ----
        e_l1 = [self._sum2d(t) for t in e1]        # LL, LH, HL, HH
        detail_high = (e_l1[1] + e_l1[2] + e_l1[3]).clamp_min(0.0)

        if self.levels >= 2:
            e_l2 = [self._sum2d(t) for t in lvl_e[1]]
            detail_mid = (e_l2[1] + e_l2[2] + e_l2[3]).clamp_min(0.0)
            low = e_l2[0].clamp_min(0.0)
        else:
            detail_mid = torch.zeros_like(detail_high)
            low = e_l1[0].clamp_min(0.0)

        if self.levels >= 3:
            e_l3 = [self._sum2d(t) for t in lvl_e[2]]
            detail_mid = (detail_mid
                          + (e_l3[1] + e_l3[2] + e_l3[3]).clamp_min(0.0))
            low = e_l3[0].clamp_min(0.0)

        eps = self.eps
        total = (low + detail_mid + detail_high).clamp_min(eps)
        low_r = low / total
        mid_r = detail_mid / total
        high_r = detail_high / total

        # ---- 方向描述（L1 三个细节方向：LH=水平, HL=垂直, HH=对角） ----
        eh, ev, ed = e_l1[1].clamp_min(0), e_l1[2].clamp_min(0), e_l1[3].clamp_min(0)
        dtot = (eh + ev + ed).clamp_min(eps)
        ph, pv, pd = eh / dtot, ev / dtot, ed / dtot
        log3 = math.log(3.0)
        ent = -(ph * torch.log(ph + eps)
                + pv * torch.log(pv + eps)
                + pd * torch.log(pd + eps)) / log3
        ent = ent.clamp(0.0, 1.0)
        # 方向向量：0°(水平) / 90°(垂直) / 45°(对角)
        c45 = math.cos(math.pi / 4)
        dom_x = ph * 1.0 + pv * 0.0 + pd * c45      # ∈ [0,1]
        dom_y = ph * 0.0 + pv * 1.0 + pd * c45
        conc = torch.maximum(torch.maximum(ph, pv), pd)

        # ---- 跨尺度一致性：相邻层细节能量比的对数差 ----
        r1 = torch.log((detail_mid + eps) / (low + eps))
        r2 = torch.log((detail_high + eps) / (detail_mid + eps))
        scale_cons = 1.0 / (1.0 + r1.abs() + r2.abs())

        # ---- 结构置信度：低频占主导 且 方向集中（熵低） ----
        structure_conf = (low_r * (1.0 - ent)).clamp(0.0, 1.0)

        cond = torch.stack([ent, dom_x, dom_y, conc,
                            low_r, mid_r, high_r,
                            scale_cons, structure_conf], dim=-1)

        if squeeze_t:
            cond = cond.reshape(B, -1, OUT_DIM).squeeze(1)   # [B,9]
        else:
            cond = cond.reshape(B, T, OUT_DIM)               # [B,T,9]

        return {"cond": cond.to(dtype=dt),
                "ratios": torch.stack([low_r, mid_r, high_r], dim=-1).reshape(
                    *cond.shape[:-1], 3).to(dtype=dt),
                "levels": self.levels}


# ----------------------------------------------------------------------
# 可选辅助损失（默认权重 0，显式开启才参与训练）
# ----------------------------------------------------------------------
def fdstcwpt_band_ratio_loss(pred_cond: torch.Tensor,
                             target_cond: torch.Tensor,
                             eps: float = 1e-6) -> torch.Tensor:
    """跨尺度能量**比例**监督（不是绝对能量）。

    只约束 (low, mid, high) 三个比例，避免"高频能量越大越好"的失控：
    2 倍噪声下高频能量天然翻倍，若直接比绝对值反而奖励噪声。
    pred_cond / target_cond: [..., 9]，索引 4..6 为 low/mid/high 比例。
    """
    p = pred_cond[..., 4:7].float().clamp_min(0.0)
    t = target_cond[..., 4:7].float().clamp_min(0.0)
    p = p / p.sum(dim=-1, keepdim=True).clamp_min(eps)
    t = t / t.sum(dim=-1, keepdim=True).clamp_min(eps)
    return (p - t).abs().mean()


def fdstcwpt_scale_consistency_loss(pred_cond: torch.Tensor,
                                   target_cond: torch.Tensor) -> torch.Tensor:
    """跨尺度一致性：预测的尺度一致性不得低于目标，否则判为"细节与结构不相容"。"""
    p = pred_cond[..., 7].float()
    t = target_cond[..., 7].float()
    return F.relu(t - p).mean()


def build_fsdtcwpt(levels: int = 3, shift: int = 1) -> FSDTCWPT:
    return FSDTCWPT(levels=levels, shift=shift)
