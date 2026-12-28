"""原始 SXPLCore 扩容对齐版 + 自研 ChebRational 有理函数叠加补丁。

同时叠加 SXPL 和有理函数」, 且 SXPL 必须是「直接扩容对齐版本」(hidden=14336
功能群不降秩, sxpl_teacher_init.build_full 机制D), 不是在原生 FFN 上改的版本。

做法:
  - 骨架 = 原始 SXPLCore 四部分 (SpatialRipple + FunctionalRipple +
    CrossDomainCoupling + StateUpdate), 满容量 14336 功能群, 从教师 W1/b1/W2/b2
    热启对齐 (step0 继承教师 FFN 函数)。
  - 激活 = 自研 ChebRational 有理函数 (替换 install() 里的 F.gelu(tanh))。
    系数直接复用 30L 有理函数达标基线 actA.a/b/mu/sigma/tscale (每层独立拟合
    真实 zA=W1 x+b1 分布上的 GELU_tanh), 与 SXPLCore group_map 输入分布一致。
  - 计算图里既无 GELU 也无教师 FFN, teacher-free。

装回 FFN 槽口径: delta = SXPLCore(x, grid) - x (M85 block 自己做 addcmul 残差)。
"""
import math
import os
import torch
import torch.nn as nn
import torch.nn.functional as F

import sxpl_core as SC
import sxpl_teacher_init as STI
from cheb_rational import ChebRational
from thesis_t1_sxplcore import _spatial_forward_no_conv3d  # ROCm MIOpen Conv3d 规避

BASELINE = ("<K_ROOT>/ai/_engines/_bridge/pyragate/outputs/theseus/lp_nbr_r/r6/"
            "finetune/BASELINE_LP30_fullwidth_r2d30.pt")


ALIGNED = ("<K_ROOT>/ai/_engines/_bridge/pyragate/outputs/theseus/lp_nbr_r/"
           "sxpl_aligned/cheb_rational_sxpl_aligned.pt")


def load_rational(BASE=ALIGNED):
    """加载每层 ChebRational 系数 (R0, 30层)。

    支持两种格式 (自动识别):
      - 对齐版 (align_sxpl_rational.py 产物): 顶层 a/b/mu/sigma/tscale,
        在扩容对齐版 SXPLCore 真实激活分布 z=W1x+b1 上拟合 GELU_tanh。默认。
      - 旧基线 (BASELINE_LP30 fullwidth_r2d30): st['state']['actA.*'],
        解耦后 W_A 分布 + R6 2D 任务精调 (与教师 W1/b1 分布不匹配, 保留可回滚)。
    """
    st = torch.load(BASE, map_location="cpu", weights_only=False)
    aligned = "a" in st and "actA.a" not in st.get("state", {})
    cfg = st.get("cfg", {})
    mode = cfg.get("mode", "r0") if aligned else "r0"
    n_groups = int(cfg.get("n_groups", 1)) if mode == "r1" else 1
    rat = ChebRational(mode=mode, n_layers=30, n_groups=n_groups,
                       u_clamp=float(cfg.get("u_clamp", 10.0)))
    with torch.no_grad():
        if aligned:
            rat.a.copy_(st["a"])
            rat.b.copy_(st["b"])
            rat.mu.copy_(st["mu"])
            rat.sigma.copy_(st["sigma"])
            rat.tscale.copy_(st["tscale"])
        else:
            s = st["state"]
            rat.a.copy_(s["actA.a"])
            rat.b.copy_(s["actA.b"])
            rat.mu.copy_(s["actA.mu"])
            rat.sigma.copy_(s["actA.sigma"])
            rat.tscale.copy_(s["actA.tscale"])
    rat.restore_fp32()
    rat.eval()
    for p in rat.parameters():
        p.requires_grad_(False)
    return rat


def install_rational(rat, fused=True):
    """先装 STI.install() 的 SXPLCore 四部分补丁, 再把功能群激活换成有理函数。

    每个 FunctionalRipple 实例须绑定 .layer_idx (0..29), 用于取该层有理系数。

    RDNA3/gfx1100 融合加速 (默认开启, fused=True):
      把 [map_bias + ChebRational + 群耦合 einsum] 三段融合为单 pass Triton kernel
      (fused_rational_triton.py), 消除 FP32 展开中间张量与额外写回。
      开关/回退:
        - install_rational(rat, fused=False) 或 PYRAGATE_FUSED_RATIONAL=0 关闭融合;
        - 仅 R0 (n_groups=1) + BF16 + CUDA/ROCm + Triton 可用时启用, 否则自动回退原版;
        - PYRAGATE_FUSED_VERBOSE=1 打印启用状态与回退原因。
      所有调用 SR.install_rational(rat) 的入口自动生效, 无需逐一修改。
    """
    STI.install()
    SC.SpatialRipple.forward = _spatial_forward_no_conv3d
    _rat = rat

    # ---- 融合路径初始化 (默认开启, 安全条件不满足时回退原版) ----
    _fused_act = None
    _fallback_reason = ""
    _env_fused = os.environ.get("PYRAGATE_FUSED_RATIONAL", "1").strip().lower()
    _verbose = os.environ.get("PYRAGATE_FUSED_VERBOSE", "0").strip() == "1"
    if not fused or _env_fused in ("0", "false", "no", "off"):
        _fallback_reason = "显式关闭 (fused=False 或 PYRAGATE_FUSED_RATIONAL=0)"
    elif getattr(rat, "mode", "r0") != "r0" or getattr(rat, "n_groups", 1) != 1:
        _fallback_reason = (f"仅支持 R0 (mode={getattr(rat, 'mode', 'r0')}, "
                            f"n_groups={getattr(rat, 'n_groups', 1)})")
    else:
        try:
            import fused_rational_triton as FRT
            if FRT.FusedRationalActivator is None:
                _fallback_reason = "Triton 不可用"
            else:
                _fused_act = FRT.FusedRationalActivator(rat)
        except Exception as _e:
            _fused_act = None
            _fallback_reason = f"融合初始化失败: {_e}"
    if _fused_act is not None or _verbose:
        _tag = "ON (fused_rational_triton)" if _fused_act is not None else f"OFF ({_fallback_reason})"
        print(f"[sxplcore+rat] fused rational = {_tag}", flush=True)

    def fr_forward_rational(self, x, cond=None, query_idx=None, kv_idx=None):
        b, n, d = x.shape
        g, dg = self.cfg.groups, self.cfg.group_dim
        z = self.group_map(x).reshape(b, n, g, dg)
        li = int(getattr(self, "layer_idx", 0))
        a = self.a_base
        if cond is not None:
            c = cond if cond.ndim == 2 else cond.mean(dim=1)
            delta = self.cond_up(F.silu(self.cond_down(c))).reshape(b, g, g)
            a = a.unsqueeze(0) + delta
        # ★ 融合路径: 单 pass 完成 map_bias + ChebRational + 群耦合 (保持逐层 BF16 舍入语义)
        if (_fused_act is not None and z.dtype == torch.bfloat16 and z.is_cuda
                and a.dtype == torch.bfloat16 and a.dim() in (2, 3)):
            bias = self.map_bias.view(1, 1, g, dg).to(z.dtype) if hasattr(self, "map_bias") else None
            zp = _fused_act(z, bias, a, li)
        else:
            # ★ 原版回退链路: 自研 ChebRational 有理函数 (替换 GELU_tanh), 逐层独立系数
            if hasattr(self, "map_bias"):
                z = z + self.map_bias.view(1, 1, g, dg).to(z.dtype)
            z = _rat(z, layer_idx=li).to(z.dtype)
            if a.dim() == 3:
                zp = torch.einsum("bngd,bgh->bnhd", z, a)
            else:
                zp = torch.einsum("bngd,gh->bnhd", z, a)
        zpf = zp.reshape(b, n, g * dg)
        if query_idx is not None:
            xg = x.gather(1, query_idx.unsqueeze(-1).expand(-1, -1, d))
            zg = zpf.gather(1, query_idx.unsqueeze(-1).expand(-1, -1, g * dg))
            out = torch.zeros_like(x)
            out.scatter_(1, query_idx.unsqueeze(-1).expand(-1, -1, d), zg)
            y = self.group_out(out) if getattr(self, "skip_out", False) else self.out(self.group_out(out))
        else:
            y = self.group_out(zpf) if getattr(self, "skip_out", False) else self.out(self.group_out(zpf))
        if hasattr(self, "out_bias"):
            y = y + self.out_bias.view(1, 1, -1).to(y.dtype)
        return y

    SC.FunctionalRipple.forward = fr_forward_rational
    return _rat


class BlockDiagLowRankLinear(nn.Module):
    """W ≈ B + U V^T 结构化线性层, 接口对齐 nn.Linear(D, D, bias=False)。

    B = diag(B_1,...,B_nb): 块对角, 保留每个 128 维子空间(对齐 M85 24 头)内完整线性变换;
    U V^T: 秩 r 全局耦合, 负责跨块信息传播, 不让所有信息挤过 r 维瓶颈。
    参数量 = nb*bs^2 + 2*D*r = 0.393M + 0.393M = 0.786M (vs 全秩 9.437M, 省 91.7%)。
    from_dense(W) 用 SVD 把任意全秩 W 分解进来, 供压缩假设逐层量化。
    """
    def __init__(self, D=3072, n_blocks=24, rank=64, dtype=torch.bfloat16):
        super().__init__()
        assert D % n_blocks == 0, "dim 必须能被块数整除"
        self.D, self.nb, self.bs, self.r = D, n_blocks, D // n_blocks, rank
        self.B = nn.Parameter(torch.zeros(n_blocks, self.bs, self.bs, dtype=dtype))  # [nb,bs_in,bs_out]
        self.U = nn.Parameter(torch.zeros(D, rank, dtype=dtype))
        self.V = nn.Parameter(torch.zeros(D, rank, dtype=dtype))

    @torch.no_grad()
    def from_dense(self, W):
        """把全秩 W [D_out, D_in] 近似分解为 B(块对角) + U V^T, 返回相对误差。"""
        D = self.D
        nb, bs, r = self.nb, self.bs, self.r
        Wf = W.float().reshape(nb, bs, nb, bs)  # [out_blk, out_i, in_blk, in_j]
        # 对角块 (out_blk == in_blk): 存成 [nb, bs_in, bs_out]
        diag = torch.stack([Wf[b, :, b, :] for b in range(nb)], dim=0)   # [nb,bs_out,bs_in]
        self.B.copy_(diag.transpose(1, 2).to(self.B.dtype))
        # 残差 R = W - B_dense, 低秩 SVD 拟合 R ≈ U V^T
        R = W.float().clone()
        for b in range(nb):
            R[b * bs:(b + 1) * bs, b * bs:(b + 1) * bs] = 0.0
        P, S, Qh = torch.linalg.svd(R, full_matrices=False)
        k = min(r, S.numel())
        U = P[:, :k] * S[:k].sqrt().unsqueeze(0)
        V = Qh[:k, :].T * S[:k].sqrt().unsqueeze(0)
        self.U.zero_(); self.V.zero_()
        self.U[:, :k].copy_(U.to(self.U.dtype))
        self.V[:, :k].copy_(V.to(self.V.dtype))
        approx = self.reconstruct().float()
        return ((approx - W.float()).norm() / (W.float().norm() + 1e-12)).item()

    def reconstruct(self):
        """重建等价全秩 W [D, D]。"""
        B_dense = torch.zeros(self.D, self.D, device=self.B.device, dtype=self.B.dtype)
        for b in range(self.nb):
            s = slice(b * self.bs, (b + 1) * self.bs)
            B_dense[s, s] = self.B[b].T  # [bs_out, bs_in]
        return B_dense + self.U @ self.V.T

    def forward(self, x):
        lead = x.shape[:-1]
        xf = x.reshape(-1, self.D)
        xb = xf.reshape(-1, self.nb, self.bs)  # [*, nb, bs_in]
        yb = torch.einsum("...bg,bgh->...bh", xb, self.B.to(xb.dtype)).reshape(-1, self.D)
        ylr = (xf @ self.V.to(xf.dtype)) @ self.U.to(xf.dtype).T
        return (yb + ylr).reshape(*lead, self.D)


class DLoRLinear(nn.Module):
    """方案 §「对角项 + 低秩项」DLoR: W = diag(d) + U V^T, 接口对齐 nn.Linear(D,D,bias=False)。

    对角项 d 保留逐通道局部自由度 (避免纯低秩表达坍缩, 恢复通用逼近能力),
    低秩 U V^T 负责跨通道全局耦合。参数 = D + 2*D*r = 3072+2*3072*64 = 0.396M/张
    (vs 全秩 9.437M, 省 95.8%, 即方案所写 0.40M = 4.2%)。
    from_dense(W) 直接继承对角 diag(W), 再对残差做 SVD 分解。
    """
    def __init__(self, D=3072, rank=64, dtype=torch.bfloat16):
        super().__init__()
        self.D, self.r = D, rank
        self.d = nn.Parameter(torch.zeros(D, dtype=dtype))       # 对角 [D]
        self.U = nn.Parameter(torch.zeros(D, rank, dtype=dtype))
        self.V = nn.Parameter(torch.zeros(D, rank, dtype=dtype))

    @torch.no_grad()
    def from_dense(self, W):
        """把全秩 W [D,D] 分解为 diag(d) + U V^T, 返回相对误差。"""
        Wf = W.float()
        self.d.copy_(torch.diag(Wf).to(self.d.dtype))
        R = Wf - torch.diag(torch.diag(Wf))
        P, S, Qh = torch.linalg.svd(R, full_matrices=False)
        k = min(self.r, S.numel())
        U = P[:, :k] * S[:k].sqrt().unsqueeze(0)
        V = Qh[:k, :].T * S[:k].sqrt().unsqueeze(0)
        self.U.zero_(); self.V.zero_()
        self.U[:, :k].copy_(U.to(self.U.dtype))
        self.V[:, :k].copy_(V.to(self.V.dtype))
        approx = self.reconstruct().float()
        return ((approx - Wf).norm() / (Wf.norm() + 1e-12)).item()

    def reconstruct(self):
        return torch.diag(self.d.float()) + self.U.float() @ self.V.float().T

    def forward(self, x):
        lead = x.shape[:-1]
        xf = x.reshape(-1, self.D)
        yd = xf * self.d.to(xf.dtype)
        ylr = (xf @ self.V.to(xf.dtype)) @ self.U.to(xf.dtype).T
        return (yd + ylr).reshape(*lead, self.D)


def _coupling_target_W(slot, D, seed, dev, dtype):
    """确定性生成打开态目标全秩矩阵 (full 与 bdlr 同槽拿到完全相同的 W, 保证 A/B 干净)。"""
    g = torch.Generator(device="cpu").manual_seed(20261223 + slot)
    return (seed * torch.randn(D, D, generator=g)).to(dev, dtype)


def open_or_compress_coupling(m, mode="sleep", seed=1e-5, rank=64, n_blocks=24,
                              dtype=torch.bfloat16):
    """三张 3072x3072 矩阵的开合/结构模式。

    sleep      : 全零 + skip=True (对齐基线, 逐位复刻教师 FFN)。
    sleep_dlor : 全零 DLoR 结构(diag+U V^T) + skip=True (默认压缩: 逐位等价 sleep,
                 三张从 28.31M/层 -> 1.19M/层, 零画质损失, 训练时 d/U/V 即压缩可训参数)。
    full       : 全秩 SEED 种子 + skip=False (真打开, 梯度链通)。
    bdlr       : 块对角(24x128)+低秩(r64) SEED 种子 + skip=False。
    dlr        : 方案 §对角项+低秩项 DLoR(diag+U V^T) SEED 种子 + skip=False。
    """
    dev = m.spatial.out.weight.device
    D = m.spatial.out.weight.shape[0]
    if mode == "sleep_dlor":
        m.spatial.skip = True
        m.coupling.skip = True
        # d=0 保证行为对齐基线; U/V 给极小非零种子, 避免将来打开 skip 训练时

        # 当前 skip=True 下 DLoR 不参与前向, 故输出仍与 sleep 逐位等价。
        for slot, (parent, attr) in enumerate([
            (m.spatial, "out"), (m.coupling, "s_from_f"), (m.coupling, "f_from_s")
        ]):
            lin = DLoRLinear(D, rank, dtype=dtype).to(dev)
            g = torch.Generator(device="cpu").manual_seed(777000 + slot)
            with torch.no_grad():
                lin.U.copy_((1e-3 * torch.randn(D, rank, generator=g)).to(dev, dtype))
                lin.V.copy_((1e-3 * torch.randn(D, rank, generator=g)).to(dev, dtype))
            setattr(parent, attr, lin)
        return
    if mode == "sleep":
        m.spatial.skip = True
        m.coupling.skip = True
        with torch.no_grad():
            m.spatial.out.weight.zero_()
            m.coupling.s_from_f.weight.zero_()
            m.coupling.f_from_s.weight.zero_()
        return
    assert mode in ("full", "bdlr", "dlr"), f"未知模式 {mode}"
    with torch.no_grad():
        # dwconv 中心置 1 (近似恒等局部传播), 耦合 gamma 从 log(0.5)
        dw = m.spatial.dwconv.weight
        dw.zero_()
        dw[:, :, 1, 1, 1] = 1.0
        m.coupling.log_gamma_s.fill_(math.log(0.5))
        m.coupling.log_gamma_f.fill_(math.log(0.5))
        for slot, (parent, attr) in enumerate([
            (m.spatial, "out"), (m.coupling, "s_from_f"), (m.coupling, "f_from_s")
        ]):
            W = _coupling_target_W(slot, D, seed, dev, dtype)
            if mode == "full":
                getattr(parent, attr).weight.copy_(W)
            elif mode == "bdlr":
                lin = BlockDiagLowRankLinear(D, n_blocks, rank, dtype=dtype).to(dev)
                err = lin.from_dense(W)
                setattr(parent, attr, lin)
                if slot == 0:
                    print(f"    [bdlr] 块对角+低秩 r{rank} 对全秩 SEED 矩阵分解 rel={err:.4f}", flush=True)
            else:  # dlr
                lin = DLoRLinear(D, rank, dtype=dtype).to(dev)
                err = lin.from_dense(W)
                setattr(parent, attr, lin)
                if slot == 0:
                    print(f"    [dlr] 对角+低秩 r{rank} 对全秩 SEED 矩阵分解 rel={err:.4f}", flush=True)
    m.spatial.skip = False
    m.coupling.skip = False


def build_core_rational(f, li, rat, device="cpu", dtype=torch.bfloat16, D=3072, H=14336, G=8,
                        dedup_out=True, coupling_mode="sleep_dlor", coupling_seed=1e-5,
                        bdlr_rank=64, bdlr_blocks=24):
    """扩容对齐版 SXPLCore (14336 功能群) + 绑定第 li 层有理函数系数。

    dedup_out=True (默认新路径): functional.out.weight 严格为 eye(D) 恒等阵,
    经单层/端到端逐位验证 max_abs_diff=0.0, 以 Identity 跳过, 每层省 9.44M
    (30 层 0.283B) 零精度损失; 不动空间涟漪 / 双域耦合。传 False 可回滚旧路径。
    coupling_mode: sleep_dlor(默认压缩: DLoR零结构,逐位等价对齐基线) /
                   sleep(全秩零回滚) / full(全秩打开) / bdlr(块对角+低秩) / dlr(方案对角+低秩打开)。
    """
    from sxpl_core import SXPLConfig
    cfg = SXPLConfig(dim=D, groups=G, group_dim=64, enabled=True)
    m = STI.build_full(cfg, hidden=H, groups=G, device=device, dtype=dtype)
    W1 = f.get_tensor(f"blocks.{li}.ffn.0.weight").to(dtype)
    b1 = f.get_tensor(f"blocks.{li}.ffn.0.bias").to(dtype)
    W2 = f.get_tensor(f"blocks.{li}.ffn.2.weight").to(dtype)
    b2 = f.get_tensor(f"blocks.{li}.ffn.2.bias").to(dtype)
    fr = m.functional
    fr.layer_idx = li
    with torch.no_grad():
        fr.group_map.weight.copy_(W1)
        fr.group_out.weight.copy_(W2)
        fr.map_bias.copy_(b1)
        fr.out_bias.copy_(b2)
        fr.a_base.copy_(torch.eye(G, dtype=dtype))
        if dedup_out:
            # identity 恒等投影去重: 逐位等价 (eye * x == x), 免存 9.44M/层
            fr.skip_out = True
            fr.out = torch.nn.Identity()
        else:
            fr.out.weight.copy_(torch.eye(D, dtype=dtype))
        m.update.scale.fill_(1.0)
    open_or_compress_coupling(m, mode=coupling_mode, seed=coupling_seed,
                              rank=bdlr_rank, n_blocks=bdlr_blocks, dtype=dtype)
    m.eval().requires_grad_(False)
    del W1, b1, W2, b2
    return m
