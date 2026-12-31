# -*- coding: utf-8 -*-
"""Sakiko Native Fusion — 零新增参数、免训练、数学等价的 SXPL 推理计算重构。

针对 720P 5 秒 (75,600 token) 下 FunctionalRipple 物化完整 [B,N,12800] BF16
(2.02 GiB) ×2 (z + zp) 的显存/访存瓶颈，且真实 ckpt 满足 a_base = eye(G)、
推理 cond=None：群耦合 z -> einsum(z, I) 为严格恒等，FunctionalRipple 完全
逐 token 独立。

三项改造（全部零新增参数，不改模型函数，不改权重，可回滚）：
  A. 恒等耦合特化：a = eye(G) 且 cond=None 时，跳过 8×8 群耦合混合，
     直接写 r（FP32 下 1.0*r + 0 == r 精确，BF16 输出逐位等价）。
     更一般的静态 a 可预折叠进 group_out: W2_eff = W2 (A0^T ⊗ I_dg)。
  B. Clenshaw recurrence 计算分子 P(u)=Σ_{i=0..5} a_i T_i(u)，
     分母 Q(u)=1+v(d1+v(d2+v d3)), v=u² (Horner)。零新增参数，
     减少同时存活的多项式中间值；FP32 内差 ~1e-6，BF16 输出近逐位。
  C. token 分块：把 FunctionalRipple 按 token 分块执行
     group_map -> bias -> ChebRational -> group_out，中间的 [ch,12800]
     峰值从 2.02 GiB 降到 ch/75600 × 2.02 GiB，逐位等价（逐 token 无依赖）。

开关：
  PYRAGATE_NATIVE_FUSION=0  关闭，回退原 fused_rational_triton 路径
  PYRAGATE_NATIVE_CHUNK=N   分块 token 数（默认 16384）
  PYRAGATE_NATIVE_CLENSHAW=0 关闭 Clenshaw/Horner，用原显式 T0..T5（仅作 A/B 对照）
"""
import os, sys
import torch
import torch.nn.functional as F

try:
    import triton
    import triton.language as tl
    _HAS_TRITON = True
except Exception:
    _HAS_TRITON = False


if _HAS_TRITON:
    @triton.jit
    def _fused_bias_rat_id(
        Z, BIAS, O,
        N: tl.constexpr, G: tl.constexpr, DG: tl.constexpr,
        HAS_BIAS: tl.constexpr, BLOCK_D: tl.constexpr,
        CLENSHAW: tl.constexpr,
        A0: tl.constexpr, A1: tl.constexpr, A2: tl.constexpr,
        A3: tl.constexpr, A4: tl.constexpr, A5: tl.constexpr,
        D1: tl.constexpr, D2: tl.constexpr, D3: tl.constexpr,
        MU: tl.constexpr, INV_S: tl.constexpr, U_CLAMP: tl.constexpr,
    ):
        """每 program 处理 (bn, d_block)：寄存器内算 R(x)，a=eye(G) 时直接 store r。

        保留两处 BF16 舍入语义（与原 fused_rational_triton 一致）：
          x = (zraw + bias).to(bf16).to(fp32)
          r = (P / Q).to(bf16).to(fp32)
        """
        pid_bn, pid_d = tl.program_id(0), tl.program_id(1)
        offs_d = pid_d * BLOCK_D + tl.arange(0, BLOCK_D)
        mask_d = offs_d < DG
        offs_g = tl.arange(0, G)
        z_base = Z + pid_bn * (G * DG)
        o_base = O + pid_bn * (G * DG)
        for g in range(G):
            zraw = tl.load(z_base + g * DG + offs_d, mask=mask_d, other=0.0).to(tl.float32)
            if HAS_BIAS:
                bias = tl.load(BIAS + g * DG + offs_d, mask=mask_d, other=0.0).to(tl.float32)
                x = (zraw + bias).to(tl.bfloat16).to(tl.float32)
            else:
                x = zraw.to(tl.bfloat16).to(tl.float32)
            u = tl.minimum(tl.maximum((x - MU) * INV_S, -U_CLAMP), U_CLAMP)
            if CLENSHAW:
                # Clenshaw for P = sum_{i=0..5} a_i T_i(u):
                #   c5=a5, c_k=2u c_{k+1} - c_{k+2} + a_k, P = u c1 - c2 + a0
                c5 = A5 + tl.zeros([BLOCK_D], tl.float32)
                c4 = 2.0 * u * c5 + A4
                c3 = 2.0 * u * c4 - c5 + A3
                c2 = 2.0 * u * c3 - c4 + A2
                c1 = 2.0 * u * c2 - c3 + A1
                P = u * c1 - c2 + A0
                # Horner for Q = 1 + d1 u^2 + d2 u^4 + d3 u^6, v=u^2
                v = u * u
                Q = 1.0 + v * (D1 + v * (D2 + v * D3))
            else:
                u2 = u * u
                u4 = u2 * u2
                u6 = u4 * u2
                T0 = tl.full([BLOCK_D], 1.0, tl.float32)
                T1 = u
                T2 = 2.0 * u * T1 - T0
                T3 = 2.0 * u * T2 - T1
                T4 = 2.0 * u * T3 - T2
                T5 = 2.0 * u * T4 - T3
                P = A0 * T0 + A1 * T1 + A2 * T2 + A3 * T3 + A4 * T4 + A5 * T5
                Q = 1.0 + D1 * u2 + D2 * u4 + D3 * u6
            r = (P / Q).to(tl.bfloat16).to(tl.float32)
            tl.store(o_base + g * DG + offs_d, r.to(tl.bfloat16), mask=mask_d)

    class NativeRationalActivator:
        """按 layer_idx constexpr 特化的 kernel 封装（系数构造时一次读出）。"""
        def __init__(self, rat, block_d=None, num_warps=4, clenshaw=True):
            self.rat = rat
            self.block_d = block_d
            self.num_warps = int(num_warps)
            self.clenshaw = bool(clenshaw)
            a_eff = (rat.a / rat.tscale).detach()
            d = F.softplus(rat.b.detach())
            self._coefs = []
            for li in range(rat.n_layers):
                ae, bd = a_eff[li, 0], d[li, 0]
                self._coefs.append((
                    float(ae[0]), float(ae[1]), float(ae[2]),
                    float(ae[3]), float(ae[4]), float(ae[5]),
                    float(bd[0]), float(bd[1]), float(bd[2]),
                    float(rat.mu[li, 0]),
                    1.0 / (float(rat.sigma[li, 0]) + rat.eps),
                    float(rat.u_clamp),
                ))

        def __call__(self, zraw, bias, li, chunk_n, inplace=True):
            """zraw: [1, chunk_n, G, DG] BF16 (group_map 输出, 未加 bias) -> +bias+rat, BF16 同形。

            inplace=True 时原地写回 zraw（每 program 独立 (bn,d_block)，load→store 一对一，
            无跨 program 依赖），消除第二份 [chunk,G,DG] 中间张量，数学逐位等价。
            """
            B, N, G, DG = zraw.shape
            has_bias = bias is not None
            bd = self.block_d or (256 if B == 1 else 512)
            o = zraw if inplace else torch.empty_like(zraw)
            c = self._coefs[int(li) % len(self._coefs)]
            _fused_bias_rat_id[(B * N, triton.cdiv(DG, bd))](
                zraw, bias if has_bias else zraw, o,
                N=N, G=G, DG=DG, HAS_BIAS=has_bias, BLOCK_D=bd,
                CLENSHAW=self.clenshaw,
                A0=c[0], A1=c[1], A2=c[2], A3=c[3], A4=c[4], A5=c[5],
                D1=c[6], D2=c[7], D3=c[8], MU=c[9], INV_S=c[10], U_CLAMP=c[11],
                num_warps=self.num_warps,
            )
            return o
else:
    NativeRationalActivator = None


def _is_identity_coupling(fr, cond=None):
    """判断群耦合是否为恒等（a_base=eye(G) 且 cond=None）。仅装配期/首次调用使用。"""
    if cond is not None:
        return False
    a = fr.a_base
    return bool(a.dim() == 2 and torch.equal(a.detach().cpu(), torch.eye(a.shape[0], dtype=a.dtype)))


def warm_identity_flags(model):
    """装配期一次性判定每层 FunctionalRipple 的恒等耦合标志，前向不再访问 CPU。

    返回 {layer_idx: bool}；未命中标志的实例在首次 fr_native 调用时兜底计算一次。
    注意 SXPLCoreAdapter 用 object.__setattr__ 持有 `_core`（未注册为子模块），
    需显式下钻才能遍历到 FunctionalRipple。
    """
    out = {}
    seen = set()

    def visit(m):
        if id(m) in seen:
            return
        seen.add(id(m))
        core = getattr(m, "_core", None)
        if core is not None and core is not m:
            visit(core)
        if hasattr(m, "a_base") and hasattr(m, "group_map") and hasattr(m, "group_out"):
            flag = _is_identity_coupling(m, None)
            m._nf_id_coupling = flag
            out[int(getattr(m, "layer_idx", -1))] = flag
        for c in m.children():
            visit(c)

    visit(model)
    return out


def install_native_fusion(rat, chunk=None, clenshaw=None):
    """把 FunctionalRipple.forward 替换为 token 分块 + 恒等耦合特化版。

    仅当 a_base=eye(G)、cond=None、query_idx=None、且 Triton 融合可用时启用；
    其余情况逐位回退原 fr_forward_rational（由 install_rational 安装）。
    """
    import sxpl_core as SC
    chunk = int(chunk or os.environ.get("PYRAGATE_NATIVE_CHUNK", "16384"))
    clenshaw = (os.environ.get("PYRAGATE_NATIVE_CLENSHAW", "1") != "0") if clenshaw is None else bool(clenshaw)
    _hip_on = os.environ.get("PYRAGATE_SXPL_HIP", "0").strip().lower() in ("1", "true", "yes")
    if _hip_on:
        # 原生 HIP/C++ 后端：逐位等价 Triton 版，unroll-4 实测更快
        from pathlib import Path as _P
        _here = _P(__file__).resolve().parent / "cpp_adaln"
        _cpp = str(_here if _here.is_dir()
                   else (_P(__file__).resolve().parents[2] / "_doc_in" / "nura_audit" / "cpp_adaln"))
        if _cpp not in sys.path:
            sys.path.insert(0, _cpp)
        import sxpl_rational_hip as _SH
        act = _SH.HipRationalActivator(rat, clenshaw=clenshaw)
    else:
        act = NativeRationalActivator(rat, clenshaw=clenshaw) if _HAS_TRITON else None
    orig = SC.FunctionalRipple.forward

    def fr_native(self, x, cond=None, query_idx=None, kv_idx=None):
        if act is None or query_idx is not None or cond is not None:
            return orig(self, x, cond=cond, query_idx=query_idx, kv_idx=kv_idx)
        # 恒等耦合标志：装配期 warm_identity_flags() 一次算好；未预热则首次兜底并缓存。
        # 原实现每次前向都 torch.equal(a.detach().cpu(), eye) -> 每层每步 GPU->CPU 同步。
        idc = getattr(self, "_nf_id_coupling", None)
        if idc is None:
            idc = _is_identity_coupling(self, None)
            self._nf_id_coupling = idc
        if not idc:
            return orig(self, x, cond=cond, query_idx=query_idx, kv_idx=kv_idx)
        b, n, d = x.shape
        g, dg = self.cfg.groups, self.cfg.group_dim
        li = int(getattr(self, "layer_idx", 0))
        has_bias = hasattr(self, "map_bias")
        bias = self.map_bias.view(1, 1, g, dg).to(x.dtype) if has_bias else None
        y = torch.empty((b, n, d), device=x.device, dtype=x.dtype)
        skip_out = getattr(self, "skip_out", False)
        out_bias = self.out_bias.view(1, 1, -1).to(x.dtype) if hasattr(self, "out_bias") else None
        for i in range(0, n, chunk):
            xi = x[:, i:i + chunk, :]
            ci = xi.shape[1]
            zi = self.group_map(xi).reshape(b, ci, g, dg)
            zp = act(zi, bias, li, ci)            # +bias +ChebRational, a=I 恒等跳过耦合
            zpf = zp.reshape(b, ci, g * dg)
            yi = self.group_out(zpf) if skip_out else self.out(self.group_out(zpf))
            if out_bias is not None:
                yi = yi + out_bias
            y[:, i:i + chunk, :] = yi
        return y

    SC.FunctionalRipple.forward = fr_native

    # 改造 D: CrossDomainCoupling + StateUpdate 按 token 分块融合。
    # 二者均为逐 token 运算（BDLR 线性 + 有界调制 + q + scale*p_sxpl），
    # 分块后 ms/mf/ps/pf/p_sxpl 只在 chunk 大小存活，消除完整 [B,N,D] 中间张量。
    core_orig = SC.SXPLCore.forward

    def core_native(self, x, cond=None, space_mask=None, grid=None,
                    query_idx=None, kv_idx=None, step=0):
        if (os.environ.get("PYRAGATE_NATIVE_COUPLE", "1") == "0"
                or query_idx is not None or cond is not None):
            return core_orig(self, x, cond=cond, space_mask=space_mask, grid=grid,
                             query_idx=query_idx, kv_idx=kv_idx, step=step)
        if not self.enabled:
            return x
        flat = (x.ndim == 3)
        if flat:
            b, n, d = x.shape
            f, h, w = grid
        else:
            b, f, h, w, d = x.shape
            n = f * h * w
        xf = x.reshape(b, n, d)
        p_s = self.spatial(xf, space_mask=space_mask, grid=(f, h, w))
        p_f = self.functional(xf, cond=cond, query_idx=query_idx, kv_idx=kv_idx)
        y = torch.empty_like(xf)
        for i in range(0, n, chunk):
            sl = slice(i, min(i + chunk, n))
            ps, pf, tel = self.coupling(p_s[:, sl], p_f[:, sl], step=step)
            y[:, sl] = self.update(xf[:, sl], ps + pf)
        if self.training and getattr(self, "capture_projections", True):
            self.last_p_s = ps
            self.last_p_f = pf
        else:
            self.last_p_s = None
            self.last_p_f = None
        return y.reshape(b, f, h, w, d) if not flat else y

    SC.SXPLCore.forward = core_native
    return {"chunk": chunk, "clenshaw": clenshaw, "triton": _HAS_TRITON,
            "hip": _hip_on, "couple_chunk": True}
