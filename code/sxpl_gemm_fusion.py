# -*- coding: utf-8 -*-
"""Sakiko Native Fusion — Kernel 01: group_map GEMM + bias + ChebRational epilogue。

原 FunctionalRipple 路径（3 段，物化完整 z [B,N,12800] 与 zp 两份大张量）：
    z  = x @ W1.T                      # group_map GEMM, BF16 输出 [B,N,12800]
    z' = (z + map_bias)                # BF16 add
    r  = R_l(z')                       # ChebRational, FP32 算 -> BF16 输出
    y  = group_out(r) + out_bias       # a=I 恒等, 无群耦合

Kernel 01 把前三段融成一个 GEMM epilogue kernel：
    tile GEMM (FP32 acc) -> BF16 舍入 -> +bias BF16 舍入 -> Clenshaw/Horner -> BF16 store
直接输出 r，不再单独物化 z / zp，省一份 [B,N,12800] 中间张量与一次 HBM 往返。

零新增参数、免训练、完整稠密计算；保留原 BF16 舍入语义（与 fused_rational_triton 同口径）。
开关: PYRAGATE_GEMM_FUSION=0 回退原 group_map + NativeRationalActivator 路径。
      PYRAGATE_GEMM_BM/BN/BK 调 tile; PYRAGATE_GEMM_WARPS 调 num_warps。
"""
import os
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
    def _gemm_bias_rat_epilogue(
        X, W, BIAS, O,
        M: tl.constexpr, N: tl.constexpr, K: tl.constexpr,
        BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
        HAS_BIAS: tl.constexpr, CLENSHAW: tl.constexpr,
        A0: tl.constexpr, A1: tl.constexpr, A2: tl.constexpr,
        A3: tl.constexpr, A4: tl.constexpr, A5: tl.constexpr,
        D1: tl.constexpr, D2: tl.constexpr, D3: tl.constexpr,
        MU: tl.constexpr, INV_S: tl.constexpr, U_CLAMP: tl.constexpr,
    ):
        """O[M,N] = R_l( (X[M,K] @ W[N,K].T -> bf16) + bias[N] ), 逐 tile 融合。"""
        pid_m = tl.program_id(0)
        pid_n = tl.program_id(1)
        offs_m = pid_m * BM + tl.arange(0, BM)
        offs_n = pid_n * BN + tl.arange(0, BN)
        offs_k = tl.arange(0, BK)
        mask_m = offs_m < M
        acc = tl.zeros((BM, BN), dtype=tl.float32)
        for k in range(0, K, BK):
            a = tl.load(X + offs_m[:, None] * K + (k + offs_k)[None, :],
                        mask=mask_m[:, None], other=0.0)
            b = tl.load(W + offs_n[:, None] * K + (k + offs_k)[None, :])
            acc += tl.dot(a, tl.trans(b))
        # 复现 group_map GEMM 的 BF16 输出舍入
        z = acc.to(tl.bfloat16).to(tl.float32)
        if HAS_BIAS:
            bias = tl.load(BIAS + offs_n).to(tl.float32)
            x = (z + bias[None, :]).to(tl.bfloat16).to(tl.float32)  # 复现 map_bias BF16 舍入
        else:
            x = z
        u = tl.minimum(tl.maximum((x - MU) * INV_S, -U_CLAMP), U_CLAMP)
        if CLENSHAW:
            c5 = A5 + tl.zeros((BM, BN), tl.float32)
            c4 = 2.0 * u * c5 + A4
            c3 = 2.0 * u * c4 - c5 + A3
            c2 = 2.0 * u * c3 - c4 + A2
            c1 = 2.0 * u * c2 - c3 + A1
            P = u * c1 - c2 + A0
            v = u * u
            Q = 1.0 + v * (D1 + v * (D2 + v * D3))
        else:
            u2 = u * u; u4 = u2 * u2; u6 = u4 * u2
            T0 = tl.full((BM, BN), 1.0, tl.float32); T1 = u
            T2 = 2.0 * u * T1 - T0; T3 = 2.0 * u * T2 - T1
            T4 = 2.0 * u * T3 - T2; T5 = 2.0 * u * T4 - T3
            P = A0 * T0 + A1 * T1 + A2 * T2 + A3 * T3 + A4 * T4 + A5 * T5
            Q = 1.0 + D1 * u2 + D2 * u4 + D3 * u6
        r = (P / Q).to(tl.bfloat16)
        tl.store(O + offs_m[:, None] * N + offs_n[None, :], r, mask=mask_m[:, None])

    class FusedGemmRational:
        """按 layer_idx 特化的 group_map+bias+ChebRational 融合 kernel。"""
        def __init__(self, rat, BM=64, BN=128, BK=64, num_warps=4, clenshaw=True, num_stages=2):
            assert getattr(rat, "mode", "r0") == "r0" and getattr(rat, "n_groups", 1) == 1
            self.rat = rat
            self.BM, self.BN, self.BK = int(BM), int(BN), int(BK)
            self.num_warps = int(num_warps)
            self.num_stages = int(num_stages)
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

        def __call__(self, x2d, W, bias, li):
            """x2d [M,3072] BF16; W [12800,3072] BF16; bias [12800] BF16 或 None -> r [M,12800] BF16。"""
            M, K = x2d.shape
            N = W.shape[0]
            o = torch.empty((M, N), device=x2d.device, dtype=x2d.dtype)
            c = self._coefs[int(li) % len(self._coefs)]
            _gemm_bias_rat_epilogue[(triton.cdiv(M, self.BM), triton.cdiv(N, self.BN))](
                x2d, W, bias if bias is not None else x2d, o,
                M=M, N=N, K=K, BM=self.BM, BN=self.BN, BK=self.BK,
                HAS_BIAS=bias is not None, CLENSHAW=self.clenshaw,
                A0=c[0], A1=c[1], A2=c[2], A3=c[3], A4=c[4], A5=c[5],
                D1=c[6], D2=c[7], D3=c[8], MU=c[9], INV_S=c[10], U_CLAMP=c[11],
                num_warps=self.num_warps, num_stages=self.num_stages,
            )
            return o
else:
    FusedGemmRational = None


def install_gemm_fusion(rat, chunk=None, clenshaw=None,
                        BM=None, BN=None, BK=None, num_warps=None, num_stages=None):
    """把 FunctionalRipple.forward 换成 Kernel 01（GEMM epilogue）+ group_out 分块。

    仅当 a_base=eye(G)、cond=None、query_idx=None、FusedGemmRational 可用时启用；
    否则回退原路径。零新增参数。
    """
    import sxpl_core as SC
    from sxpl_native_fusion import _is_identity_coupling
    chunk = int(chunk or os.environ.get("PYRAGATE_NATIVE_CHUNK", "16384"))
    clenshaw = (os.environ.get("PYRAGATE_NATIVE_CLENSHAW", "1") != "0") if clenshaw is None else bool(clenshaw)
    BM = int(BM or os.environ.get("PYRAGATE_GEMM_BM", "64"))
    BN = int(BN or os.environ.get("PYRAGATE_GEMM_BN", "128"))
    BK = int(BK or os.environ.get("PYRAGATE_GEMM_BK", "64"))
    num_warps = int(num_warps or os.environ.get("PYRAGATE_GEMM_WARPS", "4"))
    num_stages = int(num_stages or os.environ.get("PYRAGATE_GEMM_STAGES", "2"))
    gemm = FusedGemmRational(rat, BM=BM, BN=BN, BK=BK, num_warps=num_warps,
                             clenshaw=clenshaw, num_stages=num_stages) if _HAS_TRITON else None
    orig = SC.FunctionalRipple.forward

    def fr_gemm(self, x, cond=None, query_idx=None, kv_idx=None):
        if (gemm is None or query_idx is not None or cond is not None
                or not _is_identity_coupling(self, cond)):
            return orig(self, x, cond=cond, query_idx=query_idx, kv_idx=kv_idx)
        b, n, d = x.shape
        g, dg = self.cfg.groups, self.cfg.group_dim
        M = g * dg
        li = int(getattr(self, "layer_idx", 0))
        bias = self.map_bias.to(x.dtype) if hasattr(self, "map_bias") else None
        skip_out = getattr(self, "skip_out", False)
        out_bias = self.out_bias.view(1, d).to(x.dtype) if hasattr(self, "out_bias") else None
        W1 = self.group_map.weight
        W2 = self.group_out.weight
        y = torch.empty((b, n, d), device=x.device, dtype=x.dtype)
        for i in range(0, n, chunk):
            ci = min(chunk, n - i)
            xs = x[:, i:i + ci, :].reshape(b * ci, d)
            r = gemm(xs, W1, bias, li)               # GEMM+bias+ChebRational 单 kernel
            yi = torch.nn.functional.linear(r, W2)   # group_out GEMM
            if not skip_out:
                yi = self.out(yi)
            if out_bias is not None:
                yi = yi + out_bias
            y[:, i:i + ci, :] = yi.reshape(b, ci, d)
        return y

    SC.FunctionalRipple.forward = fr_gemm
    return {"kernel01": True, "BM": BM, "BN": BN, "BK": BK,
            "num_warps": num_warps, "num_stages": num_stages,
            "chunk": chunk, "clenshaw": clenshaw}
