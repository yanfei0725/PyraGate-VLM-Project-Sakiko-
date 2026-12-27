"""RDNA3/gfx1100 Wave32 友好: [map_bias + ChebRational + 群耦合] 单 pass 融合 kernel。

落地依据: rdna3_wave32_sakiko_readonly_analysis.md 第 10-12 节 (真实 ALIGNED ckpt 30 层验证)。
替换 fr_forward_rational 中原本三段独立算子:
    1) z = z + map_bias                (BF16 add, 0.981 ms)
    2) z = rat(z, layer_idx=li)         (FP32 展开 T0..T5 + u2/u4/u6 + P/Q, 93.794 ms, 占 69%)
    3) zp = einsum("bngd,bgh->bnhd")   (5.796 ms)
为一个 Triton kernel, 寄存器内递推 T0..T5 算 P/Q, 再按 a[b,g,h] 做 8x8 混合, 一次 store。
真实 ckpt 实测 (B=1/B=2, constexpr 按层特化):
    B=1 1.413 ms (121.73x), B=2 2.722 ms (110.75x);
    30 层逐字节一致 99.9865% (最差 99.9801%, max_abs 1.562e-2 = 1 ULP);
    显存由参考 FP32 展开 B=1 ~15GB / B=2 OOM 降至 1.05GB / 2.04GB。

关键精度语义 (不可省, 否则真实 ckpt 逐字节一致率从 ~100% 掉到 ~67%):
    - 复现 map_bias add 的 BF16 舍入: x = (zraw + bias).to(bf16).to(fp32)
    - 复现 ChebRational 输出的 BF16 舍入: r = (P / Q).to(bf16).to(fp32)
    - A0..A5 取 rat.a[li] / rat.tscale[li] (还原 tscale 重标定, 跨度 1e4)
    - D1..D3 = softplus(rat.b[li]), MU = rat.mu[li], INV_S = 1/(rat.sigma[li] + eps)

开关:
    - install_rational(rat, fused=False) 或环境变量 PYRAGATE_FUSED_RATIONAL=0 关闭融合, 回退原版链路。
    - 环境变量 PYRAGATE_FUSED_VERBOSE=1 打印融合启用状态与回退原因。
    - 仅支持 R0 (n_groups=1) + BF16 + Triton 可用; 其余情况自动回退原版, 保证安全。
    - 推理专用 (系数作 constexpr 编译期常量); 训练需改用 torch.autograd.Function 补反向。
"""
import os
import torch
import torch.nn.functional as F

try:
    import triton
    import triton.language as tl
    _HAS_TRITON = True
except Exception:  # pragma: no cover - 无 Triton 时安全回退
    _HAS_TRITON = False


if _HAS_TRITON:

    @triton.jit
    def _fused_bias_rat_coupling(
        Z, BIAS, A, O,
        N: tl.constexpr, G: tl.constexpr, DG: tl.constexpr,
        A3D: tl.constexpr, HAS_BIAS: tl.constexpr, BLOCK_D: tl.constexpr,
        A0: tl.constexpr, A1: tl.constexpr, A2: tl.constexpr,
        A3: tl.constexpr, A4: tl.constexpr, A5: tl.constexpr,
        D1: tl.constexpr, D2: tl.constexpr, D3: tl.constexpr,
        MU: tl.constexpr, INV_S: tl.constexpr, U_CLAMP: tl.constexpr,
    ):
        """每 program 处理 (bn, d_block): 连续加载 8 个 g 段, 寄存器内递推算 R(x),
        再按 a[g,h] 做 8x8 混合, 一次 store 回 [B,N,G,DG]。零 permute, 无 FP32 中间张量落地。"""
        pid_bn, pid_d = tl.program_id(0), tl.program_id(1)
        offs_d = pid_d * BLOCK_D + tl.arange(0, BLOCK_D)
        mask_d = offs_d < DG
        offs_g = tl.arange(0, G)
        a_base = A + ((pid_bn // N) * (G * G) if A3D else 0)
        z_base = Z + pid_bn * (G * DG)
        o_base = O + pid_bn * (G * DG)
        acc = tl.zeros((G, BLOCK_D), dtype=tl.float32)
        for g in range(G):
            zraw = tl.load(z_base + g * DG + offs_d, mask=mask_d, other=0.0).to(tl.float32)
            if HAS_BIAS:
                bias = tl.load(BIAS + g * DG + offs_d, mask=mask_d, other=0.0).to(tl.float32)
                x = (zraw + bias).to(tl.bfloat16).to(tl.float32)   # 复现 map_bias BF16 舍入
            else:
                x = zraw.to(tl.bfloat16).to(tl.float32)
            u = tl.minimum(tl.maximum((x - MU) * INV_S, -U_CLAMP), U_CLAMP)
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
            r = (P / Q).to(tl.bfloat16).to(tl.float32)              # 复现 ChebRational 输出 BF16 舍入
            a_col = tl.load(a_base + g * G + offs_g).to(tl.float32)
            acc += a_col[:, None] * r[None, :]
        tl.store(o_base + offs_g[:, None] * DG + offs_d[None, :],
                 acc.to(tl.bfloat16), mask=mask_d[None, :])

    class FusedRationalActivator:
        """按 layer_idx  constexpr 特化的融合激活器。系数在构造时从 rat 一次性读出。"""

        def __init__(self, rat, block_d=None, num_warps=4):
            if getattr(rat, "mode", "r0") != "r0" or getattr(rat, "n_groups", 1) != 1:
                raise ValueError("FusedRationalActivator 仅支持 R0 (n_groups=1)")
            self.rat = rat
            self.block_d = block_d
            self.num_warps = int(num_warps)
            a_eff = (rat.a / rat.tscale).detach()   # [n_layers, G, 6], fp32 还原 tscale
            d = F.softplus(rat.b.detach())          # [n_layers, G, 3]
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

        def _pick_block_d(self, B):
            if self.block_d is not None:
                return self.block_d
            return 256 if B == 1 else 512   # 真实 ckpt 实测最优 (B=1 / B=2)

        def __call__(self, zraw, bias, a, li):
            """zraw: [B,N,G,DG] BF16 (group_map 输出, 未加 bias);
            bias: [1,1,G,DG] BF16 或 None; a: [G,G] 或 [B,G,G] BF16; -> zp [B,N,G,DG] BF16。"""
            B, N, G, DG = zraw.shape
            a = a.contiguous()
            a3d = (a.dim() == 3)
            has_bias = bias is not None
            bd = self._pick_block_d(B)
            o = torch.empty_like(zraw)
            c = self._coefs[int(li) % len(self._coefs)]
            _fused_bias_rat_coupling[(B * N, triton.cdiv(DG, bd))](
                zraw, bias if has_bias else zraw, a, o,
                N=N, G=G, DG=DG, A3D=a3d, HAS_BIAS=has_bias, BLOCK_D=bd,
                A0=c[0], A1=c[1], A2=c[2], A3=c[3], A4=c[4], A5=c[5],
                D1=c[6], D2=c[7], D3=c[8], MU=c[9], INV_S=c[10], U_CLAMP=c[11],
                num_warps=self.num_warps,
            )
            return o

else:
    FusedRationalActivator = None
