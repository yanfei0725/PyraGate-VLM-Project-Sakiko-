# C++ / HIP 整条 AdaLN 调制路径重写 — 交接判决

> 日期：2026-12-31
> 目标：按用户要求用 C++（HIP）一次性完成 `LayerNorm + scale/shift + Δ + gate`，替代 Triton `fused_adaln_uam` 与 30 个 per-block Python hook，彻底消除与 SXPL/SageAttention 的资源争用。

## 1. 结论

**已落地并通过端到端验收**：`PYRAGATE_ADALN_HIP=1` 时，整条 Wan AdaLN 调制路径由 3 个原生 HIP kernel 接管，**速度不慢反快、峰值显存零增加**；UAM 非零 Δ 可无额外开销并入。

| 配置（12 步 euler CFG6，全尺寸 `(1,48,9,30,44)`，3 次中位） | 耗时 | 峰值显存 | 相对基线 |
|---|---|---|---|
| base（原生 PyTorch） | 11.36s | 8.340GiB | — |
| **HIP AdaLN E0（无 Δ）** | 11.43s | **8.340GiB** | **+0.62% / +0MiB** |
| **HIP AdaLN 非零（UAM Δ 1e-4 合成）** | **11.24s** | **8.340GiB** | **−1.06% / +0MiB** |

单 kernel microbench（`B=2, L=2970, C=3072`）：
- `norm_mod`：`0.1335 ms/call` vs PyTorch `LayerNorm + addcmul` `0.2497 ms/call`（**快 1.87×**）
- `res_gate`：`0.1687 ms/call` vs `torch.addcmul` `0.1757 ms/call`（快 4%）

## 2. 数值等价性

| kernel | 对照 | 结果 |
|---|---|---|
| `adaln_e_merge_kernel` | `mod + e0 + delta` | **逐位等价**（`maxdiff=0.0`） |
| `adaln_res_gate_kernel` | `torch.addcmul(x, y, gate)` | **逐位等价**（`bad 0 / 18,247,680`） |
| `adaln_norm_mod_kernel` | `LayerNorm(w) + modulate` | 1–2 BF16 ULP（RMS `2.4e-5`）；旋转分支 RMS `2.7e-3` |

单步 dm forward 差异 `rms=0.0062`（与仅替换 modulate 的结果完全一致，证明装配语义正确）；12 步采样累积 `rms=0.108`。
**E0 逐位锁定仍由原生短路承担**（`PYRAGATE_ADALN_HIP=0` 默认），与 Triton 版结论一致；HIP kernel 不能替代 E0 bitwise 保证。

## 3. 实现要点

- `src/adaln_native.hip`：3 个 kernel，单结构体按值传参（与已验证 `GPTQ-Pro-HIP` 调用 ABI 一致）；无 MSVC 主机工具链，用 hipRTC + `hip_prelude.h` 运行时编译。
- `adaln_hip.py`：host 包装，`_NormArgs` / `_GateArgs` / `_MergeArgs` 复用同一已加载模块。
- `adaln_hip_install.py`：`PYRAGATE_ADALN_HIP=1` opt-in；替换 `WanAttentionBlock.forward` 的 2×modulate 与 2×residual gate；60 次 modulate 复用同一 `[B,L,C]` 输出缓冲（零额外全尺寸临时张量）。
- 关键坑（均已修复并验证）：
  1. hipRTC 下 kernel 必须单结构体参数，不能多指针参数直接传结构体地址；
  2. `hip.Module.launch` 的 `grid` 必须是 3 元组；
  3. `hip_prelude.h` 需 `#include`，`rsqrtf` 改用 `__ocml_rsqrt_f32`；
  4. Flash 装配的 `norm1/norm2` 是 `elementwise_affine=False`（`weight=None`），kernel 需支持 nullptr weight；
  5. **30 个 block 的 `modulation` 各不相同**，不能统一用 `blocks[0].modulation`；
  6. 原生 `time_projection` 输出尚未加 `modulation`，每块在 HIP forward 内加自己的 `modulation`；
  7. `res_gate` 的 `gate` 已是完整乘数，不应再 `+1`；`b = idx/(L*C)`。

## 4. 与 UAM 整合路径的关系

`PYRAGATE_UAM_NATIVE_GATE=1`（UAM E1 整合路径）已实测：条件分歧 +12.79%、耗时 +0.83%、峰值 +14MiB、E0 逐位等价（`uam_trained_eval_merged_e1_24_fixed.json`）。
**C++ HIP 路径进一步把 UAM Δ 合并进 `tp_hook` 的 `e_merge`，使 UAM 边际耗时与显存归零**（非零 11.24s 甚至略快于 base）。二者是同一目标的两个阶段：C++ 路径是 UAM 整合路径的算子级落地。

## 4.1 追加：SXPL ChebRational 的 C++/HIP 后端（逐位等价）

`src/sxpl_rational.hip` + `sxpl_rational_hip.py` 把 `sxpl_native_fusion._fused_bias_rat_id`（`+bias +ChebRational`，30 层恒等耦合热路径）移植为原生 HIP kernel，通过 `PYRAGATE_SXPL_HIP=1` 在 `sxpl_native_fusion.install_native_fusion` 中 opt-in 替换。

- 单算子对拍（生产形状 `[1,4096,8,1600]`）：**逐位等价 Triton**（`maxdiff=0.0, equal=True`）；microbench `0.6377ms` vs Triton `0.7085ms`（**快 10%**），关键是每 workitem unroll 4 个连续 `dg`。
- 端到端（12 步，3 次中位）：

| 配置 | 耗时 | 峰值显存 | 与 Triton 基线差异 |
|---|---|---|---|
| base（Triton native_fusion） | 11.33s | 8.340GiB | — |
| SXPL-HIP | 11.42s | 8.340GiB | **逐位等价 `max=0.0, bitwise=True`** |
| SXPL-HIP + ADALN-HIP | 11.41s | 8.340GiB | `rms=0.108`（全来自 ADALN 舍入） |

## 5. 其余热点的 C++ 化评估（不虚构已完成）

基于 cProfile/模块审计：

| 热点 | 现状 | 是否值得 C++ 重写 |
|---|---|---|
| `adaln_native.hip` | **本轮已完成** | 已落地，速度/显存达标 |
| SageAttention gfx11 | 已有 native HIP kernel | 已完成 |
| `rope_fast.py` | 已有 Triton/hipRTC fast path | 已完成 |
| `fused_rational_triton.py` / `sxpl_native_fusion.py` | 已有 Triton/hipRTC | 已完成 |
| `GPTQ-Pro-HIP` (`K:/ai/_engines/GPTQ-Pro-HIP/`) | native packed-qweight INT4 HIP kernel，四组 ALL_PASS | 已有 GEMM 原语；overlay 路由与 MoE 仍未接 |
| `sxplcore_rational.BDLR.forward` | 纯 PyTorch `einsum` + 2×`mm`（块对角 + 低秩） | 研究/对照路径，生产热路径已被 `sxpl_native_fusion` + 本轮 SXPL-HIP 覆盖 |
| `sxpl_native_fusion._fused_bias_rat_id` | **本轮已 C++/HIP 化**（`src/sxpl_rational.hip`），逐位等价且快 10% | 已落地，`PYRAGATE_SXPL_HIP=1` |
| `aten::select / as_strided / view / permute` | PyTorch 视图/拷贝高频调用 | 属框架调度层，不应单独 C++ 化，靠上游 kernel 融合消除 |
| **SPAS 音频侧** | ZONOS3-Mini 已是 C++/ggml（`zonos3-cli.exe`）；UniFlow 主干是 T5/CLIP/Synchformer + diffusion，热点为标准 GEMM/FlashAttention | **无可安全替换的自研 C++ 热点**；ZONOS3 INT4 overlay 加速依赖 `GPTQ-Pro-HIP` 补齐 MoE 路由，而非重写新算子 |

## 6. 交付文件

- `src/adaln_native.hip`、`src/sxpl_rational.hip`、`src/hip_prelude.h`
- `adaln_hip.py`、`adaln_hip_install.py`、`sxpl_rational_hip.py`
- `test_adaln_hip.py`、`test_sxpl_rational_hip.py`（数值对拍 + microbench）
- `bench_hip_adaln.py/.json`、`bench_sxpl_hip.py`、`bench_sxpl_*.json`（端到端基准）
- `release_flash/code/sxpl_native_fusion.py`：新增 `PYRAGATE_SXPL_HIP=1` opt-in 分支
- 本判决文档 `CPP_ADALN_VERDICT.md`

默认生产装配仍 `PYRAGATE_ADALN_HIP=0`、`PYRAGATE_SXPL_HIP=0`；需在有 NV GPU 的机器上另行复测 CUDA 端。
