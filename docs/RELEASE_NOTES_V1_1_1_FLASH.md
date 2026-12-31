# V1.1.1-flash 发布说明 / Release Notes

> 基线：`PyraGate-Sakiko-V1.0-Flash` / v1.1.0（4,219,023,246 磁盘参数，4,217,517,936 活跃参数）。
> **权重零变动**：`weights_manifest.json` 全部 94 个权重文件字节与 SHA-256 与 v1.1.0 一致。
> **默认前向逐位等价**：所有新增能力均为 opt-in，默认开关与 v1.1.0 相同；默认路径不改任何模型权重或采样公式。
> 实测环境：AMD RX 7900 XT / ROCm 7.2 / HIP 7.17（`HIP_VISIBLE_DEVICES=1`）；NVIDIA 端未测。

## 1. SNAO V1.0.5 Runtime Patch（默认开，逐位等价）

代码：`code/snao_runtime_cache.py`、`code/verify_snao_bitwise.py`，接线 `code/assemble_flash.py`，文档 `docs/HANDOFF_SNAO_V105.md`。

去噪循环三项缓存，消除重复 RoPE / 文本 / KV 计算：
- **P1 Wan 3D RoPE 频率缓存**：缓存最终 `freqs`（非 Q/K），key 覆盖 t/h/w、scale/shift、source_id、device/dtype、theta/axes_dim 等，有界 8 项。
- **P2 文本 embedding 身份/数值缓存**：2 槽 LRU，`_same()` 身份或 `torch.equal` 数值逐位相同即返回同一 Tensor 对象，使 `CrossX1Cond` 跨去噪步命中（实测 `text_cache_hit=22 / miss=2`）。
- **P3 CrossX1 双分支 KV LRU**：默认 1 槽（原行为），`PYRAGATE_CROSS_KV_SLOTS=2` 启用双槽防顺序 CFG 交替抖动。

验收（12 步 euler/simple、CFG6、seed1234）：base 12.16s / 14.216GiB；FULL 双槽 12.13s / 14.216GiB；逐项 `torch.equal=True, maxdiff=0.0`。收益不大是因原生 cross-attn K/V 跨 step 缓存已覆盖大部分重复计算，价值主要在身份统一与 CFG 防抖。

## 2. 文本编码器 clip 缓存（`code/public_runtime.py::_load_cond`）

模块级 `_CLIP_CACHE` 使同一 UMT5-XXL 文本编码器只加载一次，供多条件编码复用；编码后 `PR._CLIP_CACHE.clear()` 释放约 6GiB 常驻显存，保持多配置峰值口径一致。

## 3. UAM-AdaLN 2.0 定位纠偏 + FusedAdaLN 优化（`code/uam_fused_adaln.py`）

按「同时省显存、提速度、增强条件控制」重构整合路径，不接受额外 5GB / +43% 开销：
- 4 个 basis Linear 合并单次 GEMM，减少 launch；
- `te_hook` 去 `.detach()`，`fused_modulate` 训练态可微 fallback，推理走 Triton；
- CFG gate 维度修复（`dgate.unsqueeze(1)`）、动态 `block_pre` hook、E0 短路时卸除空转 hook；
- `PYRAGATE_UAM_NATIVE_GATE=1` 整合路径、`PYRAGATE_UAM_NO_GATE` 消融开关。

**测量更正**：此前 CHK4 `+4.898GiB / +42.98%` 是 CHK3 反传残留污染 `max_memory_allocated` 的测量伪影。干净进程实测：base 12.25s / 8.428GiB，未融合 UAM clean 11.93s / 8.446GiB，真实增量约 +18MiB、无耗时增加。判决见 `docs/UAM_ADALN_2_VERDICT.md`。

## 4. UAM E1 训练闭环（`_doc_in` 研究脚本的验收记录，不进发布代码）

修 `PowBackward0 returned nan`：根因为条件目标索引写反致 `l_cond=0`、`sqrt(0)` 导数无穷，修为 `other = (ref if use_b else ref_b).float()` 并给 RMS 加 `eps=1e-8`；训练关闭全部 no-autograd 推理加速。E1 24 步跑通，单步条件分歧 +12.79%（整合路径）/ +19.03%（Triton 路径）——**仅代理指标，非语义/画质证明**。

## 5. C++/HIP 整条 AdaLN 调制路径（opt-in：`PYRAGATE_ADALN_HIP=1`）

代码：`code/cpp_adaln/src/adaln_native.hip`、`adaln_hip.py`、`adaln_hip_install.py`；接线 `assemble_flash.py`。

3 个原生 HIP kernel（`adaln_norm_mod_kernel` / `adaln_res_gate_kernel` / `adaln_e_merge_kernel`）一次性完成 `LayerNorm + scale/shift + UAM Δ + Givens + residual gate`，替代 2×PyTorch modulate + 2×addcmul + 30 per-block hook + Triton；60 次 modulate 复用同一 `[B,L,C]` 输出缓冲，额外全尺寸临时张量为 0。

全尺寸 12 步 euler CFG6（3 次中位）：

| 配置 | 耗时 | 峰值显存 | 相对基线 |
|---|---:|---:|---|
| base（原生 PyTorch） | 11.36s | 8.340GiB | — |
| HIP AdaLN E0（无 Δ） | 11.43s | 8.340GiB | +0.62% / +0MiB |
| **HIP AdaLN 非零（UAM Δ 1e-4）** | **11.24s** | **8.340GiB** | **−1.06% / +0MiB** |

单 kernel：`norm_mod` 0.1335ms vs PyTorch 0.2497ms（快 1.87×）；`e_merge` 与 `res_gate` 逐位等价（`maxdiff=0.0`）。`norm_mod` 与 PyTorch LayerNorm 归约顺序有 1–2 BF16 ULP 差，**E0 逐位锁定仍由原生短路承担**（默认 `PYRAGATE_ADALN_HIP=0`）。关键坑：Flash 装配 `norm1/norm2.weight=None`（`elementwise_affine=False`）；30 个 block 的 `modulation` 各不相同，必须每块取自身。

## 6. SXPL ChebRational C++/HIP（opt-in：`PYRAGATE_SXPL_HIP=1`）

代码：`code/cpp_adaln/src/sxpl_rational.hip`、`sxpl_rational_hip.py`；接线 `code/sxpl_native_fusion.py`。

30 层恒等耦合热路径 `+bias + Clenshaw/Horner` 原生化，每 workitem unroll 4 个连续 `dg`。生产形状 `[1,4096,8,1600]` 单算子 0.6377ms vs Triton 0.7085ms（快 10%），**逐位等价（maxdiff=0.0）**；端到端 SXPL-HIP 与 Triton 基线 `bitwise=True`，SXPL-HIP + ADALN-HIP 11.41s / 8.340GiB。

## 7. BDLR HIP 评估（不接生产）

`code/cpp_adaln/src/bdlr_fused.hip`、`bdlr_fused_hip.py`、`test_bdlr_fused_hip.py`：实测 2.1447ms vs torch 0.5383ms（慢 4×），非逐位（max 0.0039）。rocBLAS 批量 GEMM 已近带宽极限，手写标量循环无法超过，保留评估记录，不接生产路径。

## 8. 判决文档

- `docs/UAM_ADALN_2_VERDICT.md`
- `code/cpp_adaln/CPP_ADALN_VERDICT.md`（含其余热点 C++ 化评估表）
- `docs/HANDOFF_SNAO_V105.md`

## 新增开关速查

| 环境变量 | 默认 | 作用 |
|---|---|---|
| `PYRAGATE_SNAO_ROPE_CACHE` | `1` | P1 Wan 3D RoPE 频率缓存 |
| `PYRAGATE_SNAO_TEXT_CACHE` | `1` | P2 文本 embedding 身份/数值缓存 |
| `PYRAGATE_CROSS_KV_SLOTS` | `1` | P3 CrossX1 KV 槽数（2=双槽防 CFG 抖动） |
| `PYRAGATE_ADALN_HIP` | `0` | C++/HIP 整条 AdaLN 调制路径（opt-in） |
| `PYRAGATE_SXPL_HIP` | `0` | C++/HIP SXPL ChebRational（opt-in） |
| `PYRAGATE_UAM_NATIVE_GATE` | `0` | UAM 整合路径（opt-in） |

## 诚实边界

- 默认生产路径仍 `PYRAGATE_ADALN_HIP=0`、`PYRAGATE_SXPL_HIP=0`，与 v1.1.0 逐位等价；HIP kernel 需 ROCm + hipRTC 运行时编译。
- UAM 非零权重仅为合成 Δ 工程验证，未做语义/画质训练验收；A/B 物理层画质提升仍未证明。
- NVIDIA 端（CUDA）未测。
