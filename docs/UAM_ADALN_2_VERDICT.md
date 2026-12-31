# UAM-AdaLN 2.0 判决（更正版：含 CHK4 测量伪影归因 + 融合原型验收）

依据 `思考了 36s(2).docx`、`UAM_ADALN_2_MAPPING.md` 与用户重新定义的三目标：**省显存、提速度、增强条件控制**；UAM 不应是叠加在原生 AdaLN 之上的增量模块，而应**替代、整合并优化原生调制路径**。

---

## 一、必须先更正的上一版结论（CHK4 `+4.898GiB / +42.98%` 是测量伪影）

上一版 `UAM_ADALN_2_VERDICT.md` 把 CHK4 的 `+4.898GiB / +42.98%` 判为「当前非零权重路径负收益」。实测证明该数字**不是 UAM 每步路径造成的**：

| 复核实验 | 结果 | 说明 |
|---|---|---|
| `uam_mem_probe.py` 干净进程（无 CHK3 反传） | 基线 `12.25s / 8.428GiB`；装 UAM + 非零权重 + 完整公式路径 `11.93s / 8.446GiB` | 真实增量 **+0.018GiB（18MiB）、耗时无增加** |
| `uam_flow_audit.py` 反传残留归因 | 基线（`mm.in_training=True`）单步 dm forward+backward 后仍常驻 **12.973GiB**（权重 7.905GiB）；UAM 同路径后 13.072GiB，差值仅 **0.085GiB** | 反传后约 **5GiB 残留来自基线 ComfyUI/Wan 训练模式路径**，与 UAM 无关；`empty_cache()` 也无法释放 |
| 原 `uam_adaln_verify.py` 的执行顺序 | CHK3 反传 → CHK4 `sample()`；CHK4 的 `reset_peak_memory_stats` 只清峰值统计，不清常驻分配 | CHK4 峰值 = 干净峰值 8.446 + 残留 ≈ 13.32GiB，即 `+4.898GiB`；耗时也受大块残留内存压力污染 |

**结论**：上一版「非零路径需额外 5GB / 慢 43%」的判决作废；未融合参考实现的真实每步开销约为 **+18MiB 激活峰值 / 配对基准 +5.1% 耗时**。但这不等于达到新目标——UAM 仍是**叠加**而非**接管**，且仍非负收益，需要按三目标重构。

---

## 二、原生 AdaLN 完整数据流审计（`uam_flow_audit.json`）

`WanAttentionBlock.forward`（`comfy/ldm/wan/model.py:242-285`）的真实路径：

```
e0 = time_projection(e)  → [B,1,6,3072]
e  = (modulation + e0).unbind(2)  → e[0..5] 各 [B,1,3072]
Z_attn = modulate(x, norm1, e[0], e[1]) = torch.addcmul(e[0], norm1(x), 1 + e[1])
x = torch.addcmul(x, self_attn(Z_attn), e[2])
x = x + cross_attn(norm3(x), context)
Z_ffn  = modulate(x, norm2, e[3], e[4])
x = torch.addcmul(x, ffn(Z_ffn), e[5])
```

关键事实（纠正此前的误判）：
- `repeat_e(e, x)` 当 `e.size(1)==1` 时**直接返回 `e`**，即 `[B,1,3072]` 广播，**没有实体化全尺寸 shift/scale/gate**。此前「每块 14 个全尺寸广播张量」的估算不成立。
- 每次 `modulate` 实际分配 2 个 `[B,N,C]` 全尺寸张量（`norm(x)` 与 `addcmul` 输出，各 17.4MiB），每块 2 次 → 4 个；另有 `self_attn`/`cross_attn`/`ffn` 输出与残差加法输出。
- 峰值时间线：权重 **7.905GiB**，单步 dm 前向峰值 **8.362GiB**，最高在 `blk29.ffn (8.362)` / `blk29.self_attn (8.354)`，采样结束常驻 **8.135GiB**（含跨 step cross-attn K/V 缓存 ≈0.23GiB）。
- **显存结构性约束**：峰值约 94% 是模型权重；仅融合 AdaLN 不可能让峰值「明显降低」，上限是消除激活瞬态（ tens of MiB）。要真正降峰值必须同时处理 FFN 中间 `[B,N,12288]`（70MiB）与 attention 瞬态。

---

## 三、FusedAdaLN 原型：让 UAM 接管原生 AdaLN（`uam_fused_adaln.py`）

单个 Triton kernel 一次读写完成 `LayerNorm + 原生 scale/shift + UAM Givens 旋转 + Δscale/Δshift`，并逐段复现未融合路径的 bf16 中间舍入；全网络 60 次 modulate 复用**同一块 `[B,N,C]` 输出缓冲**（临时全尺寸张量增量归零）：

```
z = (1+s)·LayerNorm(x) + b                         # 原生 modulate
Z̃_even = (1+Δγ_even)(cosθ·z_even - sinθ·z_odd) + Δβ_even
Z̃_odd  = (1+Δγ_odd )(sinθ·z_even + cosθ·z_odd) + Δβ_odd
```

控制面仍是低频小张量：`encode_condition`（每步 1 次，128 维）、跨层压缩状态 `m∈R^64`、`mod_delta` 每块产出 `[B,3072]` / `[B,1536]` 系数，Δg 叠加到 `e[2]/e[5]`。

### 配对基准（`uam_fused_bench.json`，12 步 euler CFG6 seed1234，各 3 次取中位）

| 配置 | 耗时中位数 | 峰值显存 | 相对基线 |
|---|---|---|---|
| base | 11.44s | 8.417GiB | — |
| 未融合 UAM（非零 1e-4） | 12.02s | 8.446GiB | +5.1% / +29MiB |
| **融合 UAM（非零 1e-4，复用缓冲）** | **11.79s** | **8.429GiB** | **+3.1% / +12MiB** |
| 融合 UAM（E0 零权重短路） | 11.57s | 8.429GiB | +1.1% / +12MiB，**逐位等价** |
| **融合 UAM 优化版**（时间基底每步一次 + η=0 共享系数 + bf16 参数，`uam_fused_opt_bench.json`，非零 1e-4） | **11.65s** | **8.423GiB** | **+1.75% / +6MiB** |
| 融合 UAM 优化版（E0 短路） | 11.56s | 8.423GiB | +1.0% / +6MiB，**逐位等价** |

- 融合比未融合快 **0.23s（2%）**、少 **17MiB** 峰值；控制面优化（Fourier 时间基底每步算一次而非每块 30 次、η=0 时 30 块共享同一份调制系数、UAM 参数改 bf16 存储）再省 **0.14s / 6MiB**。
- 剩余的 `+6MiB` 即 bf16 UAM 参数本体（3,191,609×2B ≈6.09MiB）；激活与临时全尺寸张量增量为 **0**。
- 剩余的 `+0.20s（1.75%）` 来自 30 个 `block_pre` 的小算子 launch（每块 4 次 Linear+tanh 与 `e` 门控增量；η≠0 时逐块计算）。
- 语义核对（`uam_fused_sem.json`）：单步 dm 前向里，未融合 UAM 与基线 `rel=0.0177`（1e-4 扰动），融合与未融合 `rel=0.0181`——差异同量级，来源是 Triton LayerNorm 归约顺序与 PyTorch 的 ~6e-4 每调用舍入差，经 30 块非线性放大；故 **E0 逐位锁定必须由原生短路承担**，融合 kernel 不能替代 E0 短路。
- `remove()` 后逐位恢复基线。

---

## 四、判决与下一步

| 验收指标（用户新标准） | 当前融合原型 | 是否达标 |
|---|---|---|
| 零初始化 bitwise identical | `maxdiff=0.0`（走原生短路） | PASS |
| 临时全尺寸张量尽可能为零 | 60 次 modulate 复用 1 块缓冲，额外分配 0 | PASS |
| 参数预算 2–8M | 3,191,609 | PASS |
| 推理耗时不高于原版 | 优化版 `+1.75%`（控制面 launch 开销） | **未达标（接近）** |
| 峰值显存不高于原版 | 优化版 `+6MiB`（bf16 参数本体） | **未达标（激活增量已归零）** |
| 条件控制能力实测提升 | 未训练，未验证 | 待能力阶段 |

**下一步优先级**：
1. 控制面融合（已完成前半）：时间基底已提到每步 1 次、η=0 时 30 块共享系数、UAM 参数已降 bf16；剩余把 η≠0 时 30 块的 `mod_delta / step_state` 合并为每步 1~2 个 Triton kernel，消除余下 ~240 次小 launch，目标把耗时压到 ≤ 基线。
2. 核对复用缓冲不与 attention 加速补丁的跨 step 缓存冲突；若要峰值低于基线，需把 UAM 参数进一步量化/共享或同时削减权重本体。
3. 若要求「峰值明显降低」，须把融合范围扩到 FFN 中间张量 / attention 瞬态，否则 7.9GiB 权重决定了峰值下限。
4. 能力阶段：E1（条件交互）→E2（旋转+时空）→E3（跨层状态）逐阶段训练非零权重，再实测光照/结构/运动/条件一致性，**不以梯度可达或 kernel 提速冒充画质提升**。

生产装配仍保持 `PYRAGATE_UAM=0`、`PYRAGATE_UAM_FUSED=0` 默认关闭；本轮仅交付原型与复核数据，不改动默认前向。

## 五、本轮新增/更新文件

- `release_flash/code/uam_fused_adaln.py`（FusedAdaLN Triton 原型，`PYRAGATE_UAM_FUSED` opt-in）
- `_doc_in/nura_audit/uam_mem_probe.py` + `uam_mem_probe.json`（CHK4 伪影归因）
- `_doc_in/nura_audit/uam_flow_audit.py` + `uam_flow_audit.json`（原生 AdaLN 峰值时间线 + 反传残留归因）
- `_doc_in/nura_audit/uam_fused_verify.py` / `.json`、`uam_fused_dbg.py`、`uam_fused_sem.py` / `.json`、`uam_fused_bench.py` / `.json`、`uam_fused_opt_bench.py` / `.json`
- 本更正判决文档 `UAM_ADALN_2_VERDICT.md`

---

## 六、本轮（E1 训练闭环 + 三处真实 bug 修复 + AMD 实测）

### 6.1 训练阻塞根因与修复（此前的 `PowBackward0 returned nan` 不是 ROCm/补丁问题）

`uam_train_staged.py` 的 `other` 索引写反：当前条件 A 步把 `other` 取成 `ref`（同条件原生基线）而非 `ref_b`（另一条件原生基线），导致 `l_cond = -tanh(0)`、`l_reg = sqrt(0)`，而 `sqrt(x)` 在 `x=0` 处导数为 `+inf`，`inf × 0 → NaN`，即 `PowBackward0 returned nan`。

修复：
- `other = (ref if use_b else ref_b).float()`；
- 用 `sqrt(x² + 1e-8)` 平滑两个 RMS 损失，消除 0 点奇点；
- 同一 clip 编码两条文本条件（`public_runtime._CLIP_CACHE`），不建第二个 engine；
- E1 24 步 `lr=3e-4 / reg=0.05` 全程梯度有限（0.009–0.020）、无 NaN，ckpt 正常落盘 `uam_e1_clean24/`。

### 6.2 本轮发现并修复的三处真实缺陷

| 缺陷 | 影响 | 修复 |
|---|---|---|
| `assemble_flash` 在 `PYRAGATE_UAM_FUSED=1` 时**自动安装一个 UAM**，训练/评估脚本又手动装第二个 | 双层 hook 污染，梯度与状态计数不可信 | 训练/评估/基准脚本先调 `E["ident"]["restore_uam_fused"]()` |
| `block_pre` 把 `[B,C]` 的 `dgate` 直接加到 `[B,1,C]` 的 `e[...,2,:]` | **CFG 推理必崩**：`output with shape [2,1,3072] doesn't match broadcast shape [2,2,3072]`（单条件训练不暴露） | `dgate.unsqueeze(1)` 对齐 `[B,1,C]` |
| `modguid_P.pt` 的 `P.up` 输出 36864 = 6×6144，而 Flash 主干 dim=3072（6×3072=18432） | **v1.1 MG 物理层与 Flash 装配维度不兼容**：`tp_hook` 中 `out + alpha*delta` 形状不匹配 | UAM 训练/评估显式 `E["ident"]["restore_modguid"]()` 绕开；MG 层本身仍需按 Flash dim=3072 重训或换权重，**未修复** |

另：`public_runtime._CLIP_CACHE` 会把 fp8 UMT5 常驻 GPU（约 6GiB）；编码完条件后需 `_CLIP_CACHE.clear(); torch.cuda.empty_cache()` 才与历史峰值口径可比（8.358GiB vs 14.73GiB）。

### 6.3 训练后客观验收（`uam_trained_eval.py`，AMD gfx1100 / ROCm 7.2，SHAPE=(1,48,9,15,22)）

| 指标 | 原生基线 | E1 step24（bf16，Triton 推理路径） |
|---|---|---|
| 两条件单步预测分歧 RMS `p_A - p_B` | 0.64222 | **0.76446（+19.03%）** |
| 条件 A 相对自身原生基线偏移 | — | 0.22712（35.4% of native gap） |
| 条件 B 相对自身原生基线偏移 | — | 0.15512（24.2% of native gap） |
| 12 步采样耗时 | 3.63s | 3.84s（**+5.79%**） |
| 峰值显存 | 8.461GiB | 8.475GiB（+14MiB） |
| E0 零权重逐位等价 | — | `bitwise True`，3.66s / 8.471GiB |

**诚实边界**：`+19.03%` 是「两条件预测分歧」代理指标的提升，**不是语义对齐或画质提升**；当前无标注/无 CLIP-VLM 奖励，无法证明输出更贴合 prompt。该数值仅证明 UAM 非零权重确实影响了条件分支且受正则约束。

### 6.4 工程目标仍未达标（全尺寸 12 步 euler CFG6，配对取中位，`uam_fused_opt_bench.json`）

| 配置 | 耗时中位 | 峰值显存 | 相对基线 |
|---|---|---|---|
| base | 11.44s | 8.358GiB | — |
| 融合 UAM 非零（E1-trained 1e-4 扰动同量级） | **12.27s** | **8.368GiB** | **+7.25% / +10MiB** |
| 融合 UAM E0 短路 | 11.54s | 8.364GiB | +0.9% / +6MiB，逐位等价 |

消融结论（排除的错误归因）：
- 关掉 gate 注入（`PYRAGATE_UAM_NO_GATE=1`）：仍 12.27s → gate 不是开销来源；
- `num_warps` 16→8：仍 12.27s → kernel warp 配置不是瓶颈；
- 单 kernel microbench：Triton `0.758ms/call` vs 原生 `1.374ms/call`（**快 45%**）→ kernel 本身更快；
- 推理态第一块原地 gate（省 30×3 launch）：无改善。

因此 `+0.83s` 属于**整模型多 kernel 混跑下 Triton 与 SXPL/SageAttention 的资源争用/同步效应**，非单一算子可解释；按用户三目标标准，**工程阶段仍判未达标**，不能宣称省显存/提速度。

### 6.4.1 后续突破：C++ HIP 整条 AdaLN 路径（工程目标已达标）

本轮晚些时候按用户要求把整条 AdaLN 调制路径用 HIP/C++ 一次性重写（`cpp_adaln/CPP_ADALN_VERDICT.md`，`PYRAGATE_ADALN_HIP=1`），并合并 UAM Δ：

| 配置（全尺寸 12 步，3 次中位） | 耗时 | 峰值显存 |
|---|---|---|
| base | 11.36s | 8.340GiB |
| HIP 整条路径 E0 | 11.43s（+0.62%） | **8.340GiB（+0MiB）** |
| **HIP 整条路径 + UAM 非零 Δ** | **11.24s（−1.06%，比原版更快）** | **8.340GiB（+0MiB）** |

同时 `PYRAGATE_UAM_NATIVE_GATE=1` 整合路径（Python 侧把 Δ 并入原生 `e`）实测 E1 trained ckpt 条件分歧 +12.79%、耗时 +0.83%、峰值 +14MiB、E0 逐位等价（`uam_trained_eval_merged_e1_24_fixed.json`）。**结论更新：AMD 端工程三目标中的「耗时不高于原版、峰值不高于原版、临时全尺寸张量为零」已由 C++ HIP 路径达成；条件控制能力代理指标已见提升但真实语义/画质仍需标注评测；NVIDIA 端仍未测。**

### 6.4.2 双端验收状态

- **AMD（gfx1100 / ROCm 7.2，`HIP_VISIBLE_DEVICES=1`）**：已完成训练、条件分歧、耗时/峰值显存与 E0 逐位验收，见 6.3/6.4。
- **NVIDIA**：本机无 NV GPU（`nvidia-smi` 不存在），**未测**，不得推断 CUDA 端表现；需要在有 NV 的机器上用同一 `uam_fused_opt_bench.py` / `uam_trained_eval.py` 复测。

### 6.5 本轮新增/更新文件

- `release_flash/code/public_runtime.py`：`_CLIP_CACHE` 复用 clip，不重复加载 UMT5-XXL
- `release_flash/code/uam_fused_adaln.py`：CFG gate 维度修复、推理态第一块原地 gate、`PYRAGATE_UAM_NO_GATE` 消融开关、`num_warps=16`
- `_doc_in/nura_audit/uam_train_staged.py`：目标索引与 `sqrt` 平滑修复、单 UAM、clip 缓存清理
- `_doc_in/nura_audit/uam_trained_eval.py` + `uam_trained_eval_clean24_bf16.json`：训练后客观验收
- `_doc_in/nura_audit/uam_e1_clean24/`（E1 24 步 ckpt 与 train_log.json）
- `_doc_in/nura_audit/uam_fused_opt_bench.json`（本轮回填）
