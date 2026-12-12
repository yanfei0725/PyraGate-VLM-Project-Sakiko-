# PyraGate-VLM · Sakiko 3D DiT Backbone

> English overview: [docs/README_EN.md](docs/README_EN.md) · [模型卡 MODEL_CARD](docs/MODEL_CARD.md)

纯 PyTorch 实现的视频流匹配 DiT 主干。无 diffusers / flash-attn 硬依赖，可在纯 CPU 上实例化与自检；GPU 前向与训练管线已在 AMD Radeon RX 7900 XT（ROCm 7.2.1，Windows）上实测。

> **版本口径**：v3.0 = 架构快照（3.653B SDS 主干）；v3.1 = 全模块接线与训练诊断；v3.2 = 语义条件链修复与训练稳定性；v3.3 = L2 token 条件 / 结构化字段槽位 / 死模块清理（2026-12-08）；v3.4 = SXPL 低秩 FFN 替换 + 四个容量回填 + HELIOS-X/PAE/投影接线 + 频域口径澄清 + 前沿训练目标（2026-12-11）；v3.5 = NextGen 满宽双链主干（3.4905B）+ 执行范式优化（opbasis batch-alignment bug 修复 + 三处 layout 融合），真实步速 5.628→2.705 s/step（−51.9%）（2026-12-12）；v3.6 = 梯度代数审计 + 3D 位置编码 sin/cos 修复 + SNOR CUDA 后端正确性重写（2026-12-12）；**v3.7（本次同步）= 融合 pass 实测 + 六阶段生产分解 + 纠正"8.7 倍变慢是 launch 延迟"的错误结论（真因是宿主内存枯竭）+ 梯度累积未重采样修复**（2026-12-13）。**权重未发布，画质仍未达标**。
>
> v3.5 要点：新增 `nextgen/` 满宽 3.4905B 双链主干（depth36 / hidden2304 / 48 通道），真实 b2 数据 `b=4/a=1` 端到端实测 **2.705 s/step、峰值 14.61 GB**。发现并修复了 `operator_basis` 的 **batch 对齐 bug**（原 `einsum("...kd,bk->...d")` 输出无 `b`，α 被跨 batch 求和 → per-sample 状态条件从未生效），同时融合双 einsum 消除每层 ~893 MB 中间张量，单此一项端到端 −43.2%。另做 SCOB joint 三路拆分（−14.9%）、STR merge 四路拆分（等效、省显存、无速度收益）、层间冗余 sanitize 去除（−1%）。六阶段 profiling 显示 backward 占 70.5%，forward 已榨干。完整报告见 [docs/EXECUTION_PARADIGM_20261212.md](docs/EXECUTION_PARADIGM_20261212.md)。
>
> v3.7 要点：融合 pass 全部落地并实测——并行仿射 scan 用 `addcmul` 并删掉末轮死代码、4 方向 stencil 从 8 个 kernel 降到 1 次 pad + 4 个视图、block/ops/multirate 的 `a*x+b` 换成 `addcmul`；全开 vs 全关 **2.279 → 2.260 s/step（−0.83%）**，累计 2.333 → 2.260（**−3.1%**）。判据是 **fused 与 legacy 逐位相等**（与串行参考的 ~1e-7 是 Hillis-Steele 浮点重结合，legacy 本身也有，拿它当判据是此前的错误）。六阶段分解：forward 496 ms / backward **1628 ms（70.5%）** / optimizer 193 ms / isara 7 ms / pipeline 8 ms = **2332 ms/step、峰值 14.53 GB**。**纠正**：8.7 倍变慢曾被归因于 launch 延迟（76.8 µs × 272k ≈ 20.9 s，数字精确吻合），经三态对照与 12 秒持续 bf16 matmul（稳定 74–76 TFLOPS）**证伪**——真因是宿主内存枯竭（`available` 1.3–6.5 GB → 20.9–21.3 s；释放后 2.343 s），launch 延迟只是症状。另修：梯度累积在 `accum>1` 时从不重采样（accum=1 2.391 s / accum=2 8.738 s 双路径验证）；`ckpt_every=2` 是**静默 spill**（25.86 GB / 19.98 GiB 卡、18.7 s/step），不是 OOM。
>
> **优化器已独立成仓**：父栈优化器运行时不再属于本仓或训练树，独立为 **SNOR**（Native GPU Optimizer Runtime），实现 **BLAPO** 公式，见 [GitHub `yanfei0725/SNOR-Native-GPU-Optimizer`](https://github.com/yanfei0725/SNOR-Native-GPU-Optimizer) 与 [HuggingFace](https://huggingface.co/yanfei0725/SNOR-Native-GPU-Optimizer)。满宽 3,490,451,583 参数双序单变量 A/B：**−49.8% / −47.9%** 步时、峰值 18.41 → 12.86~12.89 GB、18 个记录点 loss 最大绝对差 0.0002；真实 WAN2.2 TI2V-5B 教师（5.0B，真实前后向，24 步双序）**−81.3% / −79.8%**。本仓只保留调用点与开关。
>
> v3.4 要点：主干 FFN 从 75.553M/块降到 6.425M/块（SXPL 同维传播），再用 SwiGLU low-rank backfill / ParallelMultiCore / R2 joint / PL-X 四层叠加补回容量；PL-X 默认开但 `tanh(out_gate)` 零起步（实测 step0 `|PLX(x)|max=0`）。生成主干**无 FFT**，统一用 DCT / WPT / LWT；J19 残差已由 rFFT 改为 1D DCT-II（`PYRAGATE_J19_SIGNAL=fft` 可回滚）。可选 f-loss 训练目标含一个 per-frame 2D FFT，详见 §「频域口径」。新目标 NSPH-V + focal log-frequency 的 20 步单变量 A/B 见 §「前沿训练目标」。**当前模型全参数量以真实 ckpt 实测 2,615,125,364（2.615B）为准**，v3.0 的 3.653B 是改造前快照。

## 模型概览（v3.0）

- **规模**：当前真实 ckpt 全参数 **2.615B（2,615,125,364）**；v3.0 架构快照为 3.653B（3,652,972,704）。**SDS 单-双-单**拓扑：共享 stem 8 层（dim 3072）→ 非对称双链核心 12 层 → 共享 tail 8 层。
- **双链核心**：S 链（Structure，dim 1536，JointAttention）+ R 链（Rendering，dim 2304，SpatialAttention）；低秩跨链通信 rank=256，每 2 层耦合一次（12 层共 6 组双向通信）。
- **FFN（v3.4 现状）**：16 个 enc/dec 块的原 4× 扩张 SwiGLU FFN（75.553M/块）已替换为 SXPL/DPLCore 同维结构化传播（6.425M/块，`no_ffn_expansion=True`）。容量由四个**叠加**组件补回，详见下节；旧 HG-ConvGLU-S 仍可由 `ffn_type=hg/swiglu` 回滚。
- **条件注入**：教师式 AdaLN——共享两层 embedder + 每块 `(1,6,dim)` 零初始化小表（替代逐块 `Linear(dim, 6dim)`，省 ~1.45B 参数）。
- **注意力**：2+1D 时空分解；3D RoPE 按 t/h/w 三段分频，实数 fp32 共享表（batch 广播、无逐样本循环）。
- **输出头**：`FullGatedTokenHead`（77.27M，可训练 22.39M）+ 速度场主头 + 时序辅助头 + DDT 式高频细节残差头（均零门控起步，初始严格恒等）。
- **条件扩展**：VLM 北大桥（4096→3072）+ 低秩 per-token CrossAttn 注入链；分层风格条件编码器与参考帧重采样对齐编码器；可选全局条件空间 MoE（α=0 时逐 bit 恒等）。

## 统一世界状态与计划条件（v3.1 新增）

架构遵循「单一状态、多视图」：几何不另建状态，而是从 HWM 的 `WorldStateEncoding`（54 维）**只读派生**。

| 模块 | 作用 | 生产入口 | 开关（默认关） |
|---|---|---|---|
| `n3d_view.py` | 无参数、不可变的几何视图；几何缺失时显式标未知 | 由 `plan_cond_proj` 派生消费 | 随 `plan_cond_enabled` |
| `plan_cond_proj.py` | 计划节点/边 → 零初始化 S/R 双出口，接进主干 | `sakiko.py` SDS 分支 | `plan_cond_enabled` |
| `semantic_world_plan.py` | 语义世界计划编译（节点/边/约束） | `plan_cond_proj` / `asp_compiler` | `plan_cond_enabled` |
| `dual_prior_tasks.py` | 双先验任务分派 + 分任务 loss/σ 统计 | `train_staged.py` TaskSampler | `--dual-prior` |
| `partial_sidecar.py` | 指针侧车（文本/latent 路径映射，避免整份复制） | `train_staged.py` | `--partial-sidecar` |
| `asp_compiler.py` | 真 prompt → `ASPPlan` 编译与注入 | `tools/sample_video.py` | `--asp-plan` |

`arch_boundaries.py` 提供边界契约校验：生产消费者计数（`n_unwired`）、开关默认值、null 契约、侧车契约。

## FFN 槽位与容量回填（v3.4）| FFN slot and capacity backfill

EN: `_SXPLFFN` (`ffn_type=sxpl`) replaces the original 4× SwiGLU FFN in all 16 encoder/decoder blocks. One block's FFN drops from **75.553M to 6.425M** params, flipping FFN:attn from 2:1 to 1:6. Four **additive** components restore capacity (not alternatives):

| # | Component | Placement | Contribution | Rollback |
|---|---|---|---|---|
| 0 | SXPL / DPLCore (main body) | 6.425M/block, all 16 | `y = core(x, grid)` | `ffn_type=hg/swiglu` |
| 1 | SwiGLU low-rank backfill | +18.87M/block, all 16 | `y += exp_up(silu(exp_gate(x))·exp_down(x))` | `PYRAGATE_SXPL_FFN_EXPAND=0` |
| 2 | ParallelMultiCore | every 4 blocks | `y += W_o[αA(H)+βB(H)+γC(H)]` | `PYRAGATE_MULTICORE_EVERY=0` |
| 3 | R2 joint J15/18/19/23 | every 4 blocks | four zero-init residual operators; J19 = frequency-aware detail reconstruction | `PYRAGATE_R2_JOINT_EVERY=0` |
| 4 | PL-X four components | every 8 blocks (2 of 16), default-on | `y += tanh(out_gate)·damping·(multi_rate + cross_mem + rank_expand)` | `PYRAGATE_PLX_EVERY=0` / `PYRAGATE_PLX=0` |

PL-X starts at exact identity via `out_gate=zeros(1)`; measured step-0 `|PLX(x)|max = 0.0`, and `PYRAGATE_PLX_ZEROSTART=0` restores the old non-identity behavior. **Honest cost**: enabling PL-X slowed the parent stack ~21% (new params entering the optimizer plus group scanning; the operator itself is only 1.64 ms/block). No end-to-end 20-step A/B has been run on PL-X.

中文：SXPL 是同维结构化传播，不做 FFN 的 4× 扩张；单块 FFN 从 75.553M 降到 6.425M，所以要补的是 **FFN 前馈容量**，而不是给 SXPL 补容量。上表四行回填与 SXPL 主体是叠加关系。PL-X 默认开但零起步，实测不扰动父 ckpt；~21% 步速代价来自优化器与参数扫描，尚未做端到端 A/B，不宣称提速。

## NextGen 满宽主干 + 执行范式优化（v3.5）| NextGen full-width backbone & execution-paradigm optimization

EN: `nextgen/` is a full-width dual-strand backbone — depth 36, hidden 2304, 18 heads, 48 latent channels, **3,490,451,583 params (3.4905B)**, within the 3.5B budget. On real b2 latent data with `b=4 / accum=1`, SNOR-BLAPO optimizer, iSARA lite and `checkpoint-every=1`, the measured step time is **2.705 s (peak 14.61 GB)** after four single-variable optimizations.

| optimization | step time | Δ | note |
|---|---|---|---|
| baseline | 5.628 s | — | buggy opbasis |
| **opbasis fused** | 3.197 s | **−43.2%** | fixes batch-alignment bug + removes `[B,F,N,K,d]` ≈893 MB/layer |
| SCOB joint split | 2.721 s | −14.9% | removes `[B,F,N,3d]` ≈669 MB/layer |
| STR merge split | 2.731 s | ~0 | equivalent, −2 GB, no speed gain (honest) |
| layer sanitize removed | 2.705 s | −1% | idempotent duplicate |

**The bug:** `operator_basis.py` computed `y = einsum("...kd,bk->...d", ops, alpha)`. The output subscript has no `b`, so PyTorch contracts α across the batch — every sample shared one global gate, and the per-sample state condition never took effect during the 2000-step run. The fix contracts α into the basis first: `w_eff = einsum("bk,krd->brd")`, then `y = einsum("b...r,brd->b...d")`. It is numerically identical to explicit per-batch math (`max_abs_diff = 0.0`) and eliminates the 893 MB intermediate.

**Phase breakdown (pure `perf_counter`, not `torch.profiler`):** forward 575 ms / **backward 1900 ms (70.5%)** / optimizer 192 ms / iSARA 11.5 ms / pipeline 17 ms. Forward is exhausted; backward is the only remaining lever. Interleaved `checkpoint-every=2` is **measured infeasible** (OOM at gpu-frac 0.86/0.90/0.95 — the non-checkpointed layers' activations exceed 20 GB). Full report: [docs/EXECUTION_PARADIGM_20261212.md](docs/EXECUTION_PARADIGM_20261212.md).

中文：`nextgen/` 是满宽双链主干——depth 36、hidden 2304、18 头、48 通道，**3,490,451,583 参数（3.4905B）**，在 3.5B 预算内。真实 b2 数据 `b=4/a=1` + SNOR-BLAPO + iSARA lite + `checkpoint-every=1`，四项单变量优化后实测 **2.705 s/step、峰值 14.61 GB**。上表四项中，opbasis 一项就贡献 −43.2%：它同时修掉了 batch 对齐 bug 并消除了每层 ~893 MB 的 `[B,F,N,K,d]` 中间张量。bug 根因是 `einsum("...kd,bk->...d")` 输出没有 `b`，α 被跨 batch 收缩求和，per-sample 状态条件在 2000 步训练中从未生效；修复后与显式 per-batch 数学逐元素相等（diff=0）。六阶段拆解显示 backward 占 70.5%，forward 已榨干；隔层 checkpoint 实测物理不可行（三种 gpu-frac 全 OOM）。完整报告见 [docs/EXECUTION_PARADIGM_20261212.md](docs/EXECUTION_PARADIGM_20261212.md)。

## 频域口径：生成主干无 FFT | No FFT in the generation backbone

EN: The frequency representation of the generation path uses **DCT / WPT / LWT**, not FFT. `SAKIKO_SPECTRUM_BACKEND` defaults to `wpt`; the J19 residual formerly ran `torch.fft.rfft` and was switched on 2026-12-11 to 1-D DCT-II (`dct1_seq`), rollback `PYRAGATE_J19_SIGNAL=fft`. DCT was **not** measured faster or more memory-efficient — the benefit is semantic consistency and removing complex backward, not a speed/memory win. The only FFT in the project is inside the **optional training objective** `f_loss` (`model/x0_fourier_band_loss.py`): a per-frame 2-D FFT of `x0_hat` vs `x0`. The precise claim is therefore: **no FFT in the generation backbone; the optional frequency loss uses a 2-D FFT.**

中文：生成主干**没有 FFT**，频域表征统一走 DCT / WPT / LWT；J19 已从 rFFT 换成 1D DCT-II，且实测没有更快或更省显存，收益只是口径一致、去掉复数反向。唯一例外是**训练损失** f-loss 里的一层 per-frame 2D FFT，它不在生成路径上。不能笼统说“全项目零 FFT”。

## 前沿训练目标（v3.4）| Frontier training objectives

| Objective | Mechanism | Measured effect |
|---|---|---|
| **NSPH-V** (Noise-Scaled Pseudo-Huber V-Loss) | σ-bucket target-only EMA scale + Pseudo-Huber + bounded SNR weight | strict 20-step single-variable A/B: gnorm **8.556 vs 10.196 (-16.1%)** |
| **f-loss** (Focal Log-Frequency) | per-frame 2-D FFT, `e=\|F_pred−F_target\|`, focus by detached error envelope | included in the A/B; emphasizes high-frequency structure |
| **Soft-Min-SNR** | smooth σ-dependent weighting | paired with the above in the same recipe |

Same checkpoint, seed, σ sequence, 11 log points, median of 9: cos **0.7112 vs 0.7131**, step time **11.06 vs 11.15 s**, peak memory **16.5 GB** — all unchanged. Loss values are **not comparable across groups** because NSPH-V changes the metric definition; the result supports a gradient-norm change only, **not** a claim of better video quality.

![Per-step grad norm A/B](assets/chart_loss_ab_gnorm_steps.svg)
![Steady-state A/B summary](assets/chart_loss_ab_steady.svg)
![Noise adaptation](assets/chart_loss_noise_adapt.svg)

## v3.1 实测状态（2026-12-03）

以下是训练与诊断的**实测结论**，用于区分「架构已接线」与「能力已生效」。**画质尚未达标，不得据本节宣称收敛或可用性。**

| 项目 | 实测结论 |
|---|---|
| 马赛克根因 | VAE 解码链路正常（真 latent 解码清晰）；step1600 采样块状马赛克来自**模型 latent 未收敛**，不是 VAE、也不是 σ 调度 |
| σ 调度对照 | 三档（teacher shift8 / shift3 / uniform）同 seed 20 步：闪烁 A=0.126 < B=0.147 < C=0.158（反预期），三档肉眼均为马赛克；**σ 调度错配不是高 σ 主因** |
| 五模块有效性 | step1600 ckpt 中 plan_cond / world / n3d / asp / sidecar / dual_prior 权重数**全为 0**——是 v3.1 能力储备，未参与该 ckpt，不能解释或修复当前画质 |
| 分段训练 | step1601→2100 第一段完成，20 步采样较 step1600 块状减轻但无明确语义结构；第二段两次 NaN（step2500 / step2350），首个非有限在 step2136、σ≈0.1484，模型 forward 输出整张 NaN |
| NaN 定位 | gnorm 阈值 15→30 未解决；125 步短跑表明是**学习率过热**（lr-scale 20→10 后稳定）；最新干净 ckpt step2250 |
| 采样对照 | 同 seed 20 步真实对照：step2250 高频噪点比 step2100 更重、结构更散，**无可辨认提升反而退化**；按「有提升才继续」标准已停止该路线 |
| 性能瓶颈 | profiler：纯前反向 0.939 s/it vs 训练 2.74 s/step，瓶颈是 **host 同步**（`aten::_local_scalar_dense` 占 46%），换 FA2 / WSL 治不了；已将 62 处统计累加改为 GPU 张量、日志步才取回 |
| 优化器状态 | `opt_gate` 实测 109.285M 参数，fp32 状态 ≈874 MB → 8-bit ≈219 MB（省 ≈655 MB）；新增 `--adamw8bit-gate`（只换 opt_gate，主干 Adafactor 不动，强制 `--reset-optim`） |
| bf16 小 scale | `pre_proj_scale` 在 bf16 1.0 处量子吞掉更新；直接 promote fp32 会破坏前向 dtype（已撤销）；正确做法是 SR master 配 `--sr-modules` 正则覆盖，参数本体保持 bf16 |

## Files

| File | Content |
|---|---|
| `model/sakiko.py` | 主干全部结构（AdaLN / 2+1D / GSA / SwiGLU / GatedSkip / 金字塔 / 输出头 / RoPE / SDS 双链 / HELIOS 完整双链） |
| `model/uvit3d.py` | 向后兼容垫片（24 行，`sys.modules` 指向 `sakiko`，与 `sakiko` 同一模块实例） |
| `model/helios_sds.py` | SDS 核心：`LowRankCrossComm` / `SDSCoreBlock` / `SDSMerge` / `SDSUnify` |
| `model/helios_full.py` | HELIOS 完整双螺旋：`CrossStrandInterface` / `UnifiedX0Head` |
| `model/hg_convglu.py` | HG-ConvGLU FFN（旧路径，可由 `ffn_type=hg` 回滚） |
| `model/plx.py` | PL-X 四组件：多速率状态 / 跨深度记忆 / 自适应阻尼 / 选择性容量；默认开、零起步 |
| `model/multi_core.py` / `model/dpl.py` / `model/dpl_x.py` | ParallelMultiCore 三核并行与 DPL 传播核（SXPL 的本地实现） |
| `model/helios_x/` | HELIOS-X：核心残差旁路 C1/C2/C4、GCF2、PAE（B timeline + C video_cond）、functional projection、UEIR、world state；PAE/projection 冻结，不训练 |
| `model/helios_x_bridge.py` / `helios_x_ext_bridge.py` | HELIOS-X 与主模型/采样端的接线桥 |
| `model/comfy_compat.py` | ComfyUI fork 缺 `comfy_aimdo` / `comfy_kitchen` 时的最小导入桩（回滚 `PYRAGATE_COMFY_STUB=0`） |
| `model/reversible_main.py` / `hetero_reversible.py` | 异构可逆主干与省激活反向；与 block checkpoint 互斥 |
| `model/full_gated_head.py` | 完整门控输出头（通道频域 / 头尺度 / 组掩码 / 时域调制 / Sobel / 金字塔等） |
| `model/text_cross_attn.py` | 文本 cross-attn、低秩线性、tier context tokens、σ 滑动 adapter |
| `model/vlm_bridge.py` | VLM 接入：北大桥（4096→3072）+ 多尺度分层注入器 |
| `model/cond_encoders.py` | 分层风格条件编码器 + 参考帧重采样对齐编码器 |
| `model/attn_backend.py` | 注意力后端适配：flash_attn → SDPA FLASH → SDPA → CPU math，逐级诚实降级 |
| `model/linear_attn.py` / `vsa_attention.py` | 线性/混合注意力、VSA 块稀疏注意力 |
| `model/wavelet_loss.py` | LWT / WPT / DTCWPT / DCT 变换与频带损失 |
| `model/mrse.py` / `uaap.py` | 多分辨率空间交换 / 统一抗锯齿金字塔 |
| `model/srf/` | 语义表征反馈 + 语义规划器 |
| `sakiko_op/` | 门控残差自定义算子（Triton / FX 后端，缺失时原生降级） |
| `model_causal/` / `model_hwm/` | 因果图编译 / 世界状态与模块 |
| `model/train_staged.py` | 分阶段训练主循环（含双先验任务、侧车、checkpoint 策略） |
| `model/train_backbone.py` | 基础训练循环（Adafactor + bf16 + 梯度检查点） |
| `model/distill_loss.py` | 蒸馏损失四项（速度场 / 层特征 / 时序一致性 / flicker 正则） |
| `model/quant_plan.py` | 混合量化分层清单与红线校验，只产出计划不执行量化 |
| `model/arch_boundaries.py` | 架构边界契约校验器 |
| `tests/` | 11 个 CPU 测试文件（92 项：结构 / 契约 / 数值等价 / 参数量硬断言） |

## Quick start (CPU self test)

```bash
cd model
pytest tests/ -q                # 核心测试套件（92 项）
python arch_boundaries.py       # 架构边界契约校验
python distill_loss.py          # 蒸馏 loss 自检
python quant_plan.py            # 量化清单校验
```

路径类参数（VAE / 教师权重 / 文本编码器 / ComfyUI 根）统一走环境变量，不写死本机目录：

```bash
export PYRAGATE_VAE_PATH=/path/to/Hummingbird-Wan2.2-VAE_bf16.safetensors
export PYRAGATE_TEACHER=/path/to/Wan5B_fastwan_m85.safetensors
export PYRAGATE_TEXT_ENCODER=/path/to/umt5_xxl_int8.safetensors
export PYRAGATE_COMFY_ROOT=/path/to/ComfyUI
```

Paths for data / checkpoints / teacher weights are supplied at runtime via CLI arguments or environment variables (e.g. `COMFYUI_DIR`, `PYTHON`); no machine-specific absolute paths are stored in this repository.

- **注意力后端**：`attn_backend="flash2"` 默认。安装社区 Triton 后端 wheel（`flash_attn 2.8.4 win-rocm` + `amd_aiter`，纯 Triton kernel 无需 MSVC）后自动走 `fa2_package`；未安装时降级 torch SDPA FLASH（2048 序列实测 3.45× vs math）；CPU/fp32 明确降级 math，不伪装。
- **torch.compile**：本平台实测首次编译 89–210s 且编译后慢 2.4–5.6×（inductor 不支持 complex 算子），不建议启用。
- **显存**：bf16 全参 + 梯度检查点 + Adafactor；`mem_frac` 熔断默认 0.93、硬上限 0.95；周期重启清 HIP 碎片；存档串行化避免多线程同时驻留大 state_dict 的内存尖峰。
- **构建大模型（3–4B 级）**：避免 `with torch.device('cuda')`（本机 ROCm 会 0xC0000005），用 `build_model(...).to(device).to(dtype)`。

- Backend: on RDNA3 + Windows ROCm the Triton backend is 1.8-2.3x faster than SDPA on mid/long sequences; default is fine.
- `torch.compile`: first compile 89-210s and compiled run 2.4-5.6x slower on this platform (inductor lacks complex operators); not recommended.
- Training memory: bf16 full parameters (weights + grads ~14.3GB @4.0B, v2.0 measurement) + gradient checkpointing + Adafactor; `mem_frac` circuit breaker defaults to 0.93, hard cap 0.95; periodic clean restart (exit 43) clears fragmentation; checkpoint saving is serialized to avoid multi-thread state_dict memory spikes.

**CPU 测试**：11 个测试文件、92 项测试通过；边界校验器 `n_unwired=0`、无 WARN/BREAK、`ARCH_BOUNDARY_OK`；侧车冒烟 16/16 回读成功。覆盖：

- 结构前向 / gate=0 逐 bit 恒等回归（`torch.equal`）
- RoPE 实数版与复数参考版逐值对齐（差 ≤1 ULP）
- 各零门控模块恒等起步 / 梯度检查点前后数值与梯度逐值一致
- 五模块接线契约（生产消费者计数、null 契约、侧车路径校验）
- 参数量硬断言（meta device）

**GPU 实测**：v2.0 时期 4.0B 模型上 bf16 真前向、Triton 前反向数值对齐、FA2 五组配置对齐通过。v3.0/3.1 的 3.653B 结构已做真实 GPU 分段训练与 20 步采样（见「v3.1 实测状态」），但**画质未达标、未收敛**，不把链路健康等同于能力生效。

## 诚实边界

1. **结构验证 ≠ 画质达标**：上述 92 项为 CPU 结构/数值测试，**未**包含 GPU 真实 ckpt 前向、采样画质评测或端到端收敛验证。结构、红线、数值等价有自动化验证；画质/时序指标需成片评测。
2. **计划条件与双先验为 opt-in**：`plan_cond_enabled`、`--dual-prior`、`--partial-sidecar`、`--asp-plan` 默认关闭，开启后需自行验证与既有训练流程的兼容性。
3. **训练未收敛、画质未达标**：已完成分段训练到 step2250，但step2250 采样较 step2100 退化、第二段两次 NaN，训练路线已暂停；`distill_loss.py` 仍只定义 loss 与自检。
4. **GSA 为骨架实现**：门控源当前用条件向量，可换 per-token 特征；与 2+1D 的对照需真消融。
5. **VAE 仅路径配置**：解码 / tiled decode 属部署链，不在本骨架内。
6. 部署侧机制（调度 / 缓存 / 校验链 / 输出后处理）见技术白皮书，不在本仓库代码范围内。
7. **v3.4 仍未证明能力**：HELIOS-X 线路最高 ckpt 为 step54，可出视频但画面仍是彩色马赛克；这证明链路通，不证明模型学到了语义或运动。HX7 projection 仅完成严格配对校准与 plan/pins 产物，**仍是恒等、冻结、未训练、未 A/B 出图**；PAE B/C 已接线但同样冻结零 delta。
8. **显存仍有缺口**：默认 b=2/a=1 在实测中 OOM，step50 稳定 ckpt 使用 micro-batch=1 / accum=2 的等价配置；权重常驻约 4.3GB，纯前向激活净增约 1.8GB，峰值来自全尺寸激活在线共存而非单个模块。三次省中间张量改写实测零峰值收益。

## 架构对照

![HSTA vs SDS](docs/images/hsta_vs_sds_comparison.png)

同一套主干，差别只在「有多少层是双份的」：HSTA 全 28 层双链（7.406B），SDS 只在中间 12 层双链、两端 stem/tail 共享（3.653B）。

## 技术文档

设计细节、参数账、量化红线、蒸馏课程与实现记录见 [`docs/TECHNICAL_WHITEPAPER.md`](docs/TECHNICAL_WHITEPAPER.md)。

## License

[**BUSL-1.1**](LICENSE)（Business Source License 1.1）：源码可见、可修改、可再分发；研究、教学、评估等非生产用途开放。生产/商业使用需等 Change Date（2030-01-01）后按 GPL-3.0-or-later 使用，或向 Licensor 单独取得授权。

> SPDX 标识为 `BUSL-1.1`。注意不要简写成 `BSL-1.1`——SPDX 无此标识，而 `BSL-1.0` 是 Boost Software License，与本源码可用许可无关。

## Citation

若在研究中引用本工作，请使用仓库根目录的 [`CITATION.cff`](CITATION.cff)；GitHub 仓库页右侧 **"Cite this repository"** 可直接导出 BibTeX / APA。

```bibtex
@software{pyragate_vlm_sakiko_v3,
  title   = {PyraGate-VLM (Project Sakiko): a 2.615B SDS single-dual-single
             3D DiT backbone for video flow matching},
  author  = {{yanfei0725}},
  year    = {2026},
  version = {3.4},
  license = {BUSL-1.1},
  url     = {https://github.com/yanfei0725/PyraGate-VLM-Project-Sakiko-}
}
```
