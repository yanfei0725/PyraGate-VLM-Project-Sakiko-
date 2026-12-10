# 模型卡 · PyraGate-VLM（Sakiko 2.615B SDS 主干，v3.4）

> Model card — 中文为主，关键术语附英文。最后更新：2026-12-11 · 架构 v3.0 / 诊断 v3.1 / 语义修复 v3.2 / 条件链 v3.3 / FFN 与频域口径 v3.4 · License: BUSL-1.1
>
> 版本口径：v3.0 架构快照 3.653B；v3.4 真实 ckpt 全参数 **2,615,125,364（2.615B）**。
> **画质尚未达标，未收敛，权重未发布**。v3.2 完整口径见 [`V3_2_RELEASE_NOTES.md`](V3_2_RELEASE_NOTES.md)，v3.4 变更见 [`CHANGELOG.md`](../CHANGELOG.md)。

## 1. 模型概述

| 项 | 值 |
|---|---|
| 模型名 | PyraGate-VLM 主干（架构代号 **Sakiko**） |
| 架构 | **SDS 单-双-单**：共享 stem 8 层（3072）→ 非对称双链核心 12 层 → 共享 tail 8 层 |
| 双链核心 | S 链 Structure（dim 1536，JointAttention）+ R 链 Rendering（dim 2304，SpatialAttention）；低秩跨链通信 rank=256，每 2 层耦合一次 |
| 参数量 | v3.4 真实 ckpt **2.615B（2,615,125,364）**；v3.0 快照 3.653B（3,652,972,704） |
| 隐层 | stem/tail dim 3072 · 24 heads · FFN 槽位 v3.4 为 SXPL/DPLCore 6.425M/块 + 四层叠加回填；旧 HG-ConvGLU-S 可回滚 |
| 注意力 | 2+1D 时空分解（S 链 joint / R 链 spatial）+ 可选 GSA 门控混合；3D RoPE（t/h/w 分频，实数 fp32 表） |
| 条件注入 | 教师式 AdaLN：共享两层 embedder + 每块 (1,6,dim) 零初始化表；可选 VLM 北大桥（4096→3072）per-token CrossAttn |
| 计划条件 | `plan_cond_proj` 从统一 `WorldStateEncoding` 只读派生几何（`n3d_view`），零初始化 S/R 双出口注入；默认关 |
| MoE（可选） | 全局条件空间三专家，Top1 硬路由 + α 门控加法注入，α=0 严格恒等 |
| 目标范式 | 流匹配（Flow Matching）速度场预测，20 步采样对齐教师 |
| 语言/实现 | Python / 纯 PyTorch（无 diffusers、flash-attn 硬依赖） |
| License | **BUSL-1.1**（Business Source License 1.1；Change License: GPL-3.0-or-later，Change Date: 2030-01-01） |

### v3.4 关键口径

- **FFN 槽位**：16 块原 4× SwiGLU FFN（75.553M/块）→ SXPL 同维传播（6.425M/块）；四层叠加回填为 SwiGLU low-rank（+18.87M/块）、ParallelMultiCore（every 4）、R2 joint（every 4）、PL-X 四组件（every 8，默认开且零起步，`|PLX(x)|max=0`）。PL-X 实测慢约 21%（优化器/分组扫描），尚无端到端 A/B。
- **频域**：生成主干无 FFT，统一 DCT / WPT / LWT；J19 由 rFFT 改 1D DCT-II（`PYRAGATE_J19_SIGNAL=fft` 可回滚），实测不更快不省显存。唯一 FFT 在可选训练损失 f-loss（per-frame 2D FFT），不在生成路径。
- **前沿目标**：NSPH-V + focal log-frequency 的 20 步单变量 A/B：gnorm 8.556 vs 10.196（-16.1%），cos / 步时 / 峰值显存持平；loss 数值跨组不可比，不宣称画质提升。对比图见 [gnorm](../assets/chart_loss_ab_gnorm_steps.svg)、[steady](../assets/chart_loss_ab_steady.svg)、[noise](../assets/chart_loss_noise_adapt.svg)。
- **仍不达标**：step54 能出视频但仍是彩色马赛克；HX7 projection 与 PAE 均冻结恒等；默认 b=2/a=1 OOM，step50 用 micro-batch=1/accum=2。

## 2. 结构示意

```mermaid
flowchart TB
    X["latent [B,48,T,H,W]<br/>(Hummingbird-VAE 48ch/16×)"] --> P["Conv3d patchify (1,2,2)"]
    P --> STEM["Shared Stem ×8 (dim 3072)<br/>2+1D 交替注意力 + HG-ConvGLU-S<br/>AdaLN-Zero(共享 embedder + 逐块表)"]
    STEM --> S["S 链 Structure ×12 (dim 1536)<br/>JointAttention"]
    STEM --> R["R 链 Rendering ×12 (dim 2304)<br/>SpatialAttention"]
    S <-->|"低秩跨链通信 r=256<br/>每 2 层耦合一次"| R
    S --> TAIL["Shared Tail ×8 (dim 3072)<br/>双链 unify + 2+1D + FFN"]
    R --> TAIL
    COND["条件 e = t_emb + UMT5 文本 (+VLM 北大桥)"] -->|"AdaLN 全程"| STEM
    COND --> S
    COND --> R
    COND --> TAIL
    PLAN["SemanticWorldPlan<br/>n3d_view 只读派生几何"] -.->|"plan_cond 零门控 S/R 双出口"| S
    PLAN -.-> R
    TAIL --> HEAD["输出头：速度场 v + 时序辅助 + 高频细节（零门控）"]
    HEAD --> V["v [B,48,T,H,W]"]
```

## 3. 意图用途

- **用途**：本地视频生成研究底座——作为蒸馏学生，向教师管线（20 步采样）对齐流匹配速度场；支持后续挂载风格专家、VLM 条件、参考对齐编码器、语义世界计划条件。
- **适用者**：视频生成架构研究、消融实验、蒸馏训练方法验证、消费级 AMD GPU（ROCm）上的本地推理研究。
- **不适用**：面向终端用户的成品视频生成产品（需完成训练与部署链）；对真实人物的换脸/伪造用途（见 §9）。

## 4. 训练数据

| 项 | 值 |
|---|---|
| 来源 | **OpenVidHD**（研究许可数据集）本地提取切段 → 离线 VAE latent 预编码 |
| 规模 | 千条量级 9 帧 latent（持续扩容中） |
| 文本配对 | OpenVidHD 官方 caption，配对成功率 >99% |
| 配套分数 | aesthetic / motion / temporal-consistency / camera-motion 列可用于课程筛选（未启用） |
| 许可注意 | OpenVidHD 为研究许可；**本仓库只发布代码与配对脚本，不随仓库分发任何数据片段** |

## 5. 训练配置

- 教师：20 步采样管线（双轴混血权重 + 时序低通算子），CFG-A 合成速度场 → 学生推理可 CFG-free。
- 热启动：教师 embed/head 级同构张量直拷（形状校验映射）；其余新模块以教师谱 `N(0, 0.02)` 初始化。
- 优化：Adafactor + bf16 全参 + 块级梯度检查点 + 梯度累积；分批冻结计划中。
- 数据侧车：`partial_sidecar` 以指针映射文本/latent，避免整份复制（`--partial-sidecar`）。
- 双先验任务：`dual_prior_tasks` 按微批分派任务并分任务统计 loss/σ（`--dual-prior`）。
- 状态：**本仓库不含权重文件**。已完成分段训练诊断：step1601→2100 为第一段，第二段两次 NaN；最新干净 ckpt 为 step2250，但采样对照较 step2100 退化，训练路线已暂停。详见 §6。

## 6. 评测

| 层 | 内容 | 状态 |
|---|---|---|
| 结构/契约测试 | 11 个测试文件、92 项纯 CPU 测试（gate=0 位级恒等、RoPE 实数/复数等价 ≤1 ULP、检查点前后数值一致、α=0 回退、五模块接线契约、参数量硬断言） | ✅ 通过 |
| 边界契约 | `arch_boundaries.py`：`n_unwired=0`、无 WARN/BREAK、`ARCH_BOUNDARY_OK` | ✅ |
| 前向实测 | v2.0 时期 4.0B 上 bf16 真前向、Triton/FA2 数值对齐通过；v3.0/3.1 的 3.653B 已做真实分段训练与 20 步采样（step1601→2250），但**未收敛、画质未达标** | ⚠️ 部分 |
| 生成质量 | flicker / identity / LPIPS / PSNR / SSIM 脚本就绪；教师锚点 flicker **0.0244** / 身份 **0.9892**。学生侧：step2100 较 step1600 块状减轻但无语义结构；step2250 采样反而退化，训练已暂停 | ⏳ 未达标 |
| 马赛克根因 | VAE 解码链路正常（真 latent 解码清晰）；σ 三档对照反预期（闪烁 0.126/0.147/0.158，三档均马赛克）；根因是**模型 latent 未收敛** | ✅ 已定位 |
| 五模块 | step1600 ckpt 中 plan_cond / world / n3d / asp / sidecar / dual_prior 权重数全为 0，未参与训练，属 v3.1 能力储备 | ⚠️ 未启用 |
| 性能 | profiler：纯前反向 0.939 s/it vs 训练 2.74 s/step，瓶颈是 host 同步（46%）；`opt_gate` 8-bit 省 ≈655 MB | ✅ 已测 |

> **92 项 CPU 测试是结构/契约验证；GPU 链路健康也不等价于画质达标。当前状态是「马赛克根因已定位、训练未收敛、v3.1 五模块未启用」。**

## 7. 示例

**教师参考管线输出**（蒸馏目标质量锚点；20 步 @704×480，AI 生成图像）：

| 冠军配置（混血权重 + 时序低通，flicker 0.0244） | 纯教师基线（flicker 0.0554） |
|---|---|
| ![champion](images/sample_teacher_champion_m85_lowpass.jpg) | ![baseline](images/sample_teacher_baseline_pure.jpg) |

> ⚠️ 以上为**教师参考管线**的实拍帧，用于标注学生训练的目标质量档位；**学生（Sakiko 主干）自身输出将在首训完成后回填至此**。当前请勿将上图理解为已发布模型的生成结果。

**架构对照**（同一套主干，差别只在「有多少层是双份的」）：

![HSTA vs SDS](images/hsta_vs_sds_comparison.png)

## 8. 局限与已知边界

1. 权重未发布：仓库为"结构 + 训练管线 + 自检"；分段训练到 step2250 但**未收敛、画质未达标**，训练路线已暂停；
2. **链路健康 ≠ 画质达标**：92 项 CPU 测试是结构/契约验证，GPU 真实 ckpt 前向与 20 步采样虽已跑通，但 step2250 采样较 step2100 退化；
3. GSA 为骨架实现，与 2+1D 的对照消融未跑；
4. 2+1D 学生与 full-3D 教师非同构——对齐依赖层特征对齐 loss（REPA 族），其效力待训练验证；
5. 计划条件 / 双先验 / 侧车 / ASP 均为 opt-in，默认关闭；step1600 ckpt 中这些模块权重数为 0，**从未真正启用**；
6. bf16 更新精度：`pre_proj_scale` 在 1.0 处被量子吞掉；直接 promote fp32 破坏前向 dtype（已撤销），正确修法是 SR master + `--sr-modules`，参数本体保持 bf16；
7. 数据侧规模偏小，课程中依赖流匹配逐步重加噪缓解过拟合，扩容继续中；
8. 第二段训练两次 NaN（step2500 / step2350），首个非有限在 step2136、σ≈0.1484；125 步短跑指向学习率过热，lr-scale 20→10 后稳定，但完整段未再跑完。

## 9. 伦理与安全

- 生成内容可能被滥用于伪造；发布配置默认不包含任何真实人物权重/LoRA，身份兜底属部署链且默认关闭；
- 数据为研究许可公开数据集，不含个人敏感采集；
- 本仓库发布代码不包含任何数据集片段或教师权重。

## 10. 引用

见 [CITATION.cff](../CITATION.cff)。技术细节见 [TECHNICAL_WHITEPAPER.md](TECHNICAL_WHITEPAPER.md)。
