# PyraGate-VLM · Sakiko 3D DiT Backbone

> English overview: [docs/README_EN.md](docs/README_EN.md) · [模型卡 MODEL_CARD](docs/MODEL_CARD.md)

纯 PyTorch 实现的视频流匹配 DiT 主干。无 diffusers / flash-attn 硬依赖，可在纯 CPU 上实例化与自检；GPU 前向与训练管线已在 AMD Radeon RX 7900 XT（ROCm 7.2.1，Windows）上实测。

> **版本口径**：v3.0 = 架构快照（3.653B SDS 主干）；v3.1 = 全模块接线 + 训练/诊断实测阶段；**v3.2 = 语义条件链修复与训练稳定性工程**（2026-12-08）。**画质仍未达标**，详见 [`docs/V3_2_RELEASE_NOTES.md`](docs/V3_2_RELEASE_NOTES.md) 与下方「诚实边界」。
>
> v3.2 要点：修复语义注入器零初始化梯度死锁（gate 与 proj 互锁、训练 2202 步仍精确为 0）；UMT5-XXL Enhanced 多层语义 token + 双向 refiner；自研 iSARA-BSA 语义对齐权重沿革 0.05→0.18→0.20（CLI flag 字面 `--repa-weight`，非社区 REPA）；EMA 默认关改 Adafactor+LR Decay+Raw；X3D 热路径真实复用 A/B 省 1.22s/采样（9.3%）；VAE tiled 提速 1.67×。**权重未发布**。

## 模型概览（v3.0）

- **规模**：3.653B（meta device 精确统计 3,652,972,704）。**SDS 单-双-单**拓扑：共享 stem 8 层（dim 3072）→ 非对称双链核心 12 层 → 共享 tail 8 层。
- **双链核心**：S 链（Structure，dim 1536，JointAttention）+ R 链（Rendering，dim 2304，SpatialAttention）；低秩跨链通信 rank=256，每 2 层耦合一次（12 层共 6 组双向通信）。
- **FFN**：HG-ConvGLU-S（空间 depthwise 卷积 + GLU 门控；R 链额外挂时间算子，`gate_temporal` 零初始化 → 起步严格恒等）。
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
| `model/hg_convglu.py` | HG-ConvGLU FFN（SDS / HELIOS 默认） |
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
  title   = {PyraGate-VLM (Project Sakiko): a 3.653B SDS single-dual-single
             3D DiT backbone for video flow matching},
  author  = {{yanfei0725}},
  year    = {2026},
  version = {3.2},
  license = {BUSL-1.1},
  url     = {https://github.com/yanfei0725/PyraGate-VLM-Project-Sakiko-}
}
```
