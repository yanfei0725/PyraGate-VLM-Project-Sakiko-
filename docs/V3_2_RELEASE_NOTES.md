# v3.2 Release Notes — 语义条件链修复与训练稳定性工程

> 版本：v3.2 · 日期：2026-12-08 · 基于 v3.0 架构快照（3.653B Sakiko SDS 主干）
>
> 本版本**不发布权重**。它是训练语义条件链的一次结构性修复 + 工程稳定性升级，
> 附带诚实的评测结论。画质仍未达标，见文末「诚实边界」。

## 一句话

v3.1 时期我们证明「模块都接上了」；v3.2 时期我们发现并修复了「接上了但梯度从未流过」的语义注入器死锁，
并把文本条件从「单一 pooled 向量」升级为「多层融合语义 token + 双向 refiner」，
同时把训练优化器与采样缓存链路做了可回滚的工程加固。

## 相对 v3.1 的实质变化

### 1. 语义条件链（iSARA-BSA 自研体系）

- **UMT5-XXL Enhanced**：SDPA 高效注意力；第 6/12/18/24 层多层特征融合；固定随机投影得到 64 个语义 token（512 维）。
  token 的有效掩码由 tokenizer `attention_mask` 回填，避免 padding 零向量参与 softmax/mean。
- **双向 Token Refiner**：低秩 rank=256、2 层 MHA + FFN，latent query 消费 refined semantic token；
  refiner 尊重 `key_padding_mask`、交叉注意力 logits mask、mask-aware pooling。
- **零初始化死锁修复（关键）**：原 `semantic_token_injector` 的 `gate` 与 `out_proj/pool_proj` 同时零初始化，
  造成 `gate.grad ∝ dz=0`、`out_proj.grad ∝ tanh(gate)=0` 互相锁死——训练 2202 步五个关键张量仍精确为 0。
  修复为小随机投影初始化 + gate=0.1 唤醒；新增唤醒哨兵，实测 ckpt 中 gate 稳定在 0.096、
  out_proj≈0.099、pool_gate≈0.093，梯度链确认打通。
- **iSARA 语义对齐权重沿革**：0.05（最早）→ 0.18（2026-12-07）→ **0.20（2026-12-08）**。
  CLI flag 字面为 `--repa-weight`，但它是本仓库自研 iSARA-BSA 的语义对齐权重（走 `isara.crepa_proxy` 的
  TRD/CREPA 项 + `ISARA_ALIGN_PATH=both`），**不是社区 REPA 算法**。

### 2. 训练稳定性与配置固化

- 默认配方显式固化：自研 iSARA-BSA 真接管（`PYRAGATE_ATTN_BACKEND=bsa`、`bsa_adaptive=0`、
  `ISARA_CREPA_WEIGHT=0.5`、`ISARA_ALIGN_PATH=both`）、自研反向版 FreqPrior、Soft-Min-SNR γ=5.0。
- EMA 默认关闭：改为 **Adafactor + LR Decay + Raw**，取消 6.2GB CPU EMA shadow；ckpt 从 14.4GB 降到 7.4GB。
- 优化器更新融合：`--opt-foreach` 默认关（21GB OOM / chunks 更慢，显式打印状态）；去 `.item()` 探针因慢 1.92× 被否决。
- 零初始化死锁加入三层训练守卫：CLI 拦截 / 开训前审计 / 运行时哨兵。
- 保留 ROCm bf16 异步竞态防线：GRAD_BARRIER 的逐张量 D2H + 每 micro 一次 synchronize（约 1–2ms/step），
  历史受控实验证明移除会在 step20~150 冲出 inf/nan，属不可动的红线。

### 3. 采样热路径

- TeaCache stride=2 从内联逻辑收进模块本体，默认 stride=2（窗口 0.10~0.65）；`--no-teacache` 回滚。
- X3D / SceneIR / CacheIdentity（AST / Visual Scene Grammar / World State Graph / Causal Dynamics 规划层的 L0 契约）
  从离线规划链接进采样 Euler 热路径；sigma 桶数按采样步数自适应 `clamp(steps//2,4,8)`，
  修复了「接线全绿但 reused 恒为 0」的空转问题。严格 A/B 实测：10 步采样去噪段 13.20s → 11.98s，
  **省 1.22s（约 9.3%）**，复用的是全算精确 pred。
- USM（Unified Semantic Map）统一语义注册层：Entity / Event / Relation / State 四类对象、四态分离
  （Observed / Target / Predicted / Generated），硬检查 generated 不得写回 target；
  AST / Grammar / World / Causal 四平面共享一次解析结果，支持增量更新。
- VAE 解码：蜂鸟轻量 Wan2.2 VAE（48 通道，空间 16× / 时间 4×），tiled 空间 tile 默认 16→32、
  overlap 4→8。本机 A/B：4519ms → 2712ms（1.67×），PSNR 50.3dB，峰值显存仍低于去噪阶段全局峰值。
  非 tiled 全解码实测 OOM，tiled 是必需路径。ffmpeg 实测仅 160ms，不是瓶颈。

### 4. 诚实边界（v3.2 仍未解决）

- **画质未达标**：step2234 四档评测（low / mid / high / pure_noise，Raw 与 EMA 双权重）FAIL。
  真实看图：两个不同 prompt 生成的画面几乎一致，无可辨识语义结构。
  自动续训链按规则停在 FAIL，不自动跳过。
- **权重未发布**：本仓库仍只有结构、训练管线与自检，不含任何 `.pt` / `.safetensors` 权重。
- 语义链修复后从 step2236 续训 50 步到 step2286（iSARA 权重 0.20），尚需更长训练与四档评测验证。
- 训练/采样/评测一律 eager：`torch.compile` 在本机 Windows + MSVC 工具链下因 Dynamo graph break
  卡死（900s timeout 无 `.so`）；GPU Graph Replay 因前向 host 同步点捕获失败。两条加速路线均未落地。

## 测试与复现

- CPU 结构/数值自检：11 个测试文件、92 项（`tests/`），架构边界校验 `n_unwired=0`。
- 本机训练/采样平台：AMD RX 7900 XT，ROCm 7.2.x + PyTorch bf16。
- 运行时路径全部由环境变量或 CLI 注入，仓库不含本机绝对路径。关键变量：
  `PYRAGATE_VAE_PATH`、`PYRAGATE_TEACHER`、`PYRAGATE_TEXT_ENCODER`、`PYRAGATE_COMFY_ROOT`、
  `PYRAGATE_ROOT`、`PYRAGATE_ATTN_BACKEND`。

## 许可与引用

BUSL-1.1，Change Date 2030-01-01 后按 GPL-3.0-or-later。引用请用仓库根 `CITATION.cff`。
