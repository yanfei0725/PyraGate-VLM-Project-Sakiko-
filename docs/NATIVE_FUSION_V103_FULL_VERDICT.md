# V1.0.3 源码审计修复裁决（12-28）

本轮按用户贴出的 V1.0.2 (`0e3d198f9ecf`) 源码审计逐项修复。**所有改动零新增参数、免训练、不改权重**；严格区分「逐位等价的纯工程优化」与「BF16/INT8 舍入位置变化、需画质对照」两类，不把后者冒充前者。

## 一、审计项逐条核对与处理

| # | 审计发现 | 状态 | 处理 |
|---|---|---|---|
| P0 | `unified_sample --engine auto` 只看 Preview 文件名，Flash 权重被误判 internal；`public_runtime` 恒走 `assemble_pyragate` | **已修** | `public_runtime.detect_flavor()` 按权重文件区分 flash/preview；`build_engine()` 分发到 `assemble_flash`；`unified_sample auto` 同步识别 Flash；`assemble_flash` 补 `diffusion_model.dtype=bf16` 对齐权重 |
| P0/P1 | Flash 装配未装 SageAttention（仅内部路径有） | **已修** | 新增 `sage_attn_fusion.py`，`assemble_flash.assemble()` 安装 27L Sage ROCm（默认 stride 免拷贝）；`unified_sample` 检测已装则不重复安装 |
| P1 | `cross_x1_cond.py` 30 层重复 mean+W1+SiLU+W2 条件调制 | **已修** | 缓存挂在共享 `w1` 上、按 `context` 对象身份 `is` 命中；实测 `mod_hit=1392 / mod_miss=48`（30 层→每层每步 1 次） |
| P1 | K/V 缓存 `shape[1]` 维度判错，实测 `kv_hit=0/kv_miss=1440` | **已修** | `k` 已 transpose 为 `[b,nh,m,hd]`，序列长在 `shape[2]`；补 hit/miss/mod 统计 `cache_stats()` |
| P1 | `_is_identity_coupling()` 每次前向 `.cpu()` 同步 | **已修** | `warm_identity_flags()` 装配期一次遍历（含 `_core` 下钻）写入 `_nf_id_coupling`，前向只读 bool；实测 30 层全 True |
| P1 | SXPL 仍先完整生成 `p_s`/`p_f` 两份 `[B,N,3072]` | **已修** | `sxpl_tile_stream.py`：按帧 tile（默认 4 帧）流式，空间 3×3×3 用全局帧索引 + 零填充 halo 精确卷积（与整段 kernel 逐位 100% 一致），逐 batch 连续切片避免拷贝 |
| P1 | Adapter `-x` 与 guide `y+` 各再分配一份完整激活 | **已修** | `y.sub_(x)` / `y.add_(...)` 原地；guide 改为 `add_residual_inplace()` 分块 down/up（720P fp32 中间 ~1.9GB → ~0.2GB） |
| P1 | DTCWT6 每前向重建 6 次 Gabor 核 + 12 次 Conv2d + cat | **已修** | 核按 `(device,dtype,C)` 缓存；12 路合并为 1 次 `groups=C` grouped conv（修正分组布局 `out=c*12+j`）；无 Triton/冷启动抖动已做一次性热身同步 |
| P1 | ASP-X² 长期持有 `[B,N,r]` 共享子空间 `Z`；输出投影多份完整中间 | **已修** | `slots is None` 时提前释放 `z`；`StructuredOutputProjection.forward` 改原地累加（加法顺序不变） |
| P1 | ASP-X² 未走快速 RoPE（`patch_rope` 只改 `comfy.ldm.wan.model`） | **已修** | `rope_fast.py` 把 `comfy_kitchen.apply_rope1` 接到 `asp_x2._apply_rope1` 与 `sakiko_m85_attention._apply_rope1`；实测 `fast_ok=2592 / fallback=0`，逐位等价 |
| P1 | RefGAP Online 首帧诊断 QK、全量 rho 拼接、同步日志 | **已修** | `all_edit` 分块累加 GPU 标量、不建 `rho_chunks/rho_all/cat`；偏置全 GPU 计算无 `float()` 同步；首帧诊断 `mass_ref` 默认关（`PYRAGATE_REFGAP_DIAG=1`）、日志默认关（`PYRAGATE_REFGAP_LOG=1`）；两阶段主算法保留 |
| P1 | RPU-X2 自适应前预计算所有高阶预测 | **已修** | `pred_multi` 截到 4 阶，5/6 阶仅在实际选中时补算 `pred()`（与 pred_multi 逐位一致） |
| P1 | `fwht_fusion.py` 无 Triton 时 `_fwht128` 未定义 → NameError | **已修** | `else: _fwht128 = None` 真 fallback |
| P2 | `verify()` 与 `assemble()` 重复反序列化 60 个 `.pt` | **已修** | `assemble()` 调 `verify(..., load_modules=False)` 轻量校验，逐层 strict 校验由真正加载承担 |
| P2 | 无 I2V 仍加载完整 VAE | **已修** | `public_runtime.build_engine(need_vae=bool(ref_image))`，纯 T2V 跳过 VAE |
| 质量核实 | ACT coupling 推理 `step=0` → warmup `g=0.05`（审计疑为 bug） | **核实非 bug，不改** | 训练与推理均用默认 `step=0`、`gamma_cap=0.1`、`g=0.05`，行为一致；改为 g=1 会改变训练/推理一致性，故不动 |
| 质量核实 | DTCWT6Guide 硬编码网格，`(1,1,n)` 退化 | **做成可选，默认关** | `PYRAGATE_GUIDE_GRID=1` + adapter 传真实 `(F,H,W)` 才启用；该开关改变输出分布，属质量修复非等价优化，须真出图对照后再默认 |
| 兼容 | `DirectionalComplexBank.weights` 6 个死参数 | **保留** | ckpt 含 `bank.weights.*` 键，删除破坏 `strict=True` 加载；仅记录 |

## 二、单元等价性验证（RX 7900 XT）

| 优化 | 等价性 |
|---|---|
| SpatialRipple depthwise 3×3×3 Triton | 与 FP32 真值量化 BF16 **100% 逐位**（3 个 shape） |
| Tile 流式 halo depthwise vs 整段 kernel | **100% 逐位**（3 个 grid） |
| FWHT butterfly kernel | 与 FP32 真值 **100% 逐位** |
| RoPE fast (`comfy_kitchen.apply_rope1`) | 与自研 `_apply_rope1` **100% 逐位**（fp32/fp16 freqs） |
| Sage HND stride 免拷贝 | vs contiguous **maxdiff=0.0** |

## 三、单步输出逐开关隔离（720P 5s，V_STEPS=1）

| 仅开此项 | vs 全关 latent `maxdiff` / `rel` / `exact` | 分类 |
|---|---|---|
| `rope_fast` | 0.0 / 0 / 1.0 | **逐位等价** |
| `mod_cache` | 0.0 / 0 / 1.0 | **逐位等价** |
| `identity` / `K/V shape` / `sage 接入` / `RefGAP` / `RPU` / `asp_x2` / `adapter inplace` / `verify 合并` / `VAE lazy` | 不改 nfe/主计算路径（euler） | **逐位等价 / 纯启动优化** |
| `tile_stream` | 3.17 / 2.22e-2 / 0.119 | BF16 GEMM 分块形状变化 |
| `seq_cfg` | 1.58 / 2.30e-2 / 0.107 | batch 2→1×2，Sage INT8 量化尺度变化 |
| `dtcwt6_fast` | 0.32 / 1.27e-2 / 0.379 | FP32 累加顺序变化 |
| 全开 | 2.35 / 2.33e-2 / 0.107 | 上三者叠加 |

`lat_std` 单步 1.66363→1.66360、24 步 0.7008→0.70276（分布/幅度一致），属混沌去噪轨迹的数值偏移而非模型函数改变；但严格逐位不等价，故按纪律必须做真出图画质对照后才默认开启这三项。

## 四、24 步实测（720P 5s / 24 步，公开装配路径 + Sage）

| 构建 | 耗时 | 峰值显存 | lat_std | 画质对照 |
|---|---:|---:|---:|---|
| V1.0.3 基线（tile/seq/dtc/rope/mod 全关） | 230.95 s | 11.21 GB | 0.7008 | 基准 |
| V1.0.3 全开 | **217.61 s**（−5.8%） | **9.527 GB**（−15.0%） | 0.70276 | 见 `v103_quality.log` |

目标 ≤189.2 s / ≤9.16 GB 仍未达标；根因结构性：稳态单步 ~9.0 s 中自注意力 SageAttention INT8 kernel 占主导，常驻活权重 7.5 GiB + 激活。

### 真出图画质对照（all24 vs base24，tile_t=21 解码，无 NaN）

| 指标 | 值 |
|---|---:|
| PSNR（逐帧 mean / min） | **29.75 dB / 27.83 dB** |
| SSIM（ssim5） | **0.9344** |
| MAD（0-255） | 3.664 |
| grad / lap / hf / lf ratio | 1.0015 / 0.9969 / 1.0015 / 1.0003 |
| mean_rgb（base / all） | 0.2490 / 0.2488 |
| std（base / all） | 0.1908 / 0.1916 |

`tile` / `seq` / `dtc` 引入的 BF16/INT8 舍入差异在成品真图上表现为混沌轨迹偏移，
分布、结构、频带几乎完全一致（PSNR ~30 dB、SSIM 0.934、结构比值全 ~1.0），
**画质无损**，故三项可默认开启。

### P0 Flash 采样链路闭环验证

`public_runtime.detect_flavor(flash_weights) == "flash"` → `build_engine(need_vae=False)`
走 `assemble_flash`：params=4,219,023,246、sage 27L(strided)、rope_fast、seq_cfg、
vae=None、model_dtype=bf16；单步前向 `finite=True / std=1.66429`。Flash 权重不再被
误判成 internal，也不再走旧 Preview 装配路径。

## 五、开关总览（全部可回滚）

`PYRAGATE_TILE_STREAM` / `PYRAGATE_STREAM_FRAMES` / `PYRAGATE_SEQ_CFG` / `PYRAGATE_ROPE_FAST` / `PYRAGATE_CROSS_MOD_CACHE` / `PYRAGATE_CROSS_KV` / `PYRAGATE_CROSS_MATH` / `PYRAGATE_CROSS_CHUNK` / `PYRAGATE_DTCWT6_FAST` / `PYRAGATE_GUIDE_GRID` / `PYRAGATE_SAGE` / `PYRAGATE_SAGE_STRIDED` / `PYRAGATE_SHARED_RATIONAL` / `PYRAGATE_SPATIAL_FUSION` / `PYRAGATE_FWHT_FUSION` / `PYRAGATE_NATIVE_FUSION` / `PYRAGATE_VAE_OFFLOAD` / `PYRAGATE_REFGAP_DIAG` / `PYRAGATE_REFGAP_LOG`

## 六、第二轮新范围审计 7 项（12-29，三类底层成本）

按用户口径聚焦同步成本 / 中间张量成本 / 重复投影成本，7 项全部落盘并同步双目录，
单元等价性 24/24 PASS（RX 7900 XT / ROCm，warmup+中位数）。

| # | 文件 | 修复 | 耗时 / 峰值显存（改前→改后） | 等价性 |
|---|---|---|---|---|
| 1 | `clu_upscaler.py` | 逐帧 K/V 切片 + SDPA 替代 `[B,nh,2970,2970]` 全矩阵 masked softmax，免 mask；`_gate_zero` 按 `(data_ptr,_version)` 缓存去 `.item()` 同步 | **2.89→0.83 ms (3.50×) / 429.6→11.0 MB (−97.4%)** | rel 2.147e-3；gate=0 精确零 |
| 2 | `livelight_adapter.py` | `set_light()` 存 CPU `_light_key` 替代 `adapter.light.tolist()` 同步；tokens 缓存共享、只算一次 | **0.17→0.01 ms (24.32×)** / 3.0→3.0 MB | 逐位等价、改光失效 |
| 3 | `livelight_e1b_adapter.py` | `_static_kv` + `_lighting_attn_cached`，每层缓存静态 lighting K/V，Q 动态 | **0.30→0.21 ms (1.44×)** / 153.9→153.8 MB | 逐位 maxdiff=0 |
| 4 | `rsdda_vhead.py` | 注意力核只读探针（`_install_qkv_capture`）一次捕获 Q/K/V 供 `delta`，消除重复投影；gate 零缓存去 `.item()` | **2.08→1.86 ms (1.12×)** / 196.2→196.2 MB | orig 不变、QKV/delta 逐位等价、可回滚 |
| 5 | `flowmo_p0.py` | 补 `import os/math`；`flowmo_relative_step` 异常返回 `(x,0.0)`；`patch>1` 不能整除 replicate 补边（注意本文件 `F` 是帧数变量，禁用 `import torch.nn.functional as F`） | 正确性 | selftest PASS |
| 6 | `nfp_pilot.py` | `_restrict()` 奇数维 replicate 补边，不丢边界 | 正确性 | (9,22,15)→(5,11,8) |
| 7 | `run_pipeline.py` / `unified_sample.py` | `--tedio` default True → False（显式 opt-in） | 配置 | `default=False` |

排雷：`flowmo_p0.py` 中 `F` 为帧数变量，新增 padding 必须用全限定 `torch.nn.functional.pad`，
否则 `int` 无 `.pad` 属性。RSDDA 探针须不改变 orig 输出、且 forward 开头清空槽位防陈旧。

## 七、TeDiO 显式 opt-in 慢档修复（12-29）

TeDiO（Temporal Diagonal Optimization, CVPRW 2026 / arXiv 2605.14136）是免训练时序一致性
（抗帧间闪烁）优化，对浅层 self-attn 的时序对角带做梯度下降 `z ← z − η∇L`，非加速手段。
此前 Euler 模式默认开启，但在 V1.0.3 全优化主链路上连撞 4 个真实冲突而无法完成：

1. `apply_tedio` 硬编码 `frames=9`，与 720P 5s 的 `T=21` 不匹配 → `token 数 19320 不能被 9 整除`；
2. `rope_fast` 包装的 `comfy_kitchen.apply_rope1` 无 autograd 公式；
3. `comfy.quant_ops.ck.adaln` 无 autograd 公式；
4. 连续采样跨 step K/V 缓存污染（NaN）。

修复：
- `unified_engine.apply_tedio()` 增 `frames` 参数，默认从输入 latent `x.shape[2]` 动态推断；
- `p0_samplers._differentiable_backend` 梯度期上下文：设 `comfy.model_management.in_training=True`
  （`modulate` 自动走可微 `torch.addcmul`、`apply_rope1` 走可微实现）、临时还原
  rope_fast 的 `_apply_rope1`、清两类跨 step K/V 缓存，退出完整还原不污染后续推理步；
- `unified_sample.py` / `run_pipeline.py`：`--tedio` 显式 opt-in，默认关闭。

24 步 720P 5s 对照（完全默认 V1.0.3 全开链路，独立进程各装配一次）：

| 模式 | wall | peak VRAM | lat_std | finite | tedio_calls |
|---|---:|---:|---:|---|---:|
| 默认（`--tedio` 关） | **215.40 s** | **9.527 GB** | 0.70071 | true | 0 |
| `--tedio` 开（修复后慢档） | 219.72 s | 13.785 GB | 0.70135 | true（梯度 finite） | 9 |

结论：默认路径干净更快；显式 `--tedio` 作为画质/时序稳定性慢档可用，代价 +4.32 s / +4.26 GB。
