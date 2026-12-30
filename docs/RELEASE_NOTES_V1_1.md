# V1.1.0 发布说明 / Release Notes

> 基线身份仍为 `PyraGate-Sakiko-V1.0-Flash`（4,219,023,246 磁盘参数 / 4,217,517,936 装配后活跃参数），
> 30 层主干低秩主体与既有权重逐位不变；新增能力全部**旁挂、可回滚**，默认前向与 v1.0.5 逐位等价
> 的唯一例外是 **Modulation Guidance 默认启用**（已单独验收）。

## 1. A/B 双物理层（opt-in：`PYRAGATE_AB=1`）

| 层 | 插入点 | 结构 | 参数 |
|---|---|---|---:|
| A · STGM (`stgm_layer.py`) | `block12` 后 | A1 点态 / A2 传输 / A3 局部-全局保护 / A4 重建 / A5 门控融合 + `WorldStateAB` 跨层几何态 | 29,728,198 |
| B · LMR (`lmr_layer.py`) | `block16` 后 | B1 材质 / B2 平面 / B3 物理态 / B4 频域 / B5 反射与缓存 / B6 投影 + ACO 条件耦合 | 29,606,954 |
| **合计** | | `WorldStateAB` 零参数传递 G/M/L/R | **59,335,152（113.2 MiB BF16）** |

- 装配门面 `ab_physical_install.py::install_ab`，forward hook 注入，不挂主干 `named_modules`、
  不动 4,217,517,936 活跃参数账；`PYRAGATE_AB=0` 时 hook 旁路、逐位等价。
- 随包发布 `weights/ab_physical.pt`（阶段4 联合训练 `stage4_AB_bb400/ckpt_step400.pt` 的 A/B 权重，BF16，118.7 MB）。
- 推理开销实测：权重 113.2 MiB、激活 +79 MiB、12 步采样 +1.0%~+1.6%；训练峰值 10.89–14.57 GiB，0 NaN。
- **诚实边界**：A/B/AB 三阶段与阶段4 解冻主干均完成工程验收，但结构指标未证明画质提升
  （左轮畸变在部分 prompt/seed 改善、另一部分无差异）；属受控残差算子，非结构重建器。

## 2. FusedAdaLN / UAM-AdaLN 2.0（opt-in：`PYRAGATE_UAM_FUSED=1` 或 `PYRAGATE_UAM=1`）

- `uam_adaln_module.py`：零初始化结构化增量分支（条件交互 / 有界调制 / Givens 正交旋转 /
  时间基底 / 压缩跨层状态 / 残差门控），3,191,609 参（6.09 MiB BF16），`PYRAGATE_UAM=0` 默认关。
- `uam_fused_adaln.py`：单个 Triton kernel 接管原生 `comfy.ldm.wan.model.modulate`，一次读写完成
  `LayerNorm + 原生 scale/shift + UAM 旋转与增量调制`；全网络 60 次 modulate 复用同一输出缓冲，
  额外临时全尺寸张量为 0；与 `PYRAGATE_UAM` 互斥。
- 配对基准（12 步 euler CFG6 seed1234，RX 7900 XT）：

| 配置 | 耗时中位 | 峰值显存 | 相对基线 |
|---|---:|---:|---:|
| base | 11.45s | 8.417GiB | — |
| 未融合 UAM 非零 1e-4 | 12.02s | 8.446GiB | +5.1% / +29MiB |
| 融合 UAM 优化版（非零 1e-4） | 11.65s | 8.423GiB | +1.75% / +6MiB |
| 融合 E0 零权重短路 | 11.56s | 8.423GiB | 逐位等价 |

- **更正说明**：上一版记录的 CHK4「+4.898GiB / +42.98%」为验证脚本 CHK3 反传残留污染
  `max_memory_allocated` 的测量伪影，不是 UAM 每步路径开销；干净进程真实增量 +18MiB / 无耗时增加。
- **诚实边界**：尚未达到「不高于原版」，剩余 +6MiB 为 bf16 参数本体、+1.75% 为控制面小算子 launch；
  非零权重未训练，能力阶段（E1→E2→E3）未启动，不以梯度可达或 kernel 提速冒充画质提升。

## 3. 文本池化调制引导 Modulation Guidance（默认启用：`PYRAGATE_MODGUID=1`）

- `modguid_module.py::TextModProj(4096→128→18432)`，2,883,584 参，权重 `weights/modguid_P.pt`。
- 捕获真实 cond 分支的 `context.mean(1)` 文本池化嵌入，注入 `dm.time_projection` 输出（AdaLN 前）；
  cond / uncond 两分支注入同一 delta，不改变 CFG 差值结构；不挂主干命名树。
- 实测开销：+0.06s（+0.53%）、峰值 +0.01 GiB（≈10 MiB），latent rel=0.0999；
  `PYRAGATE_MODGUID=0` 回滚逐位等价，强度 `PYRAGATE_MODGUID_ALPHA`。

## 4. 本版修复与结构就位

- **V1.1 P1–P3**（`multi_ref.py` / `asp_x2.py::_apply_id_rot` / `cross_x1_cond.py::layer_id`）：
  多参考输入结构、PoCo 身份侧信息旋转、Vera 分层身份读取；全部零新增参数、默认逐位等价，
  联合验证 `v113_verify.json ALL_PASS=true`。
- **N7 确定性死权重剥离**（`PYRAGATE_STRIP_DEAD=1` 默认）：装配期移除 30×50,177=1,505,310 个
  前向不被调用的死参数，活跃参数 4,217,517,936，逐位等价。
- **骨架探针瘦身**：磁盘 `blocks.0.ffn.0.weight` 探针压至 84 MiB 骨架版，装配期内存补齐；
  ComfyUI 检测常量 14336 不变，30 层 FFN 前向不受影响。
- **训练/采样侧修复**：ASP-X² / Sakiko RoPE 快速核、SageAttention-ROCm、CFG 顺序执行、
  SXPL 原生/空间/FWHT 融合、tile streaming、gate CPU 同步消除、cross-attn K/V 跨 step 缓存。

## 5. 开关速查

| 环境变量 | 默认 | 作用 |
|---|---|---|
| `PYRAGATE_MODGUID` | `1` | 文本池化调制引导（默认启用） |
| `PYRAGATE_UAM_FUSED` | `0` | FusedAdaLN Triton 融合核（与下项互斥） |
| `PYRAGATE_UAM` | `0` | 未融合 UAM-AdaLN 2.0 增量分支 |
| `PYRAGATE_AB` | `0` | A/B 双物理层（需 `weights/ab_physical.pt`） |
| `PYRAGATE_A6` | `0` | A6 几何先验算子 |
| `PYRAGATE_STRIP_DEAD` | `1` | 死权重剥离 |

## 6. 发布产物

- GitHub：主仓 `code/` + `docs/` + `README.md` + `weights_manifest.json`，tag / Release `v1.1.0`
- Hugging Face：`yanfei0725/PyraGate-VLM-Project-Sakiko` revision `v1.1`（含 `weights/` 全量）
- 许可：MITNC-1.1（Source-Available，非 OSI 开源）
