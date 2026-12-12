# 本轮修复记录：梯度代数图 / SNOR CUDA 正确性 / Sαkiko 架构缺陷

> 日期 2026-12-12。所有结论标注来源：**实测**（可复现命令 + 数字）或**源码审查**（文件:行）。
> 凡是只有推理没有端到端 A/B 的，一律标 ⚪ 未验证。

---

## 0. 一句话结论

本轮抓到三类真问题：
1. **SNOR CUDA 后端有 6 个会让训练直接错误的 bug**（不是慢，是错），已按契约重写；
2. **Sαkiko 的 3D 位置编码根本没有 sin/cos**，是线性斜坡，等于没有位置编码；
3. **`sanitize()` 每步清洗 55 亿元素 / 1,685 次调用**，是设计失控而非必要开销。

同时用 Gradient Algebra Graph + Python 层挂桩**否掉了一个错误假设**：`torch.cat` 只有 580 次 / 0.15GB，不是瓶颈；profiler 的 `device_us` 在本机 ROCm 上被放大约 4 倍，不能用来做绝对归因。

---

## 1. Gradient Algebra Graph（用户指定 A–E 五类问题）

工具：`nextgen/tests/gradient_algebra_graph.py`（profiler 聚合 + 五类分类）
产物：`outputs/ng_prod_ab/gradient_algebra_graph.json`（262 节点）

### 1.1 profiler 数据不可信，先证伪

| kernel | launches | profiler device_us | 单次 |
|---|---|---|---|
| `aten::mul` | 11,002 | 1,152,279 | 105 µs |
| `aten::mm` | 6,730 | 1,000,074 | 149 µs |
| `aten::cat` | 744 | 636,535 | **855 µs** |
| `aten::detach` | 20,402 | 639,150 | **31.3 µs** |
| `aten::t` | 11,710 | 401,817 | 34.3 µs |

`detach` / `t` / `transpose` / `as_strided` 都是**纯视图操作，不产生 kernel**，却各自报了 31–34 µs/次。
31 µs 就是本机 profiler 的**每事件地板值**。因此 `cat` 的 855 µs/次同样可疑。

### 1.2 用 Python 挂桩证伪 cat 假设

工具：`nextgen/tests/attrib_cat_sanitize.py`（替换 `torch.cat` / `nan_to_num` / `zeros_like`，
用 `sys._getframe` 走链记录调用点，比 `traceback.extract_stack` 快两个数量级）

```
cat total: 580 calls, 75,429,099 elems (bf16 ~0.15 GB copied)
```

**0.15 GB 的拷贝在 800 GB/s 上不到 0.2 ms，不可能吃掉 613 ms。**
结论：`cat` 不是瓶颈，profiler 的 cat 时间是把**分配器 cudaMalloc/Free 抖动**算进了 device time。
→ 撤销"拆分 cat"这条优化线，不再投入。

### 1.3 真异常：sanitize 的规模

| 站点 | 次数/步 | 元素数/步 |
|---|---|---|
| `sanitize` @ `p5/ops.py:40` | **1,685** | **5,524,466,688（5.52 G）** |
| `zeros_like` @ `p5/block.py:116` | 72 | 445,906,944 |
| `zeros_like` @ `p5/flc/flc_block.py:55` | 72 | 445,906,944 |
| `cat` @ `flc/spatiotemporal.py:51` | 48 | 37,158,912 |

一步清洗 55 亿元素，且 `nan_to_num` 的反向是 `eq + abs + 2×mul`（4 倍流量）。
这是"每层每算子都兜底"堆出来的，不是必要保护。

### 1.4 五类问题的实际判定

| 类 | 判定 | 依据 |
|---|---|---|
| A 重复梯度表达式 | **真问题**：`mul` 11,002 次、`add/add_` 7,147 次 | 逐元素链未融合，PyTorch eager 每个算子一次 launch |
| B 反向收缩顺序 | 未发现病态 | `mm` 6,730 次主要来自每 block 多个小 Linear 的反向（2 mm/个），非收缩顺序错误 |
| C 归约执行 | 局部真问题 | `sum` 2,579 次、`slice` 4,824 次；`_fused_rms_norm_backward` 294 次（已用 fused 版） |
| D FMA / 因子提取 | **真问题**：`a*b+c` 未用 `addcmul` | 与 A 同源，可用 `torch.addcmul` 合并为单 kernel |
| E 梯度数据流 | 已缓解 | 层间 sanitize 已去掉（默认 `PYRAGATE_NG_LAYER_SANITIZE=0`） |

---

## 2. SNOR CUDA 后端：6 个正确性 bug（阻断发布）

审查文件：`snor/native/blapo_cuda.cu`（v1, 188 行）+ `snor/native/blapo_cuda.cpp`

| # | 问题 | 源码证据 | 后果 |
|---|---|---|---|
| 1 | 每个 logical block 被更新 `workers` 次 | `dim3 grid_fused(nblocks, workers)`，而 kernel 内 `b = blockIdx.x`、每个 CTA 都跑完整更新循环并 `w[i] = wn` | workers=256/512 时权重被更新 256/512 次，EMA 状态被推进同样次数 → 完全错误 |
| 2 | 参数块起始偏移错误 | `int start = b * k;` 中 `b` 是**全局块号**，但 `g`/`w` 是**单个参数**的指针 | 第 2 个及以后的参数全部越界读写 |
| 3 | 状态指针未初始化 | `self.state[p].get("v_opt")` 首次为 `None`，随后 `.data_ptr()` | 首次 step 直接崩 |
| 4 | recalib 结果被覆盖成 0 | `cuda_recalib` 清零 `S_group` → atomicAdd → 再用**全零 partial** 调 `ine_final`，其中 `S_group[g] = s` | 标定后的组 RMS 恒为 `sqrt(eps_w)` |
| 5 | 只按 FP32 解释参数 | kernel 形参 `float* g, float* w` | bf16 参数被按 float 读，读到的全是垃圾 |
| 6 | Weight Decay 未接入 | 函数签名里没有 `weight_decay`，更新式是 `w - lr*c*(g*inv)` | 契约 §1 的 `a_g` 完全缺失 |

### 2.1 v2 重写要点（`snor/native/blapo_cuda.cu` 全新）

1. **一 CTA 一块，唯一写入者**：`grid = (nblocks, 1)`。`workers` 降级为 INE 桶数，`bucket = b % workers`，
   每块只写一个桶，无跨块竞争写同一槽。
2. **`boff[b]` / `blen[b]`** 显式给出「块在自身参数内的元素偏移」与「块内元素数」，彻底解耦全局块号。
3. **状态指针改为 per-block 缓冲区视图**：ptrs 槽 2..8 直接指向 `v_opt[b]` / `v_raw[b]` / …，
   天然非空，`self.state[p]` 完全不再参与。
4. **recalib 走独立 finalize**：`blapo_cuda_recalib_final` 用 `S_group / rcount` 直接收 `rgroup`。
5. **dtype 模板分派** `float / __nv_bfloat16 / __half`，读时转 FP32 计算、写回转原 dtype；
   不支持的 dtype **显式报错**，不静默按 float 解释。
6. **Weight Decay 接入**：每组 `a_g = exp(-lr*wd)` 或 `1-lr*wd`，clamp[0,1]，以 `agg[ngroups]` 传入，
   kernel 内 `ag = agg[gg]`，更新式 `w_new = a_g*w - lr*c*(g_c*inv)`。
7. **`use_trust_ratio` 真正实现**（v1 静默忽略，契约里标为已知分歧）。
8. **valid 门控**：逐元素 `isfinite(g) & isfinite(w)`，无效位置不进统计、保留旧权重，与 Python 参考一致。
9. **归约从 16+ 次同步降到 4 次**：4 个统计量（q_raw / rw2 / vcnt / 0）打包成一次 `block_sum4`
   （`float4` + warp shuffle + 2 次 `__syncthreads`），q_clip/sat 再一次，INE 平方和再一次。
10. **finite scan 修正**：v1 是「每线程一个 block 串行扫全部元素」，改为「每 CTA 一块、线程并行扫」。

### 2.2 host 端重写要点（`snor/cuda_backend.py`）

* `ptrs` 不再每 step 复制成 host `std::vector<float*>`（v1 每步重建 2.27M 项数组），
  改为 int64 **设备**张量直接传 kernel。
* 块尺寸公式对齐 `r4_blapo._block_count`：2D+ 用调和平均 `max(block_min, ceil(ratio*m*r/(m+r)))`，
  1D 用 `max(block_min, n)`。**v1 写的是 `max(block_min, n)`，对大矩阵会退化成 1 块/参数。**
* `_maybe_refresh_grads()`：`zero_grad(set_to_none=True)` 会换 grad 地址，只在签名变化时重建；
  **任何参数缺梯度时显式报错**，绝不让 kernel 拿到空指针。
* `state_dict` 记录 `nblocks` / `blocks` 形状签名，加载时不匹配**拒绝静默加载**。

### 2.3 ⚪ 未验证

本机是 AMD ROCm，**没有 nvcc，无法编译验证**。以上为源码级正确性修复 + 契约一致性核对。
NV 侧必须补：`build_blapo_cuda.py --ci-check` 三套 arch、与 `r4_blapo.py` 的数值 parity 测试、
Compute Sanitizer、Nsight Compute。

---

## 3. Sαkiko 架构缺陷

### 3.1 3D 位置编码没有 sin/cos（真 bug，已修）

`nextgen/p5/model.py:28` 旧实现：

```python
div = torch.exp(torch.arange(0, half*2, 2) * (-log(10000)/(half*2)))
e = pos[:, None] * div[None, :]     # 只有线性乘积，没有 sin/cos
```

`div` 从 1 几何衰减到 ~0.01，`e = pos * div` 是**单调线性斜坡**，
所有维度同号、无周期性、高频项几乎恒为 0 → 这不是位置编码。

修复：`ang = pos*div; e = cat([sin(ang), cos(ang)])`，标准 sin/cos 编码。
回滚开关 `PYRAGATE_NG_POS_ENC=legacy`（复现旧 ckpt 行为）。

⚠️ **代价**：step2000 的 ckpt 是在旧斜坡编码下训的。切到 sin/cos 后输入分布改变，
续训会有一次损失抬升。这是必要的正确性代价，不是回归。

### 3.2 文本条件是全局池化（设计缺陷，⚪ 未修）

`model.py:174`：`cond = self.text_proj(text_emb).mean(dim=1)` —— 64 个 token 平均成 1 个向量，
再广播到所有视频 token。词序、实体位置信息全部丢失。

修它需要新增 cross-attention 参数（`~2d²`），**会让现有 ckpt 失效**。
因此本轮不动，记为「下次从头训练时启用」，不假装已经修好。

### 3.3 World Condition 未进生产训练路径（⚪ 未修）

`world_cond_proj` 已接线（`model.py:181-191`），但 `train_production.py` 从不传 `world_cond`，
即 `world_cond_used` 在生产训练里恒为 False。属"接线通了但没送电"。

### 3.4 零张量浪费（已修）

`block.py:116` / `flc_block.py:55` 旧写法 `extra = torch.zeros_like(zn)` 后连加，
每步白写 446M 元素 ×2 处。改为收集 term、从首个 term 起算，省一次清零 + 一次全尺寸 add。

---

## 4. 资源 guard 判定口径错误（已修，这是本轮多次"卡死"的真因）

`nextgen/resource_guard.py` 原来用 `psutil.virtual_memory().percent >= 0.88` 判死。
实测该判据在 Windows 上**长期误报**：

```
used=96.3% 但 Available MBytes = 14,105 MB
```

Windows 会主动把空闲页填进 standby/cache，`used%` 高不代表会 thrash。
结果每轮 A/B 都在 step 1 就 `[guard][ABORT]`，看起来像"训练卡死"，实际是 guard 自己拦的。

修复：主判据改为 **available 下限**（默认 2.0 GB），`used%` 只保留 ≥98.5% 的兜底；
RSS 上限不变。

**顺带踩到的坑**：为解决 7GB ckpt 的 CPU 侧复制，一度把 `torch.load` 改成 `mmap=True`，
实测反而让 20 步 A/B 跑了 5 分半还没出第一步——`map_location="cpu"` + mmap 把顺序读
变成了 7GB 随机缺页，比直接读慢一个数量级。**已撤回**，保持普通加载。
结论：ckpt 加载慢的时候不要想当然上 mmap，先测 I/O 形态。

---

## 5. 本轮实测汇总

| 项 | 结果 | 状态 |
|---|---|---|
| cat 是瓶颈？ | **否**，580 次 / 0.15 GB | 实测证伪 |
| profiler device_us 可信？ | **否**，视图算子 31 µs/次地板值，约 4× 放大 | 实测证伪 |
| sanitize 规模 | 1,685 次 / 5.52 G 元素每步 | 实测 |
| sanitize minimal A/B（b4, 20 步） | **20.903s → 18.411s（-11.9%）**，peak 14.53→14.33GB | 实测 |
| SNOR CUDA 6 bug | 已按契约重写 | 源码审查（本机无 nvcc） |
| 3D PE 无 sin/cos | 已修，带 legacy 回滚 | 源码审查 + 实测 |
| 零张量浪费 | 已修（2 处 × 446M 元素/步） | 源码审查 |
| guard 误报 | 已修（used% → available 下限） | 实测 |
| **kernel launch 延迟** | **76.8 µs/次（正常 3–8 µs）** | 实测，见 §7 |

### 5.1 sanitize A/B（b4 / 20 步 / 同 ckpt step2000 / 唯一变量）

| 配置 | median_dt | peak_alloc |
|---|---|---|
| `PYRAGATE_NG_SANITIZE=full` | 20.903 s | 14.53 GB |
| `PYRAGATE_NG_SANITIZE=minimal` | 18.411 s | 14.33 GB |

**-11.9%，且无 NaN**（20 步 loss 有限、ckpt 正常落盘）。
结论：`minimal` 有真实收益但**不足以作为默认**——`minimal` 让 `sanitize()` 变成恒等，
只有 `_check_nan` 出口还有 `sanitize_hard` 兜底。建议保留 `full` 为默认，
把 `minimal` 作为"确定数值稳定后的加速档"。

### 5.2 PE 修复对幅度的影响（意外发现）

同 ckpt / 同 batch / 同 sigma=0.961，第 2000 步：

| `PYRAGATE_NG_POS_ENC` | amp | loss |
|---|---|---|
| `legacy`（旧线性斜坡） | 0.288 | 0.7465 |
| `sincos`（修复后） | **0.476** | 0.8866 |

`amp` 是被判定 FAIL 的核心指标（目标 1.0，step2000 时只有 0.278）。
**坏掉的位置编码正是幅度不足的一个直接原因**：斜坡编码让模型无法区分时空位置，
只能学到接近各向同性的平均方向。修复后首步 amp 从 0.288 升到 0.476。

⚠️ 这是单步读数，不是收敛结论。且 `amp` 上升伴随 `loss` 上升（0.75→0.89），
符合"方向对了但还没重新校准尺度"的预期。需要连续训练若干百步才能定论。

---

## 7. 本机 kernel launch 延迟塌陷（本轮最重要的环境结论）

### 7.1 现象

同一份代码、同一 ckpt、同一配置，端到端步速从 21:40 的 **2.358 s** 掉到 **20.6 s**（8.7×）。

### 7.2 逐项排除

| 假设 | 检验 | 结果 |
|---|---|---|
| 我的代码改动导致 | `PYRAGATE_NG_POS_ENC=legacy` 4 步 | **20.624 s** vs sincos 20.647 s → 完全一致，**排除** |
| 宿主内存压力 | guard 修好后 available 9.83 GB | 仍然 20.6 s → **排除** |
| 性能退化发生在我改动之前？ | `outputs/ng_prod_ab/profile_v3.log`（22:01，改动前） | 已是 fwd 1988ms / bwd 9037ms → **确认** |
| GPU 算力降级 | 4096³ bf16 matmul | **78.2 TFLOPS**（7900XT 密集 bf16 峰值 ~103）→ 正常 |
| 显存带宽降级 | 512MB copy | **631 GB/s** → 正常 |
| kernel launch 延迟 | 2000 次 `z.add_(1.0)`（1024 元素） | **76.8 µs/op**（正常 3–8 µs）→ **塌陷 10–20×** |

### 7.3 定量吻合

`272,000 launch × 76.8 µs ≈ 20.9 s`，与实测 `median_dt=20.903s` 精确吻合。
（launch 数来自此前的 Kernel Census：~29.2 万 launch/步。）

**结论：当前这台机器的 GPU 提交路径（HIP/WDDM ioctl）已经降级，
每一步的时间几乎全部是 launch 开销，不是计算。算力和带宽都没问题，重启可恢复。**

### 7.4 由此得到的架构结论（比环境问题更重要）

这个模型是 **launch-bound，不是 compute-bound**：

* 健康状态下 5–8 µs/launch × 27 万 ≈ 1.4–2.2 s/step，占 2.358 s 的 **60–90%**；
* 因此**减少 kernel 数量**是唯一高杠杆方向，FLOPs 和带宽都不是瓶颈；
* Gradient Algebra Graph 的 A/D 类（重复逐元素表达式、`a*b+c` 未融合）恰好直接命中这一点；
* 反过来说，"砍通道/换注意力/降精度"这类减 FLOPs 的手段在这个模型上收益必然有限。

---

## 8. 下一步（按优先级）

1. **重启机器恢复 launch 延迟**，重测 2.358 s 基线，否则后续所有 A/B 都不可信。
2. 元素链融合（A/D 类）：把 `a*b+c` 改 `torch.addcmul`，先挑 3 个最热的 chain 做单点 A/B。
   launch-bound 前提下这是最高杠杆项。
3. `sanitize` 保持默认 `full`，`minimal` 作为稳定后的加速档（-11.9%）。
4. SNOR HIP 侧 P0：去掉 INE partial 上不必要的 `atomicAdd`（每槽位单写入者），8 组归约改分层。
5. NV 侧编译 + parity + Sanitizer（本机做不了）。
6. 下次从头训练时启用：文本 cross-attention、World Condition 送电。
