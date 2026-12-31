# 交接文档：SNAO V1.0.5 Runtime Patch（P1/P2/P3）

> 日期：2026-12-30
> 基线：`K:\ai\2026-12-01-16-45-03\release_flash`（v1.1.0，包含 V1.0.5 全部优化与权重）
> 目标：免训练、默认逐位等价，消除 Sakiko 去噪循环里的重复 RoPE/文本/KV 计算

## 1. 已落地文件

| 文件 | 作用 |
|---|---|
| `code/snao_runtime_cache.py` | P1/P2/P3 核心实现 + `STATS` 命中计数 + 独立实验开关 |
| `code/assemble_flash.py` | 在 `_apply_fagcc` 之后调用 `SNAO.install_all()` 与 `install_text_cache_instances(mp)`，新增 `import importlib` |
| `code/verify_snao_bitwise.py` | 端到端逐位验收驱动（同 prompt/seed/steps，base vs cache） |

## 2. 三项改动与数学等价性

### P1 — Wan 3D RoPE 频率缓存
- 注入点：`comfy.ldm.wan.model.WanModel.rope_encode`（`ComfyUI/comfy/ldm/wan/model.py:654`）
- 缓存对象：**最终 `freqs` 张量**（不缓存 Q/K，它们每步不同）
- key 覆盖：`t,h,w,patch_size,t_start,steps_t/h/w,rope_options(scale_t/y/x, shift_t/y/x),source_id,device,dtype,rope_embedder.theta,axes_dim,dim,num_heads` + `fp32_coord` 开关
- 有界缓存 8 项，避免多分辨率长跑无限增长
- 默认开：`PYRAGATE_SNAO_ROPE_CACHE=0` 关闭

### P2 — 文本 embedding 身份/数值缓存
- 注入点：`WanModel.text_embedding`（`nn.Sequential` 实例级 hook，装配后按 `named_modules()` 挂）
- 2 槽 LRU，命中判据 `_same(a, b)`：**对象身份相同**或**shape/dtype/device 一致且 `torch.equal(a, b)` 数值逐位相同**；命中后返回**同一个 Tensor 对象**
- 目的：让 `CrossX1Cond` 的 `context is cache[0]` 跨去噪步命中。首次实测仅用 `obj is context` 身份比较时采样期命中为 0，原因是 ComfyUI 每步 `cond_cat` 会生成新 context Tensor 对象（数值仍逐位相同）；改为 `_same()` 后 `text_cache_hit=22 / miss=2`
- 默认开：`PYRAGATE_SNAO_TEXT_CACHE=0` 关闭

### P3 — CrossX1 双分支 KV LRU
- 注入点：`cross_x1_cond.CrossX1Cond.forward`
- 命中时把 `(context,k,v)` 填回官方 `_kv_cache`，**完全复用官方 forward**，零逻辑分叉
- 默认 **1 槽（原行为）**；`PYRAGATE_CROSS_KV_SLOTS=2` 启用双槽，解决顺序 CFG 下 cond/uncond 交替抖动
- 显存代价：batch=1 / text=512 / 24 heads / head_dim=128 / BF16 / 30 层，双槽比单槽多约 180 MiB
- 建议：先跑单槽统计 `kv_hit/kv_miss`，确认交替 miss 后再开 2 槽

### 独立实验开关（默认关闭，非严格等价）
- `PYRAGATE_SNAO_ROPE_COORD_FP32=1`：让 `rope_encode` 以 FP32 生成坐标（可能改善长视频位置精度，但会改变位置编码数值，不得与严格等价验收混用）

## 3. 验证状态（如实）

**已验证（2026-12-30 端到端补跑）**：
- `python -m py_compile` 通过；未改动任何模型权重、公式或采样器
- ROCm venv（torch 2.15.0+rocm10.2.0 / HIP 7.17，RX 7900 XT / `HIP_VISIBLE_DEVICES=1`）安装钩子实测：P1 `rope_cache`、P2 `text_cache`、P3 `cross_kv_lru=2` 全部安装成功
- 端到端逐位验收：`torch.equal(L_base, L_cache) == True`，`maxdiff = 0.0`（12 步 euler/simple、CFG 6、seed 1234、720P 口径 `noise shape=(1,48,9,30,44)`）
- 命中统计（`cache_meta.json`）：`rope_cache_hit=23 / miss=1`，`text_cache_hit=22 / miss=2`，`cross_kv_hit=660 / miss=60`
- 耗时/峰值（12 步）：
  | 配置 | `sample_s` | `peak_GiB` | `load_s` |
  |---|---:|---:|---:|
  | base（SNAO 全关） | 12.26 | 14.216 | 21.1 |
  | cache（P1+P2+P3 双槽） | 12.82 | 14.216 | 22.4 |
- **性能消融（2026-12-30 补测，`--snao rope,text,slots` 显式控制）**：
  | 配置 | `sample_s` | `peak_GiB` | `torch.equal(base, ·)` | 命中统计 |
  |---|---:|---:|---|---|
  | base `0,0,1` | 12.16 | 14.216 | — | 全 0 |
  | P1 `1,0,1` | 12.18 | 14.216 | True / 0.0 | rope 23/1 |
  | P1+P2 `1,1,1` | 12.21 | 14.216 | True / 0.0 | rope 23/1, text 22/2 |
  | FULL 双槽 `1,1,2` | **12.13** | 14.216 | True / 0.0 | rope 23/1, text 22/2, kv 660/60 |
  - 结论：此前 12.82s 是单次波动，**不是 P2 `torch.equal` 或 P3 双槽的必然开销**；四项均在 12.13–12.21s 与基线持平（双槽略快 0.03s），峰值显存一致，全部逐位等价。收益本就不大是因为原生 `cross-attn: K/V 跨 step 缓存启用` 已覆盖大部分重复计算，SNAO 价值主要在 RoPE/text 对象身份统一与双槽 CFG 防抖动。

**端到端验收命令**（两个分支独立进程；默认 12 步）：

```bash
V="K:\ComfyUI-rocm\venv"
$env:HIP_VISIBLE_DEVICES="1"
$env:PATH="$V\Lib\site-packages\torch\lib;C:\Program Files\AMD\ROCm\7.2\bin;$V\Scripts;"+$env:PATH
$env:PYRA_WEIGHTS_DIR="K:\ai\2026-12-01-16-45-03\release_flash\weights"
$env:PYRA_VAE_CKPT="K:\ai\cache\wan2.2_vae_official.safetensors"
$env:PYRA_TEXT_ENC="K:\ComfyUI-rocm\ComfyUI\models\text_encoders\umt5_xxl_fp8_e4m3fn_scaled.safetensors"

# 基线（SNAO 全关）
$env:PYRAGATE_SNAO_ROPE_CACHE="0"; $env:PYRAGATE_SNAO_TEXT_CACHE="0"; $env:PYRAGATE_CROSS_KV_SLOTS="1"
& "$V\Scripts\python.exe" code\verify_snao_bitwise.py --tag base --steps 12 --out code\snao_verify

# 缓存版（P1+P2+P3 双槽）
$env:PYRAGATE_SNAO_ROPE_CACHE="1"; $env:PYRAGATE_SNAO_TEXT_CACHE="1"; $env:PYRAGATE_CROSS_KV_SLOTS="2"
& "$V\Scripts\python.exe" code\verify_snao_bitwise.py --tag cache --steps 12 --out code\snao_verify

# 比较
& "$V\Scripts\python.exe" -c "import torch; a=torch.load(r'code\snao_verify\base_latent.pt'); b=torch.load(r'code\snao_verify\cache_latent.pt'); print('BITWISE', torch.equal(a,b), 'maxdiff', (a.float()-b.float()).abs().max().item())"

# 消融：显式指定 rope,text,slots（覆盖按 tag 推导的开关）
& "$V\Scripts\python.exe" code\verify_snao_bitwise.py --tag P1 --snao 1,0,1 --steps 12 --out code\snao_ablation
& "$V\Scripts\python.exe" code\verify_snao_bitwise.py --tag P1P2 --snao 1,1,1 --steps 12 --out code\snao_ablation
```

**重要环境提醒**：本机默认 `WORKBUDDY_GPU_DEVICE_NAME=AMD Radeon(TM) Graphics`（gfx1036）。V1.0.5 的 SageAttention native gfx11 kernel 需要 RX 7900 XT，跑 Sakiko 或 HIP kernel 请设 `HIP_VISIBLE_DEVICES=1`；否则会报 `hipErrorInvalidKernelFile` / `unspecified launch failure`，易误导为 kernel 文件损坏。

## 4. 不重复造轮子的清单（V1.0.5 已具备）

- `rope_fast.py`：`comfy_kitchen.apply_rope1` 已接入 `asp_x2` / `sakiko_m85_attention`
- `sage_attn_fusion.py`：27 层 ASP-X² `_attn_core` 已接 SageAttention ROCm（INT8 QK + FP16 PV，strided view+transpose）
- `sageattention/rocm/` 自带完整 gfx11 HIP kernel 与 hiprtc 编译
- `seq_cfg.py` 顺序 CFG、`sxpl_native_fusion.py`、`sxpl_spatial_fusion.py`、`fwht_fusion.py`、`sxpl_tile_stream.py`、死权重剥离均已启用
- **未覆盖**：L22–24 三层原生 Wan Self-Attention 不在 Sage patch 范围内（P4 后端对比待做）
