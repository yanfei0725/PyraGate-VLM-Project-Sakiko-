# LayoutLoss + PatchVarLoss 实现与 A/B（2026-12-14 晚）

依据 `docs/STRUCTURE_PLATEAU_DIAG_20261214.md` 的瓶颈排序实施两项最小改动。均为零参数辅助损失，不新增网络、不动主干 kernel、不改 SNOR C++/HIP 路径；默认开并可回滚。

## 实现

### 1. LayoutLoss（`nextgen/training/layout_loss.py`）
- 输入：主干 `info["isara_tap"]`（`final_norm` 前 token `[B,N,D]`）与真 `x0 [B,C,F,H,W]`。
- 做法：把 `x0` 按生产 patch 尺寸 `(1,2,2)` 展平成 `[B,N,C·pf·ph·pw]`；对模型 token 与真 patch token 各取确定性 `linspace` 子采样 192 个，算 L2 归一化后的两两相似度矩阵，取上三角做 Pearson 相关 `c_i`。
- 损失：`L = λ · mean_i[ramp(σ_i) · (1 − c_i)]`，`ramp=clamp((σ−0.40)/0.60,0,1)`。`λ=0.05`。
- 目的：直接对症 σ=1 主干 `layout_corr≈0.005–0.037`，推动它向 >0.1 移动。
- 回滚：`PYRAGATE_NG_LAYOUT=0`。

### 2. PatchVarLoss（`nextgen/training/patch_var.py`）
- 从线性路径代数恢复 `x0hat = xt − σ·v`，按 patch 拆成 `[B,C,F,pf,nh,ph,nw,pw]`。
- 计算 patch 内方差比 `r_in=(σ_in_pred+ε)/(σ_in_true+ε)` 与 patch 间方差比 `r_bt`，对 `log r` 做 Huber(δ=0.5)。
- `L = λ · ramp(σ) · (Huber(log r_in)+Huber(log r_bt))`，`λ=0.05`，`ramp` 起点 σ=0.30。
- 目的：把高噪档 3.17×/0.15× 的错配拉回 ~1。
- 回滚：`PYRAGATE_NG_PATCHVAR=0`。

### 3. 接线
- `nextgen/config.py` 新增 8 个字段 + 两个 env 回滚映射。
- `nextgen/train_production.py` 实例化并打印开关状态；在 MSS 之后、Dispersive 之前加入两项 loss；每 200 步打印 `layout_corr` 与两个方差比。
- 旧 ckpt 无新增参数，加载零 missing key。

### 4. 单元验证（`tools/verify_layout_patchvar_20261214.py`）
9/9 PASS：loss 有限、梯度回传主干/v、layout_corr 在 toy 优化中上升、方差比误差下降、低噪档 Layout 贡献为 0、两个 env 回滚生效。`import nextgen.train_production` 正常。

## A/B 设置

- 起点：step10600（结构诊断的健康 ckpt）；终点 10900，300 步。
- 两个臂使用内容完全相同的独立 ledger 副本（md5 `220293ef...`），同 seed 1234、同 `--total-steps 15000`、同 balanced_ln、同数据/文本/REPA 目录。
- 唯一变量：OFF=`PYRAGATE_NG_LAYOUT=0 PYRAGATE_NG_PATCHVAR=0`；ON=默认开。
- 脚本：`tools/run_layout_ab_20261214.sh`；日志：`outputs/ab_layout_20261214/logs/train_{off,on}.log`。
- 评测：`tools/diag_structure_layers_20261214.py --no-decode` + `tools/compare_layout_ab_20261214.py`，固定样本 collage 人工看图。

## 结果（2026-12-14 23:45 完成）

两臂均跑满 300 步（step10600→10900），同 seed/同账本内容/同 LR 与数据配置，唯一变量为两个 loss 开关。训练期间宿主 available≈11.4GB，符合「>3GB 才采信」纪律。

### 四层结构指标（3 固定样本均值，OFF → ON）
| σ | 指标 | OFF | ON | Δ |
|---|---|---|---|---|
| 0.85 | 通道均值 cos | 0.9658 | 0.9781 | +0.0124 |
| 0.85 | 4×低通 cos | 0.9236 | 0.9260 | +0.0023 |
| 0.85 | patch 均值 cos | 0.9523 | 0.9563 | +0.0040 |
| 0.85 | 完整 latent cos | 0.5139 | 0.5006 | **−0.0134** |
| 1.00 | 通道均值 cos | 0.0843 | 0.0525 | **−0.0318** |
| 1.00 | 4×低通 cos | 0.0346 | −0.0287 | **−0.0633** |
| 1.00 | patch 均值 cos | 0.0593 | −0.0037 | **−0.0630** |
| 1.00 | 完整 latent cos | 0.0085 | −0.0067 | **−0.0152** |

高噪档四项结构 cos **全部下降**，与「提升高噪空间布局」的预期相反。

### patch 方差与幅度
| σ | 指标 | OFF | ON | Δ |
|---|---|---|---|---|
| 0.85 | patch 内方差（预测） | 0.5964 | 0.5977 | +0.0013 |
| 0.85 | patch 间方差（预测） | 0.0305 | 0.0322 | +0.0017 |
| 0.85 | 幅度比 | 1.1313 | 1.1178 | −0.0135 |
| 1.00 | patch 内方差（预测） | 0.7865 | 0.7969 | +0.0104 |
| 1.00 | patch 间方差（预测） | 0.0099 | 0.0257 | +0.0158 |
| 1.00 | 幅度比 | 1.1246 | 1.1388 | +0.0142 |
| 1.00 | cos(v,v*) | 0.3500 | 0.3255 | **−0.0246** |
| 1.00 | ‖v‖/‖v*‖ | 0.4317 | 0.4526 | +0.0209 |

PatchVar 确实把 σ=1 的 patch 间方差从 0.0099 拉到 0.0257，但这是**把预测方差整体抬高**，并未转化为结构或幅度正确（幅度比反而从 1.12 升到 1.14，速度场 cos 下降）。

### 三位置 layout_corr（样本 b2_000029）
- σ=0.85：`block35` 0.0135→0.0095、`norm_in` 0.3374→0.3311、`proj_out` 0.7623→0.7594，全部微降。
- σ=1.00：`block35` 0.0057→0.0101、`norm_in` 0.0320→0.0536、`proj_out` 0.0207→0.0693，数值上升但仍在 ≈0.01–0.07 的极低区间，远未达到 >0.1 的预期判据，且没有传导到完整 latent cos。

### 训练曲线与看图
- loss（最后 10 步均值）：OFF −1.4048、ON −1.3620；中位步速 OFF 4.505s、ON 4.174s（差在噪声范围内，不据此宣称提速）。
- 固定样本解码拼图：`outputs/ab_layout_20261214/diag_{off,on}/collage_step10900.png` 人工查看。参考行是清晰球员画面；σ=0.85 单步、σ=1.00 单步、16 步 rollout 两臂均为彩噪，ON 臂无可辨认结构，与 OFF 无可见差异。

### 判定
**机制生效但无收益，默认回滚为关。** 两项 loss 都已保留代码与显式开启开关，但 `config.py` 中 `layout_on=False`、`patchvar_on=False`，可通过 `PYRAGATE_NG_LAYOUT=1` / `PYRAGATE_NG_PATCHVAR=1` 单独复核。不得宣称这两个损失改善画质或加速训练。

按 `docs/COMMUNITY_RESEARCH_20261214.md`，下一步优先级更高的是修 iREPA 的中段 tap 与 3D 网格保留（当前 1344 token 被池化到 256 且强制 grid=(1,16,16)，对齐前空间布局已被抹掉），以及输出端 raw-state 旁路。两者尚未实现，需单独隔离 A/B 验证。
