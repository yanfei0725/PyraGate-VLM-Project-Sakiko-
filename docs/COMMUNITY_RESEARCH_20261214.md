# 社区 / 论文调研：结构平台期（2026-12-14）

背景：诊断显示 σ=1 主干 layout_corr≈0.005–0.037、patch 内方差 3.17×/patch 间 0.15×、速度场 cos≈0.51 但解码仍噪点。检索 2025–2026 论文与实现讨论，只保留对症且可落地的线索。

## 1. iREPA：空间结构而非全局语义才是关键（arXiv 2512.10794）

论文《What matters for Representation Alignment: Global Information or Spatial Structure?》（Adobe + NYU，谢赛宁团队）。

- 核心结论：REPA 的效果由 **patch token 间的空间对比度**决定，而不是 teacher 的 ImageNet linear probing。27 个 encoder 上，spatial metrics 与 FID 的 |r|≈0.85–0.89，linear probing 仅 0.26。
- 人为把 CLS/global 分量混入 patch token：linear probing 70.7%→78.5%，FID 却 19.2→25.4。全局语义增强会直接伤害生成。
- 两项最小改动（<4 行）：学生侧 MLP 投影换成 `Conv2d(3,pad=1)`；教师 token 做 `x = x - γ·mean_spatial(x); x /= (std_spatial(x)+1e-6)`，γ≈0.6–0.8。
- 效果：SiT-XL DINOv2 REPA FID 19.06→16.96；alignment 放在 layer 4/6 比 layer 8 更好（SiT-B 49.0/50.6 vs 54.8；iREPA 36.0/35.3 vs 38.9）。

**本地对照**：我们已有 `model/isara/irepa_proj.py`，conv 投影 + 教师 spatial z-score 都已实现，方向正确。但发现两处本地接线与论文结论冲突：

1. `nextgen/training/isara_native.py:142-146` 因显存把 1344 个 token `adaptive_avg_pool1d` 到 256，并强制 `grid=(1,16,16)`。这把 4 帧 ×14×24 的 3D 布局压成单帧 16×16，空间/时间结构在对齐前就被抹掉。
2. `nextgen/p5/model.py:347` 的 `isara_tap` 取的是最后一个 block 之后、`final_norm` 之前的 z；论文中最佳对齐深度是中浅层（layer 4/6），不是末层。

这两点恰好能解释「主干 layout_corr≈0.01 但输出头低噪时 layout_corr=0.907」：对齐监督没有有效送到需要它的中后段主干。

## 2. RiT / x-prediction：v-pred 失败是「带宽错配」，不是目标本身错

- RiT（arXiv 2605.21981）：在表征空间把输出头从 v 改成 clean representation x̂₀，训练仍用速度损失 `‖(x̂₀−z_t)/(1−t) − v‖²`，等价于 `1/(1−t)²·‖x̂₀−z₀‖²`，分母 clamp 0.05。冻结 decoder 不用改，只换 denoiser 输出头。ImageNet 80ep FID 3.17→2.63，400ep 1.86→1.70。
- 《What kills v-prediction? A Patch-wise PCA Perspective ...》（arXiv 2611.12852，NeurIPS 2026 Spotlight，清华 + 上海期智）：patch PCA 中 >500/768 方向方差 <1% 噪声方差；这些 minor 方向的速度近似 `(x_t−μ)/t`，必须把原始带噪坐标一路传到输出端，深层因而与语义建模争带宽。x-prediction 天然有 `x_t/t` 旁路；RiT 进一步在输出端用轻量 decoder 直接读 raw noisy subpatch + 可学习 shortcut。数据投影实验：k=128 时 v-pred FID 33.99 优于 x-pred 35.01；full 768 时 v-pred 崩到 149.07，x-pred 40.39。

**本地可迁移**：不改完整架构的最小版本是在输出速度里加一条 raw-state 旁路：`v = out_proj(z) + gate·(xt_patch − μ)/σ`，gate 零初始化、可回滚。这与我们诊断的「高噪 patch 内塞满噪声」直接对应：模型不必在 2304 维 token 里逐层搬运 192 维原始噪声。

## 3. CorrFlow：残差自校正（arXiv 2610.24750）

训练一个约 base 10% 参数的轻量 refiner，用同一次 forward 的 `x̂₀`、hidden states、condition、noise level 预测 realized velocity residual `r=(ε−x₀)−v_θ`，推理时每步 `v←v+κ·r`。是训练+推理联合机制，不是纯 inference trick；但增加参数与每步一次 refiner forward，当前阶段优先级低于前两项。

## 4. 已排除或不重复

- SRA（需要额外 teacher forward）、RAE（架构级 autoencoder 改动）、Dispersive（已实测无画质收益）、balanced_ln（已实测非解药）、MLE rollout（已实测过拟合）均不再重复。
- iREPA 本身我们已经实现，不需要「再加一遍」；要改的是接线位置与 token 对齐方式。

## 建议优先级（尚未实施，当前 Layout/PatchVar A/B 跑完后决定）

1. **iREPA 中后段 tap + 保 3D 网格的 token 子采样**：把 `isara_tap` 暴露一个 block 8/18 版本；把 1344→≤336 的下采样改成按 `(T,H,W)` 网格均匀取点（如 T=4,H=7,W=12=336），不再压成 (1,16,16)。测量 `layout_corr` 是否从 ~0.01 升到 >0.1。
2. **输出 raw-state 旁路**：`v = out_proj(z) + gate·W_raw(xt_patch)/σ`，零初始化 gate，单独 A/B。
3. x-prediction 输出头：收益证据强但属架构改动，作为第 2 项无效后的备选。

来源：arXiv 2512.10794 / 2605.21981 / 2611.12852 / 2610.24750；社区讨论与实现索引（知乎 iREPA 解读、PixelHDM 的 DINOv3 iREPA loss、51CTO 对 NeurIPS 2026 Spotlight 的中文详解）。

## 5. 补充检索（2026-12-14 23:45）：拿到可运行的 iREPA 源码，发现第三处本地偏差

社区项目 `yetrtyog-creator/PixelHDM`（pixel-space flow matching + v-pred）在 `src/training/losses/repa/core.py` 给出了 iREPA 的完整实现。关键代码逐字如下（与论文「3 行」一致）：

```python
self.projector = nn.Conv2d(hidden_dim, dino_dim, kernel_size=3, padding=1)

def _spatial_normalize(self, x):        # 只作用于 teacher
    x = x - x.mean(dim=1, keepdim=True)
    x = x / (x.std(dim=1, keepdim=True) + 1e-6)
    return x

y = self._spatial_normalize(y)          # teacher
h_2d = h_t.permute(0,2,1).reshape(B, D, H, W)
h_proj = self.projector(h_2d).flatten(2).permute(0,2,1)   # 学生走 Conv2d
h_norm = F.normalize(h_proj, dim=-1)                     # 学生只做 L2
y_norm = F.normalize(y, dim=-1)
loss = lambda_repa * (1 - (h_norm * y_norm).sum(-1)).mean()
```

其余可核对的配置：`repa_align_layer=8`、`repa_hidden_size=768`、`repa_lambda=0.5`、`repa_early_stop=250000`（250K 步后关闭，避免与去噪目标冲突）。README 更新日志另有一条重要实测：**pooled text embedding 过强会造成 over-smoothing，产生「假的 REPA loss 下降」，最终难以收敛**；他们最终移除了 pooling 层与 pooled text embedding。该项目自述是未充分测试的实验性工程，不能当作定量证据，只能作为实现口径参考。

### 与本地代码的三处差异（按优先级）
1. **学生侧归一化对象错**（新发现）：官方只给 teacher 做 spatial z-score，学生只做 `F.normalize(dim=-1)`。本地 `nextgen/training/isara_native.py:153-154` 对 `stu_raw` 和 `tea_raw` **都**做了 `spatial_zscore`，再送 TRD。这会把学生 token 的空间均值也减掉，与论文保留学生空间对比度的做法不一致。
2. **token 网格被压平**：`isara_native.py:142-146` 把 1344 token 池化到 256 并强制 `grid=(1,16,16)`（已在第 1 节记录）。
3. **对齐深度与早停**：本地 tap 在末层且无 early stop；论文最佳层 4/6，PixelHDM 用 layer 8 且 250K 步早停。层号随主干深度变化，不能照抄 8，但「中段 + 后期退出」是两处来源的共同点。

第 1 处最容易改（删除学生侧 z-score，改成 L2 normalize），且与 `layout_corr≈0.01` 直接相关，建议与网格修复一起做隔离 A/B；第 2、3 处保持原优先级。三者都尚未实施。

## 6. 第二轮检索（2026-12-15 00:15）：对齐层会随训练阶段变化，早停有独立证据

- arXiv 2611.24380《Where Should a Diffusion Transformer Meet Its Teacher?》：对齐层不是固定越好。SiT-S/2 从 100K ckpt 继续 25K 时深层 Layer 12 最好（80.926 vs Layer 2 85.123），到 200K ckpt 时反转，Layer 2 最好（71.256 vs Layer 12 75.019）。固定层 400K 最终 Layer 4（51.795）优于 Layer 8（58.137）。AdaREPA 用 FM 梯度与对齐梯度的兼容度在线选层（CS-Cosine，EMA β=0.99，λ=0.5 不衰减），400K FID-10K 46.940，优于共享 projector 51.119。
- 同一篇对比的 HASTE 明确早停：S/2、B/2 在 100K 停，L/2、XL/2 在 250K 停（总训练 400K）；动机是对齐梯度与去噪梯度兼容性随训练下降。CFG=1 下 HASTE 四个规模都优于 REPA，CFG=1.5 下小模型优、大模型略差，因此**早停收益不能与 HASTE 的 attention alignment 完全分离**。
- VideoREPA（NeurIPS 2025，aHapBean/VideoREPA）在视频上用 token-relation distillation 而非直接特征对齐，与本地 TRD 思路一致；说明保 token 空间/时间关系是对的方向，但我们此前把 3D token 池成单帧 16×16，正好破坏了这个前提。

**据此决定的落地口径**：本轮先修「中段 tap + 3D 网格 + 学生 L2 + 12000 步早停」这一组最小可回滚改动（保守早停点，相当 15K 训练的 80%）；AdaREPA 动态选层作为下一阶段候选，不在本轮引入，因为它需要每层独立 projector 与在线梯度兼容度统计，改动面明显更大。
