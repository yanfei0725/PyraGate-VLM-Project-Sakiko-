"""perceptual_loss.py — 【UN-WIRED · NOT IN TRAINING PATH】留档模块，禁止接线。

⚠️ 2026-11-28 拍板：**训练 loss 不加 LPIPS，不做感知 decode 反传**；本模块仅作为
"为什么不做进训练" 的证据与未来扩容后的参考，**未被 train_staged.py 或任何训练脚本
import**，也不要接入。验收/门禁走离线 tools/lpips_gate_eval.py。

⚠️ 现状结论（2026-11-28 实测，见 artifacts/lpips 报告）：
   训练基线峰值 ≈16.9GB / 20GB 卡；在线整段 VAE decode 峰值 12.774GB(768) /
   14.610GB(832)，叠加后 ≈29.7～31.6GB **硬 OOM**；逐帧切片 decode 2.623/2.828GB，
   叠加 LPIPS+教师仍 ≈21.36GB 越限。**默认不要在训练步在线开感知损失**；
   本模块保留给「离线预计算 RGB 后在线只跑冻结 AlexNet」或「低频/每 N 步存档评估」场景。

口径（修正既有 lpips_provider 的 D-04 错配）
------------------------------------------
- 输入 RGB 保持 [0,1]，构造 ``LearnedPerceptualImagePatchSimilarity(net_type="alex",
  normalize=True)``；内部自动映射到 [-1,1]。不要再用 [0,1]+normalize=False 组合。
- AlexNet / 线性层权重全部本地缓存，零联网；metric 参数 ``requires_grad_(False)``。
- 每次 forward 后清空 ``metric.all_scores``，避免 torchmetrics 状态列表驻留抬高峰值（D-09）。

Hook 接口签名
-------------
``PerceptualLPIPS.forward(pred_rgb: Tensor, target_rgb: Tensor) -> Tensor``
    pred/target: [B,3,T,H,W] 或 [B,3,H,W]，[0,1]；返回标量感知距离（已按帧/批平均）。

``decode_latent_to_rgb(vae, latent, per_frame: bool = True) -> Tensor``
    latent: [B,48,Tl,H,W]；返回 [B,3,T,H,W] [0,1]。per_frame=True 逐帧切片 decode，
    峰值受限（768 ≈2.62GB）；False 整段 decode 峰值 12.77GB，训练步禁止使用。

接入点（model/train_staged.py，本模块不改该文件；以下为 patch 说明）
------------------------------------------------------------------
- 文件：model/train_staged.py
- 函数：训练主循环 micro-step 内，loss 装配段（x0hat/x0 可用之后、``loss.backward`` 之前）。
  锚点：``x0hat`` 在 ≈3176/3180 行得到；现有 ``loss = loss + args.xxx_weight * _aux``
  模式见 ≈3332/3363/3450 行；``loss.backward()`` 在 ≈3887/3889 行。
- 插入三行（描述，代码由编排 owner 落）：
  1. 模块构造一次（模型 build 后）：``self.perceptual = PerceptualLPIPS(device)``；
  2. loss 装配段：``loss = loss + args.lpips_weight *
     self.perceptual(decode_latent_to_rgb(vae, x0hat), decode_latent_to_rgb(vae, x0))``；
  3. backward 前确认 ``x0hat`` 保留计算图（decode 不包 inference_mode）。
- 权重配比建议：基线 v-MSE loss 量级 ≈0.34（1596 run）；LPIPS alex 自然图量级 0.1～0.4，
  建议初始 ``--lpips-weight 0.05～0.10``，先在低 σ / 每 N 步开启，按 gnorm 与感知曲线回调。

注意
----
- 本模块不 import train_staged / train_backbone，避免循环依赖；vae 由调用方传入。
- 训练内 RGB 必须来自同一 VAE 解码；禁止拿离线视频帧与在线 latent 解码帧混算。
"""
from __future__ import annotations

import os

os.environ.setdefault("SAKIKO_SKIP_TEXT_CROSS_INIT", "1")

import torch  # noqa: E402
from torch import nn  # noqa: E402


class PerceptualLPIPS(nn.Module):
    """冻结 AlexNet LPIPS 包装；[0,1] RGB 输入，normalize=True。"""

    def __init__(self, device: str = "cuda", net_type: str = "alex"):
        super().__init__()
        from torchmetrics.image.lpip import LearnedPerceptualImagePatchSimilarity

        self.metric = LearnedPerceptualImagePatchSimilarity(
            net_type=net_type, normalize=True)
        self.metric = self.metric.to(device).eval()
        for p in self.metric.parameters():
            p.requires_grad = False
        self.device = device

    @torch.no_grad()
    def _reset_state(self) -> None:
        # D-09：清空 torchmetrics all_scores 状态累积，防止历史张量驻留。
        scores = getattr(self.metric, "all_scores", None)
        if scores is not None:
            scores.clear()

    def forward(self, pred_rgb: torch.Tensor, target_rgb: torch.Tensor) -> torch.Tensor:
        """[B,3,T,H,W]/[B,3,H,W] [0,1] -> 标量 LPIPS（保留 pred 侧梯度）。"""
        if pred_rgb.dim() == 5:
            b, c, t, h, w = pred_rgb.shape
            pred_rgb = pred_rgb.permute(0, 2, 1, 3, 4).reshape(b * t, c, h, w)
            target_rgb = target_rgb.permute(0, 2, 1, 3, 4).reshape(b * t, c, h, w)
        self._reset_state()
        value = self.metric(pred_rgb, target_rgb)
        self._reset_state()
        return value


def decode_latent_to_rgb(vae, latent: torch.Tensor,
                         per_frame: bool = True) -> torch.Tensor:
    """latent [B,48,Tl,H,W] -> RGB [B,3,T,H,W] [0,1]。

    per_frame=True：逐帧切片 decode，帧间释放，峰值受限（768 ≈2.62GB）；
    per_frame=False：整段 decode，峰值 12.77GB(768)/14.61GB(832)，训练步禁用。
    """
    from eval_rollout import to_frames

    latent = latent.to("cuda", dtype=vae.vae_dtype)
    if not per_frame:
        dec = vae.first_stage_model.decode(latent)
        pix = vae.process_output(dec.float())
        return pix.clamp(0.0, 1.0)

    frames = []
    for ti in range(latent.shape[2]):
        dec = vae.first_stage_model.decode(latent[:, :, ti:ti + 1])
        pix = vae.process_output(dec.float())
        frames.append(pix)
        del dec, pix
    out = torch.cat(frames, dim=2)
    return out.clamp(0.0, 1.0)


def perceptual_term(perceptual: PerceptualLPIPS, vae,
                    x0hat: torch.Tensor, x0: torch.Tensor,
                    weight: float, per_frame: bool = True) -> torch.Tensor:
    """供训练循环调用：返回 ``weight * LPIPS(decode(x0hat), decode(x0))``。"""
    pred_rgb = decode_latent_to_rgb(vae, x0hat, per_frame=per_frame)
    target_rgb = decode_latent_to_rgb(vae, x0.detach(), per_frame=per_frame)
    return weight * perceptual(pred_rgb, target_rgb)
