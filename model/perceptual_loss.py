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
from torch.nn import functional as F  # noqa: E402


class PerceptualLPIPS(nn.Module):
    """冻结 AlexNet LPIPS 包装；[0,1] RGB 输入，normalize=True。

    G9 严格等价优化（构造/forward 签名、state_dict key 不变）：
    - 多尺度统计共享：pred/target 拼成单个 batch 过一次 AlexNet，再按 batch
      切分做 5 尺度归一化/线性归约；等价于 torchmetrics 分别过两次。
    - 特征归约缓存：缓存 ``all_scores`` 列表句柄与 5D->4D 重塑计划；
      target 不要求梯度时按 (data_ptr,_version,shape,dtype,device) 复用其多尺度特征。
    回滚：``G9_LPIPS_SHARED=0`` 走 torchmetrics 原生路径；
          ``G9_LPIPS_TARGET_CACHE=0`` 关闭 target 特征缓存。
    """

    def __init__(self, device: str = "cuda", net_type: str = "alex"):
        super().__init__()
        from torchmetrics.image.lpip import LearnedPerceptualImagePatchSimilarity

        self.metric = LearnedPerceptualImagePatchSimilarity(
            net_type=net_type, normalize=True)
        self.metric = self.metric.to(device).eval()
        for p in self.metric.parameters():
            p.requires_grad = False
        self.device = device
        # G9：缓存 torchmetrics 状态列表句柄（特征归约入口）。
        self._scores = getattr(self.metric, "all_scores", None)
        self._reshape_cache: dict = {}
        self._tgt_key = None
        self._tgt_feats = None
        self._tgt_ref = None   # 强引用防止 data_ptr 被分配器复用造成误命中
        self._shared = (
            net_type == "alex"
            and str(os.environ.get("G9_LPIPS_SHARED", "1")).strip().lower()
            not in ("0", "false", "no", "off"))
        self._tgt_cache = (
            str(os.environ.get("G9_LPIPS_TARGET_CACHE", "1")).strip().lower()
            not in ("0", "false", "no", "off"))

    @torch.no_grad()
    def _reset_state(self) -> None:
        # D-09：清空 torchmetrics all_scores 状态累积，防止历史张量驻留。
        scores = getattr(self.metric, "all_scores", None)
        if scores is not None:
            scores.clear()
            self._scores = scores

    @staticmethod
    def _feature_key(t: torch.Tensor):
        return (t.data_ptr(), t._version, tuple(t.shape), str(t.dtype), str(t.device))

    def _shared_forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        # 与 torchmetrics _LPIPS.forward(normalize=True) 逐式等价，仅把两次
        # AlexNet 前向合并为一次（共享多尺度特征提取）。
        if (pred.dim() != 4 or pred.shape[1] != 3
                or float(pred.detach().min()) < 0.0
                or float(pred.detach().max()) > 1.0
                or float(target.detach().min()) < 0.0
                or float(target.detach().max()) > 1.0):
            raise ValueError(
                "Expected both input arguments to be normalized tensors with "
                "shape [N, 3, H, W] and values in [0, 1].")
        net = self.metric.net
        in0 = 2 * pred - 1
        in1 = 2 * target - 1
        x0 = net.scaling_layer(in0)
        n = pred.shape[0]
        use_cache = self._tgt_cache and not target.requires_grad
        tkey = self._feature_key(target) if use_cache else None
        if (tkey is not None and tkey == self._tgt_key
                and self._tgt_ref is target):
            outs0 = net.net.forward(x0)
            outs1 = self._tgt_feats
        else:
            x1 = net.scaling_layer(in1)
            if tkey is not None:
                # target 不要求梯度：单独在 no_grad 下抽取并缓存，避免其与
                # 本轮 pred 的计算图相连（跨轮复用会触发二次反向错误）。
                with torch.no_grad():
                    outs1 = net.net.forward(x1)
                outs0 = net.net.forward(x0)
                self._tgt_key, self._tgt_feats, self._tgt_ref = tkey, outs1, target
            else:
                outs = net.net.forward(torch.cat([x0, x1], 0))
                outs0 = [o[:n] for o in outs]
                outs1 = [o[n:] for o in outs]

        res = []
        eps = 1e-8
        for kk in range(net.L):
            f0 = outs0[kk] / torch.sqrt(eps + outs0[kk].pow(2).sum(dim=1, keepdim=True))
            f1 = outs1[kk] / torch.sqrt(eps + outs1[kk].pow(2).sum(dim=1, keepdim=True))
            d = (f0 - f1).pow(2)
            res.append(net.lins[kk](d).mean([2, 3], keepdim=True))
        val = sum(res)
        return val.squeeze().mean()

    def forward(self, pred_rgb: torch.Tensor, target_rgb: torch.Tensor) -> torch.Tensor:
        """[B,3,T,H,W]/[B,3,H,W] [0,1] -> 标量 LPIPS（保留 pred 侧梯度）。"""
        if pred_rgb.dim() == 5:
            key = (tuple(pred_rgb.shape), str(pred_rgb.device), str(pred_rgb.dtype))
            plan = self._reshape_cache.get(key)
            if plan is None:
                b, c, t, h, w = pred_rgb.shape
                plan = (b * t, c, h, w)
                self._reshape_cache[key] = plan
            bt, c, h, w = plan
            pred_rgb = pred_rgb.permute(0, 2, 1, 3, 4).reshape(bt, c, h, w)
            target_rgb = target_rgb.permute(0, 2, 1, 3, 4).reshape(bt, c, h, w)
        self._reset_state()
        value = (self._shared_forward(pred_rgb, target_rgb)
                 if self._shared else self.metric(pred_rgb, target_rgb))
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


# ---------------------------------------------------------------------------
# R2-G7 / OP_087：opt-in 结构辅助距离（不增加任何感知网络）
# ---------------------------------------------------------------------------
# 【逐帧 decode 的显存口径，勿改】per_frame=True 逐帧切片 decode 峰值
# 2.623GB(768)/2.828GB(832)；整段 decode 峰值 12.774GB(768)/14.610GB(832)，
# 叠加训练基线 ≈16.9GB 会硬 OOM。逐帧只为压峰值，不是为了精度；以下函数只
# 消费已经 decode 好的 [0,1] RGB，不引入第二套感知网络、不进默认 loss。
# 回滚：不调用即可；``perceptual_aux_terms`` 三个开关默认全 False，返回常量 0。


def _as_4d(rgb: torch.Tensor) -> torch.Tensor:
    """[B,3,T,H,W]/[B,3,H,W] [0,1] -> [B*T,3,H,W]（仅视图规整，不改数值）。"""
    if rgb.dim() == 5:
        b, c, t, h, w = rgb.shape
        return rgb.permute(0, 2, 1, 3, 4).reshape(b * t, c, h, w)
    if rgb.dim() == 4:
        return rgb
    raise ValueError(f"RGB 必须是 [B,3,T,H,W] 或 [B,3,H,W]，得到 {tuple(rgb.shape)}")


def _luma(x4: torch.Tensor) -> torch.Tensor:
    return (0.299 * x4[:, 0:1] + 0.587 * x4[:, 1:2] + 0.114 * x4[:, 2:3])


def _grad2(y: torch.Tensor):
    """一阶前向差分 + replicate 补齐，输入/输出均为 [B,1,H,W]。"""
    # 4D 张量的 pad 需 6 元组：(W左,W右,H上,H下,C前,C后)。
    gy = F.pad(y[:, :, 1:, :] - y[:, :, :-1, :], (0, 0, 1, 0, 0, 0),
               mode="replicate")
    gx = F.pad(y[:, :, :, 1:] - y[:, :, :, :-1], (1, 0, 0, 0, 0, 0),
               mode="replicate")
    return gy, gx


def structural_gradient_distance(pred_rgb: torch.Tensor,
                                 target_rgb: torch.Tensor,
                                 eps: float = 1e-6) -> torch.Tensor:
    """结构梯度距离：梯度幅值差 + 1-梯度方向余弦（纯图像算子，无网络）。"""
    p = _as_4d(pred_rgb).float()
    t = _as_4d(target_rgb).float().detach()
    py, px = _grad2(_luma(p))
    ty, tx = _grad2(_luma(t))
    mp = torch.sqrt(px.pow(2) + py.pow(2) + eps)
    mt = torch.sqrt(tx.pow(2) + ty.pow(2) + eps)
    mag = (mp - mt).abs().mean()
    # 分子同样加 eps：两输入逐值相同时 cos 严格为 1，恒等距离严格为 0。
    cos = ((px * tx + py * ty + eps) / (mp * mt)).mean()
    return mag + (1.0 - cos)


def multiscale_lowfreq_structure_distance(pred_rgb: torch.Tensor,
                                          target_rgb: torch.Tensor,
                                          levels: int = 3) -> torch.Tensor:
    """多尺度低频结构距离：多级 avg-pool 后亮度 L1 均值（无网络、无频域变换）。"""
    p, t = _as_4d(pred_rgb).float(), _as_4d(target_rgb).float().detach()
    lp, lt = _luma(p), _luma(t)
    lim = min(lp.shape[-2:])
    total = None
    for k in range(int(levels)):
        s = min(2 ** k, lim)
        a = F.avg_pool2d(lp, s, s)
        b = F.avg_pool2d(lt, s, s)
        d = (a - b).abs().mean()
        total = d if total is None else total + d
    return total / max(1, int(levels))


def feature_relation_matrix_distance(pred_rgb: torch.Tensor,
                                     target_rgb: torch.Tensor,
                                     patch: int = 4,
                                     eps: float = 1e-6) -> torch.Tensor:
    """特征关系矩阵距离：patch 的 RGB+梯度幅值特征做归一化后比较两两关系矩阵。"""
    p, t = _as_4d(pred_rgb).float(), _as_4d(target_rgb).float().detach()
    k = max(1, int(patch))

    def feat(x):
        gx = _grad2(_luma(x))
        amp = torch.sqrt(gx[0].pow(2) + gx[1].pow(2) + eps)
        f = torch.cat((F.avg_pool2d(x, k, k), F.avg_pool2d(amp, k, k)), dim=1)
        return F.normalize(f.flatten(2), dim=1, eps=eps)

    fp, ft = feat(p), feat(t)
    rp = fp @ fp.transpose(1, 2)
    rt = ft @ ft.transpose(1, 2)
    return (rp - rt).abs().mean()


def perceptual_aux_terms(pred_rgb: torch.Tensor, target_rgb: torch.Tensor,
                         use_gradient: bool = False,
                         use_lowfreq: bool = False,
                         use_relation: bool = False,
                         gradient_weight: float = 1.0,
                         lowfreq_weight: float = 1.0,
                         relation_weight: float = 1.0) -> torch.Tensor:
    """OP_087 opt-in 汇总。三个开关默认全关 -> 常量 0，默认训练路径完全不变。"""
    if not (use_gradient or use_lowfreq or use_relation):
        return torch.zeros((), device=pred_rgb.device, dtype=pred_rgb.dtype)
    out = None

    def add(v, w):
        nonlocal out
        term = float(w) * v
        out = term if out is None else out + term

    if use_gradient:
        add(structural_gradient_distance(pred_rgb, target_rgb), gradient_weight)
    if use_lowfreq:
        add(multiscale_lowfreq_structure_distance(pred_rgb, target_rgb), lowfreq_weight)
    if use_relation:
        add(feature_relation_matrix_distance(pred_rgb, target_rgb), relation_weight)
    return out
