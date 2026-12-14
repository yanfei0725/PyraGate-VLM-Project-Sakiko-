"""P5 主干模型：NextGenDualStrand.

输入视频 latent [B,C,F,H,W]，输出速度预测 v_pred [B,C,F,H,W]。
不使用旧 ckpt / 旧模块接口 / 旧训练路径。
"""

from __future__ import annotations

import math
import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from ..config import NextGenConfig
from .block import DualStrandBlock
from .ops import RMSNorm, sanitize, sanitize_hard, sigma_b


def _pos_enc_mode() -> str:
    """PYRAGATE_NG_POS_ENC=sincos(默认) | legacy(回滚到无 sin/cos 的线性 ramp)。

    审查发现：旧实现 `e = pos * div` 根本没有 sin/cos，得到的是单调线性 ramp，
    且 div 从 1 衰减到 ~0.01，绝大多数维度对位置几乎不敏感（高频项全为 0）。
    这不是位置编码，是位置斜坡。默认改为标准 sin/cos，legacy 仅供复现旧 ckpt。
    """
    v = str(os.environ.get("PYRAGATE_NG_POS_ENC", "sincos")).strip().lower()
    return "legacy" if v in {"legacy", "0", "false", "no", "off"} else "sincos"


_POS_ENC = _pos_enc_mode()


def _build_3d_sincos(f: int, h: int, w: int, d: int, device, dtype) -> torch.Tensor:
    """轻量 3D 正弦位置编码，避免 [F,H,W,D] 可学习表占用上百 MB。

    三个轴各占 d//3 维，拼接后补齐到 d；输出严格 [f,h,w,d]。
    每个轴内部前一半维度用 sin、后一半用 cos，频率按 10000^(-2i/dim) 几何衰减。
    """
    def axis_emb(length: int, dim: int) -> torch.Tensor:
        pos = torch.arange(length, device=device, dtype=torch.float32)
        half = max(1, dim // 2)
        div = torch.exp(torch.arange(0, half, device=device, dtype=torch.float32)
                        * (-math.log(10000.0) / max(half, 1)))
        ang = pos[:, None] * div[None, :]                      # [L, half]
        if _POS_ENC == "legacy":
            e = ang                                            # 旧行为：线性 ramp
        else:
            e = torch.cat([torch.sin(ang), torch.cos(ang)], dim=-1)  # [L, 2*half]
        if e.shape[-1] < dim:
            e = torch.cat([e, e.new_zeros(length, dim - e.shape[-1])], dim=-1)
        return e[..., :dim]

    df = dh = d // 3
    dw = d - df - dh
    ef, eh, ew = axis_emb(f, df), axis_emb(h, dh), axis_emb(w, dw)
    pe = torch.cat([
        ef[:, None, None, :].expand(f, h, w, -1),
        eh[None, :, None, :].expand(f, h, w, -1),
        ew[None, None, :, :].expand(f, h, w, -1),
    ], dim=-1)
    return pe.to(dtype)


class NextGenDualStrand(nn.Module):
    def __init__(self, cfg: NextGenConfig | None = None):
        super().__init__()
        cfg = cfg or NextGenConfig()
        self.cfg = cfg
        pt, ph, pw = cfg.patch_t, cfg.patch_h, cfg.patch_w
        d = cfg.hidden_dim

        # patch embedding：与 Conv3d(k=C, stride=kernel) 数学等价，但走 Linear 避开
        # Windows ROCm 的 miopenStatusUnknownError，且 launch 更少。
        self.patch = nn.Linear(cfg.in_channels * pt * ph * pw, d, bias=True)
        self.pos_cache: dict[tuple[int, int, int, str, torch.dtype], torch.Tensor] = {}

        self.text_proj = nn.Sequential(
            nn.LayerNorm(cfg.text_dim),
            nn.Linear(cfg.text_dim, d, bias=False),
        ) if cfg.text_cond else None

        self.sigma_mlp = nn.Sequential(
            nn.Linear(1, d), nn.SiLU(), nn.Linear(d, d)
        )

        self.blocks = nn.ModuleList([
            DualStrandBlock(cfg, layer_idx=_i, total_depth=cfg.depth)
            for _i in range(cfg.depth)
        ])
        # #45 正交初始化（Hodge 正交块初始化的可用形式）：
        # 对 2D Linear 权重做行正交化，保证早期前向不衰减、反向不爆炸。
        # 不用 torch.linalg.qr（本机无 LAPACK）；用 Gram-Schmidt，并对规模设上限
        # （2304x2304 的 O(n^3) 跑不动），超限的层跳过并计数上报。
        try:
            from ..improvements import on as _on45, orthonormalize_rows
            if _on45("NG_INIT_ORTHO", "1"):
                _n_orth = _n_skip = 0
                for _m in self.modules():
                    if isinstance(_m, nn.Linear) and _m.weight.dim() == 2:
                        _ok, _new = orthonormalize_rows(_m.weight.data)
                        if _ok:
                            _m.weight.data.copy_(_new)
                            _n_orth += 1
                        else:
                            _n_skip += 1
                print(f"[impr] init_ortho applied={_n_orth} skipped(too_large)={_n_skip}",
                      flush=True)
        except Exception as _e:  # noqa: BLE001
            print(f"[impr][warn] init_ortho skipped: {_e}", flush=True)
        # R1 分组系数（用户 v2 方案 §二.1）：实测随机初始化下注入强度随深度衰减
        # 约 7.7×（B_l 1.28 -> 0.166），深层支路并未死，但贡献偏弱。这里按 4 个
        # 深度段给 alpha 不同的初始化（1.0/1.15/1.30/1.45），把深层有效残差抬回
        # 可控区间；alpha 仍是可学习参数且有非零下界，不是硬编码常数。
        # 回滚：PYRAGATE_NG_IDENTITY_RESIDUAL=0（此时 block 不建 alpha_a）。
        if getattr(cfg, "identity_residual_on", True):
            _stage_targets = (1.0, 1.15, 1.30, 1.45)
            for _i, _blk in enumerate(self.blocks):
                if getattr(_blk, "alpha_a", None) is None:
                    continue
                _st = min(len(_stage_targets) - 1,
                          _i * len(_stage_targets) // max(1, cfg.depth))
                _lo, _hi = _blk.alpha_min, _blk.alpha_max
                _frac = (_stage_targets[_st] - _lo) / max(_hi - _lo, 1e-6)
                _frac = min(max(_frac, 1e-3), 1.0 - 1e-3)
                _blk.alpha_a.data.fill_(math.log(_frac / (1.0 - _frac)))
        # FLC-300：每个 block 挂一个 FLC 组合器；状态（锚点 bank / DSG state）
        # 在 block 间显式传递，和 HCSA 双缓冲同构，兼容 gradient checkpoint。
        from .flc.flc_config import build_spec
        from .flc.flc_block import FLCBlock
        self.flc_enabled = bool(getattr(cfg, "flc_on", True))
        self.flc_spec = build_spec(cfg)
        self.flc_blocks = nn.ModuleList([
            FLCBlock(self.flc_spec, i) for i in range(cfg.depth)
        ]) if self.flc_enabled else None
        # P6 AMFR：真正接进 forward（默认输出门控=0，不改变未训练时的生成）
        from ..p6.amfr.amfr import AMFR
        self.amfr = AMFR(cfg) if getattr(cfg, "amfr_on", True) else None
        # P2 WGA 条件入口：WorldCondition [B,4,d] -> 主干条件 d
        self.world_cond_proj = nn.Linear(4 * d, d, bias=False) if d > 0 else None
        # 零参数世界状态代理：生产训练无观测流，用 token 统计顶替 P2 WorldState。
        # 默认关——world_cond_proj 在已有 ckpt 里是「从未被调用」的初始化权重，
        # 直接打开等于往训练好的模型里注入一个随机投影，必须先从头训才开。
        _wc_env = str(os.environ.get("PYRAGATE_NG_WORLD_COND", "0")).strip().lower()
        self.world_cond_stats = _wc_env in {"1", "stats", "on", "true", "yes"}
        # 2026-12-14 S3R：统一共享低秩空间残差，只在中后段放一个位置（不逐层堆叠）。
        # 零初始化门控 => 旧 ckpt 严格加载后首步逐位等价；PYRAGATE_NG_S3R=0 回滚。
        from .s3r import SharedSpatioResidual
        self.s3r = SharedSpatioResidual(cfg)
        self.s3r_at = min(cfg.depth - 1, max(1, cfg.depth // 2))  # 中后段单点
        self.final_norm = RMSNorm(d)
        self.out_proj = nn.Linear(d, cfg.in_channels * pt * ph * pw, bias=False)
        self.pt, self.ph, self.pw = pt, ph, pw
        self.grad_ckpt = cfg.grad_checkpoint
        # 选择性 checkpoint：默认隔层 checkpoint，回滚开关关掉后恢复每层全量。
        self.selective_ckpt = bool(getattr(cfg, "selective_checkpoint", True))
        self.ckpt_every = max(1, int(getattr(cfg, "checkpoint_every", 1) or 1))
        self.sanitize_on = cfg.fwd_sanitize
        # 层间重复清洗开关（默认关：block/flc 返回前已清洗，幂等冗余）。
        import os as _os
        self.layer_sanitize = str(_os.environ.get("PYRAGATE_NG_LAYER_SANITIZE", "0")).strip().lower() in {
            "1", "true", "yes", "on"}
        self.nan_halt_ratio = cfg.nan_halt_ratio
        self.last_anomaly: float = 0.0
        # iSARA tap: expose encoder feature [B,N,D] for the native iSARA loss.
        # Default ON; NEXTGEN_ISARA=0 rolls back to no tap (zero cost when off).
        self.isara_tap_on = os.environ.get("NEXTGEN_ISARA", "1").strip().lower() not in {
            "0", "false", "no", "off"}
        # 2026-12-15 iREPA 对齐层修复：末层 tap 让中段主干拿不到布局监督。
        # 默认取中段 block（depth//2）；PYRAGATE_NG_ISARA_TAP=last 回滚旧末层 tap，
        # PYRAGATE_NG_ISARA_TAP_LAYER=N 可指定层号。不新增参数，旧 ckpt 严格兼容。
        _tap_mode = str(os.environ.get("PYRAGATE_NG_ISARA_TAP", "mid")).strip().lower()
        self.isara_tap_mid = _tap_mode != "last"
        self.isara_tap_layer = max(0, min(
            int(cfg.depth) - 1,
            int(os.environ.get("PYRAGATE_NG_ISARA_TAP_LAYER", str(int(cfg.depth) // 2)))))
        # Dispersive Loss tap: 独立于 iSARA 的同一 z 视图 [B,N,D]。
        # 默认开；PYRAGATE_NG_DISP=0 关闭（零成本，仅一次字典引用）。
        self.disp_tap_on = os.environ.get("PYRAGATE_NG_DISP", "1").strip().lower() not in {
            "0", "false", "no", "off"}

    def _use_ckpt(self, layer: int) -> bool:
        """本层是否走 checkpoint。Python int 判定，无 GPU 同步。"""
        if not (self.grad_ckpt and self.training):
            return False
        if not self.selective_ckpt:
            return True
        return (int(layer) % self.ckpt_every) == 0

    def _check_nan(self, t: torch.Tensor, name: str, do_sync: bool = False) -> torch.Tensor:
        """清洗永远做（廉价逐元素）。isfinite 统计含 .item() 是 GPU->CPU 同步，
        只在最终输出做一次；block 内调用绝不同步，否则 24 层 x 重算的同步会
        把流水线打断，导致 F=81 从 2s 恶化到 78s（profile 实测 391 次 isfinite）。"""
        if not self.sanitize_on:
            return t
        if do_sync:
            bad = (~torch.isfinite(t)).float().mean().item()
            self.last_anomaly = max(self.last_anomaly, bad)
            if bad > self.nan_halt_ratio:
                raise RuntimeError(f"[nextgen] NAN-HALT at {name}: ratio={bad:.3f}")
        # 关键出口用 sanitize_hard：即便 PYRAGATE_NG_SANITIZE=minimal 也真清洗
        return sanitize_hard(t)

    def patchify(self, x: torch.Tensor) -> tuple[torch.Tensor, int, int, int]:
        b, c, f, h, w = x.shape
        pf, ph, pw = self.pt, self.ph, self.pw
        # 尺寸对齐：不足部分复制填充，保持可逆还原
        fpad = (-f) % pf
        hpad = (-h) % ph
        wpad = (-w) % pw
        if fpad or hpad or wpad:
            x = F.pad(x, (0, wpad, 0, hpad, 0, fpad), mode="replicate")
        f2, h2, w2 = x.shape[2], x.shape[3], x.shape[4]
        nf, nh, nw = f2 // pf, h2 // ph, w2 // pw
        # 等价的 conv3d 展平：[B,C,F',pf,H',ph,W',pw] -> [B,N,C*pf*ph*pw]
        xp = x.reshape(b, c, nf, pf, nh, ph, nw, pw)
        xp = xp.permute(0, 2, 4, 6, 1, 3, 5, 7).reshape(b, nf * nh * nw, -1)
        z = self.patch(xp)                                      # [B,N,D]
        return z, nf, nh, nw

    def unpatchify(self, z: torch.Tensor, f: int, h: int, w: int, b: int) -> torch.Tensor:
        pf, ph, pw = self.pt, self.ph, self.pw
        c = self.cfg.in_channels
        y = self.out_proj(z).view(b, f, h, w, c, pf, ph, pw)
        y = y.permute(0, 4, 1, 5, 2, 6, 3, 7).reshape(
            b, c, f * pf, h * ph, w * pw
        )
        return y

    def forward(
        self,
        x: torch.Tensor,
        sigma: torch.Tensor,
        text_emb: torch.Tensor | None = None,
        world_cond: torch.Tensor | dict | None = None,
        return_info: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, dict]:
        """主干前向。world_cond 是 P2 WGA 的四类条件 [B,4,d] 或其输出字典。"""
        b, c, f0, h0, w0 = x.shape
        z, nf, nh, nw = self.patchify(x)                       # [B, N, D]
        z = self._check_nan(z, "patchify")

        key = (nf, nh, nw, str(z.device), z.dtype)
        pe = self.pos_cache.get(key)
        if pe is None:
            pe = _build_3d_sincos(nf, nh, nw, z.shape[-1], z.device, z.dtype)
            self.pos_cache = {key: pe}
        z = z + pe.view(1, -1, z.shape[-1])

        if text_emb is not None and self.text_proj is not None:
            cond = self.text_proj(text_emb).mean(dim=1)
        else:
            cond = torch.zeros(b, z.shape[-1], device=z.device, dtype=z.dtype)
        # sigma 形状归一（2026-12-13）：原来写死 sigma.view(b, 1)，b>1 时传标量
        # 会直接 RuntimeError: shape '[2, 1]' is invalid for input of size 1，
        # 导致 batch>1 采样根本跑不起来。统一走 ops.sigma_b（b==1 逐位一致）。
        cond = sanitize(self.sigma_mlp(sigma_b(sigma, b, z.dtype)) + cond)

        # P2 WGA 条件真正进入主干：只接四类压缩条件，不把完整 WorldState 变 token。
        world_cond_used = False
        if world_cond is not None and self.world_cond_proj is not None:
            wc = world_cond.get("cond") if isinstance(world_cond, dict) else world_cond
            if wc is not None:
                wc = wc.to(device=z.device, dtype=z.dtype)
                if wc.dim() == 2:                       # [4,d] -> [B,4,d]
                    wc = wc.unsqueeze(0).expand(b, -1, -1)
                elif wc.dim() == 4:                     # [B,T,4,d] -> [B,4,d]
                    wc = wc.mean(dim=1) if wc.shape[1] != 4 else wc[:, :4]
                if wc.dim() == 3 and wc.shape[0] == b and wc.shape[1] == 4:
                    cond = cond + self.world_cond_proj(wc.reshape(b, -1))
                    world_cond_used = True

        # 零参数世界状态代理（PYRAGATE_NG_WORLD_COND=stats 开启）。
        #
        # 为什么不直接送 P2 的 WorldCondition：WGA 的输入是 WorldState，需要
        # 结构化观测流（geometry 三容器 / entities 位姿速度 / relations）。训练数据
        # 只有 latent + text + repa，没有观测流。空 WorldState 走 _features 会得到
        # 全零 → 四个 Linear(bias=False) 输出全零 → cond 增量为 0，等于没接。
        # 所以"送电"必须给真信号，否则只是让 world_cond_proj 看起来被调用。
        #
        # 这里用已 patchify 的 token 统计出 4 个语义槽位，零新增参数：
        #   slot0 全局外观（mean）/ slot1 显著内容（amax）/
        #   slot2 时间运动（相邻帧差的 mean）/ slot3 空间异质性（std）
        # 走模型里已存在但生产训练从未调用过的 world_cond_proj，让它真正拿到梯度。
        if getattr(self, "world_cond_stats", False) and self.world_cond_proj is not None:
            _zf = z.view(b, nf, z.shape[1] // nf, z.shape[-1]).float()
            _mean = _zf.mean(dim=(1, 2))
            _max = _zf.amax(dim=(1, 2))
            _dyn = (_zf[:, 1:] - _zf[:, :-1]).mean(dim=(1, 2)) if nf > 1 \
                else torch.zeros_like(_mean)
            _std = _zf.std(dim=(1, 2), unbiased=False)
            _wc = torch.stack([_mean, _max, _dyn, _std], dim=1).to(z.dtype)  # [B,4,d]
            cond = cond + self.world_cond_proj(_wc.reshape(b, -1))
            world_cond_used = True

        # block 需要 4D [B,F,N,D]；N = nh*nw
        z4 = z.view(b, nf, nh * nw, z.shape[-1])
        # HCSA-3 双缓冲：跨块传递仿射摘要 (prev_a, prev_b)，初始恒等 a=1,b=0
        ds = self.cfg.state_dim
        prev_a = torch.ones(b, 1, device=z4.device, dtype=z4.dtype)
        prev_b = torch.zeros(b, ds, device=z4.device, dtype=z4.dtype)
        # 事件证据跨块状态 H^event + 多速率三档状态
        b0 = self.blocks[0]
        h_event = None
        if getattr(b0, "event_on", False) and b0.event_submit is not None:
            h_event = b0.event_submit.empty_event_state(
                b, b0.event_submit.e_dim, z4.device, z4.dtype)
        mr_states = None
        if getattr(b0, "multirate_on", False) and b0.multirate is not None:
            mr_states = b0.multirate.empty(b, ds, z4.device, z4.dtype)
        # FLC 跨块状态：锚点 bank [2,A,B,F,r] + DSG 分组状态 [B,4,g]
        bank = dsg = None
        if self.flc_enabled:
            bank, dsg = self.flc_blocks[0].init_state(
                self.flc_spec, b, nf, z4.device, z4.dtype)
        # AMFR 表示接口：给 MFR 一个非同步的决策向量（[4]，来自选择器统计量）
        amfr_vec = None
        if self.flc_enabled and self.amfr is not None and getattr(self.amfr, "on", False):
            # decision_vector 返回 float32 [4]（无同步），扩展到 [B,4] 并转主干 dtype，
            # 否则 bf16 模型在 GPU 上 Linear(amfr_vec) 报 dtype 不匹配（CPU fp32 测不出）。
            amfr_vec = (self.amfr.selector.decision_vector(x)
                        .view(1, -1).expand(b, -1).to(z4.dtype))
        isara_tap_mid = None  # 中段对齐 tap（仅命中指定层时赋值，零额外显存）
        for i, blk in enumerate(self.blocks):
            use_ckpt = self._use_ckpt(i)
            if use_ckpt:
                z4, prev_a, prev_b, h_event, mr_states = checkpoint(
                    blk, z4, sigma, cond, prev_a, prev_b, h_event, mr_states, i,
                    use_reentrant=False, preserve_rng_state=False)
            else:
                z4, prev_a, prev_b, h_event, mr_states = blk(
                    z4, sigma, cond, prev_a, prev_b, h_event, mr_states, step=i)
            # FLC 五算子统一组合：真进残差，状态跨块传递
            if self.flc_enabled:
                flc_blk = self.flc_blocks[i]
                if use_ckpt:
                    z4, bank, dsg = checkpoint(
                        flc_blk, z4, cond, bank, dsg, amfr_vec,
                        use_reentrant=False, preserve_rng_state=False)
                else:
                    z4, bank, dsg = flc_blk(z4, cond, bank, dsg, amfr_vec)
            # 只清洗不同步；同步检查留给最终输出一次
            # 2026-12-12：block 与 flc_blk 返回前都已 sanitize（幂等），此处再扫一遍
            # 全张量 [B,F,N,D] 属冗余，且 backward 重算时再付一次。默认跳过层间重复清洗；
            # 回滚 PYRAGATE_NG_LAYER_SANITIZE=1 恢复逐层清洗。
            if self.sanitize_on and getattr(self, "layer_sanitize", False):
                z4 = sanitize(z4)
            # 2026-12-14 S3R：统一共享低秩残差，只在中后段调用一次。
            # gate 零初始化 => 此步逐位等价；关闭时 forward 直接恒等返回。
            if i == self.s3r_at:
                z4 = self.s3r(z4, nh, nw)
            # 中段 iREPA tap：保留 3D 展开前的 token 视图，供关系对齐使用。
            if self.isara_tap_mid and i == self.isara_tap_layer:
                isara_tap_mid = z4.reshape(b, nf * nh * nw, z4.shape[-1])
        z = z4.reshape(b, nf * nh * nw, z.shape[-1])
        # iSARA encoder tap: detach-free view of [B,N,D] before final_norm so
        # gradients flow into the backbone through the projection loss.
        isara_tap = z if self.isara_tap_on else None

        z = self.final_norm(z)
        y = self.unpatchify(z, nf, nh, nw, b)
        # 裁回原始尺寸；清洗不同步，把同步留给 AMFR 最终输出的一次合并传输
        y = self._check_nan(y[..., :f0, :h0, :w0], "pre_amfr", do_sync=False)

        if self.amfr is not None and getattr(self.amfr, "on", False):
            anomaly = (~torch.isfinite(y)).float().mean()
            y, amfr_info = self.amfr(y, return_info=True, anomaly=anomaly)
            amfr_info["anomaly_ratio"] = float(amfr_info.get("anomaly_ratio", 0.0))
            ratio = amfr_info["anomaly_ratio"]
            self.last_anomaly = max(self.last_anomaly, ratio)
            if ratio > self.nan_halt_ratio:
                raise RuntimeError(f"[nextgen] NAN-HALT at amfr output: ratio={ratio:.3f}")
            y = self._check_nan(y, "amfr_output", do_sync=False)
        else:
            y = self._check_nan(y, "output", do_sync=True)
            amfr_info = dict(enabled=False)

        if return_info:
            flc_info = dict(enabled=self.flc_enabled)
            if self.flc_enabled:
                flc_info["spec"] = self.flc_spec.summary()
                flc_info["params"] = sum(p.numel() for p in self.flc_blocks.parameters())
                flc_info["state_shape"] = list(dsg.shape) if dsg is not None else []
                # PRA 训练接口：暴露中间层表示（anchor 摘要 + DSG 分组状态），
                # 不暴露完整 [B,F,N,D]，不引入任何 GPU->CPU 同步。
                flc_info["pra_anchor"] = bank[:, 0].mean(dim=0) if bank is not None else None
                flc_info["pra_state"] = dsg
            # FIN-25/26 零参数诊断：坐标感知（连续坐标→sincos 查询）+ 稳定动力约束
            # （HCSA 衰减 a=sigmoid+eps∈(0,1)，双缓冲 new_a=a·prev_a ⇒ |a|<1）。
            gaps_info = dict(
                coordinate_aware=bool(getattr(self.cfg, "coord_compose_on", True)),
                coordinate_source="continuous 3D sincos query (no learned table)",
                stable_dynamics=bool(getattr(self.blocks[0], "hcsa_on", True)),
                stability_note="a=sigmoid(.)+1e-4, new_a=a*prev_a => spectral radius < 1")
            info = dict(amfr=amfr_info, world_cond_used=world_cond_used,
                        last_anomaly=self.last_anomaly, flc=flc_info,
                        gaps=gaps_info, enabled=self.cfg.enabled_report(),
                        s3r=self.s3r.report(), s3r_at=self.s3r_at)
            info["isara_tap"] = isara_tap
            # 2026-12-15：中段 tap 优先；旧末层 tap 保留供回滚/对照。
            info["isara_tap_mid"] = isara_tap_mid if self.isara_tap_mid else None
            info["isara_tap_layer"] = self.isara_tap_layer if self.isara_tap_mid else -1
            # Dispersive tap: 与 isara_tap 同源 z，但独立开关，回滚 iSARA 仍可用。
            info["disp_tap"] = z if self.disp_tap_on else None
            # #9/#43 正则只取最后一层（全局正则不应按层累加 36 次）
            _reg = getattr(self.blocks[-1], "_last_reg_aux", None)
            if _reg:
                info["reg"] = _reg
            return y, info
        return y

    def count_params(self) -> int:
        return sum(p.numel() for p in self.parameters())
