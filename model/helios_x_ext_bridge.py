"""HELIOS-X 扩展子系统接入桥：HX1 UEIR / HX5 GCF2 / HX7 Projection（冻结）。

边界（用户 2026-12-11 亲订）
----------------------------
* 五个子系统全部构造并进入前向；PAE 与 HX7 **冻结**（requires_grad=False），
  不训练、不宣称已获得外部能力。
* HX2 WorldState 已在 ``helios_x_bridge._CondSource`` 里接进 C2 的 M。
* HX4 PAE 输出波形 [B,T]，只能接采样/输出侧（见 tools/sample_video.py），
  本模块只提供构造函数，不塞进视频 token 流。

零增量保证
----------
HX1 的条件投影与 HX5 的 delta_proj 都是零初始化 ⇒ 接入瞬间 `e`/`v` 逐值不变。
HX7 默认 `stage=IDENTITY` 且 plan 无 accepted 层 ⇒ forward 原样返回输入。
回滚：``PYRAGATE_HELIOS_X_EXT=0``（整体不构造）。
"""

from __future__ import annotations

import os

import torch
from torch import nn

try:
    from helios_x.ueir.compiler import FEAT_DIM, UEIRCompiler
    from helios_x.ueir.types import UEIR, UEIREntity
    from helios_x.gcf2.construction import GenerativeConstructionFabric
    from helios_x.projection.gcf_projection import GCFProjection, InheritancePlan
    from helios_x.projection.inherited import ProjectionStage
except ImportError:
    try:
        from .helios_x.ueir.compiler import FEAT_DIM, UEIRCompiler
        from .helios_x.ueir.types import UEIR, UEIREntity
        from .helios_x.gcf2.construction import GenerativeConstructionFabric
        from .helios_x.projection.gcf_projection import GCFProjection, InheritancePlan
        from .helios_x.projection.inherited import ProjectionStage
    except ImportError:
        FEAT_DIM = UEIRCompiler = UEIR = UEIREntity = None
        GenerativeConstructionFabric = GCFProjection = InheritancePlan = None
        ProjectionStage = None

_OFF = ("0", "false", "no", "off")


def helios_x_ext_enabled() -> bool:
    return str(os.environ.get("PYRAGATE_HELIOS_X_EXT", "1")).strip().lower() not in _OFF


def build_frozen_pae():
    """构造 HX4 PAE 双路径并**冻结**（用户亲订：接入但不训练）。

    只供采样/输出侧使用：输出波形 [B,T] 与视频 token (B,N,3072) 不同维，
    绝不塞进视频前向。渲染时调用方还须包 `torch.no_grad()`。
    """
    try:
        from helios_x.pae.dual import PAEDualPath
    except ImportError:
        from .helios_x.pae.dual import PAEDualPath
    pae = PAEDualPath()
    frozen = []
    for attr in ("native", "external", "mixer"):
        obj = getattr(pae, attr, None)
        if isinstance(obj, nn.Module):
            obj.requires_grad_(False)
            frozen.append(attr)
        elif obj is not None:
            for sub in vars(obj).values():
                if isinstance(sub, nn.Module):
                    sub.requires_grad_(False)
                    frozen.append(f"{attr}.{type(sub).__name__}")
    print(f"[helios-x-pae] constructed + FROZEN ({frozen}; 输出波形不进视频前向)",
          flush=True)
    return pae


class HeliosXExtBridge(nn.Module):
    """HX1/HX5/HX7 的统一前向桥（dim=主干 token 宽度，v_channels=latent 通道）。"""

    def __init__(self, dim: int, v_channels: int = 4, *, state_dim: int = 32):
        super().__init__()
        if (UEIRCompiler is None or GenerativeConstructionFabric is None
                or GCFProjection is None):
            raise RuntimeError("helios_x 的 ueir/gcf2/projection 子系统不可用")
        self.dim = int(dim)
        self.v_channels = int(v_channels)

        # ── HX1 UEIR：零参数编译器 + 零初始化条件投影 ──────────────────
        self.ueir_compiler = UEIRCompiler()
        self.ueir_proj = nn.Linear(FEAT_DIM, self.dim, bias=False)
        nn.init.zeros_(self.ueir_proj.weight)
        self._ueir_t = -1
        self._ueir_plan = None

        # ── HX5 GCF2：三级结构状态 -> Delta_v（零起步）────────────────
        self.gcf2 = GenerativeConstructionFabric(
            latent_channels=self.v_channels, cond_channels=self.dim,
            state_dim=int(state_dim))
        # ★ 双零死锁修复（2026-12-11 实测）：gcf2 原实现四个权重全零 ⇒
        #   dL/d(enc) = delta_projᵀ·grad⊗cond = 0，dL/d(delta_proj) = grad⊗states = 0，
        #   3 步真实步进 |Δθ| 全为 0。按 LoRA 口径只让末层 delta_proj 保持零
        #   （step0 恒等由它保证），三个 encoder 用 nn.Linear 标准初始化打散。
        for enc in (self.gcf2.global_enc, self.gcf2.object_enc, self.gcf2.local_enc):
            nn.init.kaiming_uniform_(enc.weight, a=5 ** 0.5)
        nn.init.zeros_(self.gcf2.delta_proj.weight)

        # ── HX7 Projection：五层入口冻结 + 空计划（无源块/校准 ⇒ 拒绝迁移）──
        # 用户明确要求冻结；不搬运权重、不伪造 accepted 层。
        plan = InheritancePlan(
            num_layers=0, source_depth=0, pair_map={}, alignments=[],
            accepted_layers=[], rejected_layers=[])
        self.projection = GCFProjection(plan, [], dim=self.dim)
        self.projection.requires_grad_(False)
        for p in self.projection.parameters():
            p.requires_grad_(False)
        self._log_once = False

    # ------------------------------------------------------------------
    def ueir_condition(self, grid, device, dtype) -> torch.Tensor:
        """由 grid 的帧构造最小 UEIR → CompiledPlan → [dim] 条件增量。

        每帧一个 ``object`` 实体；无几何/关系（用编译器默认 bbox）。
        输出零起步（ueir_proj 全零），但梯度可到 ueir_proj。
        """
        try:
            t = int(grid[0])
        except (TypeError, IndexError, ValueError):
            t = 1
        t = max(1, t)
        if self._ueir_t != t or self._ueir_plan is None:
            ueir = UEIR(version=0)
            for i in range(t):
                ueir.entities[f"hx_frame_{i}"] = UEIREntity(
                    entity_id=f"hx_frame_{i}", entity_type="object",
                    confidence=1.0)
            self._ueir_plan = self.ueir_compiler.compile(ueir, world=None)
            self._ueir_plan.to_device(device, torch.float32)
            self._ueir_t = t
        feat = self._ueir_plan.slot_feat
        if feat.shape[0] == 0:
            return torch.zeros(self.dim, device=device, dtype=dtype)
        f = feat.to(self.ueir_proj.weight.dtype)
        return self.ueir_proj(f).mean(dim=0).to(dtype)

    def apply_to_condition(self, e: torch.Tensor, grid) -> torch.Tensor:
        """把 UEIR 条件增量加到 [B, K, dim] 的 e（逐 sample 广播）。"""
        if e.dim() != 3:
            return e
        d = self.ueir_condition(grid, e.device, e.dtype)
        return e + d.reshape(1, 1, -1)

    def apply_to_v(self, v: torch.Tensor, e: torch.Tensor) -> torch.Tensor:
        """HX5 Delta_v 修正 + HX7 冻结恒等调用。

        v: [B, C, T, H, W]；e: [B, K, dim] 或 [B, dim]。
        """
        b, c = v.shape[0], v.shape[1]
        cond = e.mean(dim=1) if e.dim() == 3 else e
        if not self._log_once:
            self._log_once = True
            print(f"[helios-x-ext] apply_v called: v={tuple(v.shape)} "
                  f"e={tuple(e.shape)} expect_channels={self.v_channels} "
                  f"cond_dim={cond.shape[-1]}", flush=True)
        if cond.shape[-1] != self.dim or c != self.v_channels:
            print("[helios-x-ext][warn] shape mismatch -> Delta_v SKIPPED "
                  "(参数会进 ckpt 但不进前向)", flush=True)
            return v  # 形状不匹配时不硬凑，保持老输出
        # 不用 gcf2.forward()：它内部直接 v_theta + delta_v，要求 dv 与
        # [B,C,T,H,W] 同形；这里按通道广播，显式走 encode_state/delta_v，
        # 参数与数学完全一致（v_hat = v_theta + Delta_v）。
        states = self.gcf2.encode_state(cond.to(self.gcf2.delta_proj.weight.dtype))
        delta = self.gcf2.delta_v(states).to(v.dtype).reshape(b, c, 1, 1, 1)
        # HX7 冻结接口：无 accepted 层 → 原样返回；这里是真实前向调用，
        # 但不产生任何训练信号（用户要求冻结）。
        self.projection(e.reshape(-1, e.shape[-1]), layer=0)
        return v + delta

    def extra_repr(self) -> str:
        return (f"dim={self.dim} v_channels={self.v_channels} "
                f"ueir=ON gcf2=ON projection=FROZEN(stage=IDENTITY)")
