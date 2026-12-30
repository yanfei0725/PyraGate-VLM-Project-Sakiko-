# -*- coding: utf-8 -*-
"""A(STGM)@block12后 + B(LMR)@block16后 生产装配门面（opt-in，默认关闭）。

契约：
  - 不挂进 dm 的 named_modules，A/B 参数独立管理、独立优化器，
    不干扰 assemble_flash.py 的 4,217,517,936 活跃参数账。
  - enabled=False 时 hook 直接旁路，逐位等价 v1.0.5（已四查验证）。
  - 文本条件来自 dm.text_embedding 后的 3072 维 context（零新增参数）。
  - A 的几何状态 G_t 经 WorldStateAB 跨 L13-15 传给 B；主干冻结但不 torch.no_grad
    包裹 A/B 后续路径，梯度可穿过冻结主干。

用法：
    bundle = install_ab(dm, model_sampling, enabled=False)
    bundle.set_train_layer("A")     # 阶段1：只训 A
    ...
    bundle.save(path) / bundle.load(path)
"""
import os
import torch
from stgm_layer import STGMLayer
from lmr_layer import LMRLayer
from world_state_ab import WorldStateAB
from a6_geom_prior import A6GeomPrior

A_INSERT = 12
B_INSERT = 16


class ABBundle:
    def __init__(self, dm, model_sampling, enabled=False, device=None, dtype=None):
        # 不能仅用 next(dm.parameters()).device：ComfyUI 在 prepare_sampling 前
        # patch_embedding.weight 仍在 CPU，会导致 A/B 被误建到 CPU 并在 hook 前向
        # 触发 native_layer_norm device mismatch。优先用 ComfyUI 实际运行设备。
        try:
            import comfy.model_management as _mm
            run_dev = _mm.get_torch_device()
        except Exception:
            run_dev = None
        dev = device or run_dev or next(dm.parameters()).device
        dt = dtype or torch.bfloat16
        self.dm = dm
        self.MS = model_sampling
        self.A = STGMLayer(enabled=enabled).to(dev, dt)
        self.B = LMRLayer(enabled=enabled).to(dev, dt)
        # A6 几何先验算子：opt-in（PYRAGATE_A6=1），独立权重，不进 A/B state_dict
        a6_on = os.environ.get("PYRAGATE_A6", "0").strip().lower() in ("1", "true", "yes", "on")
        self.A6 = A6GeomPrior(enabled=a6_on).to(dev, dt)
        self.ws = WorldStateAB()
        self.ctx = {"sigma": None, "cond": None}
        self.hooks = []
        self._install()

    @staticmethod
    def _sync_frames(layer, x):
        """按当前 token 数自适应帧轴，避免训练池 T=3 与 rollout T=9 下
        regular_grid=False 导致时序子模块（A2/A3/A4、B4/B5/B6）静默旁路。
        frames 只影响 view/scan，不涉及任何参数形状或权重。"""
        if not torch.is_tensor(x) or x.ndim != 3:
            return
        spatial = layer.hs * layer.ws
        n = x.shape[1]
        if n > 0 and n % spatial == 0:
            layer.frames = n // spatial

    def _install(self):
        dm = self.dm; A = self.A; B = self.B; ws = self.ws; ctx = self.ctx; MS = self.MS

        def dm_pre(mod, args, kwargs):
            t = args[1] if len(args) > 1 else kwargs.get("timestep")
            if torch.is_tensor(t):
                ctx["sigma"] = float(MS.sigma(t.reshape(-1).to(torch.float32)).mean())

        def te_hook(mod, args, out):
            if torch.is_tensor(out) and out.ndim == 3:
                ctx["cond"] = out.mean(dim=1) if torch.is_grad_enabled() else out.mean(dim=1).detach()

        def hook_a(mod, args, out):
            x = out[0] if isinstance(out, (tuple, list)) else out
            if not torch.is_tensor(x):
                return None
            y = x
            if A.enabled:
                self._sync_frames(A, x)
                y = A(x, sigma=ctx["sigma"], cond=ctx["cond"], world_state=ws)
            # A6 几何先验算子独立于 A：即使 A 旁路，只要 A6 启用也照常执行
            if self.A6.enabled:
                self._sync_frames(self.A6, y)
                y = self.A6(y, trust=A.trust_scale.detach())
            return y if (A.enabled or self.A6.enabled) else None

        def hook_b(mod, args, out):
            x = out[0] if isinstance(out, (tuple, list)) else out
            if not B.enabled or not torch.is_tensor(x):
                return None
            self._sync_frames(B, x)
            return B(x, sigma=ctx["sigma"], cond=ctx["cond"],
                     geom_state=ws.get("G"), world_state=ws)

        self.hooks = [
            dm.register_forward_pre_hook(dm_pre, with_kwargs=True),
            dm.text_embedding.register_forward_hook(te_hook),
            dm.blocks[A_INSERT].register_forward_hook(hook_a),
            dm.blocks[B_INSERT].register_forward_hook(hook_b),
        ]

    def set_enabled(self, flag):
        self.A.enabled = bool(flag)
        self.B.enabled = bool(flag)

    def set_train_layer(self, which):
        """按训练方案阶段切换可训层：'A' / 'B' / 'AB' / None（全冻结）。
        A6 随 A 一起可训（'A'/'AB'/'A+B'），且仅在其启用时才有意义。"""
        which = (which or "").upper()
        a_on = which in ("A", "AB", "A+B")
        for p in self.A.parameters():
            p.requires_grad_(a_on)
        for p in self.A6.parameters():
            p.requires_grad_(a_on and self.A6.enabled)
        for p in self.B.parameters():
            p.requires_grad_(which in ("B", "AB", "A+B"))

    def clear_state(self):
        self.ws.clear()

    def param_report(self):
        a6_p = sum(p.numel() for p in self.A6.parameters())
        return {"A": self.A.param_report(), "B": self.B.param_report(),
                "A6": self.A6.param_report(),
                "A_params": sum(p.numel() for p in self.A.parameters()),
                "B_params": sum(p.numel() for p in self.B.parameters()),
                "A6_params": a6_p,
                "total_params": sum(p.numel() for p in self.A.parameters())
                              + sum(p.numel() for p in self.B.parameters()) + a6_p,
                "insert": {"A_after_block": A_INSERT, "B_after_block": B_INSERT}}

    def state_dict(self):
        return {"A": self.A.state_dict(), "B": self.B.state_dict(),
                "A6": self.A6.state_dict()}

    def load(self, path):
        sd = torch.load(path, map_location="cpu", weights_only=True)
        self.A.load_state_dict(sd["A"], strict=True)
        self.B.load_state_dict(sd["B"], strict=True)
        if "A6" in sd:
            self.A6.load_state_dict(sd["A6"], strict=True)

    def save(self, path):
        torch.save(self.state_dict(), path)

    def remove(self):
        for h in self.hooks:
            h.remove()
        self.hooks = []


def install_ab(dm, model_sampling, enabled=False, device=None, dtype=None):
    return ABBundle(dm, model_sampling, enabled=enabled, device=device, dtype=dtype)
