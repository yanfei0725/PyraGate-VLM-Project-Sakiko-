# -*- coding: utf-8 -*-
"""把 C++/HIP 一次性 AdaLN 调制路径接入 Wan 生产装配（opt-in）。

PYRAGATE_ADALN_HIP=1 才启用；与 UAM-Fused 互斥（二者都接管 modulate）。
安装内容：
  - 每步 1 次：text/time embedding hook -> 生成 UAM Δ（可选，来自 UAM 模块）
  - 每步 1 次：time_projection hook -> adaln_hip.e_merge 合成 e=[B,6,3072]
  - 每块：HIP norm_mod 替代 modulate（LayerNorm+scale/shift+Δ+Givens 单 kernel）
  - 每块：HIP res_gate 替代两处 addcmul(x, y, repeat_e(e[gate], x))
零额外全尺寸临时张量（60 次 modulate 复用同一输出缓冲）。
"""
from __future__ import annotations
import os, sys, torch

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
import adaln_hip as AH

try:
    import comfy.ldm.wan.model as WM
    import comfy.model_management as MM
except Exception:
    WM = None; MM = None


class HipAdaLNInstaller:
    """替换 WanAttentionBlock.forward 的调制路径为 HIP kernel 族。"""

    def __init__(self, dm, uam_state=None):
        self.dm = dm
        self.uam_state = uam_state  # 可选：dict 提供 cur_const / short / eta_nonzero
        self._patched = []
        self._hooks = []
        self._scratch = None
        self._gate_scratch = None
        self._e_merged = None

    def install(self):
        assert WM is not None, "comfy.ldm.wan.model unavailable"
        dm = self.dm
        inst = self

        def dm_pre(m, args, kwargs):
            inst._e_merged = None
            return None

        def tp_hook(m, args, out):
            """time_projection 输出 [B,1,6,C] -> 合并调制/门控 e=[B,6,C]。"""
            if out.ndim != 3 or out.shape[-1] != 6 * 3072:
                return None
            # 注意：各 block.modulation 不同，此处只合并时间投影 e0 与 UAM Δ；
            # 每块在 hip_forward 内再加自己的 modulation。
            mod = torch.zeros((6, 3072), dtype=out.dtype, device=out.device)
            delta = None
            st = inst.uam_state
            if st is not None and not st.get("short", True) and st.get("cur_const") is not None:
                dg, db, _, _, dgate = st["cur_const"]
                dg3 = dg.to(out.dtype).unsqueeze(1)
                db3 = db.to(out.dtype).unsqueeze(1)
                gt3 = dgate.to(out.dtype).unsqueeze(1)
                # slots: [shift1, scale1, gate1, shift2, scale2, gate2]
                delta = torch.cat((db3, dg3, gt3, db3, dg3, gt3), dim=1).contiguous()
                st["native_merged"] = True
            inst._e_merged = AH.e_merge(mod, out, delta)
            return None

        self._hooks.append(dm.register_forward_pre_hook(dm_pre, with_kwargs=True))
        self._hooks.append(dm.time_projection.register_forward_hook(tp_hook))

        # 原生 WanAttentionBlock.forward 的 HIP 替换版（其余逻辑逐行保留）
        orig_forward = WM.WanAttentionBlock.forward

        def hip_forward(self_blk, x, e, freqs, context,
                        context_img_len=257, transformer_options={}):
            if inst._e_merged is None:
                return orig_forward(self_blk, x, e, freqs, context,
                                    context_img_len=context_img_len,
                                    transformer_options=transformer_options)
            patches = transformer_options.get("patches", {})
            x = x.contiguous()
            B, L, C = x.shape
            # 每块加自己的 modulation（原生语义），再拆 6 个 [B,C] 切片
            mm = self_blk.modulation[0].to(inst._e_merged.dtype)
            e0, e1, e2, e3, e4, e5 = (mm + inst._e_merged).unbind(1)
            # 1) self-attention branch
            z1 = inst._mod(x, self_blk.norm1, e0, e1)
            y = self_blk.self_attn(z1, freqs, transformer_options=transformer_options)
            x = AH.res_gate(x, y, e2.to(torch.bfloat16))
            del y
            # 2) cross-attention + ffn branch
            x = x + self_blk.cross_attn(self_blk.norm3(x), context,
                                        context_img_len=context_img_len,
                                        transformer_options=transformer_options)
            if "attn2_patch" in patches:
                for p in patches["attn2_patch"]:
                    x = p({"x": x, "transformer_options": transformer_options})
            y = self_blk.ffn(inst._mod(x, self_blk.norm2, e3, e4))
            x = AH.res_gate(x, y, e5.to(torch.bfloat16))
            return x

        def _mod(x, norm, shift, scale):
            if inst._scratch is None or inst._scratch.shape != x.shape or inst._scratch.dtype != x.dtype:
                inst._scratch = torch.empty_like(x)
            w = getattr(norm, "weight", None)
            if w is not None and not w.is_contiguous():
                w = w.contiguous()
            return AH.norm_mod(x, w, shift, scale, eps=norm.eps, out=inst._scratch)

        inst._mod = _mod
        WM.WanAttentionBlock.forward = hip_forward
        self._patched.append((WM.WanAttentionBlock, "forward", orig_forward))
        return self

    def remove(self):
        for h in self._hooks: h.remove()
        self._hooks = []
        for obj, attr, fn in self._patched: setattr(obj, attr, fn)
        self._patched = []


def install_default(dm, device=None):
    if os.environ.get("PYRAGATE_ADALN_HIP", "0").strip().lower() not in ("1", "true", "yes"):
        return None, {"installed": False, "reason": "env"}
    hip = HipAdaLNInstaller(dm)
    hip.install()
    return hip, {"installed": True, "reason": "env", "kernels": "adaln_native.hip"}
