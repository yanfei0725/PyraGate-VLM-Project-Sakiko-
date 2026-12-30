# -*- coding: utf-8 -*-
"""SageAttention-ROCm 8-bit self-attention 装配（公开路径，V1.0.3）。

此前 `assemble_flash.assemble()` 未安装 SageAttention，只有内部
`unified_engine.apply_sage_attn(E)` 装了 —— 导致公开装配路径的 27 层 ASP-X²
self-attn 退回 SDPA（实测 ~3s/步 差距，与 README 的 8-bit 注意力口径不符）。

本模块把 27 层 ASP-X² 的 `_attn_core` 替换为 SageAttention ROCm（INT8 QK + FP16 PV），
并默认走 stride 免拷贝（q/k/v 仅 view+transpose，不复制；与 contiguous 逐位一致）。

开关：PYRAGATE_SAGE=0 关闭；PYRAGATE_SAGE_STRIDED=0 回退 contiguous。
"""
import os

STATS = {"enabled": False, "n_layers": 0, "calls": 0, "strided": True}


def apply_sage_attn(mp, layers=None):
    if os.environ.get("PYRAGATE_SAGE", "1").strip().lower() in ("0", "false", "no", "off"):
        return {"enabled": False, "reason": "env"}
    try:
        import sageattention
    except Exception as e:  # noqa: BLE001
        return {"enabled": False, "reason": f"import: {e}"}
    mods = dict(mp.model.named_modules())
    attn = {}
    for li in range(30):
        m = mods.get(f"diffusion_model.blocks.{li}.self_attn")
        if m is not None and hasattr(m, "_attn_core"):
            attn[li] = m
    if layers is not None:
        ls = set(layers)
        attn = {k: v for k, v in attn.items() if k in ls}
    if not attn:
        return {"enabled": False, "reason": "no ASP-X2 self_attn found"}
    strided = os.environ.get("PYRAGATE_SAGE_STRIDED", "1").strip().lower() not in ("0", "false", "no", "off")
    state = {"enabled": True, "n_layers": len(attn), "calls": 0, "strided": strided}
    orig = {li: m._attn_core for li, m in attn.items()}

    def make_core(li):
        m = attn[li]
        nh, hd = m.num_heads, m.head_dim

        def core(q, k, v):
            if not state["enabled"]:
                return orig[li](q, k, v)
            state["calls"] += 1
            b, s, _ = q.shape
            kl, vl = k.shape[1], v.shape[1]
            if strided:
                qh = q.view(b, s, nh, hd).transpose(1, 2)
                kh = k.view(b, kl, nh, hd).transpose(1, 2)
                vh = v.view(b, vl, nh, hd).transpose(1, 2)
            else:
                qh = q.view(b, s, nh, hd).transpose(1, 2).contiguous()
                kh = k.view(b, kl, nh, hd).transpose(1, 2).contiguous()
                vh = v.view(b, vl, nh, hd).transpose(1, 2).contiguous()
            o = sageattention.sageattn(qh, kh, vh, tensor_layout="HND")
            return o.transpose(1, 2).reshape(b, s, nh * hd)

        return core

    for li, m in attn.items():
        m._attn_core = make_core(li)
    STATS.update(state)
    return state
