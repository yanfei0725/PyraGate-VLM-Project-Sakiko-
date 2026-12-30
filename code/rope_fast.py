# -*- coding: utf-8 -*-
"""ASP-X² / Sakiko 自研注意力的 RoPE 快速路径接线（V1.0.3）。

背景：V1.0.1 的 `_infer_accel.patch_rope()` 只替换了
`comfy.ldm.wan.model.apply_rope1`，而 27 层 ASP-X² self-attn 用的是
`sakiko_m85_attention._apply_rope1`（自研 Python 实现，每层每前向 2 次调用），
因此快速核并未覆盖 ASP-X²。

本模块把 `comfy_kitchen.apply_rope1`（C++/HIP kernel）接到
`asp_x2._apply_rope1` 与 `sakiko_m85_attention._apply_rope1`：
  - 仅当 x 为 CUDA bf16 且最后一维为偶数时走快速核；
  - 其余情况或快速核抛错时逐位回退原自研实现；
  - 记录 STATS 命中计数（无同步）。

回滚：PYRAGATE_ROPE_FAST=0
"""
import importlib
import os
import sys

import torch

STATS = {"installed": False, "fast_ok": 0, "fallback": 0, "first_err": None}


def install_rope_fast(modules=("asp_x2", "sakiko_m85_attention")):
    if os.environ.get("PYRAGATE_ROPE_FAST", "1").strip().lower() in ("0", "false", "no", "off"):
        return {"installed": False, "reason": "env"}
    try:
        import comfy_kitchen as ck
        fast = getattr(ck, "apply_rope1", None)
    except Exception:
        fast = None
    if fast is None:
        return {"installed": False, "reason": "no comfy_kitchen.apply_rope1"}

    def _make(orig):
        def apply_rope1_fast(x, freqs_cis):
            if x.is_cuda and x.dtype == torch.bfloat16 and (x.shape[-1] % 2 == 0):
                try:
                    out = fast(x, freqs_cis)
                    STATS["fast_ok"] += 1
                    return out
                except Exception as e:  # noqa: BLE001
                    STATS["fallback"] += 1
                    if STATS["first_err"] is None:
                        STATS["first_err"] = f"{type(e).__name__}: {e}"
                    return orig(x, freqs_cis)
            STATS["fallback"] += 1
            return orig(x, freqs_cis)
        return apply_rope1_fast

    hit = []
    for mname in modules:
        m = sys.modules.get(mname)
        if m is None:
            try:
                m = importlib.import_module(mname)
            except Exception:
                continue
        if not hasattr(m, "_apply_rope1") or getattr(m, "_rope_fast_installed", False):
            continue
        m._orig_apply_rope1 = m._apply_rope1
        m._apply_rope1 = _make(m._orig_apply_rope1)
        m._rope_fast_installed = True
        hit.append(mname)
    STATS["installed"] = bool(hit)
    return {"installed": bool(hit), "modules": hit}
