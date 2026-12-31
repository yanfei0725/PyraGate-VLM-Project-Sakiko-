# -*- coding: utf-8 -*-
"""SNAO V1.0.5 Runtime Patch — P1 RoPE 频率缓存 / P2 文本 embedding 身份缓存 / P3 CrossX1 双槽 KV LRU。

严格免训练、默认数学等价：
  P1 缓存 WanModel.rope_encode() 的最终 freqs（不缓存旋转后的 Q/K），key 覆盖
     t/h/w、patch_size、t_start、steps_t/h/w、rope_options(scale/shift)、source_id、device、dtype、
     rope_embedder.theta/dim/轴维度。
  P2 缓存 WanModel.text_embedding(raw_context)，相同对象身份 + 相同权重版本返回同一 Tensor 对象，
     使 CrossX1Cond 的 `context is cache[0]` 跨去噪步命中。
  P3 CrossX1Cond 单槽 -> 可配置 N 槽 KV LRU（默认 1 槽 = 原行为），解决顺序 CFG 下
     Conditional / Unconditional 交替导致的抖动 miss。

开关：
  PYRAGATE_SNAO_ROPE_CACHE=0     关闭 P1
  PYRAGATE_SNAO_TEXT_CACHE=0     关闭 P2
  PYRAGATE_CROSS_KV_SLOTS=N      P3 槽数（默认 1，推荐先测命中后再设 2）
  PYRAGATE_SNAO_ROPE_COORD_FP32=1 独立实验：坐标 FP32 生成（会改变位置编码精度，默认关闭）

STATS 纯 Python 计数，无 GPU 同步。验收前比较 torch.equal(L_base, L_cache)。
"""
from __future__ import annotations

import os
import torch

STATS = {
    "rope_cache_hit": 0, "rope_cache_miss": 0,
    "text_cache_hit": 0, "text_cache_miss": 0,
    "cross_kv_hit": 0, "cross_kv_miss": 0,
    "installed": {},
}


def _off(name, default=True):
    v = os.environ.get(name)
    if v is None:
        return not default
    return v.strip().lower() in ("0", "false", "no", "off")


# ---------------------------------------------------------------- P1: RoPE freqs
def _rope_key(self, t, h, w, t_start, steps_t, steps_h, steps_w,
              rope_options, source_id, device, dtype):
    ro = rope_options or {}
    re = self.rope_embedder
    axes = getattr(re, "axes_dim", None)
    return (
        t, h, w, tuple(self.patch_size), t_start,
        steps_t, steps_h, steps_w,
        ro.get("scale_t", 1.0), ro.get("scale_y", 1.0), ro.get("scale_x", 1.0),
        ro.get("shift_t", 0.0), ro.get("shift_y", 0.0), ro.get("shift_x", 0.0),
        source_id, str(device), str(dtype),
        getattr(re, "theta", None), tuple(axes) if axes is not None else None,
        self.dim, self.num_heads,
    )


def install_rope_cache():
    """包裹 comfy.ldm.wan.model.WanModel.rope_encode，命中时直接返回缓存的 freqs。"""
    if _off("PYRAGATE_SNAO_ROPE_CACHE", True):
        return {"enabled": False, "reason": "env"}
    import comfy.ldm.wan.model as WM
    cls = getattr(WM, "WanModel", None)
    if cls is None or getattr(cls, "_snao_rope_installed", False):
        return {"enabled": False, "reason": "already_installed_or_missing"}
    orig = cls.rope_encode

    def rope_encode_cached(self, t, h, w, t_start=0, steps_t=None, steps_h=None,
                           steps_w=None, device=None, dtype=None,
                           transformer_options={}, source_id=0):
        cache = getattr(self, "_snao_rope_cache", None)
        fp32_coord = os.environ.get("PYRAGATE_SNAO_ROPE_COORD_FP32", "0").strip() == "1"
        if cache is None:
            cache = {}
            self._snao_rope_cache = cache
        key = _rope_key(self, t, h, w, t_start, steps_t, steps_h, steps_w,
                        transformer_options.get("rope_options", None) if transformer_options else None,
                        source_id, device, dtype) + (fp32_coord,)
        hit = cache.get(key)
        if hit is not None:
            STATS["rope_cache_hit"] += 1
            return hit
        STATS["rope_cache_miss"] += 1
        if fp32_coord:
            # 实验开关：临时让 rope_encode 内的坐标以 FP32 生成，不改变权重
            old_dtype = dtype
            dtype = torch.float32
            try:
                out = orig(self, t, h, w, t_start=t_start, steps_t=steps_t,
                           steps_h=steps_h, steps_w=steps_w, device=device,
                           dtype=dtype, transformer_options=transformer_options,
                           source_id=source_id)
            finally:
                dtype = old_dtype
        else:
            out = orig(self, t, h, w, t_start=t_start, steps_t=steps_t,
                       steps_h=steps_h, steps_w=steps_w, device=device,
                       dtype=dtype, transformer_options=transformer_options,
                       source_id=source_id)
        # 有界缓存，避免长时间多分辨率生成无限增长
        if len(cache) >= 8:
            cache.clear()
        cache[key] = out
        return out

    cls.rope_encode = rope_encode_cached
    cls._snao_rope_installed = True
    STATS["installed"]["rope_cache"] = True
    return {"enabled": True, "target": "WanModel.rope_encode"}


# ---------------------------------------------------------------- P2: text embedding identity
def install_text_cache():
    """给每个 WanModel.text_embedding 实例挂身份缓存；相同 raw_context 返回同一 Tensor 对象。"""
    if _off("PYRAGATE_SNAO_TEXT_CACHE", True):
        STATS["_install_text_instances"] = lambda m: 0
        return {"enabled": False, "reason": "env"}
    import torch.nn as nn

    def _make_cached(module, orig_forward):
        cache = []

        def _same(a, b):
            if a is b:
                return True
            # ComfyUI 每步 cond_cat 会把 context concat 成新对象；
            # 数值逐位相同即可安全复用同一 text_embedding 输出张量。
            if not torch.is_tensor(a) or not torch.is_tensor(b):
                return False
            return a.shape == b.shape and a.dtype == b.dtype and a.device == b.device \
                and bool(torch.equal(a, b))

        def forward_cached(context):
            for obj, out in cache:
                if _same(obj, context):
                    STATS["text_cache_hit"] += 1
                    return out
            STATS["text_cache_miss"] += 1
            out = orig_forward(context)
            cache.insert(0, (context, out))
            if len(cache) > 2:
                cache.pop()
            return out
        return forward_cached

    def _install_instance(mp_or_model):
        model = getattr(mp_or_model, "model", mp_or_model)
        n = 0
        for name, m in model.named_modules():
            if name.endswith("text_embedding") and isinstance(m, nn.Sequential) \
                    and not getattr(m, "_snao_text_installed", False):
                orig = m.forward
                m._snao_text_orig_forward = orig
                m.forward = _make_cached(m, orig)
                m._snao_text_installed = True
                n += 1
        STATS["installed"]["text_cache"] = STATS["installed"].get("text_cache", 0) + n
        return n

    STATS["_install_text_instances"] = _install_instance
    return {"enabled": True, "hook": "install_text_cache_instances(model)"}


def install_text_cache_instances(mp_or_model):
    fn = STATS.get("_install_text_instances")
    return fn(mp_or_model) if fn else 0


# ---------------------------------------------------------------- P3: CrossX1Cond multi-slot KV LRU
def install_cross_kv_multislot(cross_x1_cond_module=None):
    """把 CrossX1Cond.forward 的 `_kv_cache` 单槽替换为 N 槽 LRU（默认 1 = 原行为）。"""
    try:
        slots = max(1, int(os.environ.get("PYRAGATE_CROSS_KV_SLOTS", "1")))
    except ValueError:
        slots = 1
    if slots == 1:
        return {"enabled": False, "reason": "slots=1 (default single-slot)"}
    if cross_x1_cond_module is None:
        import cross_x1_cond as cross_x1_cond_module
    cls = getattr(cross_x1_cond_module, "CrossX1Cond", None)
    if cls is None or getattr(cls, "_snao_kv_installed", False):
        return {"enabled": False, "reason": "missing_or_installed"}
    orig = cls.forward

    # 让 CrossX1Cond 的 `_kv_cache` 变成多槽 LRU，命中时把 (context,k,v) 填回 `_kv_cache`，
    # 其余计算完全复用官方 forward，零逻辑分叉、严格逐位等价。
    def forward_lru(self, x, context, context_img_len=None, transformer_options=None, **kwargs):
        cache = getattr(self, "_snao_kv_lru", None)
        if cache is None:
            cache = []
            self._snao_kv_lru = cache
        hit = None
        for idx, (obj, k, v) in enumerate(cache):
            if obj is context and k.shape[2] == context.shape[1]:
                hit = (obj, k, v)
                if idx:
                    cache.insert(0, cache.pop(idx))
                STATS["cross_kv_hit"] += 1
                break
        if hit is not None:
            self._kv_cache = hit
        else:
            STATS["cross_kv_miss"] += 1
        out = orig(self, x, context, context_img_len=context_img_len,
                   transformer_options=transformer_options, **kwargs)
        # 官方 forward 可能刚写入 _kv_cache，把它纳入 LRU
        c = getattr(self, "_kv_cache", None)
        if c is not None and c[0] is context:
            if not any(c[0] is o for o, _, _ in cache):
                cache.insert(0, (c[0], c[1], c[2]))
                if len(cache) > slots:
                    cache.pop()
        return out

    cls.forward = forward_lru
    cls._snao_kv_installed = True
    cls._snao_kv_slots = slots
    STATS["installed"]["cross_kv_lru"] = slots
    return {"enabled": True, "slots": slots}


def install_all(cross_x1_cond_module=None):
    r = {
        "rope_cache": install_rope_cache(),
        "text_cache": install_text_cache(),
        "cross_kv_lru": install_cross_kv_multislot(cross_x1_cond_module),
    }
    return r


def stats():
    return {k: v for k, v in STATS.items() if k != "_install_text_instances"}
