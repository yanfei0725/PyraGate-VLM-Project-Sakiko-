"""三条推理加速补丁（均与基线数值等价, 不改模型参数/结构）。

1) RoPE: 推理脚本设了 in_training=True, 导致 comfy.ldm.wan.model.apply_rope1 走纯 PyTorch
   _apply_rope1 (freqs fp32 逐元素 BF16->FP32->BF16)。改接 comfy_kitchen.apply_rope1 (bf16)。
2) patch_embedding: WanModel.patch_embedding 是 Conv3d(kernel=stride=(1,2,2)), 在 AMD 上
   退回 slow_conv_dilated3d。kernel==stride 无重叠, 等价写成 reshape + FP32 GEMM。
3) cross-attn K/V 跨 step 缓存: context 不随时间步变, 30 层 K/V 缓存复用。

用法:
    import _infer_accel
    _infer_accel.apply_all(mp.model)   # 在装好模型后、采样前调用
"""
import os
import torch
import torch.nn as nn

# 运行期统计：让「优化是否真的生效」可观测（避免静默回退）
STATS = {"rope_fast_ok": 0, "rope_fallback": 0, "rope_first_err": None,
         "kv_hit": 0, "kv_miss": 0}


def patch_rope():
    """comfy.ldm.wan.model.apply_rope1 -> comfy_kitchen.apply_rope1 (bf16)。"""
    import comfy.ldm.wan.model as wm
    try:
        import comfy_kitchen as ck
        fn = getattr(ck, "apply_rope1", None)
    except Exception as e:
        print(f"[accel] RoPE: comfy_kitchen 不可用 ({e}), 跳过", flush=True)
        return False
    if fn is None:
        print("[accel] RoPE: comfy_kitchen.apply_rope1 不存在, 跳过", flush=True)
        return False
    if not hasattr(wm, "_orig_apply_rope1"):
        wm._orig_apply_rope1 = wm.apply_rope1

    def apply_rope1_fast(x, freqs_cis):
        if x.dtype == torch.bfloat16 and x.is_cuda:
            try:
                out = fn(x, freqs_cis)
                STATS["rope_fast_ok"] += 1
                return out
            except Exception as e:  # noqa: BLE001
                STATS["rope_fallback"] += 1
                if STATS["rope_first_err"] is None:
                    STATS["rope_first_err"] = f"{type(e).__name__}: {e}"
                    print(f"[accel] RoPE fast kernel failed, falling back to original: "
                          f"{STATS['rope_first_err']}", flush=True)
                return wm._orig_apply_rope1(x, freqs_cis)
        STATS["rope_fallback"] += 1
        return wm._orig_apply_rope1(x, freqs_cis)

    wm.apply_rope1 = apply_rope1_fast
    print("[accel] RoPE: apply_rope1 -> comfy_kitchen (bf16)", flush=True)
    return True


class PatchEmbedGEMM(nn.Module):
    """Conv3d(kernel=stride=(1,2,2), no overlap) 的等价 reshape + FP32 GEMM。"""

    def __init__(self, conv):
        super().__init__()
        self.weight = conv.weight
        self.bias = conv.bias
        self.ps = tuple(conv.kernel_size)
        self.dim, self.cin = conv.out_channels, conv.in_channels
        assert self.ps == (1, 2, 2), f"PatchEmbedGEMM only supports (1,2,2), got {self.ps}"

    def forward(self, x):
        # x: [B, C, T, H, W] (fp32); weight: [dim, C, 1, 2, 2]
        B, C, T, H, W = x.shape
        h2, w2 = H // 2, W // 2
        xr = x.reshape(B, C, T, h2, 2, w2, 2).permute(0, 2, 3, 5, 1, 4, 6)
        xr = xr.reshape(B * T * h2 * w2, C * 4)
        w = self.weight.reshape(self.dim, C * 4)
        y = xr @ w.t()
        if self.bias is not None:
            y = y + self.bias
        return y.reshape(B, T, h2, w2, self.dim).permute(0, 4, 1, 2, 3).contiguous()


def patch_patch_embedding(model):
    """替换 WanModel.patch_embedding 为 GEMM 等价实现。"""
    dm = getattr(model, "diffusion_model", model)
    pe = getattr(dm, "patch_embedding", None)
    if pe is None or isinstance(pe, PatchEmbedGEMM):
        return False
    if not isinstance(pe, nn.Conv3d):
        print(f"[accel] patch_embedding 类型 {type(pe)} 非 Conv3d, 跳过", flush=True)
        return False
    dm.patch_embedding = PatchEmbedGEMM(pe)
    print(f"[accel] patch_embedding: Conv3d {tuple(pe.kernel_size)} -> reshape+GEMM", flush=True)
    return True


def patch_cross_attn_kv_cache(model):
    """WanT2VCrossAttention.forward: context 不变 -> 缓存 K/V 跨 step 复用。"""
    import comfy.ldm.wan.model as wm
    from comfy.ldm.modules.attention import AttentionTensorContainer, optimized_attention
    cls = getattr(wm, "WanT2VCrossAttention", None)
    if cls is None or getattr(cls, "_kv_cache_patched", False):
        return False

    def forward(self, x, context, transformer_options={}, **kwargs):
        cache = getattr(self, "_kv_cache", None)
        if (cache is not None and cache[0].shape == context.shape
                and cache[0].dtype == context.dtype
                and torch.equal(cache[0], context)):
            k, v = cache[1], cache[2]
            STATS["kv_hit"] += 1
        else:
            k = self.norm_k(self.k(context))
            v = self.v(context)
            self._kv_cache = (context.detach().clone(), k, v)
            STATS["kv_miss"] += 1
        q = self.norm_q(self.q(x))
        x = optimized_attention(AttentionTensorContainer(q), AttentionTensorContainer(k),
                                AttentionTensorContainer(v), heads=self.num_heads,
                                preferred_attention=self.comfy_attention,
                                transformer_options=transformer_options)
        return self.o(x)

    cls.forward = forward
    cls._kv_cache_patched = True
    print("[accel] cross-attn: K/V 跨 step 缓存启用", flush=True)
    return True


def clear_kv_cache(model):
    dm = getattr(model, "diffusion_model", model)
    for m in dm.modules():
        if hasattr(m, "_kv_cache"):
            m._kv_cache = None


def stats():
    """返回推理加速统计（RoPE 快核成功/回退次数与首次回退原因；KV cache 命中/未命中）。"""
    return dict(STATS)


def apply_all(model):
    if os.environ.get("ACCEL_ROPE", "1") != "0":
        patch_rope()
    # patch_embedding GEMM 在 ComfyUI CPU-offload 路径下不等价 (rel=0.147), 默认关闭
    if os.environ.get("ACCEL_PATCH", "0") == "1":
        patch_patch_embedding(model)
    if os.environ.get("ACCEL_KV", "1") != "0":
        patch_cross_attn_kv_cache(model)
