# -*- coding: utf-8 -*-
"""Cross-X1-Cond：在 X1 之上叠加「条件感知投影」（D 项，单变量增量，可回滚）。

12-26 Cross 蓝图「条件感知独立投影」的最小忠实实现：
  - 文本 context 的全局语义摘要 s = mean(context) in R^d；
  - 由 s 经低秩 MLP 生成逐通道的 V 增益门控 m = 1 + tanh(gate) * W2(silu(W1 s))，
    乘到 V 侧投影输出上，实现「按 prompt 语义动态调制文本值注入」；
  - gate 为 FP32 标量、初值 0 -> step-0 严格等价于 X1（逐位透传、可回滚）；
  - 仅 ~ d*rank + rank*d = 2*3072*64 ≈ 0.39M 参/层。
对标 Comp-Attn(ICML26) SCI+LAM / DiT-ST 的条件感知思想，但不改 X1 的独立 SVD 结构。

V1.0.1 Native Fusion 推理优化（零新增参数，不改变模型函数，可回滚）：
  1. 消除 float(self.gate.item()) GPU→CPU 同步：gate 冻结且 30 层共享，
     在 __init__/装配时一次性缓存 _gate_is_zero (Python bool)，forward 内用张量
     self.gate 直接参与运算，全程无 .item() 同步。
  2. cross-attn 的 K/V 只依赖 context（跨采样步不变）-> 按 context 对象身份缓存复用，
     `is` 判断无同步，不复制 context。
  3. SDPA 去掉强制 SDPBackend.MATH，改 chunked-q + 默认后端（gfx1100 上比 MATH 快 ~31×，
     分块控显存不 OOM）。回滚：PYRAGATE_CROSS_MATH=1 恢复 MATH 全量；
     PYRAGATE_CROSS_CHUNK=N 调分块；PYRAGATE_CROSS_KV=0 关闭 K/V 缓存。
"""
from __future__ import annotations
import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.attention import sdpa_kernel, SDPBackend
from cross_x1 import CrossX1

# 轻量缓存命中统计（纯 Python 计数，无 GPU 同步，不参与计算）
_CACHE_STATS = {"kv_hit": 0, "kv_miss": 0, "mod_hit": 0, "mod_miss": 0}


def cache_stats():
    """返回 K/V 缓存与条件调制缓存的累计命中/未命中计数。"""
    return dict(_CACHE_STATS)


class CrossX1Cond(nn.Module):
    def __init__(self, x1: CrossX1, rank=64, dtype=torch.float32):
        super().__init__()
        self.x1 = x1
        d = 3072
        self.w1 = nn.Linear(d, rank, bias=False).to(x1.Vs_q.device, dtype)
        self.w2 = nn.Linear(rank, d, bias=False).to(x1.Vs_q.device, dtype)
        nn.init.normal_(self.w1.weight, std=0.02)
        nn.init.zeros_(self.w2.weight)   # step-0 m=1
        self.gate = nn.Parameter(torch.tensor(0.0, dtype=torch.float32, device=x1.Vs_q.device),
                                 requires_grad=False)
        self.impl = "cross_x1_cond"
        self._gate_is_zero = True  # 装配后由 set_gate 同步（一次 .item()）
        self.layer_id = -1         # V1.1/P3：装配期绑定层号，读共享分层系数

    @torch.no_grad()
    def set_gate(self, value):
        """装配期一次性写入共享 gate 并缓存是否为零（仅此处一次 .item()）。"""
        self.gate.copy_(torch.as_tensor(value, dtype=torch.float32, device=self.gate.device))
        self._gate_is_zero = bool(float(self.gate.item()) == 0.0)

    def param_count(self):
        return sum(p.numel() for n, p in self.named_parameters()
                   if not n.startswith("x1.") and p.numel() > 1)

    def forward(self, x, context, context_img_len=None, transformer_options=None, **kwargs):
        b, s, d = x.shape
        m = context.shape[1]
        q = self.x1.norm_q((x @ self.x1.Vs_q) @ self.x1.A_q + self.x1.b_q).view(b, s, self.x1.nh, self.x1.hd).transpose(1, 2)
        use_kv = os.environ.get("PYRAGATE_CROSS_KV", "1") != "0"
        cache = getattr(self, "_kv_cache", None) if use_kv else None
        # K/V 只依赖 context；用对象身份 is 判断（无 GPU→CPU 同步），不复制 context
        if cache is not None and cache[0] is context and cache[1].shape[2] == m:
            # k 已 transpose 为 [b, nh, m, hd]，序列长在 dim=2（V1.0.1/1.0.2 误判 shape[1]=nh
            # 导致缓存从未命中，实测 kv_hit=0/kv_miss=1440）
            k, v = cache[1], cache[2]
            _CACHE_STATS["kv_hit"] += 1
        else:
            k = self.x1.norm_k((context @ self.x1.Vs_k) @ self.x1.A_k + self.x1.b_k).view(b, m, self.x1.nh, self.x1.hd).transpose(1, 2)
            v = ((context @ self.x1.Vs_v) @ self.x1.A_v + self.x1.b_v).view(b, m, self.x1.nh, self.x1.hd)
            if use_kv:
                self._kv_cache = (context, k, v)
            _CACHE_STATS["kv_miss"] += 1
        # 无 GPU→CPU 同步：gate 用张量直接参与运算，不依赖装配期缓存
        # （FAGCC gate=0.1 恒非零，本就必须计算 mod；gate=0 时 0*mod=0 亦恒等，数学恒正确）
        # 条件调制 mod = tanh(W2(silu(W1 mean(context)))) 只依赖 context 与共享的 w1/w2/gate；
        # 30 层共享同一套权重，同一次前向/同一采样步内 30 层重复计算 30 次。
        # 缓存在 w1 对象上（按 context 对象身份 is 判定，无同步、不复制 context）：
        # 共享权重时 30 层共用一次计算，跨采样步 context 不变时复用同一结果。
        # 回滚：PYRAGATE_CROSS_MOD_CACHE=0
        use_mod = os.environ.get("PYRAGATE_CROSS_MOD_CACHE", "1") != "0"
        w1 = self.w1
        mc = getattr(w1, "_mod_cache", None) if use_mod else None
        if mc is not None and mc[0] is context and mc[1].shape[0] == b:
            mod = mc[1]
            _CACHE_STATS["mod_hit"] += 1
        else:
            cs = context.mean(dim=1).to(w1.weight.dtype)                  # [B,d]
            mod = torch.tanh(self.w2(F.silu(w1(cs))))                     # [B,d]
            if use_mod:
                w1._mod_cache = (context, mod)
            _CACHE_STATS["mod_miss"] += 1
        # V1.1/P3 Vera 分层身份读取：共享路由器给出逐层系数 alpha_l，调制 mod 强度；
        # alpha_l=0（默认）时 layer_scale=1 -> 与原式逐位等价，零新增可训练参数。
        layer_scale = 1.0
        if 0 <= self.layer_id < 30:
            try:
                import multi_ref as _MR
                if _MR.SIDE.enabled:
                    layer_scale = 1.0 + float(_MR.SIDE.layer_coeff[self.layer_id])
            except Exception:
                pass
        v = v * (1.0 + layer_scale * self.gate.to(v.dtype) * mod.to(v.dtype)).view(b, 1, self.x1.nh, self.x1.hd)
        v = v.transpose(1, 2)
        force_math = os.environ.get("PYRAGATE_CROSS_MATH", "0") == "1"
        chunk = int(os.environ.get("PYRAGATE_CROSS_CHUNK", "4096"))
        def _sdpa(qi):
            if force_math:
                with sdpa_kernel(SDPBackend.MATH):
                    return F.scaled_dot_product_attention(qi, k, v)
            return F.scaled_dot_product_attention(qi, k, v)
        if s > chunk:
            outs = [_sdpa(q[:, :, i:i + chunk, :]) for i in range(0, s, chunk)]
            y = torch.cat(outs, dim=2)
        else:
            y = _sdpa(q)
        return self.x1.o(y.transpose(1, 2).contiguous().view(b, s, d))
