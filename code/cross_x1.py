# -*- coding: utf-8 -*-
"""Cross-X1：条件感知独立低秩投影 cross-attention 替换（30 层同构 WanT2VCrossAttention）。

按 12-26 Cross 蓝图 X1 + 12-28 实测（_doc_in/cross_x1_verdict.md）：
  - Q 走视频 x、K/V 走文本 context，各自独立 top-r SVD 热启（CPU float64）；
  - norm_q/norm_k/o/bias 继承教师冻结；无 RoPE；SDPA MATH 后端；
  - 推荐 r=922（26.45M/层，比教师 37.75M 省 ~30%），step-0 热启 unseen JVP 全 < 0.5；
  - forward 签名兼容 block 调用 cross_attn(norm3(x), context, context_img_len=..., transformer_options=...)。
"""
from __future__ import annotations
import copy
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.attention import sdpa_kernel, SDPBackend


class CrossX1(nn.Module):
    def __init__(self, t_ca, r=922, dtype=torch.bfloat16, device=None, init_sd=None):
        super().__init__()
        dev = device or next(t_ca.parameters()).device
        self.nh, self.hd = int(t_ca.num_heads), int(t_ca.head_dim)
        self.r = int(r)
        self.norm_q = copy.deepcopy(t_ca.norm_q).to(dev, dtype)
        self.norm_k = copy.deepcopy(t_ca.norm_k).to(dev, dtype)
        self.o = copy.deepcopy(t_ca.o).to(dev, dtype)
        # init_sd 给定（tuned ckpt 自包含全部参数）时跳过 3 次 CPU float64 SVD，
        # 仅建占位参数再 load_state_dict；norm 结构仍继承教师（eps 不在 state_dict 中）。
        for nm, lin in (("q", t_ca.q), ("k", t_ca.k), ("v", t_ca.v)):
            if init_sd is not None:
                bt = torch.empty(3072, device=dev, dtype=dtype)
                Vs = torch.empty((3072, r), device=dev, dtype=dtype)
                A = torch.empty((r, 3072), device=dev, dtype=dtype)
                setattr(self, "b_" + nm, nn.Parameter(bt))
                setattr(self, "Vs_" + nm, nn.Parameter(Vs))
                setattr(self, "A_" + nm, nn.Parameter(A))
            else:
                b = getattr(lin, "bias", None)
                bt = b.detach().clone().to(dev, dtype) if b is not None else torch.zeros(3072, device=dev, dtype=dtype)
                setattr(self, "b_" + nm, nn.Parameter(bt))
                W = lin.weight.detach().float().cpu().double()
                U, S, Vh = torch.linalg.svd(W, full_matrices=False)
                Vs = (Vh[:r].T * S[:r].unsqueeze(0)).float().to(dev, dtype)
                A = U[:, :r].T.float().to(dev, dtype)
                setattr(self, "Vs_" + nm, nn.Parameter(Vs))
                setattr(self, "A_" + nm, nn.Parameter(A))
        if init_sd is not None:
            self.load_state_dict(init_sd, strict=True)
        self.impl = "cross_x1"

    def param_count(self):
        return sum(p.numel() for p in self.parameters())

    def forward(self, x, context, context_img_len=None, transformer_options=None, **kwargs):
        b, s, d = x.shape
        m = context.shape[1]
        q = self.norm_q((x @ self.Vs_q) @ self.A_q + self.b_q).view(b, s, self.nh, self.hd).transpose(1, 2)
        k = self.norm_k((context @ self.Vs_k) @ self.A_k + self.b_k).view(b, m, self.nh, self.hd).transpose(1, 2)
        v = ((context @ self.Vs_v) @ self.A_v + self.b_v).view(b, m, self.nh, self.hd).transpose(1, 2)
        with sdpa_kernel(SDPBackend.MATH):
            y = F.scaled_dot_product_attention(q, k, v)
        return self.o(y.transpose(1, 2).contiguous().view(b, s, d))


def replace_model_cross_attn(mp, r=922, dtype=torch.bfloat16, layers=None):
    """把指定层（默认全 30 层）的 cross_attn 替换为 CrossX1；返回 (orig_dict, new_dict)。"""
    mods = dict(mp.model.named_modules())
    pref = "diffusion_model."
    if layers is None:
        layers = tuple(range(30))
    orig, new = {}, {}
    for li in layers:
        par = mods[f"{pref}blocks.{li}"]
        t_ca = par.cross_attn
        assert type(t_ca).__name__ == "WanT2VCrossAttention", f"L{li} unexpected {type(t_ca).__name__}"
        orig[li] = t_ca
        w = CrossX1(t_ca, r=r, dtype=dtype, device=next(t_ca.parameters()).device)
        par.cross_attn = w
        new[li] = w
    return orig, new


def restore_model_cross_attn(mp, orig):
    mods = dict(mp.model.named_modules())
    pref = "diffusion_model."
    for li, t_ca in orig.items():
        mods[f"{pref}blocks.{li}"].cross_attn = t_ca
