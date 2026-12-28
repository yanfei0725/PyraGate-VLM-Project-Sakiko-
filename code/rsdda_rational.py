# -*- coding: utf-8 -*-
"""RSDDA-X E2 位置 B：有界有理函数输出残差（忠实方案原文）。

方案原文（doc_49s.txt L176-185 / L346-352）：
  R_i(H_i) = H_i + gamma_i * (a0 + a1*H_i + a2*H_i^2) / (1 + b1*|H_i| + b2*H_i^2)
  - 系数按头组共享（低阶有理函数，避免参数爆炸）；
  - gamma 采用小幅度或零初始化残差系数；
  - 分母严格远离零、控制输出幅度、BF16 数值稳定；
  - 第一阶段不替换 Softmax，只放在输出变换位置。

实现约定：
  - 24 头分为 G 组（默认 G=4，每组 6 头）；每组共享一组 128 通道的
    a0,a1,a2,b1,b2（低阶、通道维 128，参数量 G*5*HD=2560/层）。
  - b1,b2 经 softplus 映射到 [0,+inf) -> 分母 = 1 + b1|H| + b2 H^2 >= 1，
    严格远离零，BF16 下不会除零/爆炸。
  - gamma 为 FP32 标量（按组），零初始化 -> step-0 输出 = H 逐位透传；
    同时避免 bf16 零初值门控下溢。训练时先 unlock gamma 再学 a/b。
  - 可替换 E1' 载体的 _IntraHead（drop-in），保持 o0 [B,S,24,128] 形状。
"""
from __future__ import annotations
import torch
import torch.nn as nn
import torch.nn.functional as F

NH = 24
HD = 128
GROUPS = 4
GROUP_SIZE = NH // GROUPS   # 6


class BoundedRationalHead(nn.Module):
    """分组共享低阶有界有理函数输出残差：H + gamma * num/den，分母 >= 1。"""
    def __init__(self, hid=None, groups=GROUPS, hd=HD):
        super().__init__()
        assert NH % groups == 0
        self.groups = groups
        self.hd = hd
        # 每组共享 5 x hd 低阶系数；a 类可正可负，b 类经 softplus 保证非负
        self.a0 = nn.Parameter(torch.zeros(groups, hd))
        self.a1 = nn.Parameter(torch.zeros(groups, hd))
        self.a2 = nn.Parameter(torch.zeros(groups, hd))
        self.b1_raw = nn.Parameter(torch.zeros(groups, hd))
        self.b2_raw = nn.Parameter(torch.zeros(groups, hd))
        # gamma 按组，FP32（不随 bf16 降级），零初值 -> step-0 恒等
        self.gamma = nn.Parameter(torch.zeros(groups, dtype=torch.float32), requires_grad=True)

    def denominator_min(self):
        """分母理论下界（b1,b2>=0 -> >=1）。"""
        return 1.0

    def forward(self, o):
        # o: [B,S,24,HD]
        b, s, nh, hd = o.shape
        assert nh == NH and hd == self.hd
        g = self.groups
        gs = nh // g
        # 拆成 [B,S,G,gs,HD]，系数广播到组内各头
        x = o.reshape(b, s, g, gs, hd)
        a0 = self.a0.to(o.dtype).view(1, 1, g, 1, hd)
        a1 = self.a1.to(o.dtype).view(1, 1, g, 1, hd)
        a2 = self.a2.to(o.dtype).view(1, 1, g, 1, hd)
        b1 = F.softplus(self.b1_raw.to(o.dtype)).view(1, 1, g, 1, hd)
        b2 = F.softplus(self.b2_raw.to(o.dtype)).view(1, 1, g, 1, hd)
        x2 = x * x
        num = a0 + a1 * x + a2 * x2
        den = 1.0 + b1 * x.abs() + b2 * x2   # >= 1，严格远离零
        r = num / den
        gam = self.gamma.to(o.dtype).view(1, 1, g, 1, 1)
        out = x + gam * r
        return out.reshape(b, s, nh, hd)


class RSDDARationalHead(nn.Module):
    """E2 位置 B：原生输出 + 有界有理函数残差；gamma 零初值 -> step-0 逐位透传。"""
    def __init__(self, orig_attn, groups=GROUPS, gate=1.0):
        super().__init__()
        self.orig = orig_attn
        self.rational = BoundedRationalHead(groups=groups)
        self.gate = torch.nn.Parameter(torch.tensor(float(gate), dtype=torch.float32), requires_grad=False)
        self.impl = "rsdda_rational_B"
        p0 = next(orig_attn.parameters())
        self.rational.to(device=p0.device, dtype=p0.dtype)
        # gamma 保持 FP32
        self.rational.gamma.data = self.rational.gamma.data.to(p0.device)
        self.gate.data = self.gate.data.to(p0.device)

    def delta(self, o0):
        b, s, d = o0.shape
        assert d == NH * HD
        o = o0.view(b, s, NH, HD)
        inc = self.rational(o) - o
        return inc.reshape(b, s, d) * self.gate.to(o0.dtype)

    def forward(self, x, freqs, transformer_options={}):
        o0 = self.orig(x, freqs, transformer_options)
        return o0 + self.delta(o0)
