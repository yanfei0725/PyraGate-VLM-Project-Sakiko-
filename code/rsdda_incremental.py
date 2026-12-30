# -*- coding: utf-8 -*-
"""RSDDA-X E1' 增量旁挂 Head Operator（step-0 逐位透传，保持 24x128 原结构）。

E1 实验已否决一切离线减头 / 降 head_dim / 权重替换（见 _doc_in/rsdda_e1_verdict.md）：
  32Q/8KV、24Q/8KV、仅降 head_dim 三条路线在跨噪声阶段 step11 全部失败，
  而 24x128 全复制 Golden Control 通过。根因是低「权重」有效秩不等于头可合并
  （跨头余弦 0.03），且 GQA / 降维破坏 Q-KV 配对与 RoPE 量纲。

因此 E1' 不再改动教师注意力的任何计算路径，改为在原生输出 o0 [B,S,3072] 上
旁挂三个层次的增量（o0 天然可按 [B,S,24,128] 还原头结构，统一 27 ASP + 3 NAT）：

  1. 头内部 (intra-head)：每头共享的轻量通道非线性（有理风格 MLP），
     输出投影零初始化 -> step-0 严格恒等。
  2. 头之间 (inter-head)：可分解虚拟头基 U[24,r]@V[r,24] 做跨头低秩混合，
     输出零初始化 -> step-0 严格恒等。对应方案「Virtual Heads + 结构化传播」。
  3. 域之间 (cross-domain)：沿序列维的 depthwise 时间/空间耦合
     （E0 实测跨帧占比 0.57-0.87 主导），输出零初始化 -> step-0 严格恒等。

设计硬约束：
  - 包装原 self_attn，不拷贝/不重写其 QKVO/RoPE/SDPA，逐位继承教师前向。
  - 三分支输出层零初始化，全局 gate 为 FP32 标量（默认 1.0）；
    step-0 输出 = orig_out + 1.0 * (0 + 0 + 0) = orig_out，max_diff == 0。
  - 可回滚：去掉包装器即恢复原层；可真接线：训练/校准逐步打开分支权重。
  - gate 为 FP32，避免 bf16 零初值门控下溢；PROBE 提供梯度连通性自检。
"""
from __future__ import annotations
import torch
import torch.nn as nn
import torch.nn.functional as F

NH = 24
HD = 128
DIM = NH * HD   # 3072


class _IntraHead(nn.Module):
    """每头共享的通道非线性（有理风格）：Linear(HD->r) -> tanh -> Linear(r->HD)，末层零初始化。"""
    def __init__(self, hid=32):
        super().__init__()
        self.fc1 = nn.Linear(HD, hid)
        self.fc2 = nn.Linear(hid, HD)
        nn.init.zeros_(self.fc2.weight)
        nn.init.zeros_(self.fc2.bias)

    def forward(self, o):
        # o: [B,S,24,128]
        h = torch.tanh(self.fc1(o))
        return self.fc2(h)


class _InterHead(nn.Module):
    """可分解虚拟头基：跨 24 头低秩混合，末层零初始化。"""
    def __init__(self, r=8):
        super().__init__()
        self.U = nn.Parameter(torch.empty(NH, r))
        self.V = nn.Parameter(torch.empty(r, NH))
        nn.init.normal_(self.U, std=0.02)
        nn.init.zeros_(self.V)   # 零初始化 V -> M=V^T@U^T = 0

    def forward(self, o):
        # o: [B,S,24,128]; M[24,24]
        M = self.V.t() @ self.U.t()
        # [B,S,24,128] x [24,24]^T -> 沿头维混合
        return torch.einsum("bshd,jh->bsjd", o, M)


class _CrossDomain(nn.Module):
    """沿序列维的 depthwise 时间耦合（跨帧主导），输出层零初始化。"""
    def __init__(self, k=3):
        super().__init__()
        self.dw = nn.Conv1d(DIM, DIM, kernel_size=k, padding=k // 2, groups=DIM, bias=False)
        nn.init.zeros_(self.dw.weight)

    def forward(self, o):
        # o: [B,S,24,128] -> [B,S,DIM] -> conv -> [B,S,24,128]
        b, s = o.shape[:2]
        flat = o.reshape(b, s, DIM).transpose(1, 2)
        out = self.dw(flat).transpose(1, 2)
        return out.reshape(b, s, NH, HD)


class RSDDAIncrementalHead(nn.Module):
    """step-0 逐位透传的三层次旁挂增量 Head Operator，签名兼容 WanAttentionBlock。"""

    def __init__(self, orig_attn, intra_hid=32, inter_r=8, domain_k=3, gate=1.0):
        super().__init__()
        self.orig = orig_attn
        self.intra = _IntraHead(intra_hid)
        self.inter = _InterHead(inter_r)
        self.domain = _CrossDomain(domain_k)
        # 全局门控保持 FP32，禁止 bf16 参数
        self.gate = torch.nn.Parameter(torch.tensor(float(gate), dtype=torch.float32), requires_grad=False)
        self.impl = "rsdda_incremental"
        # 随原层设备/dtype 对齐；gate 保持 FP32
        p0 = next(orig_attn.parameters())
        self.intra.to(device=p0.device, dtype=p0.dtype)
        self.inter.to(device=p0.device, dtype=p0.dtype)
        self.domain.to(device=p0.device, dtype=p0.dtype)
        self.gate.data = self.gate.data.to(p0.device)

    def delta(self, o0):
        b, s, d = o0.shape
        assert d == DIM, f"expect {DIM}, got {d}"
        o = o0.view(b, s, NH, HD)
        inc = self.intra(o) + self.inter(o) + self.domain(o)
        return inc.reshape(b, s, DIM) * self.gate.to(o0.dtype)

    def forward(self, x, freqs, transformer_options={}):
        o0 = self.orig(x, freqs, transformer_options)
        return o0 + self.delta(o0)

    def extra_repr(self):
        return f"intra+inter+domain, gate={float(self.gate):.3f}"


def wrap_model_attentions(mp, layers, **kwargs):
    """把指定层的 self_attn 包装为 RSDDAIncrementalHead（幂等，可回滚）。"""
    mods = dict(mp.model.named_modules())
    wrapped = {}
    for li in layers:
        key = f"diffusion_model.blocks.{li}.self_attn"
        att = mods[key]
        if isinstance(att, RSDDAIncrementalHead):
            wrapped[li] = att
            continue
        par = dict(mp.model.named_modules())[f"diffusion_model.blocks.{li}"]
        w = RSDDAIncrementalHead(att, **kwargs)
        setattr(par, "self_attn", w)
        wrapped[li] = w
    return wrapped


def unwrap_model_attentions(mp, layers):
    """回滚：还原被包装的原 self_attn。"""
    mods = dict(mp.model.named_modules())
    for li in layers:
        par = mods[f"diffusion_model.blocks.{li}"]
        att = par.self_attn
        if isinstance(att, RSDDAIncrementalHead):
            setattr(par, "self_attn", att.orig)
