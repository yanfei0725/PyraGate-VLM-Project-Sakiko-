# -*- coding: utf-8 -*-
"""SDS ↔ HWM 直连适配器（2026-12-02）。

审计结论：当前 HWM 只能经 `ASTSceneInject` **间接**进主干，而该路径会把
场景槽池化成一个向量再按 batch 广播——关系边和对象身份在这条路上丢了。
方案要求的世界状态是"共享状态"，不是"池化摘要"，所以补一条直连。

设计：
- 输入直接吃 `WorldStateEncoding`（states [B,N,54] / mask [B,N] / relations
  [B,N,N] / camera [B,3] / event [B,E]），不经过 CompiledScene 往返；
- mask 感知池化（只对有效对象求和），不把 padding 当对象；
- 输出 S/R 双链增量 + 一个条件向量，末层零初始化，`gate=tanh(0)=0`
  → 接入后 step0 严格恒等，旧 ckpt 可热加载（新增 key 走 strict=False）；
- 不做 in-place，不改输入张量。

用法::

    bridge = SDSHWMBridge(s_dim=128, r_dim=128)
    d_s, d_r = bridge(enc)                 # [B,128], [B,128]
    s_tok = s_tok + d_s.unsqueeze(1)
"""

from __future__ import annotations

import os
from typing import Any, Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

__all__ = ["SDSHWMBridge", "encode_state_summary"]

STATE_DIM = 54   # 与 model_hwm/world_state.STATE_DIM 一致（id16+geom6+depth2+pose3+vel2+app16+rel8+conf1）


def encode_state_summary(enc: Any, hidden: int) -> Tuple[torch.Tensor, torch.Tensor]:
    """mask 感知池化：返回 (summary [B,STATE_DIM], coverage [B,1])。

    为什么不用 `states.mean(dim=1)`：padding 槽是 0，直接均值会把真实状态
    按 batch 内对象数稀释；对象数不同的样本会得到不同尺度，破坏一致性。
    """
    states = getattr(enc, "states", None)
    if states is None:
        raise ValueError("WorldStateEncoding.states is required")
    if states.dim() != 3:
        raise ValueError(f"states must be [B,N,D], got {tuple(states.shape)}")
    mask = getattr(enc, "mask", None)
    if mask is None:
        mask = torch.ones(states.shape[:2], dtype=states.dtype, device=states.device)
    if mask.dim() == 3:
        mask = mask.squeeze(-1)
    if mask.shape != states.shape[:2]:
        raise ValueError(
            f"mask {tuple(mask.shape)} must match states[:2] {tuple(states.shape[:2])}")
    m = mask.to(states.dtype).unsqueeze(-1)
    denom = m.sum(dim=1).clamp(min=1.0)
    summary = (states * m).sum(dim=1) / denom           # [B,D]
    coverage = denom / max(1, states.shape[1])          # [B,1]
    return summary, coverage


class SDSHWMBridge(nn.Module):
    """世界状态 → SDS 双链的直连投影。

    Args:
        s_dim / r_dim: SDS 双链条宽。
        state_dim: 状态向量宽度（默认 54）。
        hidden: 内部隐层宽度。
        rank: 共享 trunk 低秩宽度。
        zero_init: 出口零初始化（默认 True，保证 step0 恒等）。
    """

    def __init__(self, s_dim: int, r_dim: int, state_dim: int = STATE_DIM,
                 hidden: int = 128, rank: int = 64,
                 zero_init: bool = True) -> None:
        super().__init__()
        if min(s_dim, r_dim, state_dim, hidden, rank) <= 0:
            raise ValueError("all dims must be positive")
        self.s_dim = int(s_dim)
        self.r_dim = int(r_dim)
        self.state_dim = int(state_dim)
        self.hidden = int(hidden)
        self.rank = int(rank)

        # 状态 + 覆盖率（1 维）+ 相机（3 维）+ 事件（8 维 one-hot/进度近似）
        in_dim = self.state_dim + 1 + 3 + 8
        self.trunk = nn.Sequential(
            nn.Linear(in_dim, hidden), nn.SiLU(),
            nn.Linear(hidden, rank), nn.SiLU(),
        )
        self.norm = nn.LayerNorm(rank)
        self.to_s = nn.Linear(rank, s_dim)
        self.to_r = nn.Linear(rank, r_dim)
        # 显式门：2026-12-03 从 0.0 改成 1e-2。
        # 原实现 gate=tanh(0)=0 且 to_s/to_r 零初始化 → 双零：
        # dL/dgate = dL/dd_s · to_s(h) · (1-tanh²)，而 to_s(h)≡0；
        # dL/d(to_s.weight) = dL/dd_s · g · h，而 g≡0。
        # 两边互为对方的零点，模块永久死锁（实测 56 张量从 step2000 起 bit 级不变）。
        # 保留出口零初始化 → step0 仍严格恒等；门给 1e-2 → 出口立刻有梯度。
        self.gate = nn.Parameter(torch.tensor(1e-2))
        if zero_init:
            for head in (self.to_s, self.to_r):
                nn.init.zeros_(head.weight)
                nn.init.zeros_(head.bias)
        # G9：双出口共享 h，合并为单次投影；零张量按 (B,device,dtype) 缓存。
        # G9_SDS_FUSE=0 回滚。以上参数名/key 均不变。
        self._fuse = str(os.environ.get("G9_SDS_FUSE", "1")).strip().lower() \
            not in ("0", "false", "no", "off")
        self._zero_cache: dict = {}
        self._last: Dict[str, Any] = {}

    def _zeros(self, b: int, tail: tuple, dev, dt) -> torch.Tensor:
        key = (b, tuple(tail), str(dev), str(dt))
        t = self._zero_cache.get(key)
        if t is None:
            t = torch.zeros(b, *tail, device=dev, dtype=dt)
            self._zero_cache[key] = t
        return t

    def forward(self, enc: Any) -> Tuple[torch.Tensor, torch.Tensor]:
        summary, coverage = encode_state_summary(enc, self.hidden)
        b = summary.shape[0]
        dev, dt = summary.device, self.trunk[0].weight.dtype

        camera = getattr(enc, "camera", None)
        if camera is None:
            camera = self._zeros(b, (3,), dev, dt)
        else:
            camera = camera.reshape(b, -1)[:, :3].to(device=dev, dtype=dt)

        event = getattr(enc, "event", None)
        if event is None:
            event = self._zeros(b, (8,), dev, dt)
        else:
            event = event.reshape(b, -1).to(device=dev, dtype=dt)
            if event.shape[-1] < 8:
                event = torch.cat(
                    [event, torch.zeros(b, 8 - event.shape[-1], device=dev, dtype=dt)], -1)
            else:
                event = event[:, :8]

        x = torch.cat([summary.to(device=dev, dtype=dt),
                       coverage.to(device=dev, dtype=dt), camera, event], dim=-1)
        if x.shape[-1] != self.trunk[0].in_features:
            raise ValueError(
                f"bridge input {x.shape[-1]} != expected {self.trunk[0].in_features}")

        h = self.norm(self.trunk(x))
        g = torch.tanh(self.gate).to(dt)
        if self._fuse:
            w = torch.cat([self.to_s.weight, self.to_r.weight], dim=0)
            bb = torch.cat([self.to_s.bias, self.to_r.bias], dim=0)
            d = F.linear(h, w, bb)
            d_s = d[..., :self.s_dim] * g
            d_r = d[..., self.s_dim:] * g
        else:
            d_s = self.to_s(h) * g
            d_r = self.to_r(h) * g
        if self.training:
            with torch.no_grad():
                self._last = {
                    "gate": float(g.detach()),
                    "coverage_mean": float(coverage.float().mean()),
                    "coverage_min": float(coverage.float().min()),
                    "d_s_norm": float(d_s.float().norm(dim=-1).mean()),
                    "d_r_norm": float(d_r.float().norm(dim=-1).mean()),
                }
        return d_s, d_r

    def diagnostics(self) -> Dict[str, Any]:
        out = dict(self._last)
        out["state_dim"] = self.state_dim
        out["zero_gate"] = bool(abs(float(torch.tanh(self.gate.detach()))) < 1e-6)
        return out
