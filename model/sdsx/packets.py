"""类型化潜在信息包（Typed Latent Packets）。

方案 27s §二.3：通信不再是整片特征交换，而是 ``P_i=(z_i, tau_i, s_i, v_i, c_i)``：
  z 压缩内容 / tau 类型 / s 来源 / v 版本 / c 置信度。

实现上每类包是一组可学习 query 对源 token 做低秩 cross-attention：
  * 带宽 = slots x rank，与源 token 数无关（S coarse 336 / R fine 1344 可不等）；
  * 四类 query 共享同一份 K/V 投影，只多 4 组 query，参数量可控；
  * 置信度头输出 [B,K]，供事件路由、缓存失效和健康监控使用。
"""
from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Iterable, List, Optional, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import PACKET_ORDER


class PacketType(str, Enum):
    SEMANTIC = "semantic"
    GEOMETRY = "geometry"
    MOTION = "motion"
    UNCERTAINTY = "uncertainty"

    @classmethod
    def ordered(cls) -> tuple["PacketType", ...]:
        return tuple(cls(x) for x in PACKET_ORDER)

    @property
    def index(self) -> int:
        return PACKET_ORDER.index(self.value)


@dataclass
class TypedPacket:
    """一个方向、一类信息的压缩包。"""
    content: torch.Tensor          # [B, K, rank]
    confidence: torch.Tensor       # [B, K]
    ptype: PacketType
    source: str                    # "s" / "r"
    layer: int = 0
    version: float = 0.0

    def detach(self) -> "TypedPacket":
        return TypedPacket(self.content.detach(), self.confidence.detach(),
                           self.ptype, self.source, self.layer, self.version)

    def mean_content(self) -> torch.Tensor:
        return self.content.mean(dim=1)

    @property
    def batch(self) -> int:
        return int(self.content.shape[0])


class PacketCodec(nn.Module):
    """把一条流的 token 压成四类定长信息包。"""

    def __init__(self, src_dim: int, rank: int = 128, slots: int = 8,
                 heads: int = 4, n_types: int = len(PACKET_ORDER),
                 dropout: float = 0.0):
        super().__init__()
        self.src_dim = int(src_dim)
        self.rank = int(rank)
        self.slots = int(slots)
        h = max(1, min(int(heads), self.rank))
        while h > 1 and self.rank % h != 0:
            h -= 1
        self.heads = h
        self.dh = self.rank // h
        self.n_types = int(n_types)

        self.k_down = nn.Linear(self.src_dim, self.rank, bias=False)
        self.v_down = nn.Linear(self.src_dim, self.rank, bias=False)
        # 每类一组 query + 类型嵌入；小初始化，避免首步注意力过尖。
        self.q_bank = nn.Parameter(torch.randn(self.n_types, self.slots,
                                               self.rank) * 0.02)
        self.type_emb = nn.Parameter(torch.randn(self.n_types, self.rank) * 0.02)
        self.out_norm = nn.LayerNorm(self.rank)
        self.conf_head = nn.Sequential(
            nn.LayerNorm(self.rank),
            nn.Linear(self.rank, 1),
        )
        self.drop = nn.Dropout(float(dropout))

    def project_kv(self, src: torch.Tensor):
        B, N, _ = src.shape
        k = self.k_down(src).view(B, N, self.heads, self.dh).transpose(1, 2)
        v = self.v_down(src).view(B, N, self.heads, self.dh).transpose(1, 2)
        return k, v

    def encode_type(self, src: torch.Tensor, type_index: int,
                    k: Optional[torch.Tensor] = None,
                    v: Optional[torch.Tensor] = None) -> TypedPacket:
        B = src.shape[0]
        if k is None or v is None:
            k, v = self.project_kv(src)
        q = self.q_bank[type_index] + self.type_emb[type_index]
        q = q.view(1, self.slots, self.heads, self.dh).transpose(1, 2)
        q = q.expand(B, -1, -1, -1)
        # 手动 attention 以便同时拿到峰值权重（健康监控/因果收益要用）。
        scale = float(self.dh) ** -0.5
        scores = torch.matmul(q, k.transpose(-1, -2)) * scale
        attn = scores.softmax(dim=-1)
        agg = torch.matmul(attn, v)                       # [B,H,K,dh]
        content = agg.transpose(1, 2).reshape(B, self.slots, self.rank)
        content = self.drop(self.out_norm(content))
        conf = torch.sigmoid(self.conf_head(content).squeeze(-1))
        return TypedPacket(content=content, confidence=conf,
                           ptype=PacketType(PACKET_ORDER[type_index]),
                           source="", layer=0)

    def forward(self, src: torch.Tensor,
                types: Optional[Sequence[PacketType]] = None) -> List[TypedPacket]:
        k, v = self.project_kv(src)
        selected = list(types) if types is not None else list(PacketType.ordered())
        out: List[TypedPacket] = []
        for pt in selected:
            out.append(self.encode_type(src, pt.index, k, v))
        return out


def stack_packets(packets: Iterable[TypedPacket]) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """把同方向多类包拼成 [B, T, rank] 内容、[B, T] 置信度、[T] 类型 id。"""
    packets = list(packets)
    if not packets:
        raise ValueError("stack_packets: 空包列表")
    content = torch.cat([p.content for p in packets], dim=1)
    conf = torch.cat([p.confidence for p in packets], dim=1)
    type_ids = torch.cat([
        torch.full((p.content.shape[1],), p.ptype.index,
                   device=p.content.device, dtype=torch.long)
        for p in packets
    ])
    return content, conf, type_ids
