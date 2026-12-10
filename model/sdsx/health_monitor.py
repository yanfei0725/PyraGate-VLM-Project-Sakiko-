"""通信故障自诊断（Communication Health Monitor）。

方案 27s §八：不要等训练几百步后才发现某条流被饿死。监控：
  * 双向实际有效传输量（权重 x 包范数）；
  * 队列等待（来自 FairCreditScheduler）；
  * 包命中/失效（来自 VersionedStateCache）；
  * 压缩前后有效秩（稳定秩占比）；
  * 接收端敏感性（注意力峰值）；
  * 结构信息保留率（源摘要与接收端增量的余弦）；
  * 各流梯度范数（外部 record_grad 注入）；
  * 通信成本占比（外部注入，或按包 token 数估算）。

报警：
  P0 Stream Starvation  连续 N 个周期零有效传输
  P1 Communication Waste 大量包被发送但接收端峰值极低
  P1 Information Collapse 包有效秩占比持续过低
触发后只报告，不自动放大 Gate/辅助 Loss/预算（方案明确禁止）。
"""
from __future__ import annotations

from collections import defaultdict
from typing import Dict, Optional

import torch

from .packets import PacketType, TypedPacket


def _stable_rank_ratio(x: torch.Tensor) -> float:
    """稳定秩 ||X||_F^2 / ||X||_2^2，再除以 min(rows, cols) 归一到 (0,1]。"""
    if x is None or x.numel() == 0:
        return 0.0
    m = x.detach().float().reshape(-1, x.shape[-1])
    if m.shape[0] < 2:
        return 0.0
    try:
        s = torch.linalg.svdvals(m)
    except Exception:
        return 0.0
    denom = float((s.pow(2).sum()) + 1e-12)
    stable = float(s.sum().pow(2)) / denom
    return float(stable / max(1, min(m.shape)))


class CommunicationHealthMonitor:
    def __init__(self, directions=("s2r", "r2s"),
                 starve_patience: int = 8, waste_peak: float = 0.10,
                 waste_ratio: float = 0.80,
                 collapse_rank_ratio: float = 0.25):
        self.directions = tuple(directions)
        self.starve_patience = int(starve_patience)
        self.waste_peak = float(waste_peak)
        self.waste_ratio = float(waste_ratio)
        self.collapse_rank_ratio = float(collapse_rank_ratio)
        self.reset()

    def reset(self) -> None:
        self.sent = defaultdict(int)
        self.cache_hits = defaultdict(int)
        self.cache_misses = defaultdict(int)
        self.zero_streak = {d: 0 for d in self.directions}
        self.transfer = {d: 0.0 for d in self.directions}
        self.weight_sum = {d: 0.0 for d in self.directions}
        self.count = {d: 0 for d in self.directions}
        self.peaks = {d: [] for d in self.directions}
        self.rank_ratios = {d: [] for d in self.directions}
        self.retention = {d: [] for d in self.directions}
        self.grad_norm = {d: 0.0 for d in self.directions}
        self.by_type = defaultdict(lambda: {"sent": 0, "peak": [], "rank": []})
        self.cost_ratio = 0.0

    def record(self, direction: str, packet: TypedPacket, weight: float,
               attn_peak: float, cache_hit: bool = False,
               receiver_delta: Optional[torch.Tensor] = None) -> None:
        d = str(direction)
        w = float(weight)
        self.count[d] += 1
        self.weight_sum[d] += w
        norm = float(packet.content.detach().float().norm(dim=-1).mean())
        self.transfer[d] += w * norm
        if cache_hit:
            self.cache_hits[d] += 1
        else:
            self.cache_misses[d] += 1
        if w <= 1e-6:
            self.zero_streak[d] += 1
        else:
            self.zero_streak[d] = 0
        self.peaks[d].append(float(attn_peak))
        rr = _stable_rank_ratio(packet.content)
        self.rank_ratios[d].append(rr)
        if receiver_delta is not None and receiver_delta.numel() > 0:
            a = packet.mean_content().detach().float().reshape(-1)
            b = receiver_delta.detach().float().reshape(-1)
            n = min(a.numel(), b.numel())
            if n > 1:
                cos = torch.nn.functional.cosine_similarity(
                    a[:n].unsqueeze(0), b[:n].unsqueeze(0)).item()
                self.retention[d].append(float(cos))
        t = self.by_type[packet.ptype.value]
        t["sent"] += 1
        t["peak"].append(float(attn_peak))
        t["rank"].append(rr)

    def record_grad(self, direction: str, norm: float) -> None:
        self.grad_norm[str(direction)] = float(norm)

    def record_cost(self, ratio: float) -> None:
        self.cost_ratio = float(ratio)

    def snapshot(self) -> dict:
        out = {"directions": {}, "by_type": {}, "cost_ratio": self.cost_ratio}
        for d in self.directions:
            n = max(1, self.count[d])
            peaks = self.peaks[d] or [0.0]
            ranks = self.rank_ratios[d] or [0.0]
            ret = self.retention[d] or [0.0]
            out["directions"][d] = {
                "count": self.count[d],
                "effective_transfer": self.transfer[d] / n,
                "mean_weight": self.weight_sum[d] / n,
                "zero_streak": self.zero_streak[d],
                "cache_hit_rate": self.cache_hits[d] / max(
                    1, self.cache_hits[d] + self.cache_misses[d]),
                "attn_peak_mean": sum(peaks) / len(peaks),
                "rank_ratio_mean": sum(ranks) / len(ranks),
                "structure_retention": sum(ret) / len(ret),
                "grad_norm": self.grad_norm[d],
            }
        for pt, t in self.by_type.items():
            peaks = t["peak"] or [0.0]
            ranks = t["rank"] or [0.0]
            out["by_type"][pt] = {
                "sent": t["sent"],
                "attn_peak_mean": sum(peaks) / len(peaks),
                "rank_ratio_mean": sum(ranks) / len(ranks),
            }
        return out

    def alarms(self) -> list[dict]:
        out: list[dict] = []
        for d in self.directions:
            if self.zero_streak[d] >= self.starve_patience:
                out.append({
                    "severity": "P0",
                    "code": "stream_starvation",
                    "direction": d,
                    "detail": f"{self.zero_streak[d]} 个连续周期零有效传输",
                })
            peaks = self.peaks[d]
            if peaks:
                waste = sum(1 for p in peaks if p < self.waste_peak) / len(peaks)
                if waste >= self.waste_ratio:
                    out.append({
                        "severity": "P1",
                        "code": "communication_waste",
                        "direction": d,
                        "detail": f"{waste:.0%} 的包接收端峰值 < {self.waste_peak}",
                    })
            ranks = self.rank_ratios[d]
            if ranks:
                mean_rr = sum(ranks) / len(ranks)
                if mean_rr < self.collapse_rank_ratio:
                    out.append({
                        "severity": "P1",
                        "code": "information_collapse",
                        "direction": d,
                        "detail": f"包稳定秩占比 {mean_rr:.3f} < {self.collapse_rank_ratio}",
                    })
        return out
