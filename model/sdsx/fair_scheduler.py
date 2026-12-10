"""带保底额度的公平调度（Fair Credit Scheduling）。

普通 Gate 只学"开不开"，模型可以通过长期关闭 S 路通信取得短期损失优势，
最终把一条流饿死。这里把通信当成有预算的资源：

  B_min <= B_dir <= B_max,   B_s2r + B_r2s <= B_total

实现：
  * 每个方向维护 wait（连续欠账周期）与 credit（有效通信的指数均值）；
  * 分数低于阈值 -> wait+1；连续 ``max_wait`` 个周期没机会 -> 强制给
    ``min_budget`` 保底，**保证接收端至少能读到一次**；
  * 权重是逐样本的连续值，保留梯度；保底项只抬下界，不改变排序。
"""
from __future__ import annotations

from typing import Dict, Tuple

import torch
import torch.nn as nn


class FairCreditScheduler(nn.Module):
    def __init__(self, directions: Tuple[str, ...] = ("s2r", "r2s"),
                 min_budget: float = 0.15, max_budget: float = 0.60,
                 total_budget: float = 1.0, max_wait: int = 3,
                 threshold: float = 0.35, credit_decay: float = 0.9):
        super().__init__()
        self.directions = tuple(directions)
        self.min_budget = float(min_budget)
        self.max_budget = float(max_budget)
        self.total_budget = float(total_budget)
        self.max_wait = int(max_wait)
        self.threshold = float(threshold)
        self.credit_decay = float(credit_decay)
        n = len(self.directions)
        self.register_buffer("wait", torch.zeros(n))
        self.register_buffer("credit", torch.zeros(n))
        self.register_buffer("forced", torch.zeros(n))

    @torch.no_grad()
    def _update_state(self, i: int, score_mean: float) -> Tuple[bool, float]:
        wait = float(self.wait[i].item())
        credit = float(self.credit[i].item())
        forced = wait >= self.max_wait
        if score_mean >= self.threshold:
            wait = 0.0
            credit = self.credit_decay * credit + (1 - self.credit_decay) * score_mean
        else:
            wait += 1.0
            credit = self.credit_decay * credit
        self.wait[i] = wait
        self.credit[i] = credit
        self.forced[i] = 1.0 if forced else 0.0
        return forced, credit

    def forward(self, scores: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        weights: Dict[str, torch.Tensor] = {}
        forced_flags = {}
        for i, d in enumerate(self.directions):
            # 跟随输入（路由器输出）dtype，不强制 fp32：否则 f32 权重张量与 bf16
            # 特征相乘会把特征提升成 fp32，末尾 LayerNorm 权重 bf16 拒收。
            sc = scores[d].reshape(-1).clamp(0.0, 1.0)
            forced, credit = self._update_state(i, float(sc.mean().detach()))
            forced_flags[d] = forced
            floor = self.min_budget if forced else 0.0
            # credit 只作为下界补充：长期有效的方向不会因为单步低分被完全关掉。
            floor = max(floor, min(self.min_budget, credit * 0.5))
            w = torch.clamp(sc, min=floor, max=self.max_budget)
            weights[d] = w

        total = sum(float(w.mean().detach()) for w in weights.values())
        if total > self.total_budget > 0:
            scale = self.total_budget / (total + 1e-6)
            weights = {k: v * scale for k, v in weights.items()}

        self.last_forced = forced_flags
        self.last_total = total
        return weights

    def report(self) -> dict:
        return {
            "wait": {d: float(self.wait[i]) for i, d in enumerate(self.directions)},
            "credit": {d: float(self.credit[i]) for i, d in enumerate(self.directions)},
            "forced": {d: bool(self.forced[i] > 0.5) for i, d in enumerate(self.directions)},
        }

    def reset(self) -> None:
        self.wait.zero_()
        self.credit.zero_()
        self.forced.zero_()
