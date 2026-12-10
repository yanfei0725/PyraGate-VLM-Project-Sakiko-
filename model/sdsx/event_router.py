"""事件驱动通信路由（Event-Driven Communication）。

事件分四类输入：
  * 状态变化量 ``delta``：当前层源流摘要相对上一层的相对变化；
  * 不确定性 ``uncertainty``：信息包置信度的补（越低越需要对方校正）；
  * 噪声级 ``sigma``：高噪声阶段结构信息更值得交换；
  * 等待深度 ``wait``：公平调度喂回来的欠账，避免"学会不通信"。

输出 [B] 的通信意愿分数，交给 FairCreditScheduler 做预算分配。
末层零初始化 -> 首步 score=0.5，高于默认阈值 0.35，通信从第一步就是开着的。
"""
from __future__ import annotations

import torch
import torch.nn as nn


class EventRouter(nn.Module):
    def __init__(self, hidden: int = 64, in_dim: int = 4):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, int(hidden)),
            nn.SiLU(),
            nn.Linear(int(hidden), 1),
        )
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, delta: torch.Tensor, uncertainty: torch.Tensor,
                sigma: torch.Tensor, wait: torch.Tensor) -> torch.Tensor:
        # 训练主干在 bf16 下构建（train_staged set_default_dtype(bf16)），网络权重
        # 即 bf16；此前这里把特征强制 .float() 成 fp32，Linear 输入 fp32 / 权重 bf16
        # 直接 RuntimeError。统一 cast 到首个线性层权重 dtype，不再固定 fp32。
        wdt = self.net[0].weight.dtype

        def _b(x):
            x = x.reshape(-1)
            if x.numel() == 1:
                x = x.expand(delta.reshape(-1).numel())
            return x.clamp(0.0, 1.0).to(wdt)

        feats = torch.stack([
            _b(delta),
            _b(uncertainty),
            _b(sigma),
            _b(wait),
        ], dim=-1)
        return torch.sigmoid(self.net(feats)).squeeze(-1)
