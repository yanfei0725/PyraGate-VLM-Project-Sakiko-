"""SRF / MSP 实验包（2026-12-02）。

对应《思考了 51s》修订版的**第一、第二优先级**，与旧的 CSTP 提案区分：

- ``feedback.py``  SRF：Semantic Representation Feedback。
  把双链中间层已形成的表征聚成紧凑语义摘要，回注**现有条件通道**
  （``c_cond`` / structure strand / rendering strand），不新增输出头。

- ``planner.py``  MSP：Masked Semantic Planner。
  把 ``SemanticBoundaryDualHead`` 的 16 个语义槽从"输出端修正器"移到
  "中段语义规划器"，用连续 ViT embedding + 迭代掩码预测（不做 VQ）。

- ``audit.py``    P0 六项审计（残差归因 / Gate 状态 / 梯度冲突 /
  噪声分段 / 因果干预 / 参数-优化器一致性）。

设计红线
--------
1. 2026-12-02 用户指示改为**默认开启**（``cfg.srf_enabled`` / ``cfg.msp_enabled``
   默认 True）。默认开启后 step0 前向仍逐 bit 不变（注入投影末层零初始化），
   但参数量 +≈96M、state_dict 新增一批 key —— 换代码必须同时换 ckpt 侧兼容策略。
2. 注入项一律**末层零初始化**：step0 输出与未接时逐 bit 相等。
3. 不用 ``tanh(gate=0)`` 与零初始化的**双因子**串联（文档"问题 3"的死锁）：
   门/α 取非零初值（0.1），只让末层输出投影为零。
   这样 step0 恒等，而末层权重在**第一步**就有梯度，不必等门先学会打开。
"""
from .feedback import SemanticRepresentationFeedback
from .planner import MaskedSemanticPlanner, SemanticSlotEncoder

__all__ = [
    "SemanticRepresentationFeedback",
    "MaskedSemanticPlanner",
    "SemanticSlotEncoder",
]
