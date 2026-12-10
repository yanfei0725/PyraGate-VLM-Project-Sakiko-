"""SDS-X / USCC 重构包（2026-12-06）。

对应两份方案：
  * 27s：双流自主演化 + SCF 事件驱动通信；
  * 20s：AST / Grammar / World / Causal 四平面 + USCC 统一控制。

入口：
  ``SDSXConfig``                配置（默认开启，--no-sdsx 可退回旧通信）
  ``SparseCommunicationFabric`` 替换 LowRankCrossComm 的通信平面
  ``DualStreamReadout``         替换 SDSUnify 的双流独立预测
  ``UnifiedSceneControlCompiler`` 编译 ControlPlan
"""
from .config import SDSXConfig
from .packets import PacketType, TypedPacket, PacketCodec, stack_packets
from .event_router import EventRouter
from .fair_scheduler import FairCreditScheduler
from .versioned_cache import VersionedStateCache
from .causal_evaluator import CausalUtilityEvaluator, paired_counterfactual
from .health_monitor import CommunicationHealthMonitor
from .scf import SparseCommunicationFabric
from .dual_prediction import DualStreamReadout

__all__ = [
    "SDSXConfig", "PacketType", "TypedPacket", "PacketCodec", "stack_packets",
    "EventRouter", "FairCreditScheduler", "VersionedStateCache",
    "CausalUtilityEvaluator", "paired_counterfactual",
    "CommunicationHealthMonitor", "SparseCommunicationFabric",
    "DualStreamReadout",
]
