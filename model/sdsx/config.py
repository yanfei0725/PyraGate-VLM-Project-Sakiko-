"""SDS-X / USCC 重构配置（2026-12-06）。

设计约束（2026-12-06 用户拍板后修订）：
  * **默认开启**：`enabled=True` / `uscc_enabled=True` / `dual_prediction=True`，
    新模块必须默认走前向，不允许「默认关闭等人手动打开」；
  * **可回滚**：`--no-sdsx` / `--no-uscc` 显式关闭后回到旧
    `LowRankCrossComm` + 旧 `SDSUnify` 融合，行为可复现；
  * 所有新参数只在开启时构造，旧 ckpt `strict=False` 加载不受影响；
  * 控制平面预算、包类型、缓存阈值集中在这里，模型侧不散落魔法数。

关于 `uscc_trainable`（重要）
----------------------------
USCC 的 `WorldStateUpdater` / `StructuredCausalTransition` 需要 **场景 AST /
世界状态** 才能进入计算图。当前训练数据是预缓存 latent，不含文本或场景语义，
训练链路也不会传 `scene_ast`，因此 `compile()` 必然走 `ControlPlan.neutral`
的 early-return，这两个子模块在训练期既不前向也不产生梯度。

若不处理，它们就是「构造了却永不学习」的孤儿参数（15 个），违反
「杜绝不接线的孤儿模块」规则。所以默认 `uscc_trainable=False`：
参数照常构造（采样期有 AST 时前向真正生效），但 `requires_grad_(False)`，
不进优化器、不占 step 时间。等有了 causal 监督（方案 §L_causal 的标注数据）
再置 True 放开训练。
"""
from __future__ import annotations

from dataclasses import dataclass, field, asdict
from typing import Tuple


@dataclass
class SDSXConfig:
    # ---- 总开关（2026-12-06 用户拍板：默认开启；--no-sdsx 可退回旧通信）----
    enabled: bool = True
    uscc_enabled: bool = True

    # ---- 类型化信息包（Typed Latent Packets）----
    packet_slots: int = 8             # 每类包槽位数 K
    # 默认 256 = 旧 comm_rank，便于从旧 ckpt 的低秩投影直接热启动迁移。
    packet_rank: int = 256            # 包内容低秩宽度
    packet_heads: int = 4             # 包内注意力头数
    packet_types: Tuple[str, ...] = (
        "semantic", "geometry", "motion", "uncertainty")

    # ---- 事件路由（Event-Driven Communication）----
    event_hidden: int = 64
    event_threshold: float = 0.35     # 低于阈值进入等待，由公平调度兜底

    # ---- 公平调度（Fair Credit Scheduling）----
    min_budget: float = 0.15          # 单方向保底权重（反饥饿）
    max_budget: float = 0.60          # 单方向上界
    total_budget: float = 1.00        # 双向合计预算
    max_wait: int = 3                 # 连续多少个通信周期没机会就强制保底

    # ---- 版本化缓存（Versioned State Cache）----
    cache_enabled: bool = True
    cache_state_thresh: float = 0.05  # 相对状态变化低于此值可复用
    cache_sigma_lo: float = 0.0       # 有效噪声级下界
    cache_sigma_hi: float = 1.0       # 有效噪声级上界
    cache_max_age: int = 2            # 最多跨几层复用

    # ---- 因果收益反馈（Causal Utility Feedback）----
    utility_decay: float = 0.95
    utility_cost: float = 0.01
    utility_floor: float = 0.0

    # ---- 通信健康监控 ----
    health_enabled: bool = True
    starve_patience: int = 8          # 连续 N 个周期零有效传输 -> P0
    waste_peak: float = 0.10          # 注意力峰值低于此值视为无效包
    waste_ratio: float = 0.80         # 无效包比例超过此值 -> P1
    collapse_rank_ratio: float = 0.25 # 稳定秩占比低于此值 -> P1

    # ---- 双流独立预测（Dual Prediction）----
    # 2026-12-06：与 sakiko.sdsx_dual_prediction 默认值对齐（都开）。
    dual_prediction: bool = True
    dual_joint_rank: int = 128

    # ---- Pull 反向请求（可微 soft-pull，2026-12-06 拍板走可微）----
    # 默认关：开启后接收方对四类包出可微请求权重并门控编码；请求投影零初始化，
    # 首步等权、旁路增量为 0，等价纯 Push。需先做编码带宽/消融实验确认收益再默认开。
    pull_enabled: bool = False

    # ---- 残差门 ----
    gate_init: float = 0.05           # 小非零：保证门与输出投影首步都有梯度

    # ---- USCC 控制 ----
    # 训练期无 AST -> 控制平面走 neutral，updater/transition 不参与梯度。
    # 默认冻结它们以消除孤儿参数；有 causal 监督后再置 True 放开。
    uscc_trainable: bool = False
    uscc_default_budget: float = 1.0
    uscc_min_direction: float = 0.10
    uscc_max_direction: float = 0.90
    cif_grid: Tuple[int, int, int] = (4, 7, 12)
    cif_sigma: float = 0.18
    world_state_dim: int = 16
    causal_hidden: int = 128
    causal_actions: int = 32

    def to_dict(self) -> dict:
        d = asdict(self)
        d["packet_types"] = list(self.packet_types)
        d["cif_grid"] = list(self.cif_grid)
        return d

    @classmethod
    def from_dict(cls, data: dict | None) -> "SDSXConfig":
        if not data:
            return cls()
        known = {f for f in cls.__dataclass_fields__}
        kw = {k: v for k, v in dict(data).items() if k in known}
        if "packet_types" in kw:
            kw["packet_types"] = tuple(kw["packet_types"])
        if "cif_grid" in kw:
            kw["cif_grid"] = tuple(kw["cif_grid"])
        return cls(**kw)

    @classmethod
    def from_cfg(cls, cfg) -> "SDSXConfig":
        """从 UViT3DConfig 读取 sdsx_* 字段。"""
        data = {}
        # 这两个在 UViT3DConfig 上不带 sdsx_ 前缀，单独映射。
        _direct = {"uscc_enabled": "uscc_enabled",
                   "uscc_trainable": "uscc_trainable"}
        for f in cls.__dataclass_fields__:
            if f in _direct:
                key = _direct[f]
            else:
                key = f"sdsx_{f}"
            if hasattr(cfg, key):
                data[f] = getattr(cfg, key)
        return cls.from_dict(data)


# 方案里的包类型顺序固定，索引即 type id，便于控制计划做掩码。
PACKET_ORDER = ("semantic", "geometry", "motion", "uncertainty")
