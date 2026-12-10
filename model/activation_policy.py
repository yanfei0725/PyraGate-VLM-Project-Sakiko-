"""统一显存管理策略层 (Batch-Aware Memory Management)。

三层策略，由通用到专用：
  SAC         人工白名单：显式指定哪些算子 RECOMPUTE / SAVE，零分析开销。
  TapeSAC     自动推导：按依赖深度 + 重算成本/激活收益 打分，选 top-k 重算。
  SXPL-aware  专用保护：SXPL 传播状态、跨层依赖、临时 Tensor 为一等公民，
             强制 PROTECTED（不静默跳过梯度路径）+ 消除与外层 block 的嵌套重算。

硬约束（用户定）：
  - 不改变 loss 数学 / 有效 batch / optimizer.step 次数 —— checkpoint 天然满足。
  - 默认开启、每层独立回滚。
  - 绝不静默跳过 SXPL 梯度路径：PROTECTED 单元若被判 SAVE 会被强制拉回 RECOMPUTE。
  - ROCm/WSL 实测，不照搬 CUDA 结论。

默认决策逐位等价旧行为：所有 block RECOMPUTE；SXPL 单元 PROTECTED。
回滚 PYRAGATE_ACT_POLICY=off → 完全走旧 ckpt_scope 逻辑（本层不参与）。
"""
from __future__ import annotations

import os
import threading
from dataclasses import dataclass
from typing import Optional

RECOMPUTE = "recompute"
SAVE = "save"
PROTECTED = "protected"

# SXPL 语义链路关键片段：命中即 PROTECTED，禁止降级为 SAVE。
_SXPL_KEYS = ("sxpl", "dpl", "text_cross", "semantic_token", "cross_modal")


def _flag(name: str, default: bool) -> bool:
    return str(os.environ.get(name, "1" if default else "0")).strip().lower() \
        not in ("0", "false", "no", "off")


@dataclass
class Decision:
    action: str            # RECOMPUTE / SAVE / PROTECTED
    reason: str
    est_save_bytes: int = 0      # 若 SAVE，估计多占用的激活字节
    est_recompute_cost: float = 0.0  # 若 RECOMPUTE，估计重算成本（代理：参数量）


class SACDecider:
    """人工白名单。格式 'name_pattern:action,name_pattern:action'。
    action ∈ recompute|save|protected；最长匹配优先。零分析开销。"""

    def __init__(self, spec: str = ""):
        self.rules = []
        for part in str(spec or "").split(","):
            part = part.strip()
            if not part or ":" not in part:
                continue
            pat, act = part.rsplit(":", 1)
            act = act.strip().lower()
            if act in (RECOMPUTE, SAVE, PROTECTED):
                self.rules.append((pat.strip(), act))

    def decide(self, name: str) -> Optional[Decision]:
        best = None
        for pat, act in self.rules:
            if pat and pat in name and (best is None or len(pat) > len(best[0])):
                best = (pat, act)
        if best is None:
            return None
        return Decision(best[1], f"SAC 白名单命中 '{best[0]}'")


class TapeSACDecider:
    """依赖 + 成本自动推导。
    benefit = est_save_bytes / (est_recompute_cost + 1)：激活大、重算便宜的 → 值得重算。
    按 benefit 排序选 top-k RECOMPUTE，其余 SAVE。
    top_k<=0 表示'全部重算'（默认，逐位等价现状）。
    """

    def __init__(self, top_k: int = 0, enabled: bool = True):
        self.top_k = max(0, int(top_k))
        self.enabled = bool(enabled)
        self._seen = {}

    def score(self, name: str, n_params: int, seq_len: int,
              elem_bytes: int = 2, depth: int = 0) -> Decision:
        # 激活保存字节代理：seq_len × 参数量平方根 × dtype（参数量反映宽度）
        est_save = int(seq_len * max(1, n_params ** 0.5) * elem_bytes)
        # 重算成本代理：参数量 × 依赖深度（越深越贵的链式重算）
        est_cost = float(n_params) * (1.0 + 0.05 * max(0, depth))
        benefit = est_save / (est_cost + 1.0)
        return Decision(RECOMPUTE, f"TapeSAC benefit={benefit:.3e}",
                        est_save_bytes=est_save, est_recompute_cost=est_cost)

    def finalize(self, scores: dict) -> dict:
        """按 benefit 排序，top-k 重算，其余 SAVE。k<=0 全重算。"""
        if not self.enabled or self.top_k <= 0 or not scores:
            return {k: Decision(RECOMPUTE, "TapeSAC 默认全重算(=现状)") for k in scores}
        ranked = sorted(
            scores.items(),
            key=lambda kv: kv[1].est_save_bytes / (kv[1].est_recompute_cost + 1.0),
            reverse=True)
        keep = {k for k, _ in ranked[:self.top_k]}
        out = {}
        for k, dec in scores.items():
            if k in keep:
                out[k] = dec
            else:
                out[k] = Decision(SAVE, "TapeSAC 低收益→保存激活",
                                  est_save_bytes=dec.est_save_bytes)
        return out


# 外层 block checkpoint 上下文：内层 SXPL 检测到外层已重算时跳过自身嵌套 checkpoint。
_CTX = threading.local()


class outer_ckpt:
    """上下文管理器：标记'外层已在 checkpoint 中'。"""

    def __enter__(self):
        self._old = getattr(_CTX, "depth", 0)
        _CTX.depth = self._old + 1

    def __exit__(self, *a):
        _CTX.depth = self._old

    @staticmethod
    def active() -> bool:
        return getattr(_CTX, "depth", 0) > 0


class ActivationPolicy:
    """统一策略入口：SAC(人工) → TapeSAC(自动) → SXPL-aware(保护) 级联。"""

    def __init__(self):
        self.enabled = _flag("PYRAGATE_ACT_POLICY", True)
        self.sac = SACDecider(os.environ.get("PYRAGATE_SAC_WHITELIST", ""))
        self.tapesac = TapeSACDecider(
            top_k=int(os.environ.get("PYRAGATE_TAPESAC_TOPK", "0") or 0),
            enabled=_flag("PYRAGATE_TAPESAC", True))
        self.sxpl_protect = _flag("PYRAGATE_SXPL_PROTECT", True)
        # 2026-12-09 实测纠正：deny_nested 默认必须 False。
        # 开启后内层 SXPL 跳过自身 checkpoint，SXPL 中间激活(~1.4GB)在 block
        # 重算期全留在显存 → allocated 17.37GB 涨到 18.76GB，OOM 更早。
        # 这是"省重算次数换显存"，与当前 OOM 目标相反。要提速才显式开。
        self.deny_nested = _flag("PYRAGATE_SXPL_DENY_NESTED", False)
        self._scores = {}
        self._decisions = {}
        self._log = []

    @staticmethod
    def is_sxpl(name: str) -> bool:
        low = str(name).lower()
        return any(k in low for k in _SXPL_KEYS)

    def decide(self, name: str, module=None, seq_len: int = 1,
               elem_bytes: int = 2, depth: int = 0) -> Decision:
        if not self.enabled:
            return Decision(RECOMPUTE, "策略层关闭(旧路径)")
        # 1) SXPL-aware 最高优先级： PROTECTED，任何情况下都不降级为 SAVE
        if self.sxpl_protect and self.is_sxpl(name):
            d = Decision(PROTECTED, "SXPL-aware 传播状态保护→强制重算")
            self._register(name, d)
            return d
        # 2) SAC 人工白名单（覆盖 TapeSAC）
        d = self.sac.decide(name)
        if d is not None:
            self._register(name, d)
            return d
        # 3) TapeSAC 自动打分，延迟 finalize
        n_params = sum(p.numel() for p in module.parameters()) if module is not None else 1
        d = self.tapesac.score(name, n_params, seq_len, elem_bytes, depth)
        self._scores[name] = d
        self._register(name, d)
        return d

    def _register(self, name, d):
        self._decisions[name] = d
        if len(self._log) < 64:
            self._log.append(f"{name}: {d.action} ({d.reason})")

    def finalize(self):
        """TapeSAC top-k 决策落定（ PROTECTED 永不被改写）。"""
        if not self.enabled:
            return
        final = self.tapesac.finalize(self._scores)
        for k, d in final.items():
            _prev = self._decisions.get(k)
            if _prev is not None and _prev.action == PROTECTED:
                continue
            self._decisions[k] = d

    def summary(self) -> str:
        self.finalize()
        counts = {}
        for d in self._decisions.values():
            counts[d.action] = counts.get(d.action, 0) + 1
        sxpl_n = sum(1 for k in self._decisions if self.is_sxpl(k))
        return (f"[activation-policy] enabled={self.enabled} "
                f"sac_rules={len(self.sac.rules)} "
                f"tapesac(topk={self.tapesac.top_k})={self.tapesac.enabled} "
                f"sxpl_protect={self.sxpl_protect} deny_nested={self.deny_nested} "
                f"decisions={counts} sxpl_units={sxpl_n} "
                f"(回滚 PYRAGATE_ACT_POLICY=off)")

    def want_checkpoint(self, name: str, module=None, seq_len: int = 1) -> bool:
        # 缓存：同名 block 只在首次遍历参数打分，避免每步每块重复 sum(params)
        # （1.774B 参数 × 28 块 × 每步会显著拖慢训练）。
        if name in self._decisions:
            d = self._decisions[name]
        else:
            d = self.decide(name, module, seq_len)
        return d.action in (RECOMPUTE, PROTECTED)

    def get(self, name: str) -> Optional[Decision]:
        return self._decisions.get(name)


_POLICY: Optional[ActivationPolicy] = None


def get_policy() -> ActivationPolicy:
    global _POLICY
    if _POLICY is None:
        _POLICY = ActivationPolicy()
    return _POLICY


def reset_policy():
    global _POLICY
    _POLICY = None


def sxpl_nested_suppressed(module_name: str) -> bool:
    """SXPL 单元是否应跳过自身 checkpoint（外层已重算时避免嵌套）。
    仅对 SXPL 单元生效；PROTECTED 的梯度路径仍由外层 checkpoint 保证。"""
    p = get_policy()
    return (p.enabled and p.deny_nested and p.is_sxpl(module_name)
            and outer_ckpt.active())
