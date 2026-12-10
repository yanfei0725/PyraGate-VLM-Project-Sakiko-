"""Visual Scene Grammar：场景组合规则（硬约束 / 软约束 / 学习先验）。

方案 20s §三：规则不是普通自然语言语法，而是可编译、可执行、可检查的
视觉场景组合系统。三类规则：
  * Hard Grammar：身份、存在性、物理状态互斥，不能被注意力权重覆盖；
  * Soft Grammar：常见动作/空间关系/视觉合理性，可按场景证据调整；
  * Learned Grammar：从数据学到的组合先验，以回调注入。

规则只做"检查与打分"，不直接改生成结果；USCC 把报告编译成控制预算。
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Tuple

from .scene_ast import NodeType, SceneAST


@dataclass
class GrammarRule:
    name: str
    kind: str                      # hard / soft / learned
    fn: Callable[[SceneAST, object], Tuple[bool, float, str]]
    weight: float = 1.0


@dataclass
class GrammarReport:
    violations: List[Dict[str, object]] = field(default_factory=list)
    score: float = 1.0
    hard_fail: bool = False
    checked: int = 0

    def add(self, rule: str, kind: str, ok: bool, score: float, msg: str) -> None:
        self.checked += 1
        if ok:
            return
        self.violations.append({"rule": rule, "kind": kind,
                                "score": float(score), "message": msg})
        if kind == "hard":
            self.hard_fail = True

    def finalize(self, n_rules: int) -> "GrammarReport":
        if not self.violations:
            self.score = 1.0
        else:
            pen = sum(float(v["score"]) for v in self.violations)
            self.score = max(0.0, 1.0 - pen / max(1, n_rules))
        return self


def _rule_identity_unique(ast: SceneAST, _state) -> Tuple[bool, float, str]:
    names = [n.name for n in ast.entities if n.name]
    dup = {n for n in names if names.count(n) > 1}
    if dup:
        return False, 0.4, f"实体名重复: {sorted(dup)}"
    return True, 0.0, ""


def _rule_region_bounds(ast: SceneAST, _state) -> Tuple[bool, float, str]:
    for n in ast.regions:
        box = n.attrs.get("region") or n.attrs.get("bbox")
        if not box:
            continue
        if len(box) != 4:
            return False, 0.3, f"{n.nid}: region 不是 4 元组"
        x1, y1, x2, y2 = [float(x) for x in box]
        if not (0.0 <= x1 < x2 <= 1.0 and 0.0 <= y1 < y2 <= 1.0):
            return False, 0.5, f"{n.nid}: region 越界 {box}"
    return True, 0.0, ""


def _rule_action_order(ast: SceneAST, _state) -> Tuple[bool, float, str]:
    ts = []
    for a in ast.actions:
        t = a.attrs.get("t", a.attrs.get("time", None))
        if t is not None:
            ts.append(float(t))
    if ts != sorted(ts):
        return False, 0.3, "动作时间顺序不是非降序"
    return True, 0.0, ""


def _rule_pickup_precondition(ast: SceneAST, state) -> Tuple[bool, float, str]:
    for a in ast.actions:
        name = a.name.lower()
        if "pick" not in name and "grasp" not in name and "拿起" not in a.name:
            continue
        if len(a.refs) < 2:
            return False, 0.4, f"{a.nid}: PickUp 需要 (actor, object) 两个实体"
        actor, obj = a.refs[0], a.refs[1]
        if state is not None and hasattr(state, "get"):
            ent = state.get(obj)
            if ent is not None and not bool(ent.attrs.get("graspable", True)):
                return False, 0.6, f"{a.nid}: {obj} 不可抓取"
            if hasattr(state, "has_relation") and not state.has_relation(actor, obj, "near"):
                # 软约束：训练数据不一定显式给 near，扣分但不硬失败。
                return False, 0.2, f"{a.nid}: 拿起前缺少 Near({actor},{obj})"
    return True, 0.0, ""


def _rule_holding_conflict(ast: SceneAST, _state) -> Tuple[bool, float, str]:
    holding = {n.refs[0] for n in ast.by_type(NodeType.CONSTRAINT)
               if n.name.lower() in ("holding", "held", "grasped") and n.refs}
    on_table = {n.refs[0] for n in ast.by_type(NodeType.CONSTRAINT)
                if n.name.lower() in ("on_table", "ontable") and n.refs}
    both = holding & on_table
    if both:
        return False, 1.0, f"状态互斥: {sorted(both)} 同时 Holding 与 OnTable"
    return True, 0.0, ""


BUILTIN_RULES: List[GrammarRule] = [
    GrammarRule("identity_unique", "hard", _rule_identity_unique),
    GrammarRule("region_bounds", "hard", _rule_region_bounds),
    GrammarRule("holding_conflict", "hard", _rule_holding_conflict),
    GrammarRule("action_order", "soft", _rule_action_order, weight=0.5),
    GrammarRule("pickup_precondition", "soft", _rule_pickup_precondition, weight=0.5),
]


class VisualSceneGrammar:
    def __init__(self, extra_rules: Optional[List[GrammarRule]] = None,
                 learned_prior: Optional[Callable[[SceneAST], float]] = None):
        self.rules = list(BUILTIN_RULES) + list(extra_rules or [])
        self.learned_prior = learned_prior

    def check_ast(self, ast: SceneAST) -> GrammarReport:
        rep = GrammarReport()
        for r in self.rules:
            try:
                ok, pen, msg = r.fn(ast, None)
            except Exception as exc:  # 规则异常不能中断生成
                ok, pen, msg = False, 0.1, f"规则 {r.name} 异常: {exc}"
            rep.add(r.name, r.kind, ok, pen * r.weight, msg)
        if self.learned_prior is not None:
            try:
                prior = float(self.learned_prior(ast))
                if prior < 0.3:
                    rep.add("learned_prior", "learned", False,
                            (0.3 - prior), f"学习先验偏低 {prior:.2f}")
            except Exception:
                pass
        return rep.finalize(max(1, len(self.rules)))

    def check_transition(self, state, action_name: str,
                         refs: List[str]) -> GrammarReport:
        """状态转移前的语法检查；state 为 PersistentWorldStateGraph。"""
        rep = GrammarReport()
        name = str(action_name).lower()
        if not refs:
            rep.add("action_refs", "hard", False, 0.5, "动作没有作用对象")
            return rep.finalize(1)
        obj = refs[-1]
        if "pick" in name or "grasp" in name or "拿起" in name:
            ent = state.get(obj) if state is not None and hasattr(state, "get") else None
            if ent is not None and not bool(ent.attrs.get("graspable", True)):
                rep.add("graspable", "hard", False, 0.6, f"{obj} 不可抓取")
            if state is not None and hasattr(state, "has_relation") and \
                    not state.has_relation(refs[0], obj, "near"):
                rep.add("near", "soft", False, 0.2, "拿起前不在 Near 关系")
            if ent is not None and bool(ent.attrs.get("held", False)):
                rep.add("not_holding", "hard", False, 0.4, f"{obj} 已被持有")
        if "place" in name or "put" in name or "放下" in name:
            ent = state.get(obj) if state is not None and hasattr(state, "get") else None
            if ent is not None and not bool(ent.attrs.get("held", False)):
                rep.add("holding", "soft", False, 0.2, f"{obj} 未被持有却执行放置")
        return rep.finalize(3)
