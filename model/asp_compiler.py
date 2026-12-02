# -*- coding: utf-8 -*-
"""ASP：AST Scene Plan 编译端（Prompt → 紧凑计划）。

定位澄清（避免与既有实现重复）：仓库里 `ast_compiler_adapter` 负责 AST →
`CompiledScene` 的**张量**编译；`semantic_world_plan` 负责生成**有界计划图**
（节点/边/事件时间/几何未知掩码）。缺的是两者之间那层"自然语言 → 可监督字段"
的确定性拆解，也就是方案 §3 ASP 的位置。

本模块只做三件事，不训练、不写状态：
1. 把 prompt 拆成可核对的槽位：主体 / 动作 / 方向 / 场景 / 相机 / 时序；
2. 调 `compile_semantic_world_plan` 得到计划图，并把槽位挂到计划上；
3. 给 Step 3 反事实提供**字段级差异**（只改一个字段，看输出哪部分变）。

为什么用规则拆解而不是模型：方案 §3 明确"不能将伪标签或粗糙 teacher 当作
真实世界状态"。规则拆解的每个字段都能溯源到 prompt 的具体片段，
可以直接做反事实对照；换成模型猜测反而无法归因。

用法::

    asp = ASPCompiler()
    plan = asp.compile("一只红狐狸从左向右跑过雪地")
    plan.fields["subject"]        # ('红狐狸',)
    asp.counterfactual(p0, p1)    # 字段级 diff，供 Step 3 判定可辨识性
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Dict, Optional, Sequence, Tuple

try:
    from .semantic_world_plan import SemanticWorldPlan, compile_semantic_world_plan
except ImportError:  # 直接以 model/ 为 sys.path 时
    from semantic_world_plan import SemanticWorldPlan, compile_semantic_world_plan

__all__ = ["ASPFields", "ASPPlan", "ASPCompiler", "ASP_FIELD_NAMES"]

ASP_FIELD_NAMES: Tuple[str, ...] = (
    "subject", "action", "direction", "scene", "camera", "timing",
)

# 方向词：中英各一组，命中即记录原文片段（保留溯源）。
_DIRECTION = re.compile(
    r"\b(?:left|right|up|down|forward|backward|towards?|away|clockwise|"
    r"counterclockwise|north|south|east|west)\b|从左|从右|向上|向下|向前|向后|"
    r"顺时针|逆时针|由左|由右|朝左|朝右|向左|向右", re.I)
_CAMERA = re.compile(
    r"\b(?:close[- ]?up|wide shot|medium shot|pan|zoom|dolly|tracking|aerial|"
    r"handheld|slow motion|timelapse)\b|特写|近景|远景|中景|摇镜|推镜|拉镜|"
    r"跟随|航拍|手持|慢动作|延时", re.I)
_TIMING = re.compile(
    r"\b(?:then|after|before|while|first|finally|suddenly|gradually|"
    r"starts?|stops?|continues?)\b|然后|之后|之前|同时|首先|最后|突然|逐渐|"
    r"开始|停止|继续", re.I)
_ACTION = re.compile(
    r"\b(?:run\w*|walk\w*|jump\w*|fall\w*|fly\w*|swim\w*|turn\w*|open\w*|"
    r"clos\w*|pick\w*|throw\w*|push\w*|pull\w*|danc\w*|sit\w*|stand\w*)\b|"
    r"跑|走|跳|落|飞|游|转身|打开|关闭|拿起|扔|推|拉|跳舞|坐下|站")
# 主体：去掉方向/相机/时序片段后，取最长的名词性片段（保守，宁缺勿猜）。
_SUBJECT_HINT = re.compile(
    r"(?:一只|一个|一位|一群|a |an |the )([^\s，,。.;；]{1,12})", re.I)
_SCENE = re.compile(
    r"\b(?:in|on|at|inside|outside|under|over)\s+(?:the\s+|a\s+)?([a-z]{3,20})|"
    r"(?:在|于)([^\s，,。.;；]{1,10})(?:上|里|中|内|外|下)", re.I)
# 中文场景名词：没有"在…上"结构时（"跑过雪地"）靠词表兜底，命中即溯源。
_SCENE_WORDS = re.compile(
    r"雪地|草地|沙滩|沙漠|街道|马路|房间|室内|森林|树林|水面|海面|湖面|天空|"
    r"桌面|地板|床上|门口|走廊|厨房|教室|办公室|舞台|球场|山顶|河边|城市|夜景")
# 主体候选里若只是这些方位/场景词，说明抓错了，宁可不给主体。
_SUBJECT_STOP = frozenset({
    "left", "right", "up", "down", "forward", "backward", "top", "bottom",
    "forest", "road", "room", "sky", "water", "stage", "city", "night",
})


@dataclass(frozen=True)
class ASPFields:
    """prompt 拆解结果。每个字段保存**原文命中片段**，便于溯源与反事实。"""

    subject: Tuple[str, ...] = ()
    action: Tuple[str, ...] = ()
    direction: Tuple[str, ...] = ()
    scene: Tuple[str, ...] = ()
    camera: Tuple[str, ...] = ()
    timing: Tuple[str, ...] = ()

    def as_dict(self) -> Dict[str, Tuple[str, ...]]:
        return {k: tuple(getattr(self, k)) for k in ASP_FIELD_NAMES}

    def nonempty(self) -> Tuple[str, ...]:
        return tuple(k for k in ASP_FIELD_NAMES if getattr(self, k))


@dataclass(frozen=True)
class ASPPlan:
    """ASP 输出：字段 + 计划图 + 诊断。计划图可能为空（纯文本无结构）。"""

    prompt: str
    fields: ASPFields
    plan: Optional[SemanticWorldPlan] = None
    warnings: Tuple[str, ...] = ()

    @property
    def n_nodes(self) -> int:
        return len(self.plan.nodes) if self.plan is not None else 0

    @property
    def n_edges(self) -> int:
        return len(self.plan.edges) if self.plan is not None else 0

    def diagnostics(self) -> Dict[str, Any]:
        d = {
            "prompt_chars": len(self.prompt),
            "fields": {k: list(v) for k, v in self.fields.as_dict().items()},
            "nonempty_fields": list(self.fields.nonempty()),
            "n_nodes": self.n_nodes,
            "n_edges": self.n_edges,
            "warnings": list(self.warnings),
        }
        if self.plan is not None:
            d["plan"] = self.plan.diagnostics()
        return d


def _dedup(items: Sequence[str], cap: int = 4) -> Tuple[str, ...]:
    out, seen = [], set()
    for it in items:
        s = it.strip()
        if not s or s.lower() in seen:
            continue
        seen.add(s.lower())
        out.append(s)
        if len(out) >= cap:
            break
    return tuple(out)


class ASPCompiler:
    """确定性 ASP 编译器。无参数、无随机、不消耗 RNG。"""

    def __init__(self, max_nodes: int = 32, max_edges: int = 64) -> None:
        if max_nodes <= 0 or max_edges <= 0:
            raise ValueError("max_nodes/max_edges must be positive")
        self.max_nodes = int(max_nodes)
        self.max_edges = int(max_edges)

    # ---- 字段拆解（纯规则，可逐条核对） ----
    def extract(self, prompt: str) -> ASPFields:
        if not isinstance(prompt, str):
            raise TypeError(f"prompt must be str, got {type(prompt).__name__}")
        text = prompt.strip()
        if not text:
            return ASPFields()

        direction = _dedup([m.group(0) for m in _DIRECTION.finditer(text)])
        camera = _dedup([m.group(0) for m in _CAMERA.finditer(text)])
        timing = _dedup([m.group(0) for m in _TIMING.finditer(text)])
        action = _dedup([m.group(0) for m in _ACTION.finditer(text)])

        subjects = []
        # 只取第一个"一只/一个/a/an/the"候选：多主体会让反事实无法归因到单一字段。
        _m = _SUBJECT_HINT.search(text)
        if _m:
            tail = _m.group(1).strip()
            # "一只红狐狸从左向右跑过雪地" -> group 抓到"红狐狸从左向右跑过雪地"，
            # 在方向/动作词处截断，只留主体。
            cut = len(tail)
            for pat in (_DIRECTION, _ACTION, _TIMING):
                mm = pat.search(tail)
                if mm and mm.start() > 0:
                    cut = min(cut, mm.start())
            piece = tail[:cut].strip("的，,。. ")
            if piece and piece.lower() not in _SUBJECT_STOP:
                subjects.append(piece)

        scenes = []
        for m in _SCENE.finditer(text):
            g = (m.group(1) or m.group(2) or "").strip()
            if g:
                scenes.append(g)
        # 中文常省略"在…上"（"跑过雪地"），用场景词表兜底，命中仍可溯源到原文。
        scenes.extend(_SCENE_WORDS.findall(text))

        return ASPFields(
            subject=_dedup(subjects), action=action, direction=direction,
            scene=_dedup(scenes), camera=camera, timing=timing,
        )

    # ---- 主入口 ----
    def compile(self, prompt: str, *, compiled_scene: Any = None,
                scene_graph: Any = None, n_obj: int = 12) -> ASPPlan:
        fields = self.extract(prompt)
        warnings = []
        plan = None
        try:
            plan = compile_semantic_world_plan(
                prompt, compiled_scene=compiled_scene, scene_graph=scene_graph,
                n_obj=n_obj, max_nodes=self.max_nodes, max_edges=self.max_edges)
        except Exception as exc:  # 计划图是增强项：失败必须显式记录，不静默
            warnings.append(f"plan_compile_failed:{type(exc).__name__}:{exc}")
        # 字段为空本身不是错误，但要让下游知道"这条 prompt 没有可辨识结构"。
        if not fields.nonempty():
            warnings.append("no_structured_fields")
        return ASPPlan(prompt=prompt, fields=fields, plan=plan,
                       warnings=tuple(warnings))

    # ---- Step 3 反事实：字段级 diff ----
    def counterfactual(self, base: ASPPlan, other: ASPPlan) -> Dict[str, Any]:
        """比较两次编译。返回逐字段 changed/only_in_base/only_in_other。

        `identifiable=True` 表示至少一个字段发生了可解释变化；全字段相同
        说明这两条 prompt 在 ASP 口径下不可区分（Step 3 的失败判据之一）。
        """
        if not isinstance(base, ASPPlan) or not isinstance(other, ASPPlan):
            raise TypeError("counterfactual requires ASPPlan instances")
        a, b = base.fields.as_dict(), other.fields.as_dict()
        detail: Dict[str, Any] = {}
        changed = []
        for k in ASP_FIELD_NAMES:
            sa, sb = set(x.lower() for x in a[k]), set(x.lower() for x in b[k])
            if sa != sb:
                changed.append(k)
            detail[k] = {
                "changed": sa != sb,
                "only_in_base": sorted(sa - sb),
                "only_in_other": sorted(sb - sa),
                "shared": sorted(sa & sb),
            }
        return {
            "identifiable": bool(changed),
            "changed_fields": changed,
            "detail": detail,
            "node_delta": other.n_nodes - base.n_nodes,
            "edge_delta": other.n_edges - base.n_edges,
        }
