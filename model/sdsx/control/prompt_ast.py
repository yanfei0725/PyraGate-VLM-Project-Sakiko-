"""prompt 文本 -> SceneAST 轻量适配（训练/采样链路的 AST 来源）。

背景（见 ``outputs/frt_20261205/audit_todo5_recon_20261206.md`` §7.1）：
训练缓存的 ``text_pool/*.pt`` 里存了原始 ``prompt`` caption，但训练加载器只取
``text_emb``、把 prompt 丢弃；USCC 因此在训练期拿不到 AST，走 ``neutral_no_ast``
降级。本模块把 caption 文本确定性地映射成结构化 :class:`SceneAST`，供训练/采样
链路透传给 ``UnifiedSceneControlCompiler.compile``。

边界（诚实声明，勿当生产级 NLP）：
  * 后端复用 ``model_causal/prompt_to_causal.py`` 的规则词典解析器，覆盖窄；
    无词典命中时解析器回退单个 scene 节点——AST 非空但信息量低。
  * 本模块无可学习参数、不消耗 RNG；只做字段映射。
  * 空 prompt / 解析异常 / 映射后无节点时返回 ``None``，调用方回退
    ``ControlPlan.neutral``，不崩、不静默编造结构。

字段对齐：``CausalEdge`` 用 ``relation_type``，而旧 ``from_scene_graph`` 读
``e.relation``；这里统一在适配层显式映射，避免关系类型丢失。
"""
from __future__ import annotations

import os
import sys
from typing import Optional

from .scene_ast import SceneAST

# model/sdsx/control/prompt_ast.py -> control -> sdsx -> model -> pyragate root
_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.dirname(os.path.abspath(__file__)))))
_CAUSAL_DIR = os.path.join(_ROOT, "model_causal")

# 动作/事件角色：解析器把时序动作建成 role=event 的节点，单独归到 ACTION 平面。
_ACTION_ROLES = {"action", "event"}


def _load_parser():
    """延迟导入规则解析器；model_causal 不在默认 sys.path 时临时补入。"""
    if _CAUSAL_DIR not in sys.path:
        sys.path.insert(0, _CAUSAL_DIR)
    from prompt_to_causal import parse_prompt_to_causal  # type: ignore

    return parse_prompt_to_causal


def scene_ast_from_prompt(prompt: Optional[str],
                          max_slots: int = 16) -> Optional[SceneAST]:
    """caption 文本 -> :class:`SceneAST`；不可解析时返回 ``None``。

    Args:
        prompt: 原始 caption 字符串。
        max_slots: 节点上限（与解析器节点裁剪一致）。

    Returns:
        构造好的 ``SceneAST``；空输入、解析异常或映射后无节点时为 ``None``。
    """
    if not isinstance(prompt, str) or not prompt.strip():
        return None

    try:
        parse = _load_parser()
        csg = parse(prompt, max_nodes=int(max_slots))
    except Exception:
        # 解析器缺依赖/词典异常：回退 neutral，不把训练进程带崩。
        return None

    if csg is None or not getattr(csg, "nodes", None):
        return None

    entities: list[dict] = []
    actions: list[dict] = []
    relations: list[dict] = []
    node_ids = {n.node_id for n in csg.nodes}

    for n in csg.nodes:
        role = str(getattr(n, "role", "object"))
        attrs = {
            "tier": str(getattr(n, "tier", "")),
            "region": tuple(float(v) for v in getattr(n, "region", (0.0, 0.0, 1.0, 1.0))),
            "time_range": tuple(float(v) for v in getattr(n, "time_range", (0.0, 1.0))),
            "class_name": str(getattr(n, "name", "")),
            "semantic_importance": float(getattr(n, "semantic_importance", 0.5)),
            "uncertainty": float(getattr(n, "uncertainty", 0.1)),
        }
        item = {
            "id": n.node_id,
            "name": str(getattr(n, "name", "")),
            "attrs": attrs,
            "confidence": float(getattr(n, "confidence", 1.0)),
        }
        if role in _ACTION_ROLES:
            actions.append(item)
        else:
            entities.append(item)

    for e in csg.edges:
        src, dst = str(e.src_id), str(e.dst_id)
        if src not in node_ids or dst not in node_ids:
            continue
        relations.append({
            "src": src,
            "dst": dst,
            "type": str(getattr(e, "relation_type", "related")),
            "confidence": float(getattr(e, "confidence", 1.0)),
        })

    data = {"entities": entities, "actions": actions, "relations": relations}
    try:
        ast = SceneAST.from_dict(data, raw_text=prompt.strip())
    except Exception:
        return None

    return ast if ast.nodes else None


def scene_ast_from_usm(usm, prompt: str = "", max_slots: int = 16) -> Optional[SceneAST]:
    """从 USM 的统一注册表构造 SceneAST（2026-12-07）。

    专业模块（AST / Grammar / World / Causal）只读这里，不再各自解析 Prompt。
    ``prompt`` 仅作为 raw_text 留档，不参与任何识别/抽取。
    """
    if usm is None:
        return None
    data = usm.to_scene_ast_data(max_nodes=int(max_slots))
    if not data["entities"] and not data["actions"]:
        return None
    try:
        ast = SceneAST.from_dict(data, raw_text=str(prompt or "").strip())
    except Exception:
        return None
    return ast if ast.nodes else None
