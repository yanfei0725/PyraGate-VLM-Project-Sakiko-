"""SemanticWorldPlan 节点/边投影的 CPU 回归（零初始化 + 单一状态）。"""
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "model"))

from semantic_world_plan import compile_semantic_world_plan  # noqa: E402
from plan_cond_proj import PlanConditionProjection  # noqa: E402
from n3d_view import geometry_from_world_encoding  # noqa: E402


def _plan(prompt="一只红狐狸从左向右跑过雪地"):
    return compile_semantic_world_plan(prompt, n_obj=4)


def test_projection_is_strictly_zero_at_init():
    proj = PlanConditionProjection(out_s=32, out_r=48)
    out = proj(_plan())
    assert torch.count_nonzero(out.delta_s) == 0
    assert torch.count_nonzero(out.delta_r) == 0
    assert out.delta_s.shape == (1, 32)
    assert out.delta_r.shape == (1, 48)


def test_opening_gate_produces_finite_nonzero_delta():
    proj = PlanConditionProjection(out_s=32, out_r=48)
    with torch.no_grad():
        proj.gate_s.fill_(1.0)
        proj.gate_r.fill_(1.0)
    out = proj(_plan())
    assert torch.isfinite(out.delta_s).all() and torch.isfinite(out.delta_r).all()
    assert torch.count_nonzero(out.delta_s) > 0


def test_geometry_comes_from_same_world_state():
    plan = _plan()
    view = geometry_from_world_encoding(plan.world_state)
    assert view.source == "hwm_state"
    assert view.diagnostics()["has_parameters"] is False
    # 计划自己的几何视图与 n3d 只读视图来自同一个 world_state 对象。
    gv = plan.n3d_view()
    assert gv.features.shape[0] == plan.world_state.states.shape[0]
    assert gv.mask is plan.world_state.mask


def test_no_geometry_is_not_fabricated():
    plan = compile_semantic_world_plan("模糊的请求，没有实体", n_obj=4)
    view = geometry_from_world_encoding(plan.world_state)
    assert view.n_objects == 0 or len(view.known) == 0
    assert view.known_ratio() == 0.0


def test_plan_cond_cfg_defaults_off():
    tree_plan = PlanConditionProjection()
    assert float(torch.tanh(tree_plan.gate_s).detach()) == 0.0
    assert float(torch.tanh(tree_plan.gate_r).detach()) == 0.0
