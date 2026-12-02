"""N3D 只读几何视图 + ASP 编译端的 CPU 回归。"""
import json
import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "model"))

from n3d_view import (  # noqa: E402
    N3DGeometryView, geometry_from_compiled_scene, geometry_from_world_encoding,
)
from asp_compiler import ASPCompiler  # noqa: E402


class _Scene:
    def __init__(self, ids, regions, confs):
        self.node_ids = ids
        self.slot_region = torch.tensor(regions, dtype=torch.float32)
        self.slot_conf = torch.tensor(confs, dtype=torch.float32)


class _Enc:
    def __init__(self, states, mask):
        self.states = states
        self.mask = mask


# ---------- N3D ----------

def test_zero_bbox_is_unknown_not_a_real_box():
    scene = _Scene(["a", "b"], [[0, 0, 0, 0, 0, 0], [0.1, 0.2, 0.5, 0.6, 0, 0]],
                   [0.9, 0.4])
    view = geometry_from_compiled_scene(scene)
    assert view.n_objects == 2
    assert view.boxes[0].known is False
    assert view.boxes[1].known is True
    assert view.boxes[1].bbox == pytest.approx((0.1, 0.2, 0.5, 0.6))
    assert view.known_ratio() == 0.5
    assert view.diagnostics()["has_parameters"] is False


def test_invalid_bbox_is_marked_unknown():
    # x2 <= x1 的退化框不可信，必须当未知处理
    scene = _Scene(["bad"], [[0.5, 0.5, 0.4, 0.6, 0, 0]], [0.8])
    view = geometry_from_compiled_scene(scene)
    assert view.boxes[0].known is False
    assert view.boxes[0].bbox[0] != view.boxes[0].bbox[0]   # NaN


def test_unknown_geometry_becomes_none_in_json():
    scene = _Scene(["a"], [[0, 0, 0, 0, 0, 0]], [0.5])
    payload = geometry_from_compiled_scene(scene).to_dict()
    assert payload["boxes"][0]["bbox"] == [None, None, None, None]
    json.dumps(payload)          # NaN 不能泄漏进 JSON
    assert payload["boxes"][0]["known"] is False


def test_world_encoding_respects_mask_and_batch_zero():
    states = torch.zeros(2, 3, 54)
    mask = torch.zeros(2, 3)
    # batch0: 槽0 有效且框非退化；槽1 无效；槽2 有效但宽高为0
    states[0, 0, 16:20] = torch.tensor([0.5, 0.5, 0.2, 0.2])
    states[0, 0, 22:24] = torch.tensor([0.4, 0.1])     # depth 可信
    states[0, 2, 16:20] = torch.tensor([0.5, 0.5, 0.0, 0.0])
    mask[0, 0] = 1.0
    mask[0, 2] = 1.0
    mask[1, :] = 1.0                                   # batch1 全有效但必须被忽略
    view = geometry_from_world_encoding(_Enc(states, mask))
    assert view.n_objects == 2                          # 只取 batch0 且跳过 mask=0
    assert view.boxes[0].known is True
    assert view.boxes[0].depth == pytest.approx(0.4)
    assert view.boxes[1].known is False


def test_none_input_returns_empty_view():
    assert geometry_from_compiled_scene(None).n_objects == 0
    assert geometry_from_world_encoding(None).n_objects == 0


def test_view_is_frozen():
    view = N3DGeometryView()
    with pytest.raises(Exception):
        view.boxes = ()   # frozen dataclass


# ---------- ASP ----------

def test_asp_extracts_fields_with_provenance():
    asp = ASPCompiler()
    fields = asp.extract("一只红狐狸从左向右跑过雪地")
    assert fields.subject == ("红狐狸",)
    assert "跑" in fields.action
    assert any("左" in d or "右" in d for d in fields.direction)
    assert "雪地" in fields.scene


def test_asp_english_prompt():
    f = ASPCompiler().extract("a red fox runs quickly to the left in a forest")
    assert f.subject == ("red fox",) or f.subject == ("red",)
    assert f.direction
    assert f.scene


def test_asp_empty_prompt_has_warning():
    plan = ASPCompiler().compile("   ")
    assert plan.fields.nonempty() == ()
    assert "no_structured_fields" in plan.warnings


def test_asp_counterfactual_detects_single_field_change():
    asp = ASPCompiler()
    a = asp.compile("一只红狐狸从左向右跑过雪地")
    b = asp.compile("一只灰狼从左向右跑过雪地")
    diff = asp.counterfactual(a, b)
    assert diff["identifiable"] is True
    assert "subject" in diff["changed_fields"]


def test_asp_counterfactual_identical_prompt_not_identifiable():
    asp = ASPCompiler()
    a = asp.compile("一只红狐狸跑过雪地")
    b = asp.compile("一只红狐狸跑过雪地")
    diff = asp.counterfactual(a, b)
    assert diff["identifiable"] is False
    assert diff["changed_fields"] == []


def test_asp_is_deterministic_and_does_not_touch_rng():
    torch.manual_seed(7)
    before = torch.randn(3)
    torch.manual_seed(7)
    asp = ASPCompiler()
    p1 = asp.compile("一只猫在桌上")
    p2 = ASPCompiler().compile("一只猫在桌上")
    after = torch.randn(3)
    assert p1.fields.as_dict() == p2.fields.as_dict()
    assert torch.equal(before, after)      # 编译不消耗全局 RNG
