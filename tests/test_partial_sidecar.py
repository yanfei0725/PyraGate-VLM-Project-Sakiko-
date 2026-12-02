"""partial 数据侧车（B 方案）的 CPU 回归：只留池化文本，禁止场景泄漏。"""
import json
import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "model"))

from partial_sidecar import (  # noqa: E402
    PartialSidecar, PartialSidecarRecord, assert_no_scene_leak,
)


@pytest.fixture()
def workspace(tmp_path):
    text = tmp_path / "text.pt"
    torch.save(torch.randn(1, 768), text)
    scene = tmp_path / "scene.pt"
    torch.save({"fake": "scene"}, scene)
    return tmp_path, str(text), str(scene)


def test_add_requires_pooled_text(workspace):
    tmp, text, scene = workspace
    side = PartialSidecar(str(tmp / "s.jsonl"))
    with pytest.raises(ValueError, match="pooled_text_path is required"):
        side.add("clip0", compiled_scene_path=scene)
    with pytest.raises(FileNotFoundError):
        side.add("clip0", pooled_text_path=str(tmp / "missing.pt"))


def test_duplicate_sample_id_rejected(workspace):
    tmp, text, _ = workspace
    side = PartialSidecar(str(tmp / "s.jsonl"))
    side.add("clip0", pooled_text_path=text)
    with pytest.raises(ValueError, match="duplicate"):
        side.add("clip0", pooled_text_path=text)


def test_partial_condition_has_no_scene_fields(workspace):
    tmp, text, scene = workspace
    side = PartialSidecar(str(tmp / "s.jsonl"))
    side.add("clip0", compiled_scene_path=scene, pooled_text_path=text, n_frames=13)
    cond = side.partial_condition("clip0")
    assert cond["task"] == "partial"
    assert cond["text_emb"].shape == (1, 768)
    for k in ("compiled_scene", "scene_graph", "text_tokens", "text_mask",
              "vlm_hidden", "style_tokens", "ref_latent"):
        assert cond[k] is None, k
    assert cond["crossmodal_budget"] == 0.0
    assert_no_scene_leak(cond)          # 守门人自己也要过得去


def test_leak_guard_catches_injected_scene():
    with pytest.raises(ValueError, match="leaks scene"):
        assert_no_scene_leak({"compiled_scene": object()})
    with pytest.raises(ValueError, match="leaks scene"):
        assert_no_scene_leak({"crossmodal_budget": 0.5})
    with pytest.raises(ValueError, match="leaks scene"):
        assert_no_scene_leak({"text_tokens": torch.randn(1, 4, 8)})
    # 空容器 / 0 / False 不算泄漏
    assert_no_scene_leak({"text_tokens": [], "crossmodal_budget": 0.0, "scene_prior": False})


def test_save_load_roundtrip(workspace):
    tmp, text, scene = workspace
    path = str(tmp / "s.jsonl")
    side = PartialSidecar(path)
    side.add("clip0", compiled_scene_path=scene, pooled_text_path=text, n_frames=13,
             prompt="一只猫")
    side.add("clip1", pooled_text_path=text)
    side.save()

    raw = Path(path).read_bytes()
    assert b"\r\n" not in raw            # 统一 LF，避免 Windows 换行破坏比对
    lines = [json.loads(x) for x in raw.decode("utf-8").splitlines() if x.strip()]
    assert len(lines) == 2

    back = PartialSidecar.load(path)
    assert len(back) == 2
    assert back.ids() == ("clip0", "clip1")
    assert back.get("clip0").n_frames == 13
    assert back.get("clip0").prompt == "一只猫"
    assert back.stats()["n_with_scene"] == 1


def test_load_rejects_duplicate_and_bad_rows(workspace):
    tmp, text, _ = workspace
    path = tmp / "bad.jsonl"
    path.write_text('{"sample_id": "a"}\n{"sample_id": "a"}\n', encoding="utf-8")
    with pytest.raises(ValueError, match="duplicate"):
        PartialSidecar.load(str(path))

    bad = tmp / "bad2.jsonl"
    bad.write_text('{"no_id": 1}\n', encoding="utf-8")
    with pytest.raises(ValueError, match="bad record"):
        PartialSidecar.load(str(bad))


def test_full_condition_loads_scene_via_loader(workspace):
    tmp, text, scene = workspace
    side = PartialSidecar(str(tmp / "s.jsonl"))
    side.add("clip0", compiled_scene_path=scene, pooled_text_path=text)
    cond = side.full_condition("clip0", scene_loader=lambda p: {"loaded": p})
    assert cond["task"] == "full"
    assert cond["compiled_scene"] == {"loaded": scene}


def test_record_validation():
    with pytest.raises(ValueError):
        PartialSidecarRecord.from_dict({"sample_id": ""})
    with pytest.raises(ValueError):
        PartialSidecarRecord.from_dict({"sample_id": "a", "n_frames": 0})
    assert PartialSidecarRecord.from_dict({"sample_id": "a"}).sample_id == "a"


def test_unknown_sample_raises(workspace):
    tmp, text, _ = workspace
    side = PartialSidecar(str(tmp / "s.jsonl"))
    side.add("clip0", pooled_text_path=text)
    with pytest.raises(KeyError):
        side.get("nope")
    with pytest.raises(KeyError):
        side.partial_condition("nope")
