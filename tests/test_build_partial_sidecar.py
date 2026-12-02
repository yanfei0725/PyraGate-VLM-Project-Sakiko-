"""侧车生成器的 CPU 回归（方案 B：只写指针，不复制缓存）。"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(ROOT / "model"))

from types import SimpleNamespace  # noqa: E402

from build_partial_sidecar import build_records  # noqa: E402
from partial_sidecar import PartialSidecar, assert_no_scene_leak  # noqa: E402


def test_build_records_uses_same_basename_as_training_lookup(tmp_path):
    latent = tmp_path / "latents"
    text = tmp_path / "text"
    latent.mkdir(); text.mkdir()
    for i in range(3):
        (latent / f"{i:06d}.pt").write_bytes(b"x")
        (text / f"{i:06d}.pt").write_bytes(b"x")
    (latent / "999999.pt").write_bytes(b"x")   # 故意缺文本

    args = SimpleNamespace(latent_dir=str(latent), text_emb_dir=str(text),
                           scene_cache_dir="", limit=0, strict=False)
    result = build_records(args)
    assert len(result["records"]) == 3
    assert result["skipped"] == ["999999.pt"]
    rec = result["records"][0]
    assert rec["sample_id"] == "000000.pt"
    assert rec["compiled_scene_path"] is None
    assert rec["pooled_text_path"].endswith("000000.pt")


def test_partial_condition_has_no_scene_fields(tmp_path):
    cond = {"text_emb": object(), "compiled_scene": None, "scene_graph": None}
    assert_no_scene_leak(cond)    # 空值不算泄漏
    try:
        assert_no_scene_leak({**cond, "geometry": object()})
    except ValueError:
        pass
    else:
        raise AssertionError("partial 条件带几何时必须 fail-closed")
