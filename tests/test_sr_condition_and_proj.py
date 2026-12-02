"""S/R 条件配置 + 共享投影的 CPU 回归。"""
import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "model"))

from sr_condition_config import (  # noqa: E402
    CONDITION_KINDS, ChainCondition, SRConditionConfig, with_split,
)
from sr_shared_proj import SharedSRProjection  # noqa: E402


# ---------- 条件配置 ----------

def test_legacy_default_accepts_everything_at_scale_one():
    cfg = SRConditionConfig()
    assert cfg.mode == "legacy"
    for chain in ("s", "r"):
        scale = cfg.as_scale(chain)
        assert set(scale) == set(CONDITION_KINDS)
        assert all(v == 1.0 for v in scale.values())


def test_legacy_rejects_partial_chain_config():
    half = ChainCondition(accepts={k: k != "state" for k in CONDITION_KINDS})
    with pytest.raises(ValueError, match="legacy mode requires"):
        SRConditionConfig(mode="legacy", s=half)


def test_split_requires_chains_to_differ():
    with pytest.raises(ValueError, match="identical chains"):
        SRConditionConfig(mode="split")


def test_with_split_reports_only_fields():
    cfg = with_split(SRConditionConfig(), s_off=("event", "geometry"), r_off=("plan",))
    desc = cfg.describe()
    # S 收 plan、R 不收 ⇒ plan 是 S 独有；R 收 event/geometry、S 不收 ⇒ R 独有。
    assert desc["s_only"] == ["plan"]
    assert desc["r_only"] == ["event", "geometry"]
    assert cfg.allows("s", "event") is False
    assert cfg.allows("s", "plan") is True
    assert cfg.allows("r", "plan") is False
    assert cfg.allows("r", "event") is True


def test_weight_zero_means_not_allowed():
    c = ChainCondition(weights={k: 0.0 for k in CONDITION_KINDS})
    assert c.allows("text") is False
    assert c.weight("text") == 0.0


def test_unknown_kind_is_rejected():
    with pytest.raises(ValueError):
        ChainCondition(accepts={"bogus": True})
    cfg = SRConditionConfig()
    with pytest.raises(ValueError):
        cfg.allows("s", "bogus")
    with pytest.raises(ValueError):
        cfg.chain("x")


# ---------- 共享投影 ----------

def test_shared_proj_is_exact_zero_at_init():
    proj = SharedSRProjection(dim=16, s_dim=8, r_dim=12, rank=4)
    d_s, d_r = proj(torch.randn(3, 16))
    assert d_s.shape == (3, 8) and d_r.shape == (3, 12)
    assert torch.count_nonzero(d_s) == 0
    assert torch.count_nonzero(d_r) == 0


def test_shared_proj_shapes_and_grad_after_dero():
    proj = SharedSRProjection(dim=8, s_dim=4, r_dim=6, rank=4, zero_init=False)
    out = proj(torch.randn(2, 8))
    assert out[0].shape == (2, 4) and out[1].shape == (2, 6)
    (out[0].sum() + out[1].sum()).backward()
    assert proj.to_s.weight.grad is not None
    assert proj.trunk[0].weight.grad is not None
    assert proj.trunk_r is None                      # 共享 trunk 时不建第二份
    assert proj.diagnostics()["shared_trunk"] is True


def test_shared_proj_independent_trunk_mode():
    proj = SharedSRProjection(dim=8, s_dim=4, r_dim=6, rank=4, share_trunk=False)
    assert proj.trunk_r is not None
    proj(torch.randn(1, 8))
    assert proj.diagnostics()["shared_trunk"] is False


def test_shared_proj_rejects_bad_shape():
    proj = SharedSRProjection(dim=8, s_dim=4, r_dim=6, rank=4)
    with pytest.raises(ValueError, match="cond must be"):
        proj(torch.randn(2, 7))
    with pytest.raises(ValueError):
        SharedSRProjection(dim=0, s_dim=4, r_dim=6)
