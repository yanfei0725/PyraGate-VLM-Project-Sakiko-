"""SPB / NASR / SDS-HWM 直连桥的 CPU 回归。"""
import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "model"))

from spb import SemanticPlanningBottleneck  # noqa: E402
from nasr import NASRRouter  # noqa: E402
from sds_hwm_bridge import SDSHWMBridge, encode_state_summary  # noqa: E402


class _Enc:
    def __init__(self, states, mask=None, camera=None, event=None):
        self.states = states
        self.mask = mask
        self.camera = camera
        self.event = event


# ---------- SPB ----------

def test_spb_zero_gate_gives_exact_zero_tokens():
    spb = SemanticPlanningBottleneck(dim=16, sem=8, n_slots=4, s_dim=6, r_dim=5)
    out = spb(torch.randn(2, 16))
    assert torch.count_nonzero(out.tokens) == 0
    assert out.chain_deltas is not None
    assert torch.count_nonzero(out.chain_deltas[0]) == 0
    assert out.chain_deltas[0].shape == (2, 6)
    assert out.chain_deltas[1].shape == (2, 5)
    assert out.loss is None            # 没有 target 就不算 loss


def test_spb_loss_only_in_train_with_matching_targets():
    spb = SemanticPlanningBottleneck(dim=8, sem=4, n_slots=3)
    pooled = torch.randn(2, 8)
    target = torch.randn(2, 4)

    spb.eval()
    assert spb(pooled, targets=target).loss is None

    spb.train()
    out = spb(pooled, targets=target)
    assert out.loss is not None and out.loss.dim() == 0
    assert out.loss.requires_grad

    with pytest.raises(ValueError, match="target dim"):
        spb(pooled, targets=torch.randn(2, 5))


def test_spb_reports_collapse_diagnostics():
    spb = SemanticPlanningBottleneck(dim=8, sem=4, n_slots=3)
    spb.train()
    out = spb(torch.randn(4, 8), targets=torch.randn(4, 4))
    d = out.diagnostics
    assert "cross_sample_var" in d          # 跨样本方差（防"只输出均值"）
    assert "slot_cosine_mean" in d          # 槽间可分性
    assert d["n_slots"] == 3


def test_spb_accepts_token_sequence_with_mask():
    spb = SemanticPlanningBottleneck(dim=8, sem=4, n_slots=2)
    pooled = torch.randn(2, 8)
    tokens = torch.randn(2, 5, 8)
    mask = torch.tensor([[1, 1, 0, 0, 0], [1, 1, 1, 1, 1]], dtype=torch.bool)
    out = spb(pooled, tokens=tokens, token_mask=mask)
    assert out.tokens.shape == (2, 2, 4)


def test_spb_bad_input_shapes_raise():
    spb = SemanticPlanningBottleneck(dim=8, sem=4, n_slots=2)
    with pytest.raises(ValueError, match="pooled must be"):
        spb(torch.randn(3))
    with pytest.raises(ValueError, match="tokens must be"):
        spb(torch.randn(1, 8), tokens=torch.randn(1, 4))


def test_spb_sensitivity_reports_per_slot_delta():
    spb = SemanticPlanningBottleneck(dim=8, sem=4, n_slots=3, gate_init=1.0)
    with torch.no_grad():
        spb.out.weight.normal_(0, 0.1)
    res = spb.sensitivity(torch.randn(1, 8), torch.randn(1, 8))
    assert res["total_delta"] >= 0
    assert len(res["per_slot_delta"]) == 3
    assert isinstance(res["field_specific"], bool)


# ---------- NASR ----------

def test_nasr_rejects_cap_of_one():
    with pytest.raises(ValueError, match="cap for s"):
        NASRRouter(caps={"s": 1.0, "r": 0.3})
    with pytest.raises(ValueError, match="cap for r"):
        NASRRouter(caps={"s": 0.3, "r": 1.5})


def test_nasr_init_gate_is_zero_so_no_injection():
    router = NASRRouter()
    route = router(sigma=0.9, task="cond", step=10_000)
    for chain in ("s", "r"):
        assert all(v == 0.0 for v in route.for_chain(chain).values())
    assert route.diagnostics["gate"] == 0.0


def test_nasr_uncond_is_strictly_zero_even_with_gate_open():
    router = NASRRouter()
    with torch.no_grad():
        router.out_gate.fill_(1.0)
    route = router(sigma=0.9, task="uncond", step=10_000)
    for chain in ("s", "r"):
        assert all(v == 0.0 for v in route.for_chain(chain).values())


def test_nasr_unavailable_group_is_zero():
    router = NASRRouter()
    with torch.no_grad():
        router.out_gate.fill_(1.0)
    route = router(sigma=0.5, availability={"state": False}, task="cond", step=10_000)
    assert route.for_chain("s")["state"] == 0.0
    assert route.for_chain("r")["state"] == 0.0


def test_nasr_high_sigma_prefers_global_on_s_chain():
    # cap 调高，否则两边都顶到 0.35 就看不出 σ 分层（cap 本身另有用例覆盖）
    router = NASRRouter(caps={"s": 0.9, "r": 0.9})
    with torch.no_grad():
        router.out_gate.fill_(1.0)
    hi = router(sigma=0.95, task="cond", step=10_000).for_chain("s")
    lo = router(sigma=0.05, task="cond", step=10_000).for_chain("s")
    assert hi["global"] > hi["local"]
    assert lo["local"] > lo["global"]


def test_nasr_weights_never_exceed_cap():
    router = NASRRouter(caps={"s": 0.3, "r": 0.2}, warmup_steps=0)
    with torch.no_grad():
        router.out_gate.fill_(5.0)
    route = router(sigma=1.0, task="cond", step=0)
    assert all(v <= 0.3 + 1e-6 for v in route.for_chain("s").values())
    assert all(v <= 0.2 + 1e-6 for v in route.for_chain("r").values())
    assert route.diagnostics["clipped"]


def test_nasr_warmup_scales_monotonically():
    router = NASRRouter(warmup_steps=100)
    assert router.warmup_scale(0) == 0.0
    assert router.warmup_scale(50) == pytest.approx(0.5)
    assert router.warmup_scale(100) == 1.0
    assert router.warmup_scale(500) == 1.0


def test_nasr_validates_inputs():
    router = NASRRouter()
    with pytest.raises(ValueError, match="sigma"):
        router(sigma=1.5)
    with pytest.raises(ValueError, match="sigma"):
        router(sigma=float("nan"))
    with pytest.raises(ValueError, match="task"):
        router(sigma=0.5, task="bogus")
    with pytest.raises(ValueError, match="confidence"):
        router(sigma=0.5, confidence=2.0)


# ---------- SDS <-> HWM bridge ----------

def test_bridge_zero_gate_outputs_exact_zero():
    bridge = SDSHWMBridge(s_dim=6, r_dim=5)
    enc = _Enc(torch.randn(2, 4, 54), torch.ones(2, 4))
    d_s, d_r = bridge(enc)
    assert d_s.shape == (2, 6) and d_r.shape == (2, 5)
    assert torch.count_nonzero(d_s) == 0 and torch.count_nonzero(d_r) == 0
    assert bridge.diagnostics()["zero_gate"] is True


def test_bridge_pooling_ignores_padding_slots():
    states = torch.zeros(1, 4, 54)
    states[0, 0, 0] = 2.0            # 只有槽0 有效
    mask = torch.tensor([[1.0, 0.0, 0.0, 0.0]])
    summary, coverage = encode_state_summary(_Enc(states, mask), hidden=64)
    assert summary[0, 0].item() == pytest.approx(2.0)   # 没被 3 个 padding 稀释
    assert coverage[0, 0].item() == pytest.approx(0.25)


def test_bridge_mask_shape_mismatch_raises():
    enc = _Enc(torch.randn(1, 4, 54), torch.ones(1, 3))
    with pytest.raises(ValueError, match="mask"):
        encode_state_summary(enc, hidden=8)


def test_bridge_accepts_camera_and_event():
    bridge = SDSHWMBridge(s_dim=4, r_dim=4)
    enc = _Enc(torch.randn(1, 2, 54), torch.ones(1, 2),
               camera=torch.randn(1, 3), event=torch.randn(1, 8))
    d_s, d_r = bridge(enc)
    assert d_s.shape == (1, 4)


def test_bridge_pads_short_event_vector():
    bridge = SDSHWMBridge(s_dim=4, r_dim=4)
    enc = _Enc(torch.randn(1, 2, 54), torch.ones(1, 2),
               camera=torch.randn(1, 5), event=torch.randn(1, 3))
    d_s, _ = bridge(enc)
    assert d_s.shape == (1, 4)
