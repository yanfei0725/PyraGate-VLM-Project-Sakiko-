"""采样器 ASTree 适配器的 CPU 回归：不抢积分、不传错步号、严格 Null 无隐藏语义。"""
import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "model"))
sys.path.insert(0, str(ROOT / "tools"))

from astree_denoise_loop import ASTreeDenoiseLoop  # noqa: E402
from astree_scheduler import ASTreeScheduler, InteractionGranularity, SemanticIntent  # noqa: E402
import sample_video  # noqa: E402


class RecordingBackbone:
    def __init__(self):
        self.calls = []

    def __call__(self, x, t_emb=None, text_emb=None, sigma=None,
                 crossmodal_budget=None, skip_blocks=None, **kwargs):
        self.calls.append({
            "t_emb": t_emb, "text_emb": text_emb, "sigma": sigma,
            "budget": crossmodal_budget, "skip": skip_blocks,
        })
        return x + 1.0


def _runtime(total_steps=8):
    backbone = RecordingBackbone()
    loop = ASTreeDenoiseLoop(
        backbone,
        ASTreeScheduler(num_blocks=4, total_steps=total_steps, skip_enabled=False),
        apply_skips=False, mutate_budget=False, budget_ceiling=0.5,
    )
    loop.set_intent(SemanticIntent(
        InteractionGranularity.COARSE, "A_to_B", 0.6, 0.2))
    return backbone, loop


def test_run_sample_forward_without_astree_is_one_plain_call():
    backbone = RecordingBackbone()
    x = torch.zeros(1, 2, 1, 1, 1)
    t = torch.zeros(1, 4)
    txt = torch.zeros(1, 8)
    out = sample_video.run_sample_forward(backbone, None, x, t, txt, 3, sigma=0.7)
    assert len(backbone.calls) == 1
    assert torch.equal(out, x + 1.0)
    assert backbone.calls[0]["sigma"] == 0.7


def test_astree_adapter_preserves_latent_and_records_step_index():
    backbone, loop = _runtime()
    x = torch.zeros(1, 2, 1, 1, 1)
    before = x.clone()
    t = torch.zeros(1, 4)
    txt = torch.zeros(1, 8)
    out = sample_video.run_sample_forward(
        backbone, loop, x, t, txt, 7, sigma=0.4,
        crossmodal_budget=0.9, text_tokens=None, compiled_scene=None)
    assert len(backbone.calls) == 1
    assert backbone.calls[0]["sigma"] == 0.4
    # wrapper 只做条件调度，不能自行 Euler 更新 latent
    assert torch.equal(x, before)
    assert torch.equal(out, before + 1.0)
    assert backbone.calls[0]["skip"] is None
    assert loop.forward_calls == 1
    assert loop.last_budget <= 0.5


def test_null_forward_zeroes_text_and_restores_planners():
    class M:
        def __init__(self):
            self.msp = object()
            self.gspx = object()
            self.syntax_compiler = object()

        def __call__(self, x, t_emb, text_emb, **kwargs):
            return text_emb.clone()

    model = M()
    original = (model.msp, model.gspx, model.syntax_compiler)
    txt = torch.ones(1, 8)
    out = sample_video.null_sample_forward(model, torch.zeros(1), txt, txt)
    assert torch.count_nonzero(out) == 0
    assert (model.msp, model.gspx, model.syntax_compiler) == original


def test_predict_step_signature_accepts_step_index():
    import inspect
    src = inspect.getsource(sample_video.main)
    assert "predict_step(x, t_emb, sigma, i)" in src
    assert "predict_step(x, t_emb, sigma)" not in src
