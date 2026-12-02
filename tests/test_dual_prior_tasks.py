from collections import Counter
from pathlib import Path
from types import SimpleNamespace
import sys

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from model.dual_prior_tasks import (
    PriorCondition, PriorTask, TaskSampler, TaskStats,
    assert_isolated_model, denoise, select_condition,
)


def test_task_sampling_is_weighted_and_independent_of_call_order():
    sampler = TaskSampler(1729, (3, 2, 1))
    addresses = [(step, micro) for step in range(1000) for micro in range(3)]
    choices = {pair: sampler.task(*pair) for pair in addresses}
    assert choices == {pair: sampler.task(*pair) for pair in reversed(addresses)}
    assert choices != {pair: TaskSampler(1730, (3, 2, 1)).task(*pair)
                       for pair in addresses}
    counts = Counter(choices.values())
    for task, n in zip(PriorTask, (1500, 1000, 500)):
        assert abs(counts[task] - n) < 100


def test_null_routes_no_legacy_kwargs_to_shared_model():
    class Probe(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.sds = True
            self.gain = torch.nn.Parameter(torch.tensor(1.0))

        def forward(self, xt, t_emb, text_emb, **kwargs):
            self.seen = kwargs
            return self.gain * (xt + t_emb + text_emb)

    probe = Probe()
    assert_isolated_model(probe)
    xt, t_emb, sigma = torch.ones(2, 1), torch.ones(2, 1), torch.ones(2, 1)
    scene = object()
    full = PriorCondition(torch.full((2, 1), float("nan")), torch.ones(2, 1, 1),
                          torch.ones(2, 1), torch.ones(2, 1), scene)
    partial = PriorCondition(torch.ones(2, 1))
    assert select_condition(PriorTask.FULL, full, partial) is full
    assert select_condition(PriorTask.PARTIAL, full, partial) is partial
    with pytest.raises(ValueError, match="partial"):
        select_condition(PriorTask.PARTIAL, full)
    with pytest.raises(ValueError, match="compiled_scene"):
        denoise(probe, xt, t_emb, sigma, full)
    null = select_condition(PriorTask.UNCOND, full, partial)
    prediction = denoise(probe, xt, t_emb, sigma, null)
    assert torch.equal(prediction, xt + t_emb)
    assert probe.seen["sigma"] is sigma
    assert not probe.seen["text_valid"].any()
    assert all(probe.seen[name] is None for name in
               ("text_tokens", "text_mask", "compiled_scene"))
    assert not set(probe.seen) & {"msp_targets", "gspx_targets", "vlm_hidden",
                                  "ref_latent", "style_tokens", "syntax_signals"}
    prediction.sum().backward()
    assert probe.gain.grad.item() == 4.0


@pytest.mark.parametrize("name", ("msp", "msm_encoder", "gspx", "syntax_compiler"))
def test_legacy_leakage_fails_closed(name):
    with pytest.raises(ValueError, match=name):
        assert_isolated_model(SimpleNamespace(sds=True, **{name: object()}))


def test_task_stats_track_true_sample_count_and_mean_microbatch_loss():
    stats = TaskStats()
    stats.record(PriorTask.PARTIAL, 2.0, [0.0, 0.3, 0.5, 0.7, 0.9, 1.0])
    stats.record(PriorTask.PARTIAL, 4.0, [0.4])
    row = stats.snapshot()["partial"]
    assert row["microbatches"] == 2 and row["samples"] == 7
    assert row["mean_microbatch_loss"] == 3.0
    assert list(row["sigma_counts"].values()) == [1, 2, 1, 1, 2]
    assert stats.snapshot()["full"]["mean_microbatch_loss"] is None


def test_gradient_diagnostics_read_shared_subset_without_writing_existing_grad():
    from model.dual_prior_tasks import gradient_conflict

    p = torch.nn.Parameter(torch.tensor([2.0, -3.0]))
    p.grad = torch.ones_like(p)
    loss_a = p.sum()
    loss_b = -2 * p.sum()
    result = gradient_conflict(loss_a, loss_b, (p,))
    assert result["cosine"] == pytest.approx(-1.0)
    assert result["norm_b"] == pytest.approx(2 * result["norm_a"])
    assert torch.equal(p.grad, torch.ones_like(p))
    loss_a.backward()
    assert torch.equal(p.grad, torch.full_like(p, 2.0))


def test_real_sds_cpu_null_is_independent_of_all_prompt_inputs(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "model"))
    from sakiko import UViT3D, UViT3DConfig

    cfg = UViT3DConfig.tiny()
    overrides = {
        "sds_enabled": True, "sds_core_rounds": 1, "sds_comm_rank": 16,
        "sds_stem_layers": 1, "sds_tail_layers": 1,
        "enc_depth": 1, "dec_depth": 1, "bottleneck_depth": 0,
        "msp_enabled": False, "srf_enabled": False, "hafb_enabled": False,
        "fsdtcwpt_enabled": False, "fused_ln_grn": False,
        "hgm_replace_ffn": False, "attn_backend": "sdpa", "grad_checkpoint": False,
        "pyramid": False, "in_channels": 4, "out_channels": 4,
    }
    for key, value in overrides.items():
        setattr(cfg, key, value)
    model = UViT3D(cfg).eval()
    assert_isolated_model(model)
    xt = torch.randn(1, 4, 2, 8, 8)
    t_emb, sigma = torch.randn(1, 16), torch.full((1, 1), 0.5)
    full = PriorCondition(torch.ones(1, 32))
    partial = PriorCondition(torch.full((1, 32), 0.2))
    poisoned = PriorCondition(torch.full((1, 32), float("nan")),
                              torch.full((1, 3, 32), float("nan")),
                              torch.ones(1, 3), torch.ones(1, 1), object())
    with torch.no_grad():
        results = {task: denoise(model, xt, t_emb, sigma,
                                 select_condition(task, full, partial)) for task in PriorTask}
        null = denoise(model, xt, t_emb, sigma,
                       select_condition(PriorTask.UNCOND, poisoned, poisoned))
    assert all(pred.shape == xt.shape and bool(pred.isfinite().all())
               for pred in results.values())
    assert torch.equal(null, results[PriorTask.UNCOND])
