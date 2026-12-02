"""train_staged.py 双先验接线的静态契约 + 条件选择行为回归。"""
import ast
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "model"))

from dual_prior_tasks import (  # noqa: E402
    PriorCondition, PriorTask, TaskSampler, TaskStats, select_condition,
)

_TRAIN = (ROOT / "model" / "train_staged.py").read_text(encoding="utf-8")


def _cli_defaults():
    tree = ast.parse(_TRAIN)
    out = {}
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call) or not isinstance(node.func, ast.Attribute):
            continue
        if node.func.attr != "add_argument" or not node.args:
            continue
        try:
            name = ast.literal_eval(node.args[0])
        except (ValueError, SyntaxError):
            continue
        if not isinstance(name, str):
            continue
        default = None
        has_default = False
        store_true = False
        for kw in node.keywords:
            if kw.arg == "default":
                has_default = True
                try:
                    default = ast.literal_eval(kw.value)
                except (ValueError, SyntaxError):
                    default = "<expr>"
            if kw.arg == "action" and isinstance(kw.value, ast.Constant):
                store_true = kw.value.value == "store_true"
        if not has_default and store_true:
            default = False
        out[name] = default
    return out


def test_dual_prior_cli_exists_and_defaults_off():
    d = _cli_defaults()
    assert d.get("--dual-prior") is False
    assert d.get("--dual-prior-seed") == 20261202
    assert list(d.get("--dual-prior-weights") or []) == [2, 1, 1]
    assert d.get("--partial-sidecar") == ""


def test_training_wiring_markers_present():
    for marker in ("assert_isolated_model(model)", "TaskSampler(", "_task_stats.record",
                   "_prior_task_label = None", 'model._train_step = int(step)',
                   '"dual_prior_stats"', "PartialSidecar.load("):
        assert marker in _TRAIN, f"训练接线缺少标记: {marker}"


def test_task_sampler_dispatch_is_deterministic_and_covers_all_tasks():
    sampler = TaskSampler(seed=7)
    seen = {sampler.task(step, 0) for step in range(200)}
    assert seen == set(PriorTask)
    assert [sampler.task(11, 0) for _ in range(3)] == [sampler.task(11, 0)] * 3


def test_uncond_clears_every_condition_but_keeps_shape():
    full = PriorCondition(text_emb=torch.ones(2, 8), text_tokens=torch.ones(2, 3, 4),
                          text_mask=torch.ones(2, 3, dtype=torch.bool),
                          compiled_scene=object())
    uncond = select_condition(PriorTask.UNCOND, full)
    assert torch.count_nonzero(uncond.text_emb) == 0
    assert uncond.text_emb.shape == full.text_emb.shape
    assert uncond.text_tokens is None and uncond.text_mask is None
    assert uncond.compiled_scene is None


def test_partial_rejects_missing_sidecar_condition():
    full = PriorCondition(text_emb=torch.ones(2, 8))
    try:
        select_condition(PriorTask.PARTIAL, full, None)
    except ValueError:
        pass
    else:
        raise AssertionError("partial 无独立条件时必须 fail-closed")


def test_task_stats_records_sigma_histogram():
    stats = TaskStats()
    stats.record(PriorTask.FULL, 0.5, [0.1, 0.4, 0.95])
    snap = stats.snapshot()
    assert snap["full"]["samples"] == 3
    assert sum(snap["full"]["sigma_counts"].values()) == 3
