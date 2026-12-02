"""统一边界注册表 + NASR 步号来源边界的 CPU 回归。"""
import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "model"))

from arch_boundaries import (  # noqa: E402
    audit, audit_frozen_files, audit_null_contract, audit_partial_contract,
    audit_switch_defaults, audit_wiring,
)
from nasr import NASRRouter  # noqa: E402


def test_all_new_switches_are_opt_in():
    r = audit_switch_defaults(ROOT)
    assert r["status"] == "PASS"
    assert r["n_break"] == 0
    assert r["sampling"]["--astree"]["got"] is False


def test_frozen_hash_drift_is_reported_even_when_sakiko_changed():
    if not (ROOT / "artifacts" / "BASELINE_SDS_FROZEN.json").is_file():
        pytest.skip("artifacts/BASELINE_SDS_FROZEN.json 未随仓库分发（内部冻结基线）")
    r = audit_frozen_files(ROOT)
    assert r["n_total"] == 7
    assert "model/sakiko.py" in r["files"]
    # 不假设一定无漂移；关键是漂移必须被看见，而不是被静默当成 PASS。
    assert r["status"] in ("PASS", "DRIFT")
    assert all("want" in v and "got" in v for v in r["files"].values())


def test_strict_null_and_partial_contracts_hold():
    assert audit_null_contract(ROOT)["status"] == "PASS"
    assert audit_partial_contract(ROOT)["status"] == "PASS"


def test_all_candidate_modules_now_have_production_consumers():
    r = audit_wiring(ROOT)
    assert r["n_unwired"] == 0
    assert "model/train_staged.py" in r["modules"]["dual_prior_tasks"]["production"]
    assert "model/train_staged.py" in r["modules"]["partial_sidecar"]["production"]
    assert "tools/sample_video.py" in r["modules"]["astree_denoise_loop"]["production"]
    assert "model/sakiko.py" in r["modules"]["spb"]["production"]
    assert "model/sakiko.py" in r["modules"]["plan_cond_proj"]["production"]


def test_full_audit_has_no_hard_break():
    r = audit(ROOT)
    assert r["status"] != "BREAK"
    assert r["hard_failures"] == []


def test_nasr_step_source_is_explicit_when_external_step_missing():
    router = NASRRouter(warmup_steps=10)
    with torch.no_grad():
        router.out_gate.fill_(1.0)
    a = router(sigma=0.8, task="cond")
    b = router(sigma=0.8, task="cond")
    assert a.diagnostics["step_source"] == "internal_counter"
    assert a.diagnostics["step"] == 0
    assert b.diagnostics["step"] == 1
    assert b.scale > a.scale          # warmup 不再静默恒为 0

    c = router(sigma=0.8, task="cond", step=100)
    assert c.diagnostics["step_source"] == "external"
    assert c.diagnostics["step"] == 100


def test_nasr_uncond_still_zero_with_fallback_step():
    router = NASRRouter(warmup_steps=10)
    with torch.no_grad():
        router.out_gate.fill_(1.0)
    route = router(sigma=0.9, task="uncond")
    assert all(w == 0.0 for group in route.weights.values() for w in group.values())
    assert route.diagnostics["step_source"] == "internal_counter"
