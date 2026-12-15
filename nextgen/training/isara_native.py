"""iSARA for nextgen (native port, 2026-12-12).

Ports the old production iSARA (iREPA + SARA-lite TRD + CREPA + GPA) onto
NextGenDualStrand without touching the old UViT3D stack.

Design:
  * A tap hook on NextGenDualStrand captures the encoder feature [B,N,D]
    right after the block stack (before final_norm), under a dedicated flag.
  * Projection layers (isara_proj Conv2d, sara_text_align Linear) are attached
    to a small wrapper module so the main model state_dict stays clean and the
    feature tap has no parameters of its own.
  * Loss kernels are imported from model/isara/* verbatim (same math, same
    teacher cache format [F,P,D]).

Defaults ON with explicit rollback: NEXTGEN_ISARA=0 disables entirely.

2026-12-15 iREPA 口径修复（全部默认走新路径，保留 env 回滚）：
  * 学生侧不再 spatial z-score（PYRAGATE_NG_ISARA_STUDENT_ZSCORE=1 回滚）；
  * (T,H,W) 网格子采样替代 1D 池化（PYRAGATE_NG_ISARA_GRID_CAP 调 token 上限）；
  * 优先中段 tap（PYRAGATE_NG_ISARA_TAP=last 回滚）；
  * step>=PYRAGATE_NG_ISARA_STOP(默认12000) 后早停对齐（=0 回滚）。
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

_PYRAGATE = Path(__file__).resolve().parents[2]
_MODEL_DIR = _PYRAGATE / "model"
if str(_MODEL_DIR) not in sys.path:
    sys.path.insert(0, str(_MODEL_DIR))


def isara_enabled() -> bool:
    return os.environ.get("NEXTGEN_ISARA", "1").strip().lower() not in {
        "0", "false", "no", "off"}


class Conv2dAsLinear(nn.Module):
    """Conv2d(k=3,pad=1) 的 unfold+Linear 等价实现（ROCm 无 MIOpen Conv2d）。

    CPU 实测 max_abs_diff=4.9e-6 (bf16)。权重 shape 与 nn.Conv2d 一致，
    所以 state_dict 与旧 isara_proj 兼容。
    """
    def __init__(self, in_ch: int, out_ch: int, k: int = 3, padding: int = 1,
                 bias: bool = True):
        super().__init__()
        self.in_ch, self.out_ch, self.k, self.padding = in_ch, out_ch, k, padding
        self.weight = nn.Parameter(torch.empty(out_ch, in_ch * k * k))
        self.bias = nn.Parameter(torch.empty(out_ch)) if bias else None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, C, H, W = x.shape
        u = F.unfold(x, self.k, padding=self.padding)       # [B, C*k*k, H*W]
        y = F.linear(u.transpose(1, 2), self.weight, self.bias)
        return y.transpose(1, 2).reshape(B, self.out_ch, H, W)

    def load_conv2d_state(self, sd: dict):
        """从旧 nn.Conv2d state_dict 载入（weight [O,I,3,3]）。"""
        w = sd["weight"].reshape(self.out_ch, -1)
        with torch.no_grad():
            self.weight.copy_(w)
            if self.bias is not None and "bias" in sd:
                self.bias.copy_(sd["bias"])


class NextGenISARA(nn.Module):
    """Student-side projection layers + loss for nextgen.

    The feature tap is produced by NextGenDualStrand.forward(return_info=True)
    via info['isara_tap'] = [B,N,D] when model.isara_tap_on is True.
    """

    def __init__(self, d_model: int, d_repa: int = 384, text_dim: int = 4096,
                 patch_size=(1, 2, 2)):
        super().__init__()
        self.d_repa = int(d_repa)
        self.patch_size = tuple(patch_size)
        self.isara_proj = Conv2dAsLinear(int(d_model), self.d_repa,
                                         k=3, padding=1)
        self.sara_text_align = nn.Linear(int(text_dim), self.d_repa, bias=False)
        self.on = True
        self.last_stats: dict = {}
        # 2026-12-15 iREPA 口径：
        # 1) 学生/教师都做 spatial z-score（对称）。实测关掉学生侧 z-score 后
        #    学生 Gram 矩阵被共同均值主导、与 z-score 教师不匹配，trd 尺度从
        #    ~0.06 暴涨 18× 到 ~1.07，100 步 A/B 让 σ=1 四层 cos 全面下降；
        #    故默认恢复对称 z-score（PYRAGATE_NG_ISARA_STUDENT_ZSCORE=0 可复现旧试验）；
        # 2) 用 (T,H,W) 网格子采样替代 1344→256 + grid=(1,16,16)；
        # 3) 优先取中段 tap；到 stop_step 后关闭对齐，避免与去噪目标长期争梯度。
        self.student_zscore = os.environ.get(
            "PYRAGATE_NG_ISARA_STUDENT_ZSCORE", "1").strip().lower() in {"1", "true", "yes", "on"}
        self.use_mid_tap = os.environ.get(
            "PYRAGATE_NG_ISARA_TAP", "mid").strip().lower() != "last"
        self.grid_cap = int(os.environ.get("PYRAGATE_NG_ISARA_GRID_CAP", "336") or 336)
        # HASTE 在 400K 训练的 100K/250K 早停；本仓总步数 15K，保守取 12K。
        # 0 = 不早停（显式回滚）。
        self.stop_step = int(os.environ.get("PYRAGATE_NG_ISARA_STOP", "12000") or 0)

    # -- methods expected by the ported loss kernels ------------------------
    def conv_project(self, tap: torch.Tensor, grid):
        from isara.irepa_proj import conv_project
        return conv_project(tap, self.isara_proj, grid)

    @staticmethod
    def spatial_zscore(feat: torch.Tensor) -> torch.Tensor:
        from isara.irepa_proj import spatial_zscore
        return spatial_zscore(feat)

    def saliency(self, stu, tea, text_emb):
        from isara.sara_router import saliency
        # nextgen text is [B,4,text_dim] (4 slots); the router expects pooled
        # [B,text_dim] so its per-token broadcast matches [B,N,D].
        if text_emb.ndim == 3:
            text_emb = text_emb.mean(dim=1)
        return saliency(self.sara_text_align, stu, tea, text_emb)

    def forward(self, model_out_info: dict, x0: torch.Tensor,
                text_emb: torch.Tensor, sigma: torch.Tensor,
                fpath: str, repa_cache_dir: str, step: int,
                weight: float = 0.20, trd_weight: float = 1.0,
                warmup: int = 50, crepa_weight: float | None = None,
                level: str = "full"):
        """Return (loss, stats). All inputs are on-device tensors.

        level: full = iREPA+TRD+GPA+CREPA（默认，完整四件套）
               lite = iREPA+TRD，砍 CREPA 多视图 + GPA path 网络（省显存/步时）
               off  = 全关（等价 NEXTGEN_ISARA=0）
        """
        if not self.on or not isara_enabled() or str(level).strip().lower() == "off":
            return x0.new_zeros((), dtype=torch.float32), dict(enabled=False)
        # 对齐早停：到点后完全退出，不再与 flow-matching 去噪目标争梯度。
        if self.stop_step > 0 and int(step) >= self.stop_step:
            return x0.new_zeros((), dtype=torch.float32), dict(
                enabled=False, early_stopped=True, stop_step=self.stop_step)
        level = str(level).strip().lower()
        # RouteREPA：有路由对齐支路时优先用它（多层 (1-g)*h 求和）；
        # 否则退回中段 tap / 旧末层 tap。
        tap = model_out_info.get("isara_tap_router")
        if tap is None and self.use_mid_tap:
            tap = model_out_info.get("isara_tap_mid")
        if tap is None:
            tap = model_out_info.get("isara_tap")
        if tap is None:
            raise RuntimeError("[isara][fatal] nextgen forward 未暴露 isara_tap")
        from isara.dataset_repa import target_path, load_target
        from isara.irepa_proj import align_tokens, subsample_grid
        from isara.sara_router import or_pair_weights
        from isara.combined_loss import trd_loss as _trd_loss

        path = target_path(repa_cache_dir, fpath)
        if not path or not os.path.isfile(path):
            raise FileNotFoundError(path or "<empty repa_cache_dir>")
        tea = load_target(path, x0.device, self.d_repa)      # [F,P,D] fp32 detach
        B = x0.shape[0]
        pt, ph, pw = self.patch_size
        T0, H0, W0 = int(x0.shape[2]), int(x0.shape[3]), int(x0.shape[4])
        Hg, Wg = max(1, H0 // ph), max(1, W0 // pw)
        # conv_project expects feat [B,N,C] and grid=(T,H,W) with N==T*H*W.
        Tg = max(1, T0 // pt)
        if tap.shape[1] != Tg * Hg * Wg:
            # nextgen patchify pads frames to a multiple of pt; use padded T.
            Tg = max(1, tap.shape[1] // (Hg * Wg))
        grid = (Tg, Hg, Wg)
        # 2026-12-15：按原 (T,H,W) 网格做确定性子采样（默认 ≤336 token），
        # 不再 adaptive_avg_pool1d 到 256 并强制 grid=(1,16,16)。
        # 后者把 3D 时空布局压成单帧，直接抹掉 iREPA 要监督的空间对比度。
        # PYRAGATE_NG_ISARA_GRID_CAP=256 可回到旧 token 数（但仍保留 3D 网格）。
        tap, grid = subsample_grid(tap, grid, cap=self.grid_cap)
        stu_conv, _ = self.conv_project(tap, grid)
        tea_main = tea[0:1] if tea.ndim == 3 else tea
        # 2026-12-15：必须传实际子采样网格。旧版不传，align_tokens 用 x0 推断
        # 1344 而学生只有 336，静默 mean fallback -> 学生特征塌成常数 -> TRD 梯度恒 0。
        stu_raw, tea_raw = align_tokens(stu_conv, tea_main, x0, self.patch_size,
                                        grid=grid)

        w = self.saliency(stu_raw.detach(), tea_raw.detach(), text_emb)
        W = or_pair_weights(w)
        # 2026-12-15 A/B 结论：学生侧不做 z-score 会让 trd 尺度 ×18 并破坏
        # σ=1 结构，因此默认学生/教师都做 spatial z-score（对称）。
        # PYRAGATE_NG_ISARA_STUDENT_ZSCORE=0 复现「仅教师 z-score」的失败试验。
        s = self.spatial_zscore(stu_raw) if self.student_zscore else stu_raw.float()
        t = self.spatial_zscore(tea_raw).detach()
        trd = _trd_loss(s, t, W)

        crepa = None
        cw = crepa_weight
        if cw is None:
            cw = float(os.environ.get("ISARA_CREPA_WEIGHT", "0.5") or 0)
        if level == "lite":
            cw = 0.0   # lite 砍掉 CREPA 多视图相关矩阵
        if cw > 0 and tea.ndim == 3 and tea.shape[0] > 1:
            try:
                from isara.crepa_proxy import crepa_trd
                crepa = crepa_trd(s, tea, x0, self.patch_size, T0, W, d=None)
            except Exception as e:
                if not getattr(self, "_crepa_warned", False):
                    self._crepa_warned = True
                    print(f"[isara][crepa-warn] {type(e).__name__}: {str(e)[:120]}", flush=True)

        _fw, _gw = 1.0, 0.0
        path_mode = os.environ.get("ISARA_ALIGN_PATH", "both").strip().lower()
        if path_mode != "forward" and level != "lite":
            # GPA path_weights 是额外 sigma 网络；lite 档直接用 forward-only 权重。
            try:
                from isara.gpa_policy import path_weights
                _fw, _gw = path_weights(sigma)
            except Exception:
                pass

        scale = (float(step) / warmup) if (step < warmup and warmup > 0) else 1.0
        loss = (float(weight) * float(trd_weight) * scale * trd * (_fw + _gw))
        if crepa is not None:
            loss = loss + (float(cw) * float(weight) * scale * crepa)
        stats = dict(enabled=True, level=level, trd=float(trd.detach()),
                     crepa=float(crepa.detach()) if crepa is not None else 0.0,
                     align_fwd=_fw, align_gen=_gw,
                     route=float(w.detach().mean()), scale=scale)
        self.last_stats = stats
        return loss, stats
