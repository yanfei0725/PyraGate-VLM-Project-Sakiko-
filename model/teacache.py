#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""TeaCache：去噪步冗余缓存，采样循环级零训练加速（arXiv 2410.11806 等）。

调研出处：TeaCache (Sun et al.)；FramePack / vLLM-Omni / diffusers 实现。
算法（与本实现一致）：
  - 用便宜代理量判断"该不该跳过"：timestep 调制后的 noisy input（或第一块残差）
    的相对 L1，而不是昂贵的模型输出差。
  - 多项式 rescale 把输入差映射到估计输出差，跨步累积 acc。
  - acc > 阈值 → 全算并清零；否则复用上次缓存的残差，跳过主干。
  - 首步/末步强制全算（保证起止质量）。

设计要点：
  - 缓存逻辑放采样循环层，模型 forward 保持静态 → 避开 torch.compile 动态分支坑。
  - 缓存张量保持模型 dtype（bf16 不转 fp16），避免反复切精度。
  - 系数按模型离线拟合；本实现默认用单位多项式（保守），可按模型标定。
"""
import torch
from typing import Optional, List


class TeaCache:
    """采样循环的缓存判定器。不进模型 forward，不训练，不改权重。"""

    def __init__(self, rel_l1_thresh: float = 0.15,
                 poly_coeffs: Optional[List[float]] = None,
                 start_percent: float = 0.0,
                 end_percent: float = 1.0,
                 stride: int = 0,
                 enable_rel_l1: bool = True):
        self.thresh = float(rel_l1_thresh)
        # 默认恒等映射 y=x（保守）；论文按模型拟合，如 FLUX=[498.7,-283.8,55.9,-3.82,0.264]
        # Horner: coeffs=[a,b,c,...] 表示 a*x^n + b*x^(n-1) + ...；[1,0] 即 y=x。
        self.coeffs = list(poly_coeffs) if poly_coeffs else [1.0, 0.0]
        self.start_percent = float(start_percent)
        self.end_percent = float(end_percent)
        # 2026-12-07 接线修复：把 sample_video.py 里长期内联的「均匀隔步跳」
        # 收进本模块。stride>=2 时走标定后的 stride 策略（rel_l1 累积策略在
        # ckpt7807 上实测正反馈，不采用）；stride=0 回退旧的逐相对 L1 策略。
        self.stride = max(0, int(stride))
        # stride=0 且 enable_rel_l1=False 表示完全关闭（逐值等价旧采样）；
        # 只有显式需要 rel_l1 策略时才置 True。
        self.enable_rel_l1 = bool(enable_rel_l1)
        self.reset()

    def reset(self):
        self.cnt = 0
        self.acc = 0.0
        self.prev_modulated = None
        self.cached_residual = None
        self.step = 0
        self.compute_steps = 0
        self.skip_steps = 0

    def _rescale(self, delta: float) -> float:
        y = 0.0
        for c in self.coeffs:            # Horner 正序：a*x^n + b*x^(n-1) + ...
            y = y * delta + c
        return y

    def _in_window(self, total_steps: int) -> bool:
        if total_steps <= 0:
            return True
        lo = int(self.start_percent * total_steps)
        hi = int(self.end_percent * total_steps)
        return lo <= self.step < hi

    def should_compute(self, modulated_input: torch.Tensor,
                       total_steps: int, is_first: bool = False,
                       is_last: bool = False) -> bool:
        """判定当前步是否需要完整计算。modulated_input: 任意形状张量（如 ADA 调制输入）。"""
        if is_first or is_last:
            self.step += 1
            self.compute_steps += 1
            return True

        # stride 策略：与历史 sample_video.py:1102-1107 的内联版逐位同口径。
        # 首步/末步强制全算；窗口 [lo, hi) 内每 stride 步跳 1 步（复用上次速度场）。
        # 放在 self.step 自增之前，保证 step 就是当前去噪步号。
        if self.stride >= 2:
            lo = int(self.start_percent * total_steps)
            hi = int(self.end_percent * total_steps)
            skip = (lo <= self.step < hi
                    and (self.step - lo) % self.stride == self.stride - 1)
            self.step += 1
            if skip:
                self.skip_steps += 1
            else:
                self.compute_steps += 1
            return not skip

        if not self.enable_rel_l1:
            # stride=0 的回滚语义：完全关闭，不启用 rel_l1 累积策略。
            self.step += 1
            self.compute_steps += 1
            return True
        if not self._in_window(total_steps):
            self.step += 1
            self.compute_steps += 1
            return True

        with torch.no_grad():
            cur = modulated_input.detach().float()
            if self.prev_modulated is None:
                self.prev_modulated = cur.clone()
                self.step += 1
                self.compute_steps += 1
                return True
            denom = self.prev_modulated.abs().mean().clamp(min=1e-6)
            rel_l1 = float((cur - self.prev_modulated).abs().mean() / denom)
            self.prev_modulated = cur.clone()
            self.acc += self._rescale(rel_l1)

        compute = self.acc > self.thresh
        if compute:
            self.acc = 0.0
            self.compute_steps += 1
        else:
            self.skip_steps += 1
        self.step += 1
        return compute

    def cache(self, residual: torch.Tensor):
        """全算后缓存残差（保持 dtype，不转精度）。"""
        self.cached_residual = residual.detach().clone()

    def apply(self, x: torch.Tensor) -> torch.Tensor:
        """跳步时返回缓存残差；调用方负责把它加到当前输入。"""
        if self.cached_residual is None:
            return torch.zeros_like(x)
        r = self.cached_residual.to(dtype=x.dtype, device=x.device)
        if r.shape != x.shape:
            return torch.zeros_like(x)
        return r

    def summary(self) -> str:
        total = self.compute_steps + self.skip_steps
        rate = (self.skip_steps / total) if total else 0.0
        policy = (f"stride={self.stride}" if self.stride >= 2
                  else ("rel_l1" if self.enable_rel_l1 else "off"))
        return (f"[teacache] policy={policy} compute={self.compute_steps} "
                f"skip={self.skip_steps} skip_rate={rate:.1%} acc={self.acc:.4f}")


def _selfcheck():
    torch.manual_seed(0)
    # 场景A：变化大 → 应全部全算（判定器不误跳）
    tc_a = TeaCache(rel_l1_thresh=0.15)
    for s in range(20):
        mod = torch.randn(4, 8)
        tc_a.should_compute(mod, 20, is_first=(s == 0), is_last=(s == 19))
    assert tc_a.compute_steps == 20
    print("[teacache] high-change OK", tc_a.summary())

    # 场景B：相邻步同向渐变（贴近真实去噪轨迹）→ 应触发跳步
    tc_b = TeaCache(rel_l1_thresh=0.5)
    base = torch.randn(4, 8)
    drift = torch.randn(4, 8) * 0.002
    cur = base.clone()
    for s in range(20):
        cur = cur + drift
        mod = cur
        need = tc_b.should_compute(mod, 20, is_first=(s == 0), is_last=(s == 19))
        if need:
            tc_b.cache(torch.randn(4, 8))
        else:
            r = tc_b.apply(torch.randn(4, 8))
            assert r.shape == (4, 8) and torch.isfinite(r).all()
    print("[teacache] low-change OK", tc_b.summary())
    assert tc_b.skip_steps > 0 and tc_b.compute_steps < 20
    # 场景C：stride 策略必须复现 sample_video 的 20 步标定口径（跳 3,5,7,9,11）。
    tc_c = TeaCache(stride=2, start_percent=0.10, end_percent=0.65)
    skipped = []
    for s in range(20):
        if not tc_c.should_compute(torch.zeros(2, 2), 20,
                                   is_first=(s == 0), is_last=(s == 19)):
            skipped.append(s)
    assert skipped == [3, 5, 7, 9, 11], skipped
    print("[teacache] stride OK", tc_c.summary())
    # stride=0 + enable_rel_l1=False 必须完全关闭（逐值等价旧采样）。
    tc_off = TeaCache(stride=0, enable_rel_l1=False)
    assert all(tc_off.should_compute(torch.zeros(2, 2), 20) for _ in range(20))
    assert tc_off.skip_steps == 0
    print("[teacache] off OK", tc_off.summary())
    print("[teacache] selfcheck OK")


if __name__ == "__main__":
    _selfcheck()
