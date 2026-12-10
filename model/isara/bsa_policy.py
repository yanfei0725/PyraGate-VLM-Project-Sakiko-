"""BSA 稀疏策略层：档位、重要性保护、局部连续性、渐进稀疏、质量回退。

设计原则
--------
1. **不碰 `bsa_attention.py`**（Dense 兼容基线，且训练进程正在用）。
2. 每一项改进都能单独开关，便于 A/B；全部关闭时行为等价于原选择逻辑。
3. 稀疏度只通过 schedule 的 `kv_keep` / `q_keep` 表达，attention 内部不写死。

三档保留率（用户 2026-12-04 19:28 指定）
----------------------------------------
    保守 conservative  0.76  当前参考基线
    默认 default       0.60  首选验证
    激进 aggressive    0.40  独立压力测试

四项改进
--------
- **重要性保护**：块分数叠加「语义显著性 + 运动/信息量」，避免把高信息块裁掉。
  语义显著性来自 query 侧相似度（已有），运动量用块均值的帧间差分近似，
  信息量用块内离散度近似。二者都不需要原始 latent。
- **局部连续性保护**：块分数先做邻域平滑再加权混合，使空间上相邻的块
  分数接近、倾向一起保留，避免某片区域被切碎。
- **渐进稀疏**：warmup 期全保留 → 线性/余弦降到目标保留率，稳定后再到激进档。
- **质量回退**：监测 loss 相对 EMA 的突升、gnorm 尖峰、路由熵过低，
  触发时临时提高保留率，异常消失后缓慢恢复。
"""
from __future__ import annotations

import math
import os
from dataclasses import dataclass, field

import torch
import torch.nn.functional as F

# 三档保留率
TIERS: dict[str, dict] = {
    "conservative": {"kv_keep": 0.76, "q_keep": 0.76, "desc": "当前参考基线"},
    "default": {"kv_keep": 0.60, "q_keep": 0.60, "desc": "首选验证"},
    "aggressive": {"kv_keep": 0.40, "q_keep": 0.40, "desc": "独立压力测试"},
}

# 权重（环境变量可覆盖，便于扫参）
W_DISP = float(os.environ.get("BSA_W_DISPERSION", "0.15"))   # 块内离散度（信息量）
W_MOTION = float(os.environ.get("BSA_W_MOTION", "0.15"))     # 块间帧差（运动）
W_SMOOTH = float(os.environ.get("BSA_W_SMOOTH", "0.35"))     # 邻域平滑混合系数
SMOOTH_K = int(os.environ.get("BSA_SMOOTH_K", "3"))          # 平滑核宽（奇数）


def tier_keep(tier: str) -> tuple[float, float]:
    """返回 (q_keep, kv_keep)。"""
    t = TIERS.get(tier)
    if t is None:
        raise KeyError(f"未知档位 {tier!r}，可选 {list(TIERS)}")
    return float(t["q_keep"]), float(t["kv_keep"])


# --------------------------------------------------------------------------- #
# 重要性保护
# --------------------------------------------------------------------------- #
def importance_terms(kp: torch.Tensor, nb: int, bs: int) -> tuple[torch.Tensor, torch.Tensor]:
    """返回 (dispersion, motion)，都是 [B,H,nb] 的非负分数。

    dispersion: 块内 key 的离散度 —— 纹理/细节丰富的块信息量大。
    motion:     相邻块均值 key 的差分范数 —— 帧间变化大的块运动关联强。

    注意：这里用 **key 自身**近似，不需要原始 latent。若后续能拿到真实
    帧差（latent 的 Δx），直接替换 motion 会更准。
    """
    B, H, Np, D = kp.shape
    kb = kp.reshape(B, H, nb, bs, D).float()
    disp = kb.std(dim=3).mean(dim=-1)                        # [B,H,nb]
    kb_mean = kb.mean(dim=3)                                 # [B,H,nb,D]
    if nb > 1:
        mot = (kb_mean[:, :, 1:] - kb_mean[:, :, :-1]).norm(dim=-1)
        mot = F.pad(mot, (0, 1))                             # 末块复用前一差分
    else:
        mot = torch.zeros_like(disp)
    return disp, mot


def _zscore(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """按最后一维标准化，避免不同量纲的分数直接相加被尺度主导。"""
    m = x.mean(dim=-1, keepdim=True)
    s = x.std(dim=-1, keepdim=True).clamp_min(eps)
    return (x - m) / s


def importance_boost(kp: torch.Tensor, nb: int, bs: int,
                     w_disp: float = W_DISP, w_motion: float = W_MOTION) -> torch.Tensor:
    """重要性保护项，返回 [B,H,nb]，可直接加到 kv_logits 上。"""
    if w_disp <= 0 and w_motion <= 0:
        return torch.zeros(kp.shape[0], kp.shape[1], nb, device=kp.device, dtype=torch.float32)
    disp, mot = importance_terms(kp, nb, bs)
    return w_disp * _zscore(disp) + w_motion * _zscore(mot)


# --------------------------------------------------------------------------- #
# 局部连续性保护
# --------------------------------------------------------------------------- #
def smooth_block_logits(logits: torch.Tensor, k: int = SMOOTH_K,
                        alpha: float = W_SMOOTH) -> torch.Tensor:
    """块分数邻域平滑：`(1-alpha)*自身 + alpha*邻域均值`。

    token 顺序是 (T, H, W) 展平，块沿该顺序连续覆盖，所以一维邻域平均
    近似了空间连续性。alpha=0 时原样返回。
    """
    if alpha <= 0 or k <= 1 or logits.shape[-1] < 3:
        return logits
    kk = max(3, int(k) | 1)                     # 强制奇数
    pad = kk // 2
    x = F.pad(logits, (pad, pad), mode="replicate")
    # 用平均池化实现可微的邻域均值
    nb = logits.shape[-1]
    pooled = F.avg_pool1d(x, kernel_size=kk, stride=1)[..., :nb]
    return (1.0 - alpha) * logits + alpha * pooled


# --------------------------------------------------------------------------- #
# 渐进稀疏
# --------------------------------------------------------------------------- #
@dataclass
class ProgressiveSparsitySchedule:
    """warmup 全保留 → 逐步降到目标保留率。

    - `warmup_steps` 内：keep=1.0（等价全注意力）
    - `warmup_steps` ~ `warmup_steps+ramp_steps`：cosine 从 1.0 降到 target_keep
    - 之后：稳定在 target_keep
    """
    target_keep: float = 0.60
    warmup_steps: int = int(os.environ.get("BSA_WARMUP_STEPS", "1000"))
    ramp_steps: int = int(os.environ.get("BSA_RAMP_STEPS", "2000"))
    start_keep: float = 1.0
    tau_start: float = 2.0
    tau_end: float = 0.5
    tau_steps: int = 2000
    _state_cache: dict = field(default_factory=dict, repr=False)

    def _keep_at(self, s: int) -> float:
        if s < self.warmup_steps:
            return 1.0
        # ramp_steps=1 是「立刻到位」的配置（不渐进）。此时 t=(s-warmup)/1，
        # s==warmup 时 t=0 → cosine 0 → 仍返回 1.0，等于没生效。
        # 实测踩过：端到端测速用 ramp_steps=1，keep 一直是 1.0，稀疏成了空转。
        if self.ramp_steps <= 1:
            return self.target_keep
        t = min(1.0, (s - self.warmup_steps) / self.ramp_steps)
        # cosine 下降：前期慢、后期也慢，中段变化快
        w = 0.5 * (1.0 - math.cos(math.pi * t))
        return self.start_keep + (self.target_keep - self.start_keep) * w

    def state(self, step: int | None = None) -> dict:
        if step is None:
            # 与 AnnealedSparsitySchedule 一致：None 时读模块级全局步号，
            # 训练循环通过 _set_bsa_step(step) 每步更新它。
            try:
                from .bsa_attention import get_global_step
                s = int(get_global_step())
            except Exception:
                s = 0
        else:
            s = int(step)
        if s < self.warmup_steps:
            return {"active": False, "sparsity": 0.0, "q_keep": 1.0,
                    "kv_keep": 1.0, "tau": self.tau_start, "step": s}
        keep = self._keep_at(s)
        t = min(1.0, (s - self.warmup_steps) / max(1, self.tau_steps))
        tau = self.tau_start + (self.tau_end - self.tau_start) * t
        return {"active": True, "sparsity": 1.0 - keep,
                "q_keep": keep, "kv_keep": keep, "tau": tau, "step": s}


# --------------------------------------------------------------------------- #
# 质量回退
# --------------------------------------------------------------------------- #
class GuardedSchedule:
    """包在任意 schedule 外层：检测到异常时临时提高保留率。

    监测三路信号（都走 `observe()`，由训练循环或 attention 内部上报）：
      - loss 相对 EMA 突升超过 `loss_rel` 倍
      - gnorm 超过 EMA 的 `gnorm_rel` 倍（尖峰）
      - 路由熵低于 `entropy_floor`（选择过度集中，容易把信息块裁光）

    触发时 `boost` 上调 `boost_step`（上限 `boost_max`），异常消失
    `recover_after` 步后按 `recover` 缓慢回落。
    """

    def __init__(self, inner, *, boost_step: float = 0.10, boost_max: float = 0.30,
                 recover: float = 0.95, recover_after: int = 20,
                 loss_rel: float = 1.15, gnorm_rel: float = 5.0,
                 entropy_floor: float = 0.15):
        self.inner = inner
        self.boost_step = float(boost_step)
        self.boost_max = float(boost_max)
        self.recover = float(recover)
        self.recover_after = int(recover_after)
        self.loss_rel = float(loss_rel)
        self.gnorm_rel = float(gnorm_rel)
        self.entropy_floor = float(entropy_floor)

        self.boost = 0.0
        self._loss_ema: float | None = None
        self._gnorm_ema: float | None = None
        self._clean_streak = 0
        self.last_triggers: list[str] = []
        self.trigger_count = 0
        self.last_route_entropy: float | None = None

    # -- 上报 ---------------------------------------------------------------
    def note_route_entropy(self, ent: float) -> None:
        """attention 内部上报：本次选中块分数的归一化熵（0=完全集中，1=均匀）。"""
        self.last_route_entropy = float(ent)

    def observe(self, *, loss: float | None = None,
                gnorm: float | None = None) -> dict:
        trig: list[str] = []

        if loss is not None and math.isfinite(loss):
            if self._loss_ema is None:
                self._loss_ema = float(loss)
            else:
                if loss > self._loss_ema * self.loss_rel:
                    trig.append("loss")
                self._loss_ema = 0.95 * self._loss_ema + 0.05 * float(loss)

        if gnorm is not None and math.isfinite(gnorm):
            if self._gnorm_ema is None:
                self._gnorm_ema = float(gnorm)
            else:
                if gnorm > self._gnorm_ema * self.gnorm_rel:
                    trig.append("gnorm")
                self._gnorm_ema = 0.95 * self._gnorm_ema + 0.05 * float(gnorm)

        if (self.last_route_entropy is not None
                and self.last_route_entropy < self.entropy_floor):
            trig.append("route")

        if trig:
            self.boost = min(self.boost_max, self.boost + self.boost_step)
            self._clean_streak = 0
            self.trigger_count += 1
        else:
            self._clean_streak += 1
            if self._clean_streak >= self.recover_after:
                self.boost *= self.recover
                if self.boost < 1e-3:
                    self.boost = 0.0

        self.last_triggers = trig
        return {"boost": self.boost, "triggers": trig,
                "loss_ema": self._loss_ema, "gnorm_ema": self._gnorm_ema}

    # -- 供 attention 调用 --------------------------------------------------
    def state(self, step: int | None = None) -> dict:
        st = dict(self.inner.state(step))
        if self.boost <= 0:
            return st
        q = min(1.0, st["q_keep"] + self.boost)
        kv = min(1.0, st["kv_keep"] + self.boost)
        return {**st, "q_keep": q, "kv_keep": kv,
                "sparsity": 1.0 - min(q, kv), "guarded_boost": self.boost}


def route_entropy(kv_logits: torch.Tensor) -> float:
    """选中块分数的归一化熵，用于判断路由是否过度集中。

    1.0 = 分数完全均匀（选择无偏好），趋近 0 = 极端集中（少数块吃掉全部预算）。
    """
    x = kv_logits.float()
    n = x.shape[-1]
    if n <= 1:
        return 1.0
    p = F.softmax(x, dim=-1)
    ent = -(p * (p.clamp_min(1e-12)).log()).sum(dim=-1)   # [B,H]
    return float((ent / math.log(n)).mean().clamp(0.0, 1.0))


def build_schedule(tier: str = "default", *, progressive: bool = True,
                   guarded: bool = True, **kw):
    """按档位构造调度器。

    Args:
        tier: conservative / default / aggressive
        progressive: 是否用渐进稀疏（否则直接跳到目标保留率）
        guarded: 是否套质量回退
    """
    q_keep, kv_keep = tier_keep(tier)
    if progressive:
        inner = ProgressiveSparsitySchedule(target_keep=kv_keep, **kw)
    else:
        # 不渐进：warmup=0、ramp=1，立刻到位
        inner = ProgressiveSparsitySchedule(target_keep=kv_keep, warmup_steps=0,
                                            ramp_steps=1, **kw)
    return GuardedSchedule(inner) if guarded else inner
