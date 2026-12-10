"""HELIOS-X HX3 核心接入桥：把 C1/C2/C4 作为 SXPL FFN 的残差旁路。

设计边界
--------
* 只接 HX3 的 ``core`` 子系统（C1 结构状态接口 / C2 高阶计算 / C4 多尺度）。
  ``ueir``/``world``/``pae``/``gcf2``/``projection`` 不是同构视频前向模块，
  不在本桥里硬接，避免变成"建了但没接"的孤儿。
* C3/C6 可通过 ``PYRAGATE_HELIOS_X_CORES`` 显式加入，但默认不接：
  C3 与主干时空注意力职责重叠，C6 属于读出层。C5 在桥里强制跳过：
  它构造 ``cond_proj``，而 FFN 没有 cond，硬接会留下永不前向的孤儿参数。
* 输出恒等：核心权重零初始化，``y - x`` 在 step0 严格为 0，不改变老 ckpt 行为。
* C2 投影默认降秩：``PYRAGATE_HELIOS_X_C2_RANK``（默认 512，``0`` = 保留全维）。
  HX3 原样 C2 是 ``dim×dim`` 全维 Linear，dim=3072 时 9,437,184 参数，占单块
  增量 99.5%（C1/C4 低秩合计只有 24,576）。换成 rank=512 低秩后 3,145,728。
* ★ 梯度不能死（2026-12-10 实测坐实，两处都要治）：
  HX3 原实现 ``_zero_params`` 把权重和 gate 一起置零，直接训练永远不学。
  实测（``tools/check_heliosx_wiring_20261210.py``）分两类：
    ① 单层核心（C2 ``proj`` / C3 / C6）：``delta = gate * W x``。
       把标量 gate 置 ``gate_init``（默认 0.01）即可，``dL/dW = gate*grad⊗x`` 非零。
    ② 低秩双因子核心（C1 / C4）：``delta = gate * up(down(x))``。
       两层都零时三条梯度同时为 0：
         ``dL/dW_up   = gate * grad ⊗ down(x) = 0``
         ``dL/dW_down = gate * up^T grad ⊗ x  = 0``
         ``dL/dgate   = grad · up(down(x))    = 0``
       ⇒ 光开 gate 没用（0.01 乘两个零还是零）。必须把 ``down`` 打散成随机
       （LoRA 标准 A-random / B-zero），``up`` 保持零：前向仍严格恒等，
       但 ``dL/dW_up`` 第一步非零，``W_down`` 从第二步起有梯度。
* C2 条件通路：HX3 的 C2 声明 ``HOI(x, G, M)``，但原实现拿不到 G/M 时
  退化成纯线性投影（``delta = gate·proj(x)``），线性映射只重混通道，不产生
  新能力类型。本桥用 ``_CondSource`` 补上两个条件：G 是 (H,W) 上 3×3
  depthwise 卷积得到的结构门控（``x*G`` 为乘法交互），M 是坐标时空状态占位。
  回滚 ``PYRAGATE_HELIOS_X_COND=0`` → 回到纯线性投影。
* 回滚：``PYRAGATE_HELIOS_X=0`` 不构造；``PYRAGATE_HELIOS_X_EVERY=0`` 不挂载。
"""

from __future__ import annotations

import math
import os
from typing import Iterable, Optional, Tuple

import torch
from torch import nn

try:
    from helios_x.core.six import CORE_NAMES, build_core
    from helios_x.world.delta import StateDelta as _WorldDelta
    from helios_x.world.state import PersistentWorldStateGraph, STATE_DIM
except ImportError:  # 作为 package 导入时
    try:
        from .helios_x.core.six import CORE_NAMES, build_core
        from .helios_x.world.delta import StateDelta as _WorldDelta
        from .helios_x.world.state import PersistentWorldStateGraph, STATE_DIM
    except ImportError:
        CORE_NAMES = ()
        build_core = None
        _WorldDelta = None
        PersistentWorldStateGraph = None
        STATE_DIM = 16

_DEFAULT_CORES = ("C1", "C2", "C4")
_OFF = ("0", "false", "no", "off")


def helios_x_enabled() -> bool:
    return str(os.environ.get("PYRAGATE_HELIOS_X", "1")).strip().lower() not in _OFF


def helios_x_every() -> int:
    try:
        return int(os.environ.get("PYRAGATE_HELIOS_X_EVERY", "4"))
    except ValueError:
        return 4


def helios_x_c2_rank() -> int:
    """C2 投影的秩；``0`` 表示保留 HX3 原样全维 ``dim×dim``（回滚）。"""
    try:
        return int(os.environ.get("PYRAGATE_HELIOS_X_C2_RANK", "512"))
    except ValueError:
        return 512


def helios_x_cond_enabled() -> bool:
    """C2 的条件通路（G/M）开关；``=0`` 回退成纯线性投影。"""
    return str(os.environ.get("PYRAGATE_HELIOS_X_COND", "1")).strip().lower() not in _OFF


class _CondSource(nn.Module):
    """为 C2 的 ``HOI(x, G, M)`` 提供两个条件张量。

    ``G`` 结构关系（真实新增信息）
        在 ``(H, W)`` 上做 3×3 depthwise 卷积后过 sigmoid，得到逐通道 [0,1] 门控。
        喂给 C2 后 ``features = x * G`` 是**乘法交互**（二阶），能表达
        「本 token 与邻域结构的耦合强度」，这是纯线性投影做不到的。
        权重零初始化 + bias 0 ⇒ 起步 G ≡ 0.5（常数门控），梯度从第一步就能到
        conv 权重（``dG/dW = sigmoid'·x ≠ 0``），不存在双零死锁。

    ``M`` 时空状态（HX2 WorldState + 坐标兜底）
        归一化 ``(t, h, w)`` 坐标 → 低秩 MLP → dim（末层零初始化 ⇒ M ≡ 0 起步）
        **加上** HX2 ``PersistentWorldStateGraph`` 的帧实体特征经零初始化投影。
        world 部分每次按 grid 的 T 建/更新帧实体并 commit（version 单调递增），
        `to_features()` 出 [T,STATE_DIM] 再广播到 token。
        ★ 诚实边界：world 实体值是位置/可见度等标量表，`to_features()` 用
        `torch.tensor([...])` 构造，**梯度不穿过状态值本身**；可训练的是
        `world_proj`，world 提供的是「真实 committed 状态信号」而非可学习记忆。

    grid 与 token 数不匹配（H/W 奇数等）时返回 ``(None, None)``，C2 自动退化成
    纯线性投影，不让整训崩。
    """

    def __init__(self, dim: int, *, rank: int = 64):
        super().__init__()
        self.dim = int(dim)
        self.rank = int(rank)
        # G：3×3 depthwise（groups=dim），零权重 ⇒ 起步常数门控 0.5
        self.g_conv = nn.Conv2d(self.dim, self.dim, 3, padding=1,
                                groups=self.dim, bias=True)
        nn.init.zeros_(self.g_conv.weight)
        nn.init.zeros_(self.g_conv.bias)
        # HX2 world：帧实体 + 零初始化状态投影（默认开，=0 回滚到纯坐标 M）
        self.world_on = (PersistentWorldStateGraph is not None
                         and _WorldDelta is not None
                         and str(os.environ.get("PYRAGATE_HELIOS_X_WORLD", "1"))
                         .strip().lower() not in _OFF)
        self.world = PersistentWorldStateGraph() if self.world_on else None
        self.world_proj = nn.Linear(STATE_DIM, self.dim, bias=False)
        nn.init.zeros_(self.world_proj.weight)
        self._world_t = -1
        # M：坐标 -> rank -> dim，末层零初始化 ⇒ M ≡ 0 起步
        self.m_mlp = nn.Sequential(
            nn.Linear(3, self.rank), nn.SiLU(), nn.Linear(self.rank, self.dim))
        nn.init.zeros_(self.m_mlp[2].weight)
        nn.init.zeros_(self.m_mlp[2].bias)

    def forward(self, x: torch.Tensor, grid) -> Tuple[Optional[torch.Tensor],
                                                      Optional[torch.Tensor]]:
        b, n, d = x.shape
        if grid is None or d != self.dim:
            return None, None
        try:
            t, h, w = int(grid[0]), int(grid[1]), int(grid[2])
        except (TypeError, IndexError, ValueError):
            return None, None
        if t * h * w != n or h < 1 or w < 1:
            return None, None
        dt = x.dtype
        # ── G：结构关系门控 ──────────────────────────────────────────
        # ★ dtype 安全：不写死 .float()（模型整体转 bf16 时会反过来炸），
        # 而是把输入转成 conv 权重自身的 dtype，输出再转回 x.dtype。
        # 这样「fp32 权重 + bf16 输入」和「bf16 权重 + bf16 输入」两条路都通。
        wdt = self.g_conv.weight.dtype
        xg = x.reshape(b * t, h, w, d).permute(0, 3, 1, 2)
        g = torch.sigmoid(self.g_conv(xg.to(wdt)))
        g = g.permute(0, 2, 3, 1).reshape(b, n, d).to(dt)
        # ── M：时空状态（占位，坐标编码）────────────────────────────
        dev = x.device
        tt = torch.arange(t, device=dev, dtype=torch.float32) / max(1, t - 1)
        hh = torch.arange(h, device=dev, dtype=torch.float32) / max(1, h - 1)
        ww = torch.arange(w, device=dev, dtype=torch.float32) / max(1, w - 1)
        coords = torch.stack(torch.meshgrid(tt, hh, ww, indexing="ij"), dim=-1)
        coords = coords.reshape(1, n, 3) * 2.0 - 1.0
        mdt = self.m_mlp[0].weight.dtype
        m = self.m_mlp(coords.to(mdt)).to(dt).expand(b, n, d)
        # ── HX2 WorldState：帧实体 commit -> to_features -> 零初始化投影 ──
        if self.world is not None:
            if t != self._world_t:
                # 只按帧建实体（T 通常 1~4），不是每 token 一个，避免 5376 次 commit。
                for i in range(t):
                    self.world.commit(_WorldDelta(
                        snapshot="observed", eid=f"hx_frame_{i}", field="pos",
                        value=(float(i) / max(1, t - 1), 0.0, 0.0), action="set"),
                        broadcast=False)
                self._world_t = t
            wf = self.world.to_features(snapshot="observed", dim=STATE_DIM).to(dev)
            if wf.shape[0] == t:
                wproj = self.world_proj(wf.to(self.world_proj.weight.dtype)).to(dt)
                mw = wproj.reshape(1, t, 1, 1, d).expand(1, t, h, w, d).reshape(1, n, d)
                m = m + mw
        return g, m

    def extra_repr(self) -> str:
        return (f"dim={self.dim} rank={self.rank} "
                f"(G=conv3x3门控, M=坐标{' + HX2 world' if self.world is not None else ''})")


class _LowRankProj(nn.Module):
    """``dim -> rank -> dim`` 低秩投影（A-random / B-zero，前向零起步）。

    用来替换 C2 的全维 ``proj``：全维在 dim=3072 时是 9,437,184 参数，
    占 HX3 单块增量的 99.5%；rank=512 时降到 3,145,728（省 6,291,456 / 块）。
    ``down`` 用 nn.Linear 标准初始化、``up`` 清零 —— 与 ``_prime_lowrank``
    同一套 LoRA 口径：前向严格恒等，``up`` 第一步就有梯度。
    """

    def __init__(self, dim: int, rank: int):
        super().__init__()
        self.dim = int(dim)
        self.rank = int(rank)
        self.down = nn.Linear(self.dim, self.rank, bias=False)
        self.up = nn.Linear(self.rank, self.dim, bias=False)
        with torch.no_grad():
            nn.init.kaiming_uniform_(self.down.weight, a=math.sqrt(5))
            self.up.weight.zero_()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.up(self.down(x))

    def extra_repr(self) -> str:
        return f"dim={self.dim} rank={self.rank}"


def parse_cores(raw: Optional[str] = None) -> Tuple[str, ...]:
    """解析核心列表；未知编号跳过并打印一次警告。"""
    if raw is None:
        raw = os.environ.get("PYRAGATE_HELIOS_X_CORES", ",".join(_DEFAULT_CORES))
    out = []
    unknown = []
    for part in str(raw).replace(";", ",").split(","):
        cid = part.strip().upper()
        if not cid:
            continue
        if cid not in CORE_NAMES:
            unknown.append(cid)
            continue
        if cid not in out:
            out.append(cid)
    if unknown:
        print(f"[helios-x] unknown cores skipped: {unknown} (valid={list(CORE_NAMES)})",
              flush=True)
    return tuple(out)


class HeliosXCoreResidual(nn.Module):
    """HX3 核心残差旁路：``y = x + sum_core(core(x) - x)``。

    参数量只在选中核心上产生；默认 C1/C2/C4：
      C1 rank=4 低秩、C2 全维、C4 rank=4 低秩。
    """

    def __init__(self, dim: int, *, cores: Optional[Iterable[str]] = None,
                 rank: int = 4, gate_init: float = 0.01,
                 c2_rank: Optional[int] = None):
        super().__init__()
        if build_core is None:
            raise RuntimeError("helios_x.core.six 不可用，无法构造 HX3 核心")
        self.dim = int(dim)
        self.rank = int(rank)
        self.gate_init = float(gate_init)
        # C2 的 proj 是唯一一个全维 dim×dim（其余都是低秩或单层），默认降到 rank=512。
        self.c2_rank = helios_x_c2_rank() if c2_rank is None else int(c2_rank)
        ids = tuple(cores) if cores is not None else parse_cores()
        self.core_ids = tuple(c for c in ids if c in CORE_NAMES)
        self.cores = nn.ModuleDict()
        for cid in self.core_ids:
            if cid == "C5":
                # C5 构造 cond_proj，但 FFN 桥没有 cond；硬接会留下永不前向的
                # cond_proj 参数（孤儿）。需要语义条件时应接在 block 级而非 FFN。
                print("[helios-x] C5 skipped: FFN bridge has no cond input "
                      "(would orphan cond_proj)", flush=True)
                continue
            kwargs = {"enabled": True}
            if cid in ("C1", "C4"):
                kwargs["rank"] = self.rank
            core = build_core(cid, self.dim, **kwargs)
            if cid == "C2" and self.c2_rank > 0:
                # 全维 3072×3072 = 9,437,184 参数，占单块增量的 99.5%；
                # 换 rank=512 低秩后 3,145,728（省 6,291,456 / 块）。
                # 回滚：PYRAGATE_HELIOS_X_C2_RANK=0 → 保留原 nn.Linear 全维。
                core.proj = _LowRankProj(self.dim, min(self.c2_rank, self.dim))
            self._prime_gate(core)
            self._prime_lowrank(core)
            self.cores[cid] = core
        if not self.cores:
            raise RuntimeError("HELIOS-X 未选中任何有效核心")
        # 条件通路：只有 C2 吃 G/M，所以没选 C2 就不构造，避免孤儿参数。
        self.cond = None
        if "C2" in self.cores and helios_x_cond_enabled():
            self.cond = _CondSource(self.dim)
            print("[helios-x] C2 cond=ON (G=3x3 depthwise 结构门控, "
                  "M=坐标时空状态占位；回滚 PYRAGATE_HELIOS_X_COND=0)", flush=True)

    def _prime_gate(self, core: nn.Module) -> None:
        """权重保持零初始化，只把标量 gate 开小正值，避免梯度死锁。"""
        with torch.no_grad():
            for name, p in core.named_parameters():
                if p.numel() == 1 and name.endswith("_gate"):
                    p.fill_(self.gate_init)

    def _prime_lowrank(self, core: nn.Module) -> None:
        """低秩双因子核心（C1/C4）：只留 ``up`` 为零，``down`` 打散成随机。

        ``delta = gate * up(down(x))`` 在两层都零时三条梯度同时为 0（见模块
        docstring ②）。把 ``down`` 用 nn.Linear 的标准初始化打散后：
          * 前向仍**严格**恒等 —— ``up.weight`` 为零，``up(·)`` 恒为 0；
          * ``dL/dW_up = gate * grad ⊗ down(x)`` 第一步就非零；
          * ``W_down`` 在 ``W_up`` 变非零后的第二步起有梯度。
        形状不匹配（单层核心 C2/C3/C6、或非 down/up 命名）时直接跳过。
        """
        kids = dict(core.named_children())
        down, up = kids.get("down"), kids.get("up")
        if not (isinstance(down, nn.Linear) and isinstance(up, nn.Linear)):
            return
        if (down.in_features != self.dim or up.out_features != self.dim
                or down.out_features != up.in_features):
            return
        with torch.no_grad():
            nn.init.kaiming_uniform_(down.weight, a=math.sqrt(5))
            up.weight.zero_()  # 显式清零，恒等性只由这一层保证

    def forward(self, x: torch.Tensor, grid=None) -> torch.Tensor:
        if x.shape[-1] != self.dim:
            raise ValueError(f"HELIOS-X 输入末维 {x.shape[-1]} != {self.dim}")
        g = m = None
        if self.cond is not None:
            g, m = self.cond(x, grid)
        y = x
        for cid, core in self.cores.items():
            # 只有 C2（HigherOrder）声明了 G/M；其余核心传了也不吃，别乱塞。
            if cid == "C2" and (g is not None or m is not None):
                y = core.compute(y, state_in=None, G=g, M=m).tensor
            else:
                y = core.compute(y, state_in=None).tensor
        return y - x

    def extra_repr(self) -> str:
        return (f"dim={self.dim} cores={list(self.core_ids)} "
                f"rank={self.rank} c2_rank={self.c2_rank} "
                f"cond={'on' if self.cond is not None else 'off'} "
                f"gate_init={self.gate_init}")


__all__ = [
    "HeliosXCoreResidual",
    "helios_x_enabled",
    "helios_x_every",
    "helios_x_c2_rank",
    "helios_x_cond_enabled",
    "parse_cores",
]
