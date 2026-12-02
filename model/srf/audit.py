"""P0 六项审计（文档 §七）：先测量，再改架构。

对应关系
--------
============  ==========================================  ============
编号          文档条目                                    本文件实现
============  ==========================================  ============
A1            输出残差归因（RMS / 比值 / cosine）          ``attribute``
A2            Gate 学习状态（初始值/梯度/每 10 步变化）    ``GateRecorder``
A3            分支梯度冲突 cos(g_i, g_j)                   ``grad_cosine``
A4            噪声分段贡献（σ=.5/.7/.9/.95）               ``attribute`` 的 σ 扫描
A5            条件因果干预（置零/打乱/交换语义槽）          ``plan_intervention``
A6            构造/forward/requires_grad/optimizer/ckpt 一致 ``param_optimizer_audit``
============  ==========================================  ============

这些函数都是**只读诊断**：不注册持久状态、不改权重、不参与训练。
"""
from typing import Callable, Dict, Iterable, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

GATE_PATTERNS = ("gate", "alpha", "scale", "out_gain")


def _flat(t: torch.Tensor) -> torch.Tensor:
    return t.detach().float().reshape(-1)


def rms(t: torch.Tensor) -> float:
    x = _flat(t)
    return float(x.pow(2).mean().sqrt()) if x.numel() else 0.0


def cosine(a: torch.Tensor, b: torch.Tensor) -> float:
    x, y = _flat(a), _flat(b)
    if x.numel() != y.numel() or x.numel() == 0:
        return float("nan")
    nx, ny = x.norm(), y.norm()
    if float(nx) == 0.0 or float(ny) == 0.0:
        return float("nan")
    return float((x @ y) / (nx * ny))


# ---------------------------------------------------------------------------
# A6 参数 / 优化器一致性
# ---------------------------------------------------------------------------
_DEAD_PREFIXES = (
    "ssm_low.", "ssm_high.", "single_branch.", "cross_film.", "time_mod.",
    "ctx_proj.", "gate_base.", "vlm_offset_mlp.", "sobel_mod.",
)


def param_optimizer_audit(model: nn.Module,
                          optimizer: Optional[torch.optim.Optimizer] = None,
                          ) -> Dict[str, object]:
    """构造参数 / 可训练参数 / 已冻结参数 / 优化器覆盖 五者是否一致。

    ``dead_reserved`` 指 FullHead 里保留 key 但 forward 不消费的子模块
    （``_DEAD_MODULE_PREFIXES``），它们被 ``freeze_dead_modules()`` 冻结。
    """
    total = train = frozen = 0
    dead = 0
    names_frozen: List[str] = []
    for n, p in model.named_parameters():
        k = int(p.numel())
        total += k
        if p.requires_grad:
            train += k
        else:
            frozen += k
            names_frozen.append(n)
            if any(f".{d}" in f".{n}" for d in _DEAD_PREFIXES) or \
                    any(n.startswith(d) for d in _DEAD_PREFIXES):
                dead += k
    out: Dict[str, object] = {
        "total": total, "trainable": train, "frozen": frozen,
        "dead_reserved": dead, "frozen_ratio": (frozen / total) if total else 0.0,
        "n_frozen_tensors": len(names_frozen),
        "frozen_sample": names_frozen[:8],
    }
    if optimizer is not None:
        seen = set()
        for grp in optimizer.param_groups:
            for p in grp["params"]:
                seen.add(id(p))
        covered = sum(int(p.numel()) for p in model.parameters() if id(p) in seen)
        train_ids = {id(p) for p in model.parameters() if p.requires_grad}
        out["optimizer_covered"] = covered
        out["optimizer_covers_trainable"] = (covered == train)
        out["trainable_missing_from_opt"] = sum(
            int(p.numel()) for p in model.parameters()
            if id(p) in train_ids and id(p) not in seen)
        out["frozen_in_optimizer"] = sum(
            int(p.numel()) for p in model.parameters()
            if id(p) in seen and id(p) not in train_ids)
    return out


# ---------------------------------------------------------------------------
# A2 Gate 学习状态
# ---------------------------------------------------------------------------
class GateRecorder:
    """记录所有 gate/alpha/scale 类标量参数的当前值与梯度。

    用法::

        rec = GateRecorder(model)
        rec.snapshot(step=0)          # 每 10 步调一次
        ...
        rec.history                   # list[dict]
    """

    def __init__(self, model: nn.Module, patterns: Sequence[str] = GATE_PATTERNS):
        self.patterns = tuple(patterns)
        self.named: List[Tuple[str, nn.Parameter]] = []
        for n, p in model.named_parameters():
            if p.numel() <= 8 and any(k in n.lower() for k in self.patterns):
                self.named.append((n, p))
        self.history: List[Dict[str, object]] = []

    def snapshot(self, step: int = 0) -> Dict[str, object]:
        row: Dict[str, object] = {"step": int(step)}
        for n, p in self.named:
            row[n] = {
                "value": float(p.detach().float().mean()),
                "tanh": float(torch.tanh(p.detach().float()).mean()),
                "grad": (float(p.grad.detach().float().norm())
                         if p.grad is not None else None),
            }
        self.history.append(row)
        return row

    def opened(self, thresh: float = 0.05) -> Dict[str, float]:
        """哪些 gate 已经真正打开（|tanh| > thresh）——用于回答文档"问题 3"。"""
        if not self.history:
            return {}
        last = self.history[-1]
        return {k: v["tanh"] for k, v in last.items()
                if isinstance(v, dict) and abs(v["tanh"]) > thresh}


# ---------------------------------------------------------------------------
# A1 / A4 输出残差归因 + 噪声分段
# ---------------------------------------------------------------------------
class _Capture:
    def __init__(self, modules: Dict[str, nn.Module]):
        self.modules = modules
        self.out: Dict[str, torch.Tensor] = {}
        self._h = []

    def __enter__(self):
        def _pick(o):
            """从 tensor / dict / tuple 里取出可比较的主张量。"""
            if torch.is_tensor(o):
                return o
            if isinstance(o, dict):
                for v in o.values():
                    if torch.is_tensor(v):
                        return v
            if isinstance(o, (tuple, list)):
                for v in o:
                    if torch.is_tensor(v):
                        return v
            return None

        for name, m in self.modules.items():
            def hook(_m, _i, o, _n=name):
                t = _pick(o)
                if t is not None:
                    self.out[_n] = t.detach()
            self._h.append(m.register_forward_hook(hook))
        return self

    def __exit__(self, *exc):
        for h in self._h:
            h.remove()
        return False


def attribute(forward_fn: Callable[[Optional[torch.Tensor]], torch.Tensor],
              modules: Dict[str, nn.Module],
              sigmas: Iterable[float] = (0.5, 0.7, 0.9, 0.95),
              ) -> Dict[float, Dict[str, Dict[str, float]]]:
    """逐 σ 记录各模块输出的 RMS / 相对主输出比 / 与主输出的 cosine。

    ``forward_fn(sigma)`` 应返回最终速度场 ``v``。判定"某个修正器是否在
    重复解决同一问题"看两件事：cosine 长期接近 1（同向同形）且 rms 比不小。
    """
    rows: Dict[float, Dict[str, Dict[str, float]]] = {}
    for s in sigmas:
        with _Capture(modules) as cap:
            v = forward_fn(torch.tensor([[float(s)]]))
        base = rms(v)
        per: Dict[str, Dict[str, float]] = {}
        for name, t in cap.out.items():
            r = rms(t)
            per[name] = {
                "rms": r,
                "ratio": (r / base) if base > 0 else float("inf"),
                "cos": cosine(t, v),
            }
        rows[float(s)] = per
    return rows


def ablate(forward_fn: Callable[[], torch.Tensor],
           model: nn.Module,
           attr: str,
           param: str = "gate",
           zero: float = 0.0) -> Dict[str, object]:
    """把某个 gate/参数临时置 ``zero``，度量输出变化（因果贡献，不是相关性）。

    返回 ``rms_ratio``（ablate 后 RMS / 原 RMS）、``cos``、``rel_change``。
    大于 0 才是真正在影响输出；接近 0 说明该分支只是"接了但没作用"。
    """
    mod = getattr(model, attr, None)
    if mod is None:
        return {"error": f"model 无属性 {attr}"}
    p = getattr(mod, param, None)
    if not isinstance(p, (nn.Parameter, torch.Tensor)):
        return {"error": f"{attr}.{param} 不是张量"}
    with torch.no_grad():
        v0 = forward_fn()
        old = p.detach().clone()
        p.fill_(zero)
        try:
            v1 = forward_fn()
        finally:
            p.copy_(old)
    r0, r1 = rms(v0), rms(v1)
    d = _flat(v1) - _flat(v0)
    return {
        "rms_base": r0, "rms_ablated": r1,
        "rms_ratio": (r1 / r0) if r0 > 0 else float("inf"),
        "cos": cosine(v0, v1),
        "rel_change": float(d.norm() / (_flat(v0).norm() + 1e-12)),
    }


# ---------------------------------------------------------------------------
# A3 分支梯度冲突
# ---------------------------------------------------------------------------
def grad_cosine(params_a: Sequence[nn.Parameter],
                params_b: Sequence[nn.Parameter]) -> Dict[str, float]:
    """两组参数梯度的 cosine；<0 表示在互相拉扯（DeMe 式冲突的信号）。"""
    def _cat(ps):
        gs = [p.grad.detach().float().reshape(-1) for p in ps
              if p.grad is not None]
        return torch.cat(gs) if gs else torch.zeros(0)
    ga, gb = _cat(params_a), _cat(params_b)
    if ga.numel() == 0 or gb.numel() == 0 or ga.numel() != gb.numel():
        return {"cos": float("nan"), "norm_a": float(ga.norm()),
                "norm_b": float(gb.norm())}
    return {"cos": cosine(ga, gb), "norm_a": float(ga.norm()),
            "norm_b": float(gb.norm())}


def collect(model: nn.Module, prefixes: Sequence[str]) -> List[nn.Parameter]:
    return [p for n, p in model.named_parameters()
            if any(n.startswith(x) for x in prefixes)]


# ---------------------------------------------------------------------------
# A5 条件因果干预（语义槽置零 / 打乱 / 组间交换）
# ---------------------------------------------------------------------------
def plan_intervention(planner: nn.Module, cond: torch.Tensor,
                      sigma: Optional[torch.Tensor] = None,
                      ) -> Dict[str, Dict[str, float]]:
    """对语义计划做三种干预，度量下游注入量的变化。

    - ``zero``：计划整体置零（等价"没有语义状态"）
    - ``shuffle``：batch 内打乱（语义与样本错配）
    - ``group_swap``：scene 与 motion 组互换（组职责被破坏）

    判据：注入量对三种干预都应显著变化。若 shuffle 后几乎不变，
    说明 plan 没有被下游真正使用，只是装饰性模块（文档 §六 的 C 组风险）。
    """
    planner.eval()
    with torch.no_grad():
        base = planner(cond, sigma=sigma)
        b_cond = base["d_cond"]

        def _diff(t: torch.Tensor) -> Dict[str, float]:
            return {
                "abs": float((t - b_cond).abs().mean()),
                "rel": float((t - b_cond).norm() / (b_cond.norm() + 1e-12)),
            }

        out: Dict[str, Dict[str, float]] = {}

        orig_out = planner.out_proj.weight.detach().clone()
        try:
            nn.init.zeros_(planner.out_proj.weight)
            z = planner(cond, sigma=sigma)
            out["plan_zeroed"] = _diff(z["d_cond"])
        finally:
            planner.out_proj.weight.copy_(orig_out)

        # batch 内打乱 cond（B>1 才有意义）
        if cond.shape[0] > 1:
            perm = torch.randperm(cond.shape[0], device=cond.device)
            s = planner(cond[perm], sigma=sigma)
            out["cond_shuffled"] = _diff(s["d_cond"])
        else:
            out["cond_shuffled"] = {"abs": float("nan"), "rel": float("nan")}

        # 组干预：把 scene 组整体置零（"场景职责被破坏"）。
        # 注意不能用"两组互换"——交换只是重排 multiset，plan.mean(0) 不变，
        # 会得出"注入量不变"的假结论（本探针第一版就踩了这个坑）。
        try:
            gidx2 = planner._group_index(cond.device)
            gi_s = planner.group_names.index("scene")
            sel_s = (gidx2 == gi_s).nonzero(as_tuple=True)[0]
            plan = base["plan"].clone()
            plan[:, sel_s] = 0.0
            d = planner.to_cond(plan.mean(dim=1))
            out["group_dropped"] = _diff(d.unsqueeze(1))
        except Exception as e:
            out["group_dropped"] = {"abs": float("nan"), "rel": float("nan"),
                                    "skip": str(e)[:60]}
    planner.train()
    return out


def format_rows(rows: Dict[float, Dict[str, Dict[str, float]]]) -> str:
    """把 ``attribute`` 结果排成可贴进报告的文本表。"""
    lines = ["sigma  module                 rms        ratio   cos"]
    for s, per in sorted(rows.items()):
        for name, m in per.items():
            lines.append("%-6.2f %-20s %9.4f  %6.3f  %6.3f"
                         % (s, name, m["rms"], m["ratio"], m["cos"]))
    return "\n".join(lines)
