"""SCF —— Sparse Communication Fabric（稀疏通信织网）。

替换 ``LowRankCrossComm`` 的"每层固定全宽交换"：
  1. 事件路由决定"这一层值不值得通信"；
  2. 公平调度给出双向预算，带保底额度，防止一条流被饿死；
  3. 类型化信息包把源流压成 4 类定长包（语义/几何/运动/不确定性）；
  4. 版本化缓存复用未变化的状态，避免重复投影；
  5. 接收端用低秩 query 读取包，残差回注，门为小非零初值；
  6. 因果收益与健康监控只观测、不自动放大任何门或损失。

形状约定与旧通信一致：``forward(s, r, s_grid, r_grid) -> (s, r)``，
因此可以直接在 ``SDSCoreBlock`` 里替换 ``comm_s2r/comm_r2s``。
"""
from __future__ import annotations

from typing import Dict, List, Optional, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from .causal_evaluator import CausalUtilityEvaluator
from .config import SDSXConfig
from .event_router import EventRouter
from .fair_scheduler import FairCreditScheduler
from .health_monitor import CommunicationHealthMonitor
from .packets import PacketCodec, PacketType, TypedPacket, stack_packets
from .versioned_cache import VersionedStateCache

try:  # 包内相对导入；作为顶层模块加载时也能工作
    from .control.plan import ControlPlan
except Exception:  # pragma: no cover
    from sdsx.control.plan import ControlPlan


class SparseCommunicationFabric(nn.Module):
    def __init__(self, s_dim: int, r_dim: int, cfg: SDSXConfig | None = None,
                 layer_idx: int = 0):
        super().__init__()
        self.cfg = cfg or SDSXConfig()
        c = self.cfg
        self.layer_idx = int(layer_idx)
        self.s_dim, self.r_dim = int(s_dim), int(r_dim)
        self.rank = int(c.packet_rank)

        self.codec_s = PacketCodec(self.s_dim, c.packet_rank, c.packet_slots,
                                   c.packet_heads)
        self.codec_r = PacketCodec(self.r_dim, c.packet_rank, c.packet_slots,
                                   c.packet_heads)
        self.router = EventRouter(c.event_hidden)
        self.scheduler = FairCreditScheduler(
            min_budget=c.min_budget, max_budget=c.max_budget,
            total_budget=c.total_budget, max_wait=c.max_wait,
            threshold=c.event_threshold)
        self.cache = (VersionedStateCache(
            max_age=c.cache_max_age, state_thresh=c.cache_state_thresh,
            sigma_lo=c.cache_sigma_lo, sigma_hi=c.cache_sigma_hi)
            if c.cache_enabled else None)
        self.evaluator = CausalUtilityEvaluator(
            decay=c.utility_decay, cost=c.utility_cost, floor=c.utility_floor)
        self.monitor = (CommunicationHealthMonitor(
            starve_patience=c.starve_patience, waste_peak=c.waste_peak,
            waste_ratio=c.waste_ratio,
            collapse_rank_ratio=c.collapse_rank_ratio)
            if c.health_enabled else None)

        # 接收端 query：s2r 用 R token 去读 S 包；r2s 反之。
        self.q_r = nn.Linear(self.r_dim, self.rank, bias=False)
        self.q_s = nn.Linear(self.s_dim, self.rank, bias=False)
        self.out_r = nn.Linear(self.rank, self.r_dim, bias=False)
        self.out_s = nn.Linear(self.rank, self.s_dim, bias=False)
        # 小增益 xavier：step0 贡献很小但非零，保证 gate 与投影首步都有梯度。
        nn.init.xavier_uniform_(self.q_r.weight)
        nn.init.xavier_uniform_(self.q_s.weight)
        nn.init.xavier_uniform_(self.out_r.weight, gain=0.5)
        nn.init.xavier_uniform_(self.out_s.weight, gain=0.5)
        self.type_emb = nn.Parameter(torch.randn(len(PacketType.ordered()),
                                                 self.rank) * 0.02)
        # 注意力分数上的每类标量偏置（type_emb 是内容侧的向量，不能直接当 bias）
        self.type_bias = nn.Parameter(torch.zeros(len(PacketType.ordered())))
        self.gate_s2r = nn.Parameter(torch.tensor(float(c.gate_init)))
        self.gate_r2s = nn.Parameter(torch.tensor(float(c.gate_init)))
        self.norm_s = nn.LayerNorm(self.s_dim)
        self.norm_r = nn.LayerNorm(self.r_dim)

        # Pull 反向请求（可微 soft-pull）：接收方对四类包出请求权重。
        # 开关关时投影不构造、前向不参与，等价纯 Push；开启后请求权重归一化到
        # 均值 1 再融合类型增益，零初始化投影 -> softmax 等权 -> 归一化后恰为 1。
        self.pull_enabled = bool(c.pull_enabled)
        _n_types = len(PacketType.ordered())
        if self.pull_enabled:
            self.req_r = nn.Linear(self.r_dim, _n_types, bias=False)
            self.req_s = nn.Linear(self.s_dim, _n_types, bias=False)
            nn.init.zeros_(self.req_r.weight)
            nn.init.zeros_(self.req_s.weight)
        else:
            self.req_r = None
            self.req_s = None

        self._prev_summary: Dict[str, Optional[torch.Tensor]] = {"s": None, "r": None}
        self._last_stats: Dict[str, object] = {}

    # -------------------------------------------------------- 旧 ckpt 热启动
    def _load_from_state_dict(self, state_dict, prefix, local_metadata, strict,
                              missing_keys, unexpected_keys, error_msgs):
        """旧 ``LowRankCrossComm`` 权重 -> SCF 低秩子空间迁移。

        从 step2300/2500 续训时，ckpt 里只有 comm_s2r/comm_r2s，没有 scf.*。
        直接 strict=False 会让新模块全随机；这里把同形状的旧投影搬过来：
          comm_s2r.down      -> codec_s.k_down / v_down   (S 包编码)
          comm_s2r.dst_down  -> q_r                        (R 读 S 的 query)
          comm_s2r.up        -> out_r                      (R 侧回注)
          comm_r2s.*         -> 对称
        只在新键缺失且形状一致时复制；旧键仍留给上层按 unexpected 处理。
        """
        base = prefix[:-4] if prefix.endswith("scf.") else prefix
        mapping = {
            "codec_s.k_down.weight": base + "comm_s2r.down.weight",
            "codec_s.v_down.weight": base + "comm_s2r.down.weight",
            "codec_r.k_down.weight": base + "comm_r2s.down.weight",
            "codec_r.v_down.weight": base + "comm_r2s.down.weight",
            "q_r.weight": base + "comm_s2r.dst_down.weight",
            "out_r.weight": base + "comm_s2r.up.weight",
            "q_s.weight": base + "comm_r2s.dst_down.weight",
            "out_s.weight": base + "comm_r2s.up.weight",
        }
        for new_key, old_key in mapping.items():
            dst_key = prefix + new_key
            if dst_key in state_dict or old_key not in state_dict:
                continue
            old = state_dict[old_key]
            # 取本模块同名参数的目标形状；形状不一致（rank 改过）就跳过。
            mod_path, _, param_name = new_key.rpartition(".")
            mod = self
            ok = True
            for part in mod_path.split("."):
                mod = getattr(mod, part, None)
                if mod is None:
                    ok = False
                    break
            if not ok or not hasattr(mod, param_name):
                continue
            target = getattr(mod, param_name)
            if tuple(old.shape) != tuple(target.shape):
                continue
            state_dict[dst_key] = old.detach().clone()
        super()._load_from_state_dict(state_dict, prefix, local_metadata, strict,
                                      missing_keys, unexpected_keys, error_msgs)

    # ------------------------------------------------------------------ 工具
    @staticmethod
    def _summary(x: torch.Tensor) -> torch.Tensor:
        return x.detach().float().mean(dim=1)

    def _delta(self, key: str, x: torch.Tensor) -> torch.Tensor:
        cur = self._summary(x)
        prev = self._prev_summary.get(key)
        if prev is None or prev.shape != cur.shape:
            d = torch.ones(cur.shape[0], device=cur.device)
        else:
            d = (cur - prev).norm(dim=-1) / (prev.norm(dim=-1) + 1e-6)
        self._prev_summary[key] = cur
        return d.clamp(0.0, 1.0)

    def _encode(self, source: str, x: torch.Tensor, state_delta: float,
                sigma: float, plan: ControlPlan
                ) -> tuple[List[TypedPacket], List[bool]]:
        codec = self.codec_s if source == "s" else self.codec_r
        types = plan.enabled_types()
        if not types:
            return [], []
        k, v = codec.project_kv(x)
        out: List[TypedPacket] = []
        hits: List[bool] = []
        for pt in types:
            cached = None
            # 持久缓存携带前向写入的条目状态；启用梯度检查点时，重算会复用前向
            # 已填充的缓存（hit 复用 detach 旧包），而前向首次多为 miss 现算，两次
            # 计算图分支不同、保存张量数不等，触发 CheckpointError。故训练期
            # （grad_enabled）每层现算包、不读持久缓存，保证前向/重算图等价；
            # 推理期（no_grad）再复用缓存省重复投影。
            cache_active = self.cache is not None and not torch.is_grad_enabled()
            if cache_active:
                cached = self.cache.get(source, pt.value, state_delta, sigma)
            if cached is not None:
                out.append(cached)
                hits.append(True)
                continue
            p = codec.encode_type(x, pt.index, k, v)
            p.source, p.layer, p.version = source, self.layer_idx, state_delta
            if cache_active:
                self.cache.put(source, p, state_delta, sigma)
            out.append(p)
            hits.append(False)
        return out, hits

    def _attend(self, q_tokens: torch.Tensor, packets: Sequence[TypedPacket],
                plan: ControlPlan, req_weights: Optional[torch.Tensor] = None
                ) -> tuple[torch.Tensor, float]:
        content, conf, type_ids = stack_packets(packets)
        B, T, _ = content.shape
        h = self.codec_s.heads
        dh = self.rank // h
        keys = content.view(B, T, h, dh).transpose(1, 2)
        # 类型增益只作用在 value 上，不改注意力键，避免"关一类包"改变其它包竞争。
        base_gain = plan.type_gain.to(device=content.device, dtype=content.dtype)
        if req_weights is not None:
            # Pull 请求权重 [B, num_types]；归一化到均值 1，零初始化等权时不缩幅值。
            pw = req_weights[:, type_ids]
            pw = pw / pw.mean(dim=-1, keepdim=True).clamp_min(1e-6)
            gain_tok = (base_gain[type_ids] * pw).view(B, T, 1)
        else:
            gain_tok = base_gain[type_ids].view(1, T, 1)
        # 类型嵌入加到内容上，让同类包在 value 空间可区分（不参与键竞争）。
        content_t = content + self.type_emb[type_ids].unsqueeze(0).to(content.dtype)
        vals = (content_t * gain_tok).view(B, T, h, dh).transpose(1, 2)
        q = q_tokens.view(B, -1, h, dh).transpose(1, 2)
        scale = float(dh) ** -0.5
        scores = torch.matmul(q, keys.transpose(-1, -2)) * scale
        # 每类一个标量偏置：只影响"读哪类包"的先验，不改变包内容。
        scores = scores + self.type_bias[type_ids].view(1, 1, 1, T).to(scores.dtype)
        attn = scores.softmax(dim=-1)
        agg = torch.matmul(attn, vals).transpose(1, 2).reshape(B, -1, self.rank)
        peak = float(attn.detach().amax(dim=-1).mean())
        return agg, peak

    # ------------------------------------------------------------------ 前向
    def forward(self, s: torch.Tensor, r: torch.Tensor,
                s_grid=None, r_grid=None,
                sigma: Optional[torch.Tensor] = None,
                control_plan: Optional[ControlPlan] = None) -> tuple[torch.Tensor, torch.Tensor]:
        plan = control_plan or ControlPlan.neutral(
            batch=s.shape[0], device=s.device, dtype=torch.float32)
        # 主干在 bf16 下构建，plan 控制量（budget/type_gain）默认 f32；若不跟随
        # 权重 dtype，与 bf16 特征相乘会把特征提升成 f32，末尾 LayerNorm 权重 bf16
        # 拒收 f32 输入。这里统一 cast 到 SCF 权重 dtype，避免 dtype 提升污染。
        _wdt = self.q_r.weight.dtype
        plan = plan.to(device=s.device, dtype=_wdt)
        sig = 0.5 if sigma is None else float(sigma.detach().float().mean())
        ds = self._delta("s", s)
        dr = self._delta("r", r)
        ds_m, dr_m = float(ds.mean()), float(dr.mean())

        ps, ps_hits = self._encode("s", s, ds_m, sig, plan)
        pr, pr_hits = self._encode("r", r, dr_m, sig, plan)

        def _unc(packets):
            if not packets:
                return torch.ones(s.shape[0], device=s.device)
            c = torch.cat([p.confidence for p in packets], dim=1)
            return (1.0 - c.mean(dim=1)).clamp(0.0, 1.0)

        # 公平调度的 wait 是全局状态，喂给路由作为"欠账"特征。
        wait_norm = torch.tensor(
            [float(self.scheduler.wait[0]), float(self.scheduler.wait[1])],
            device=s.device) / max(1, self.scheduler.max_wait)
        score_s2r = self.router(ds, _unc(ps), torch.full_like(ds, sig), wait_norm[0])
        score_r2s = self.router(dr, _unc(pr), torch.full_like(dr, sig), wait_norm[1])
        weights = self.scheduler({"s2r": score_s2r, "r2s": score_r2s})
        w_s2r = weights["s2r"] * plan.budget("s2r").to(s.device)
        w_r2s = weights["r2s"] * plan.budget("r2s").to(s.device)

        s0, r0 = s, r
        # Pull 可微请求：R 请求 S 包（req_r）、S 请求 R 包（req_s）；关闭时为 None。
        # 请求是整条流的类型偏好，先池化 token 维再过投影 -> [B, num_types]。
        if self.pull_enabled:
            req_r = torch.softmax(self.req_r(r0.mean(dim=1)), dim=-1)
            req_s = torch.softmax(self.req_s(s0.mean(dim=1)), dim=-1)
        else:
            req_r = req_s = None

        # S -> R：R token 读 S 包
        if ps and float(w_s2r.mean().detach()) > 1e-8:
            agg_r, peak_s2r = self._attend(self.q_r(r0), ps, plan,
                                           req_weights=req_r)
            delta_r = self.out_r(agg_r)
            r_new = r0 + torch.tanh(self.gate_s2r) * w_s2r.view(-1, 1, 1) * delta_r
            if self.monitor is not None:
                for p, hit in zip(ps, ps_hits):
                    self.monitor.record("s2r", p, float(w_s2r.mean().detach()),
                                        peak_s2r, cache_hit=hit,
                                        receiver_delta=delta_r.mean(dim=1))
            for p in ps:
                self.evaluator.update(p.ptype, peak_s2r,
                                      float(p.confidence.mean().detach()))
        else:
            r_new, peak_s2r = r0, 0.0
            if self.monitor is not None:
                self.monitor.zero_streak["s2r"] += 1

        # R -> S：S token 读 R 包（用更新前的 r0，保持对称）
        if pr and float(w_r2s.mean().detach()) > 1e-8:
            agg_s, peak_r2s = self._attend(self.q_s(s0), pr, plan,
                                           req_weights=req_s)
            delta_s = self.out_s(agg_s)
            s_new = s0 + torch.tanh(self.gate_r2s) * w_r2s.view(-1, 1, 1) * delta_s
            if self.monitor is not None:
                for p, hit in zip(pr, pr_hits):
                    self.monitor.record("r2s", p, float(w_r2s.mean().detach()),
                                        peak_r2s, cache_hit=hit,
                                        receiver_delta=delta_s.mean(dim=1))
            for p in pr:
                self.evaluator.update(p.ptype, peak_r2s,
                                      float(p.confidence.mean().detach()))
        else:
            s_new, peak_r2s = s0, 0.0
            if self.monitor is not None:
                self.monitor.zero_streak["r2s"] += 1

        self._last_stats = {
            "pull_enabled": self.pull_enabled,
            "s2r_weight": float(w_s2r.mean().detach()),
            "r2s_weight": float(w_r2s.mean().detach()),
            "s2r_peak": peak_s2r,
            "r2s_peak": peak_r2s,
            "s2r_packets": len(ps),
            "r2s_packets": len(pr),
            "cache": self.cache.stats() if self.cache is not None else None,
            "scheduler": self.scheduler.report(),
            "evaluator": self.evaluator.report(),
            "health": self.monitor.snapshot() if self.monitor is not None else None,
            "alarms": self.monitor.alarms() if self.monitor is not None else [],
            "plan": plan.describe(),
        }
        return self.norm_s(s_new), self.norm_r(r_new)

    # ------------------------------------------------------------------ 观测
    def last_stats(self) -> dict:
        return dict(self._last_stats)

    def reset_state(self) -> None:
        self._prev_summary = {"s": None, "r": None}
        self.scheduler.reset()
        if self.cache is not None:
            self.cache.clear()
        if self.monitor is not None:
            self.monitor.reset()
        self.evaluator.reset()
