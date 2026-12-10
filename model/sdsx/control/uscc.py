"""USCC —— Unified Scene Control Compiler（统一场景控制编译器）。

方案 20s §六：AST 决定"场景由什么构成"，Grammar 决定"如何合法组合"，
World State 决定"当前世界是什么状态"，Causal 决定"如何从一个状态变到
下一个状态"；USCC 把四者编译成统一的计算计划（ControlPlan），交给
SCF / SDS-X 执行。控制平面不生成视频，只决定怎样计算。
"""
from __future__ import annotations

from typing import Dict, Optional, Sequence, Tuple

import torch
import torch.nn as nn

from ..config import SDSXConfig
from ..packets import PacketType
from .causal import (CausalEventGraph, CausalInfluenceField,
                     StructuredCausalTransition)
from .grammar import GrammarReport, VisualSceneGrammar
from .plan import ControlPlan
from .scene_ast import SceneAST
from .world_state import (PersistentWorldStateGraph, WorldStateUpdater)


def _sigmoid(x: float) -> float:
    return float(1.0 / (1.0 + torch.exp(torch.tensor(-float(x))).item()))


class UnifiedSceneControlCompiler(nn.Module):
    def __init__(self, cfg: SDSXConfig | None = None):
        super().__init__()
        self.cfg = cfg or SDSXConfig()
        c = self.cfg
        self.grammar = VisualSceneGrammar()
        self.updater = WorldStateUpdater(
            state_dim=c.world_state_dim, packet_rank=c.packet_rank,
            hidden=c.causal_hidden)
        self.transition = StructuredCausalTransition(
            state_dim=c.world_state_dim, n_actions=c.causal_actions,
            hidden=c.causal_hidden)
        self.cif = CausalInfluenceField(sigma=c.cif_sigma)

        # 训练期没有 AST / 世界状态输入 -> compile() 走 neutral，updater 与
        # transition 既不前向也不产生梯度。默认冻结，避免「构造了永不学」的
        # 孤儿参数进优化器（见 config.uscc_trainable 的说明）。
        self.trainable = bool(getattr(c, "uscc_trainable", False))
        if not self.trainable:
            self.updater.requires_grad_(False)
            self.transition.requires_grad_(False)
        self._last_plan = None
        self._warned_neutral = False

    # ------------------------------------------------------------------
    def trainable_param_count(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    # ------------------------------------------------------------------
    def compile(self, ast: Optional[SceneAST] = None,
                world: Optional[PersistentWorldStateGraph] = None,
                sigma: Optional[torch.Tensor] = None,
                grid: Tuple[int, int, int] | None = None,
                batch: int = 1, device=None,
                packets: Optional[Sequence] = None) -> ControlPlan:
        c = self.cfg
        device = device or torch.device("cpu")
        grid = tuple(grid or c.cif_grid)

        if ast is None and world is None:
            plan = ControlPlan.neutral(batch=batch, device=device)
            # mode 明确标成 neutral_no_ast 而不是笼统的 neutral：
            # 训练链路（预缓存 latent，无场景语义）永远走这条，日志里必须能
            # 一眼区分「控制平面在跑」和「没有 AST 所以降级」。
            plan.diagnostics = {
                "mode": "neutral_no_ast",
                "reason": "no scene_ast / world_state supplied",
                "updater_ran": False,
                "transition_ran": False,
                "trainable": self.trainable,
            }
            self._last_plan = plan
            if not self._warned_neutral:
                self._warned_neutral = True
                print("[uscc] DEGRADED -> neutral_no_ast: 本次前向未收到 "
                      "scene_ast/world_state，控制平面按中性计划执行"
                      f"（updater/transition trainable={self.trainable}）", flush=True)
            return plan

        # ---- 1. Grammar：规则检查 ----
        report: GrammarReport = (self.grammar.check_ast(ast)
                                 if ast is not None else GrammarReport().finalize(1))
        if ast is not None and world is None:
            world = PersistentWorldStateGraph.from_scene_ast(ast)

        # ---- 2. World State：一致性 + 学习式更新 ----
        consistency = world.consistency() if world is not None else {
            "identity": 1.0, "position": 1.0}
        state_feat = (world.to_features("observed", c.world_state_dim)
                      if world is not None else torch.zeros(0, c.world_state_dim))
        state_feat = state_feat.to(device)
        if packets and state_feat.numel():
            delta, affected = self.updater(state_feat, packets)
            # 增量只用于诊断/控制强度，不直接改外部世界状态（避免前向副作用）。
            update_mag = float(delta.detach().abs().mean())
            affect_mean = float(affected.detach().mean())
        else:
            update_mag, affect_mean = 0.0, 0.0

        # ---- 3. Causal：事件图 + 状态转移 + 影响场 ----
        events = CausalEventGraph.from_scene_ast(ast) if ast is not None \
            else CausalEventGraph()
        n_actions = len(events.events)
        if state_feat.numel() and n_actions:
            ids = torch.tensor([
                abs(hash(e.action)) % c.causal_actions for e in events.events
            ], device=device, dtype=torch.long)
            trans = self.transition(state_feat, ids)
            trans_mag = float(trans["delta"].detach().abs().mean())
            affected = trans["affected"].detach()
        else:
            trans_mag = 0.0
            affected = torch.zeros(state_feat.shape[0], device=device)

        region_mask = None
        tile_mask = None
        if world is not None and world.entity_ids():
            pos = torch.tensor(
                [world.get(e).pos for e in world.entity_ids()],
                dtype=torch.float32, device=device)
            if pos.shape[1] < 3:
                pos = torch.cat([pos, torch.zeros(pos.shape[0], 3 - pos.shape[1],
                                                 device=device)], dim=1)
            regions = []
            if ast is not None:
                for r in ast.regions:
                    box = r.attrs.get("region") or r.attrs.get("bbox")
                    if box and len(box) == 4:
                        regions.append([0.0, float(box[0]), float(box[1]),
                                        float(box[2]), float(box[3]), 1.0])
            region_mask = self.cif(pos[:, :3], affected, regions, grid=grid,
                                   device=device)
            tile_mask = CausalInfluenceField.to_tile_mask(region_mask)

        # ---- 4. 编译预算 ----
        n_ent = len(ast.entities) if ast is not None else \
            (len(world.entity_ids()) if world is not None else 0)
        n_rel = len(ast.relations) if ast is not None else 0
        n_reg = len(ast.regions) if ast is not None else 0
        activity = _sigmoid(0.6 * (n_ent + n_actions - 2) + 0.3 * n_rel)
        # S->R 偏结构/运动；R->S 偏实体/关系。硬语法失败时压低运动包。
        b_s2r = c.uscc_min_direction + (c.uscc_max_direction - c.uscc_min_direction) * (
            0.5 * activity + 0.5 * min(1.0, n_actions / 3.0))
        b_r2s = c.uscc_min_direction + (c.uscc_max_direction - c.uscc_min_direction) * (
            0.5 * activity + 0.5 * min(1.0, (n_ent + n_rel) / 6.0))
        total = b_s2r + b_r2s
        if total > 1.0:
            b_s2r, b_r2s = b_s2r / total, b_r2s / total
        direction = torch.tensor([b_s2r, b_r2s], device=device, dtype=torch.float32)

        sem = 1.0 if n_ent else 0.3
        geo = 1.0 if (n_rel or n_reg) else 0.5
        mot = 1.0 if n_actions else 0.4
        unc = max(0.2, min(1.0, 1.0 - consistency.get("identity", 1.0) + 0.3))
        if report.hard_fail:
            mot *= 0.5
            unc = 1.0
        gain = torch.tensor([sem, geo, mot, unc], device=device, dtype=torch.float32)
        compute = torch.tensor([
            0.7 + 0.3 * activity + 0.2 * min(1.0, n_actions / 3.0),
            0.7 + 0.3 * activity + 0.2 * min(1.0, (n_ent + n_rel) / 6.0),
        ], device=device, dtype=torch.float32).clamp(0.5, 1.5)

        plan = ControlPlan(
            direction_budget=direction,
            type_gain=gain,
            compute_scale=compute,
            region_mask=region_mask,
            tile_mask=tile_mask,
            state_version=float(consistency.get("identity", 1.0)),
            diagnostics={
                "mode": "uscc",
                "updater_ran": bool(packets) and bool(state_feat.numel()),
                "transition_ran": bool(state_feat.numel()) and bool(n_actions),
                "trainable": self.trainable,
                "grammar_score": float(report.score),
                "hard_fail": bool(report.hard_fail),
                "violations": len(report.violations),
                "world_consistency": consistency,
                "n_entities": n_ent, "n_relations": n_rel,
                "n_regions": n_reg, "n_actions": n_actions,
                "activity": float(activity),
                "update_mag": update_mag, "affect_mean": affect_mean,
                "transition_mag": trans_mag,
            },
        )
        self._last_plan = plan
        return plan
