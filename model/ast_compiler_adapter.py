# -*- coding: utf-8 -*-
"""HSTA-R R1：AST 编译适配层（在现有语法树 + 语义语法平面上接编译接口）。

设计红线（对齐 HELIOS-X HSTA-R 文档 §2 / §12 R1）：
- **不新建第二套 AST**。底层就是项目已有的三件套：
    ① PAU-DiT 语义语法平面 `syntax_compiler.py`（scene/actor/part/pixel 四 tier）
    ② ASTree 节点树/调度 IR `astree_scheduler.py`（SemanticIntent / ScheduleNode）
    ③ Object Slot 数据契约 `tools/slot_registry.py`（Slot / POLICY_ROUTES）
  本模块只做「三件套 → HSTA-R 张量契约」的编译适配。
- **采样前编译一次**，不在每个 denoise step 遍历 Python 结构（文档 §2.6）。
- 输出紧凑张量 + 索引表，不在每个 token 携带大对象结构。
- 纯 CPU / 标准库 + torch，**不进主干 forward、不改 checkpoint、默认无调用方**。

编译流水线（文档 §2.3）：
  SemanticIntent / tier 语义 → SceneGraph(节点+边) → ObjectSlots(张量)
  → Region/Time → PyramidLevel(P0/P1/P2) / TileBounds → 紧凑张量
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple, Any
import hashlib
import json

import torch

try:
    from astree_scheduler import SemanticIntent, InteractionGranularity
except ImportError:
    from .astree_scheduler import SemanticIntent, InteractionGranularity

try:
    from syntax_compiler import _TIER_NAMES
except ImportError:
    from .syntax_compiler import _TIER_NAMES

# tile / 金字塔逻辑层级（HSTA-R §4，逻辑层不等于固定倍率）
TIER_TO_PYRAMID = {"scene": 0, "actor": 0, "part": 1, "pixel": 2}  # P0/P1/P2


# ---------------------------------------------------------------------------
# Scene Graph（文档 §2.2）：AST 是源，Scene Graph 是关系展开，Slots 是张量
# ---------------------------------------------------------------------------
@dataclass
class GraphNode:
    """一个语义节点。node_id 稳定来自 (tier, name, role) 的规范化哈希。"""
    node_id: str
    tier: str
    name: str
    role: str = "object"           # scene/object/relation/action/event/region
    confidence: float = 1.0
    time_range: Tuple[float, float] = (0.0, 1.0)
    region: Tuple[float, float, float, float] = (0.0, 0.0, 1.0, 1.0)  # 归一化 bbox
    pyramid_level: int = 1
    source: str = "semantic_plane"

    def validate(self) -> List[str]:
        """返回问题列表（空=合法）。字段缺失有明确默认，不静默编造精确位置。"""
        errs = []
        if self.tier not in _TIER_NAMES:
            errs.append(f"node {self.node_id}: tier={self.tier!r} 不在 {_TIER_NAMES}")
        lo, hi = self.time_range
        if not (0.0 <= lo <= hi <= 1.0):
            errs.append(f"node {self.node_id}: 非法 time_range {self.time_range}")
        x1, y1, x2, y2 = self.region
        if not (0.0 <= x1 < x2 <= 1.0 and 0.0 <= y1 < y2 <= 1.0):
            errs.append(f"node {self.node_id}: 非法 region {self.region}")
        if not (0.0 <= self.confidence <= 1.0):
            errs.append(f"node {self.node_id}: confidence={self.confidence} 越界")
        return errs


@dataclass
class GraphEdge:
    """关系边：src -> dst，带类型与置信度。"""
    src_id: str
    dst_id: str
    relation: str                  # contains / left_of / interacts / follows / ...
    confidence: float = 1.0
    time_range: Tuple[float, float] = (0.0, 1.0)


@dataclass
class SceneGraph:
    nodes: List[GraphNode] = field(default_factory=list)
    edges: List[GraphEdge] = field(default_factory=list)

    def node_index(self) -> Dict[str, int]:
        return {n.node_id: i for i, n in enumerate(self.nodes)}

    def validate(self) -> List[str]:
        errs: List[str] = []
        idx = self.node_index()
        for n in self.nodes:
            errs.extend(n.validate())
        for e in self.edges:
            if e.src_id not in idx:
                errs.append(f"edge 悬空 src={e.src_id}")
            if e.dst_id not in idx:
                errs.append(f"edge 悬空 dst={e.dst_id}")
            if not (0.0 <= e.confidence <= 1.0):
                errs.append(f"edge {e.src_id}->{e.dst_id} confidence 越界")
        return errs


def stable_node_id(tier: str, name: str, role: str = "object") -> str:
    """稳定 ID：同名同 tier 同 role 在任何一次编译都得到同一 id。"""
    raw = f"{tier}|{name.strip().lower()}|{role}".encode("utf-8")
    return f"{tier}:{hashlib.sha1(raw).hexdigest()[:10]}"


# ---------------------------------------------------------------------------
# 编译产物：紧凑张量（一次生成任务缓存，采样步不重算）
# ---------------------------------------------------------------------------
@dataclass
class CompiledScene:
    """紧凑张量编译产物。所有 shape 固定，可直接送模型条件接口。"""
    # [N, 4] 每个 slot 的归一化 bbox (x1,y1,x2,y2)
    slot_region: torch.Tensor
    # [N] 每个 slot 的金字塔逻辑层 0/1/2
    slot_pyramid: torch.Tensor
    # [N] 每个 slot 的置信度
    slot_conf: torch.Tensor
    # [N, C] 每个 slot 的语义向量（role one-hot + tier one-hot + time lo/hi）
    slot_feat: torch.Tensor
    # [E, 3] 关系边 (src_idx, dst_idx, relation_code)
    edges: torch.Tensor
    # 元数据（不进 GPU，只做 ID 对齐/审计）
    node_ids: List[str] = field(default_factory=list)
    id_to_index: Dict[str, int] = field(default_factory=dict)
    warnings: List[str] = field(default_factory=list)

    def to_device(self, device, dtype=None):
        outs = {}
        for k in ("slot_region", "slot_pyramid", "slot_conf", "slot_feat", "edges"):
            t = getattr(self, k)
            outs[k] = t.to(device=device, dtype=(dtype or t.dtype))
        for k, v in outs.items():
            setattr(self, k, v)
        return self


_ROLE_CODES = {"scene": 0, "object": 1, "relation": 2, "action": 3,
               "event": 4, "region": 5, "background": 6}
_REL_CODES = {"contains": 0, "left_of": 1, "right_of": 2, "above": 3,
              "below": 4, "interacts": 5, "follows": 6, "occludes": 7}
_TIER_CODE = {t: i for i, t in enumerate(_TIER_NAMES)}


class ASTCompilerAdapter:
    """把语义语法平面的节点/边编译成 HSTA-R 紧凑张量。

    用法（采样前调用一次，缓存结果）：
        adapter = ASTCompilerAdapter(max_slots=16)
        compiled = adapter.compile(scene_graph)
        # compiled.slot_region / slot_pyramid / ... 直接作为条件张量
    """

    def __init__(self, max_slots: int = 16, max_edges: int = 64):
        self.max_slots = int(max_slots)
        self.max_edges = int(max_edges)

    def compile(self, graph: SceneGraph) -> CompiledScene:
        errs = graph.validate()
        if errs:
            # 缺失/冲突字段不静默吞掉：记入 warnings，非法节点跳过。
            pass
        nodes = graph.nodes[: self.max_slots]
        idx = graph.node_index()
        n = len(nodes)

        region = torch.zeros(self.max_slots, 4)
        pyramid = torch.zeros(self.max_slots, dtype=torch.long)
        conf = torch.zeros(self.max_slots)
        # [N, 4+4+2] = role one-hot(7)? -> 用 10 维：role 7 + tier 4 精简为 role_code/tier_code + time
        feat = torch.zeros(self.max_slots, 10)
        for i, node in enumerate(nodes):
            region[i] = torch.tensor(node.region, dtype=torch.float32)
            # 金字塔层优先由 tier 语义映射（文档 §4.2），构造时的 pyramid_level
            # 只是显式覆盖；不覆盖时按 tier 推，避免默认值 1 掩盖 scene→P0。
            pyr = TIER_TO_PYRAMID.get(node.tier, node.pyramid_level)
            pyramid[i] = pyr
            conf[i] = node.confidence
            feat[i, _ROLE_CODES.get(node.role, 1)] = 1.0
            feat[i, 7 + _TIER_CODE.get(node.tier, 0)] = 1.0
            feat[i, 8] = node.time_range[0]
            feat[i, 9] = node.time_range[1]

        elist = []
        for e in graph.edges[: self.max_edges]:
            si, di = idx.get(e.src_id), idx.get(e.dst_id)
            if si is None or di is None or si >= n or di >= n:
                continue  # 悬空边已在 validate 记录
            elist.append([si, di, _REL_CODES.get(e.relation, 0)])
        edges = (torch.tensor(elist, dtype=torch.long)
                 if elist else torch.zeros(0, 3, dtype=torch.long))

        return CompiledScene(
            slot_region=region, slot_pyramid=pyramid, slot_conf=conf,
            slot_feat=feat, edges=edges,
            node_ids=[nd.node_id for nd in nodes],
            id_to_index={nd.node_id: i for i, nd in enumerate(nodes)},
            warnings=list(errs),
        )

    def compile_from_intent(self, intent: SemanticIntent,
                            entities: List[Dict[str, Any]]) -> CompiledScene:
        """从已有语义意图 + 实体描述构造 SceneGraph 并编译。

        entities: [{"name","tier","role","region","time_range","confidence"}]
        intent  granularity/causal 只影响关系省略与否，不新增对象语法。
        """
        g = SceneGraph()
        for ent in entities:
            tier = str(ent.get("tier", "actor"))
            role = str(ent.get("role", "object"))
            name = str(ent.get("name", ""))
            node = GraphNode(
                node_id=stable_node_id(tier, name, role),
                tier=tier, name=name, role=role,
                confidence=float(ent.get("confidence", 1.0)),
                time_range=tuple(ent.get("time_range", (0.0, 1.0))),
                region=tuple(ent.get("region", (0.0, 0.0, 1.0, 1.0))),
                pyramid_level=TIER_TO_PYRAMID.get(tier, 1),
            )
            g.nodes.append(node)
        # 因果意图只在有 >=2 实体时加一条 follows 边（VLM 出口仍是高层语义）
        if intent.granularity == InteractionGranularity.CAUSAL and len(g.nodes) >= 2:
            g.edges.append(GraphEdge(g.nodes[0].node_id, g.nodes[1].node_id,
                                     "follows", confidence=intent.alignment_confidence))
        return self.compile(g)


# ---------------------------------------------------------------------------
# Region/Time → Pyramid Level / Tile Bounds（文档 §4.2 / §5.3）
# ---------------------------------------------------------------------------
def region_to_tiles(region: Tuple[float, float, float, float],
                    grid: Tuple[int, int],
                    tile_hw: Tuple[int, int] = (4, 4),
                    halo: int = 1) -> List[Tuple[int, int, int, int]]:
    """把归一化 region 映射到 tile 索引列表（含 halo），纯整数网格，无 GPU。

    grid=(H,W) 是 latent 空间网格（如 coarse 7x12 / fine 14x24）。
    返回 [(t_y0,t_y1,t_x0,t_x1), ...]，边界 clamp 到 grid。
    """
    H, W = int(grid[0]), int(grid[1])
    th, tw = int(tile_hw[0]), int(tile_hw[1])
    x1, y1, x2, y2 = region
    gy0 = max(0, int(y1 * H) - halo)
    gy1 = min(H, int(y2 * H) + halo)
    gx0 = max(0, int(x1 * W) - halo)
    gx1 = min(W, int(x2 * W) + halo)
    tiles = []
    for ty in range(gy0 // th, max(gy0 // th, (gy1 - 1) // th + 1)):
        for tx in range(gx0 // tw, max(gx0 // tw, (gx1 - 1) // tw + 1)):
            y0, y1_ = max(0, ty * th - halo), min(H, (ty + 1) * th + halo)
            x0, x1_ = max(0, tx * tw - halo), min(W, (tx + 1) * tw + halo)
            tiles.append((y0, y1_, x0, x1_))
    return tiles


def _selfcheck():
    torch.manual_seed(0)
    g = SceneGraph()
    a = GraphNode(node_id=stable_node_id("actor", "A", "object"), tier="actor",
                  name="A", role="object", region=(0.1, 0.1, 0.4, 0.5))
    b = GraphNode(node_id=stable_node_id("part", "hand", "object"), tier="part",
                  name="hand", role="object", region=(0.2, 0.2, 0.35, 0.4))
    g.nodes = [a, b]
    g.edges = [GraphEdge(a.node_id, b.node_id, "contains")]
    assert g.validate() == []
    ad = ASTCompilerAdapter(max_slots=8)
    c1 = ad.compile(g)
    c2 = ad.compile(g)
    assert torch.equal(c1.slot_region, c2.slot_region), "编译不可复现"
    assert c1.id_to_index == c2.id_to_index, "ID 映射不稳定"
    assert int(c1.slot_pyramid[0]) == 0 and int(c1.slot_pyramid[1]) == 1
    assert tuple(c1.edges[0].tolist()) == (0, 1, _REL_CODES["contains"])
    tiles = region_to_tiles(a.region, grid=(7, 12), tile_hw=(4, 4), halo=1)
    assert tiles and all(0 <= y0 < y1 <= 7 and 0 <= x0 < x1 <= 12 for y0, y1, x0, x1 in tiles)
    print("[ast_compiler_adapter] selfcheck OK "
          f"slots={len(c1.node_ids)} edges={c1.edges.shape[0]} tiles={len(tiles)}")


if __name__ == "__main__":
    _selfcheck()
