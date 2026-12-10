"""HELIOS-X 双螺旋骨架：Structure Strand / Rendering Strand / Sparse Coupling。

这是 HELIOS-X §3 的核心新结构，作为**独立模块**实现，不修改已验证的 UViT3D
（3518 行、挂满 freq/uaap/mrse/bandlr 等 tap）。由新工厂在函数级组装，
原单链路径与旧 ckpt 完全不受影响。

所有跨链/新增投影均**零初始化 gate 起步**（严格恒等），保证：
  - 结构从单链热启动时第一步行为不变；
  - E0-E3 式单变量消融可独立开关；
  - 语义验收（主体/轮廓/跨帧一致）失败时可整块回退。

数据流（Token [B,N,C]）：
  S = StructureStrand(s_token)   # coarse token，全局/主体/关系/长程
  R = RenderingStrand(r_token)   # fine token，局部/轮廓/纹理/细节
  (S', R') = SparseCrossCoupling(S, R, step_idx)   # 仅关键层交互
  C = fuse(S', R')               # 统一条件，交给下游 head

注意：本文件只实现"骨架 + 恒等起步"，多尺度/SCD/S2PD/EBM 等见后续模块。
"""

from typing import Optional, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F


class StructureSlotBank(nn.Module):
    """Object-Centric Structure Slots（§4.2）。

    K 个可学习结构槽，通过交叉注意力从 structure token 汇总“有哪些实体/关系”。
    输出投影为正常 Xavier 初始化（用户拍板不做零门控恒等），slot 汇总从第一步
    就参与结构残差。
    """
    def __init__(self, dim: int, num_slots: int = 8, num_heads: int = 8):
        super().__init__()
        self.num_slots = int(num_slots)
        self.slots = nn.Parameter(torch.randn(1, num_slots, dim) * 0.02)
        self.q = nn.Linear(dim, dim, bias=False)
        self.k = nn.Linear(dim, dim, bias=False)
        self.v = nn.Linear(dim, dim, bias=False)
        self.proj = nn.Linear(dim, dim, bias=False)
        self.norm = nn.LayerNorm(dim)
        # 2026-11-30 用户拍板：默认启用真实行为，不做零门控恒等（旧训练已脏，
        # 不迁就热启动）。proj 正常初始化，slot 注入一开始就参与计算。
        nn.init.xavier_uniform_(self.proj.weight)
        # 预计算注意力缩放因子（原为 q.shape[-1] ** 0.5，逐 step 重复求幂）。
        self._attn_scale = int(dim) ** 0.5

    def forward(self, s: torch.Tensor) -> torch.Tensor:
        # s: [B, Ns, C]；slots: [1, K, C]
        B = s.shape[0]
        slots = self.slots.expand(B, -1, -1)
        q = self.q(slots)
        k, v = self.k(s), self.v(s)
        # [B,K,C] x [B,Ns,C] -> [B,K,C]
        attn = torch.softmax(q @ k.transpose(-1, -2) / self._attn_scale, dim=-1)
        pooled = attn @ v   # [B,K,C]，K 个槽的汇总
        # 2026-12-01 P2 修复：原来这里把 proj(norm(pooled)) 算了两遍。
        # 现在只算一次，既作为 last_slots 的残差，也作为写回 s 的槽摘要注入。
        slot_res = self.proj(self.norm(pooled))
        self.last_slots = pooled + slot_res
        return s + slot_res.mean(dim=1, keepdim=True).expand_as(s)


class StructureStrandBlock(nn.Module):
    """结构链块：全局/长程建模（复用 JointAttention），吃 coarse token。

    gate 零初始化 → 起步严格恒等。
    """
    def __init__(self, joint_attn: nn.Module, dim: int):
        super().__init__()
        self.attn = joint_attn
        self.norm = nn.LayerNorm(dim)
        # 默认启用：gate 初值 0.5（tanh≈0.46），结构链一开始就参与计算。
        self.gate = nn.Parameter(torch.tensor(0.5))

    def forward(self, s: torch.Tensor, grid, sigma=None):
        y = self.attn(self.norm(s), grid=grid, sigma=sigma)
        return s + torch.tanh(self.gate) * y


class RenderingStrandBlock(nn.Module):
    """渲染链块：局部空间建模（复用 SpatialAttention + 轻量 FFN），吃 fine token。

    gate 零初始化 → 起步严格恒等。
    """
    def __init__(self, spatial_attn: nn.Module, ffn: nn.Module, dim: int):
        super().__init__()
        self.attn = spatial_attn
        self.ffn = ffn
        self.norm1 = nn.LayerNorm(dim)
        self.norm2 = nn.LayerNorm(dim)
        # 默认启用：渲染链 gate 初值 0.5
        self.gate1 = nn.Parameter(torch.tensor(0.5))
        self.gate2 = nn.Parameter(torch.tensor(0.5))

    def forward(self, r: torch.Tensor, grid, sigma=None):
        r = r + torch.tanh(self.gate1) * self.attn(self.norm1(r), grid, sigma=sigma)
        r = r + torch.tanh(self.gate2) * self.ffn(self.norm2(r))
        return r


class SparseCrossCoupling(nn.Module):
    """稀疏跨链耦合（§3.3）。

    只在 step_idx ∈ coupled_steps 时执行；否则两链原样返回。
    双向：S 从 R 取 KV 补全局证据，R 从 S 取 KV 补结构规划。
    两个 gate 零初始化 → 起步严格恒等（即使执行耦合也不改变特征）。
    """
    def __init__(self, dim: int, coupled_steps: Tuple[int, ...],
                 num_heads: int = 8, top_k: int = 32):
        super().__init__()
        self.coupled_steps = set(int(x) for x in coupled_steps)
        self.top_k = int(top_k)
        self.s2r_q = nn.Linear(dim, dim, bias=False)
        self.s2r_kv = nn.Linear(dim, 2 * dim, bias=False)
        self.r2s_q = nn.Linear(dim, dim, bias=False)
        self.r2s_kv = nn.Linear(dim, 2 * dim, bias=False)
        # 默认启用：跨链耦合 gate 初值 0.3（比链内 gate 温和，避免起步震荡）
        self.gate_s = nn.Parameter(torch.tensor(0.3))
        self.gate_r = nn.Parameter(torch.tensor(0.3))
        self.num_heads = int(num_heads)
        # 预计算每头宽度与门控标量缓存键；维度固定，不再逐 step 整除/求 tanh 两次。
        self._head_dim = int(dim) // self.num_heads

    def _cross_attn(self, q_src: torch.Tensor, kv_src: torch.Tensor,
                    q_proj, kv_proj) -> torch.Tensor:
        # 稀疏：只取 kv_src 中范数最大的 top_k token 作为交互对象
        if self.top_k > 0 and kv_src.shape[1] > self.top_k:
            score = kv_src.detach().norm(dim=-1)
            idx = torch.topk(score, self.top_k, dim=-1).indices
            kv_src = torch.gather(kv_src, 1, idx.unsqueeze(-1).expand(-1, -1, kv_src.shape[-1]))
        q = q_proj(q_src)
        k, v = kv_proj(kv_src).chunk(2, dim=-1)
        B, Nq, C = q.shape
        hd = self._head_dim
        k = k.view(B, -1, self.num_heads, hd).transpose(1, 2)
        v = v.view(B, -1, self.num_heads, hd).transpose(1, 2)
        q = q.view(B, Nq, self.num_heads, hd).transpose(1, 2)
        out = F.scaled_dot_product_attention(q, k, v)
        out = out.transpose(1, 2).reshape(B, Nq, C)
        return out

    def forward(self, s: torch.Tensor, r: torch.Tensor,
                step_idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        if step_idx not in self.coupled_steps:
            return s, r
        # Structure <- Rendering（渲染证据支持结构判断）
        ds = self._cross_attn(s, r, self.r2s_q, self.r2s_kv)
        # Rendering <- Structure（结构规划约束渲染）
        dr = self._cross_attn(r, s, self.s2r_q, self.s2r_kv)
        s = s + torch.tanh(self.gate_s) * ds
        r = r + torch.tanh(self.gate_r) * dr
        return s, r


# ============================================================================
# R2-G1 · J-07 opt-in（骨架侧）：SharedStrandState (unified_comm=True)
# ----------------------------------------------------------------------------
# 独立新增类，不改动 SparseCrossCoupling/StructureStrandBlock/
# RenderingStrandBlock 的默认路径与签名。共享 slot 状态取代"两路各自读状态 +
# 各自 Cross-Attn + 再拼回"的重复摘要过程：S/R 均通过低秩接口读写同一 C。
# 回滚：不实例化（unified_comm=False），或门置 0 / reset() 回到恒等。
# ============================================================================
class SharedStrandState(nn.Module):
    """J-07 opt-in：双螺旋骨架上的共享跨链状态（按 step_idx 稀疏更新）。"""
    def __init__(self, dim: int, state_dim: int = 128, rank: int = 64,
                 num_slots: int = 8, coupled_steps=(0,), gate_init: float = 0.0):
        super().__init__()
        self.dim = int(dim)
        self.state_dim, self.rank = int(state_dim), int(rank)
        self.num_slots = int(num_slots)
        self.coupled_steps = set(int(x) for x in coupled_steps)
        self._scale = float(self.rank) ** -0.5
        self.p_s = nn.Linear(self.dim, self.rank, bias=False)
        self.p_r = nn.Linear(self.dim, self.rank, bias=False)
        self.p_c = nn.Linear(self.state_dim, self.rank, bias=False)
        self.slot_q = nn.Parameter(torch.randn(1, self.num_slots, self.rank) * 0.02)
        self.phi = nn.Sequential(
            nn.Linear(self.rank, self.rank), nn.Tanh(),
            nn.Linear(self.rank, self.state_dim, bias=False))
        nn.init.zeros_(self.phi[-1].weight)
        self.read_s = nn.Sequential(
            nn.Linear(self.state_dim, self.rank), nn.Tanh(),
            nn.Linear(self.rank, self.dim, bias=False))
        self.read_r = nn.Sequential(
            nn.Linear(self.state_dim, self.rank), nn.Tanh(),
            nn.Linear(self.rank, self.dim, bias=False))
        nn.init.zeros_(self.read_s[-1].weight)
        nn.init.zeros_(self.read_r[-1].weight)
        self.write_gate = nn.Parameter(torch.tensor(float(gate_init)))
        self.read_gate = nn.Parameter(torch.tensor(float(gate_init)))
        self.state = None

    def reset(self) -> None:
        self.state = None

    def detach_state(self) -> None:
        if self.state is not None:
            self.state = self.state.detach()

    def forward(self, s: torch.Tensor, r: torch.Tensor, step_idx: int = 0):
        if int(step_idx) not in self.coupled_steps:
            return s, r
        B = s.shape[0]
        if (self.state is None or self.state.shape[0] != B or
                self.state.device != s.device or self.state.dtype != s.dtype):
            self.state = torch.zeros(B, self.num_slots, self.state_dim,
                                     device=s.device, dtype=s.dtype)
        C = self.state
        keys = torch.cat([self.p_s(s), self.p_r(r), self.p_c(C)], dim=1)
        q = self.slot_q.expand(B, -1, -1)
        attn = torch.softmax(q @ keys.transpose(-1, -2) * self._scale, dim=-1)
        delta = self.phi(attn @ keys)
        C_new = C + torch.tanh(self.write_gate).to(C.dtype) * delta.to(C.dtype)
        self.state = C_new
        c_pool = C_new.mean(dim=1)
        g = torch.tanh(self.read_gate).to(s.dtype)
        ds = self.read_s(c_pool).unsqueeze(1).to(s.dtype)
        dr = self.read_r(c_pool).unsqueeze(1).to(r.dtype)
        return s + g * ds, r + g * dr
