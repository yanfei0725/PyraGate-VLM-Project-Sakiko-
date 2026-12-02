"""HELIOS-X SDS（Single-Dual-Single）核心模块。

设计原则（用户 2026-11-30 拍板）：
  双链是计算路径的分工，不是参数规模的简单翻倍。

结构：
  Shared Stem  : 统一 Patch Embedding / 位置编码 / 条件注入（主干 enc 前段）
  Dual Core    : 中间非对称窄双链 Structure(0.5D) / Rendering(0.75D)
                 + 低秩跨链通信 U V^T（只压通信通道，不压链内表示）
  Shared Tail  : 两链汇聚回统一特征 + 共享 x0 Head（主干 dec 后段 + full_head）

通信方程：
  Z_s = V_s^T H_s (rank r)   C_{s->r} = U_sr Z_s   （S 全局摘要 -> R）
  Z_r = V_r^T H_r (rank r)   C_{r->s} = U_rs Z_r   （R 细节摘要 -> S）
  注入采用「固定 slot 摘要 + 广播」，与 token 数无关（S coarse / R fine 可不等）。
"""

from typing import Optional, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F

try:  # HAFB-HG：Rendering 链后段局部空间增强（2026-12-02）
    from hafb import HAFB_HG
except Exception:  # pragma: no cover - 作为包被导入时的容错
    try:
        from .hafb import HAFB_HG
    except Exception:
        HAFB_HG = None

try:  # HOM-3：DyT 归一化替代 / HGM-FFN（2026-12-02）
    from hom3 import DyT, HGMFFN
except Exception:  # pragma: no cover
    try:
        from .hom3 import DyT, HGMFFN
    except Exception:
        DyT, HGMFFN = None, None

try:  # HOM-3 Engine A：Fused LayerNorm + GRN（与 LayerNorm 严格等价，默认开）
    from fused_norm import FusedLNGRN
except Exception:  # pragma: no cover
    try:
        from .fused_norm import FusedLNGRN
    except Exception:
        FusedLNGRN = None


class LowRankCrossComm(nn.Module):
    """低秩跨链通信。

    token_level=True（2026-11-30 N3）：dst 的每个 token 直接以低秩空间
      cross-attend 到 src 的每个 token，传递 token 级空间布局证据。
    token_level=False：旧 slot 全局摘要路径（8 slot -> mean -> 1 向量），
      保留作逐 bit 回退对照。
    """
    def __init__(self, src_dim: int, dst_dim: int, rank: int = 256,
                 gate_init: float = 0.3, slots: int = 8, heads: int = 8,
                 token_level: bool = True):
        super().__init__()
        self.rank = int(rank)
        self.n_slots = int(slots)
        self.heads = int(heads)
        self.token_level = bool(token_level)
        self.down = nn.Linear(src_dim, rank, bias=False)
        self.up = nn.Linear(rank, dst_dim, bias=False)
        self.norm = nn.LayerNorm(dst_dim)
        self.gate = nn.Parameter(torch.tensor(float(gate_init)))
        nn.init.xavier_uniform_(self.down.weight)
        nn.init.xavier_uniform_(self.up.weight)
        if self.token_level:
            # dst 侧投影到同一低秩空间；heads 取能整除 rank 的最大值。
            self.dst_down = nn.Linear(dst_dim, rank, bias=False)
            nn.init.xavier_uniform_(self.dst_down.weight)
            h = min(int(heads), int(rank))
            while h > 1 and rank % h != 0:
                h -= 1
            self.heads = max(1, h)
            self.slot_q = None
            self.slot_kv = None
            self.slots = None
            # 2026-12-01 1.3 修复：token-level 跨链通信没有显式空间先验。
            # 用 src/dst 的归一化 3D 网格坐标生成低秩位置向量，加到 Q/K 上；
            # 零初始化 → 起步不改行为，但第一步就能拿到位置梯度。
            self.pos_q = nn.Linear(3, rank, bias=False)
            self.pos_k = nn.Linear(3, rank, bias=False)
            nn.init.zeros_(self.pos_q.weight)
            nn.init.zeros_(self.pos_k.weight)
        else:
            self.dst_down = None
            self.slot_q = nn.Linear(src_dim, src_dim, bias=False)
            self.slot_kv = nn.Linear(src_dim, 2 * src_dim, bias=False)
            self.slots = nn.Parameter(torch.randn(1, self.n_slots, src_dim) * 0.02)
            self.pos_q = None
            self.pos_k = None

    @staticmethod
    def _coords(grid, n_tokens: int, device, dtype):
        """把 (T,H,W) 网格变成 [1,N,3] 的归一化坐标；不匹配则返回 None。"""
        if grid is None:
            return None
        T, H, W = int(grid[0]), int(grid[1]), int(grid[2])
        if T * H * W != int(n_tokens):
            return None
        tt = torch.arange(T, device=device, dtype=dtype).view(T, 1, 1)
        hh = torch.arange(H, device=device, dtype=dtype).view(1, H, 1)
        ww = torch.arange(W, device=device, dtype=dtype).view(1, 1, W)
        tt = tt.expand(T, H, W) / max(T - 1, 1)
        hh = hh.expand(T, H, W) / max(H - 1, 1)
        ww = ww.expand(T, H, W) / max(W - 1, 1)
        return torch.stack([tt, hh, ww], dim=-1).reshape(1, n_tokens, 3)

    def forward(self, src: torch.Tensor, dst: torch.Tensor,
                src_grid=None, dst_grid=None) -> torch.Tensor:
        B, Nd, C_dst = dst.shape
        Ns, C_src = src.shape[1], src.shape[-1]
        h = self.heads
        if self.token_level:
            # 真正的 token 级：src/dst 都投到 rank 维，dst token 按内容
            # cross-attend 到 src token；带宽 = Nd × rank，不再是单一全局向量。
            dh = self.rank // h
            src_low = self.down(src).view(B, Ns, h, dh).transpose(1, 2)
            dst_low = self.dst_down(dst).view(B, Nd, h, dh).transpose(1, 2)
            if self.pos_k is not None:
                _sc = self._coords(src_grid, Ns, src.device, src.dtype)
                _dc = self._coords(dst_grid, Nd, dst.device, dst.dtype)
                if _sc is not None:
                    src_low = src_low + self.pos_k(_sc).view(
                        B, Ns, h, dh).transpose(1, 2)
                if _dc is not None:
                    dst_low = dst_low + self.pos_q(_dc).view(
                        B, Nd, h, dh).transpose(1, 2)
            agg = F.scaled_dot_product_attention(dst_low, src_low, src_low)
            msg = self.up(agg.transpose(1, 2).reshape(B, Nd, self.rank))
        else:
            assert C_src % h == 0, f"comm heads {h} 不能整除 src_dim {C_src}"
            s_slots = self.slots.expand(B, -1, -1)
            q = self.slot_q(s_slots).view(B, self.n_slots, h, C_src // h).transpose(1, 2)
            kv = self.slot_kv(src).view(B, -1, 2, h, C_src // h)
            k, v = kv[:, :, 0].transpose(1, 2), kv[:, :, 1].transpose(1, 2)
            slots = F.scaled_dot_product_attention(q, k, v).transpose(1, 2) \
                     .reshape(B, self.n_slots, C_src)
            msg_slots = self.up(self.down(slots))
            msg = msg_slots.mean(dim=1, keepdim=True).expand(-1, Nd, -1)
        return self.norm(dst + torch.tanh(self.gate) * msg)


class SDSCoreBlock(nn.Module):
    """单层 SDS 双链：两条窄链各自更新 + 双向低秩通信。

    s_attn: 全局注意力（coarse）；r_attn: 局部注意力（fine）
    s_ffn/r_ffn: 各链 FFN（HGConvGLU，链内相对全宽）
    comm_s2r/comm_r2s: 低秩双向通信（rank 256）
    """
    def __init__(self, s_dim: int, r_dim: int, num_heads: int,
                 s_attn: nn.Module, r_attn: nn.Module,
                 s_ffn: nn.Module, r_ffn: nn.Module,
                 comm_rank: int = 256, comm_dim: int = 512,
                 coupled: bool = True, gate_init: float = 0.3,
                 token_level: bool = True, symmetric_comm: bool = True,
                 hafb: bool = False, hafb_cond_dim: int = 0,
                 dyt_rendering: bool = False, hgm_ffn: bool = False,
                 hgm_rank_ratio: float = 0.125,
                 fused_norm: bool = False, fused_norm_scope: str = "rendering"):
        super().__init__()
        self.s_attn, self.r_attn = s_attn, r_attn
        self.s_ffn, self.r_ffn = s_ffn, r_ffn
        # 2026-12-02 HOM-3 Engine A：Fused LayerNorm + GRN（**默认开启**）。
        # 与 nn.LayerNorm 数学等价（同一 F.layer_norm 内核 + 同名 weight/bias），
        # 旧 ckpt 的 <prefix>.weight/.bias 可直接落到同名位置；
        # 新增的 grn.gamma/.beta 零初始化 -> step0 输出逐 bit 不变。
        # 这是"新增残差分支"，不是"替换数值口径"，所以可以默认开。
        _fn_scope = str(fused_norm_scope).lower()
        _s_fused = bool(fused_norm) and FusedLNGRN is not None \
            and _fn_scope == "both"
        if _s_fused:
            self.s_norm1 = FusedLNGRN(s_dim)
            self.s_norm2 = FusedLNGRN(s_dim)
        else:
            self.s_norm1, self.s_norm2 = nn.LayerNorm(s_dim), nn.LayerNorm(s_dim)
        # Rendering 链：优先 FusedLNGRN；DyT 仅在显式 dyt_rendering 时生效
        # （DyT 与 LayerNorm **不数值等价**，属改数值口径，不默认开）。
        if bool(fused_norm) and FusedLNGRN is not None:
            self.r_norm1, self.r_norm2 = FusedLNGRN(r_dim), FusedLNGRN(r_dim)
        elif dyt_rendering and DyT is not None:
            self.r_norm1, self.r_norm2 = DyT(r_dim), DyT(r_dim)
        else:
            self.r_norm1, self.r_norm2 = nn.LayerNorm(r_dim), nn.LayerNorm(r_dim)
        self.s_gate = nn.Parameter(torch.tensor(float(gate_init)))
        self.r_gate = nn.Parameter(torch.tensor(float(gate_init)))
        self.coupled = bool(coupled)
        # True：同一轮里 S/R 都用更新前的两链做双向通信（对称）；
        # False：保留旧的顺序更新（S→R 后的 r 立刻喂给 R→S）。
        self.symmetric_comm = bool(symmetric_comm)
        # 2026-12-02 HAFB-HG：Rendering 链后段局部空间增强。
        # out_proj 零初始化 -> step0 严格恒等，旧 ckpt 可热启动。
        # 不替换 HGConvGLU（其 gate_spatial 已训，替换会改形状破坏热启动），
        # 只在 r = r + r_ffn 之后追加一个残差出口。
        self.r_hafb = None
        if hafb and HAFB_HG is not None:
            self.r_hafb = HAFB_HG(r_dim, cond_dim=hafb_cond_dim)
        # 2026-12-02 HOM-3 Engine A：HGM-FFN 可选残差分支（默认关）。
        # residual=True 时返回增量且 out 零初始化 -> 恒等热启动；
        # 真正"替换旧 FFN"需要 hgm_from_hgconvglu 权重映射 + 短程适配。
        self.r_hgm = None
        if hgm_ffn and HGMFFN is not None:
            self.r_hgm = HGMFFN(r_dim, rank_ratio=hgm_rank_ratio,
                                spatial=True, residual=True)
        if self.coupled:
            # heads 取 <=cap 且能整除 src_dim 的最大值。
            # 真实 4B：S=1536->8、R=2304->12（与原硬编码完全一致，默认零影响）；
            # tiny/链宽消融：自动下调避免 "heads 不整除 src_dim" 断言。
            def _fit_heads(dim, cap):
                h = min(int(cap), int(dim))
                while h > 1 and dim % h != 0:
                    h -= 1
                return max(1, h)
            self.comm_s2r = LowRankCrossComm(s_dim, r_dim, comm_rank, gate_init,
                                             heads=_fit_heads(s_dim, 8),
                                             token_level=token_level)
            self.comm_r2s = LowRankCrossComm(r_dim, s_dim, comm_rank, gate_init,
                                             heads=_fit_heads(r_dim, 12),
                                             token_level=token_level)
        self.num_heads = int(num_heads)
        self.s_dim, self.r_dim = int(s_dim), int(r_dim)

    @staticmethod
    def _control_at(value, index, width, batch, device, dtype):
        if value is None:
            return None
        v = value
        if v.dim() == 3:
            if index >= v.shape[1]:
                return None
            v = v[:, index]
        if v.dim() == 1:
            v = v.unsqueeze(0)
        if v.shape[-1] != width:
            v = F.interpolate(v.unsqueeze(1).float(), size=width,
                               mode="linear", align_corners=False).squeeze(1)
        if v.shape[0] == 1 and batch > 1:
            v = v.expand(batch, -1)
        return v.to(device=device, dtype=dtype).unsqueeze(1)

    def forward(self, s, r, s_grid, r_grid, sigma=None,
                ffn_modulation=None, tier_mod=None, hafb_aux_cond=None):
        # PAU 的逐块/逐层控制投影到两条窄链宽度；零初始化时严格恒等。
        sm = self._control_at(ffn_modulation, 0, self.s_dim,
                              s.shape[0], s.device, s.dtype)
        rm = self._control_at(ffn_modulation, 1, self.r_dim,
                              r.shape[0], r.device, r.dtype)
        st = self._control_at(tier_mod, 0, self.s_dim,
                              s.shape[0], s.device, s.dtype)
        rt = self._control_at(tier_mod, 0, self.r_dim,
                              r.shape[0], r.device, r.dtype)
        if st is not None:
            sm = st if sm is None else sm + st
        if rt is not None:
            rm = rt if rm is None else rm + rt
        # 链内自更新
        s_attn = self.s_attn(self.s_norm1(s), grid=s_grid, sigma=sigma)
        r_attn = self.r_attn(self.r_norm1(r), grid=r_grid, sigma=sigma)
        s = s + torch.tanh(self.s_gate) * s_attn
        r = r + torch.tanh(self.r_gate) * r_attn
        if bool(getattr(self.s_ffn, "needs_grid", False)):
            s_ffn = self.s_ffn(self.s_norm2(s), grid=s_grid)
        else:
            s_ffn = self.s_ffn(self.s_norm2(s))
        if bool(getattr(self.r_ffn, "needs_grid", False)):
            r_ffn = self.r_ffn(self.r_norm2(r), grid=r_grid)
        else:
            r_ffn = self.r_ffn(self.r_norm2(r))
        if sm is not None:
            s_ffn = s_ffn * (1.0 + sm)
        if rm is not None:
            r_ffn = r_ffn * (1.0 + rm)
        s = s + s_ffn
        r = r + r_ffn
        # HAFB-HG：Rendering 链后段局部空间增强（零初始化 -> 严格恒等）。
        # 放在跨链通信之前，使增强后的细节能作为 _r0 参与 S<->R 通信。
        if self.r_hafb is not None:
            r = self.r_hafb(r, sigma=sigma,
                            aux_cond=hafb_aux_cond, grid=r_grid)
        # HOM-3 Engine A：HGM-FFN 增量（零初始化 -> 恒等；默认未挂载）
        if self.r_hgm is not None:
            r = r + self.r_hgm(r, grid=r_grid)
        # 低秩双向通信（token-level 带网格位置先验）
        if self.coupled:
            if self.symmetric_comm:
                # 2026-12-01 1.3 修复：同一轮用更新前的 s/r 做对称双向通信，
                # 避免 S→R 的结果立刻影响 R→S 的顺序偏置。
                _s0, _r0 = s, r
                _r_new = self.comm_s2r(_s0, _r0,
                                       src_grid=s_grid, dst_grid=r_grid)
                _s_new = self.comm_r2s(_r0, _s0,
                                       src_grid=r_grid, dst_grid=s_grid)
                s, r = _s_new, _r_new
            else:
                r = self.comm_s2r(s, r, src_grid=s_grid, dst_grid=r_grid)
                s = self.comm_r2s(r, s, src_grid=r_grid, dst_grid=s_grid)
        return s, r


class SDSMerge(nn.Module):
    """Stem -> Dual Core：统一特征 z (dim=D) 分叉到两条窄链。

    S 链在 coarse token（由主干的 PatchMerge 生成，已降采样），
    R 链保持 fine token。这里只做 dim 投影，不动 token 数。
    """
    def __init__(self, dim: int, s_dim: int, r_dim: int):
        super().__init__()
        self.s_proj = nn.Linear(dim, s_dim, bias=False)
        self.r_proj = nn.Linear(dim, r_dim, bias=False)
        self.s_norm = nn.LayerNorm(s_dim)
        self.r_norm = nn.LayerNorm(r_dim)
        nn.init.xavier_uniform_(self.s_proj.weight)
        nn.init.xavier_uniform_(self.r_proj.weight)

    def forward(self, s_coarse, r_fine):
        return (self.s_norm(self.s_proj(s_coarse)),
                self.r_norm(self.r_proj(r_fine)))


class SDSUnify(nn.Module):
    """Dual Core -> Tail：s coarse 上采样到 fine，与 r 融合回统一 dim=D。"""
    def __init__(self, s_dim: int, r_dim: int, dim: int, comm_rank: int = 256,
                 gate_init: float = 0.3, token_level: bool = True):
        super().__init__()
        self.token_level = bool(token_level)
        self.s_proj = nn.Linear(s_dim, dim, bias=False)
        self.r_proj = nn.Linear(r_dim, dim, bias=False)
        # 全局汇聚的低秩残差（结构证据以 slot 摘要注入统一流）
        self.s_comm_down = nn.Linear(s_dim, comm_rank, bias=False)
        self.s_comm_up = nn.Linear(comm_rank, dim, bias=False)
        self.norm = nn.LayerNorm(dim)
        self.gate = nn.Parameter(torch.tensor(float(gate_init)))
        # 2026-12-01 1.3 修复：结构注入原本有两个来源（s_proj 上采样残差 +
        # s_comm 低秩摘要），却共用同一个 gate，关掉等于两个一起关，无法做
        # 「只留上采样 / 只留摘要」的消融。
        # comm_scale 初始为 1.0：旧 ckpt 缺这个键时乘 1 在 IEEE 下是恒等，
        # 所以 step-0 输出与修复前逐 bit 一致；把它置 0 即可只关摘要分支。
        self.comm_scale = nn.Parameter(torch.ones(1))
        nn.init.xavier_uniform_(self.s_proj.weight)
        nn.init.xavier_uniform_(self.r_proj.weight)

    def forward(self, s, r, grid, s_grid):
        B, Nr, _ = r.shape
        Tf, Hf, Wf = int(grid[0]), int(grid[1]), int(grid[2])
        Hc, Wc = int(s_grid[0]), int(s_grid[1])
        Ns = s.shape[1]
        N_expected = Tf * Hc * Wc
        if Ns != N_expected:
            raise ValueError(f"SDSUnify: s tokens={Ns} expected={N_expected} grid={grid} s_grid={s_grid}")
        # s coarse -> fine 双线性上采样
        sc = s.view(B, Tf, Hc, Wc, -1).permute(0, 4, 1, 2, 3).reshape(B * Tf, -1, Hc, Wc)
        sc = F.interpolate(sc, size=(Hf, Wf), mode="bilinear", align_corners=False)
        sc = sc.view(B, Tf, -1, Hf, Wf).permute(0, 2, 1, 3, 4).reshape(B, Nr, -1)
        # 链内投影 + 结构全局摘要残差
        fused = self.r_proj(r) + torch.tanh(self.gate) * self.s_proj(sc)
        # 摘要分支用独立缩放（comm_scale=0 只关摘要，不动上采样残差）。
        _g_comm = torch.tanh(self.gate) * self.comm_scale.to(fused.dtype)
        if self.token_level:
            # N3：用已上采样到 fine 的 sc 作 token 级结构残差（每个 token 各自取证据），
            # 不再把 Ns 个 token 压成 1 个全局向量；无新参数。
            g = self.s_comm_up(self.s_comm_down(sc))  # [B,Nr,dim]
            fused = fused + _g_comm * g
        else:
            g = self.s_comm_up(self.s_comm_down(s.mean(dim=1)))  # [B,dim]
            # 2026-12-01 P2 修复：与 token_level=True 分支一致，gate=0 时结构摘要
            # 必须零注入；原实现漏乘 tanh(gate)，零门控下仍会强行注入摘要。
            fused = fused + _g_comm * g.unsqueeze(1)
        return self.norm(fused)
