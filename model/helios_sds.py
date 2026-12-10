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
                 token_level: bool = True, bypass_cfg: dict | None = None):
        super().__init__()
        self.rank = int(rank)
        self.n_slots = int(slots)
        self.heads = int(heads)
        self.token_level = bool(token_level)
        # 预计算缓存：位置坐标只依赖 (grid,N,device,dtype)，逐 step 重建是纯浪费。
        # 缓存项只读参与加法，不进 state_dict，不影响 ckpt 与梯度。
        self._coord_cache = {}
        self.down = nn.Linear(src_dim, rank, bias=False)
        self.up = nn.Linear(rank, dst_dim, bias=False)
        self.norm = nn.LayerNorm(dst_dim)
        self.gate = nn.Parameter(torch.tensor(float(gate_init)))
        nn.init.xavier_uniform_(self.down.weight)
        nn.init.xavier_uniform_(self.up.weight)

        # ---- #52-C/D：S-Path 残差旁路（opt-in，默认关闭，旧 ckpt 逐 bit 等价）----
        # 原低路 dst_down -> SDPA -> up 完全保留；旁路是从 dst 原始特征轻量
        # 直连到 dst 空间的第二条梯度通道，绕开近均匀注意力的 Q 路瓶颈。
        #   轻量：bottleneck=rank 的两层投影，不复制整套 S 分支；
        #   独立归一化：bypass_norm 与主 self.norm 分离，避免两路尺度互相污染；
        #   受限 α：alpha = clamp(alpha0 + (alpha_max-alpha0)*tanh(raw), 0, alpha_max)，
        #            不可无限放大；raw=0 -> alpha=alpha0（小非零初值，旁路内部
        #            权重第一步即可拿到梯度，禁止完全零初始化融合系数）。
        self.bypass_cfg = dict(bypass_cfg) if bypass_cfg else None
        self.bypass_norm = None
        self.bypass_down = None
        self.bypass_up = None
        self.bypass_alpha_raw = None
        if self.bypass_cfg and bool(self.bypass_cfg.get("enabled", False)):
            bn = int(self.bypass_cfg.get("bottleneck", rank))
            self.bypass_use_norm = bool(self.bypass_cfg.get("use_norm", True))
            if self.bypass_use_norm:
                self.bypass_norm = nn.LayerNorm(dst_dim)
            self.bypass_down = nn.Linear(dst_dim, bn, bias=False)
            self.bypass_up = nn.Linear(bn, dst_dim, bias=False)
            # 标准 xavier 尺度：旁路内部梯度与主路同档，避免小增益把首步
            # 梯度压到 Adafactor eps2 下限以下；初始贡献幅度由受限 α 控制，
            # 不再靠缩小权重二次压缩。
            nn.init.xavier_uniform_(self.bypass_down.weight)
            nn.init.xavier_uniform_(self.bypass_up.weight)
            self.bypass_alpha0 = float(self.bypass_cfg.get("alpha0", 0.10))
            self.bypass_alpha_max = float(self.bypass_cfg.get("alpha_max", 0.5))
            self.bypass_alpha_raw = nn.Parameter(torch.tensor(0.0))
        if self.token_level:
            # dst 侧投影到同一低秩空间；heads 取能整除 rank 的最大值。
            self.dst_down = nn.Linear(dst_dim, rank, bias=False)
            nn.init.xavier_uniform_(self.dst_down.weight)
            h = min(int(heads), int(rank))
            while h > 1 and rank % h != 0:
                h -= 1
            self.heads = max(1, h)
            # 每头的低秩宽度固定，前向不再重复整除。
            self._dh = self.rank // self.heads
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

    def _coords(self, grid, n_tokens: int, device, dtype):
        """把 (T,H,W) 网格变成 [1,N,3] 的归一化坐标；不匹配则返回 None。

        缓存键含 device/dtype：模块 .to() 后不会取到旧设备的张量。
        """
        if grid is None:
            return None
        T, H, W = int(grid[0]), int(grid[1]), int(grid[2])
        if T * H * W != int(n_tokens):
            return None
        key = (T, H, W, int(n_tokens), str(device), dtype)
        cached = self._coord_cache.get(key)
        if cached is not None:
            return cached
        tt = torch.arange(T, device=device, dtype=dtype).view(T, 1, 1)
        hh = torch.arange(H, device=device, dtype=dtype).view(1, H, 1)
        ww = torch.arange(W, device=device, dtype=dtype).view(1, 1, W)
        tt = tt.expand(T, H, W) / max(T - 1, 1)
        hh = hh.expand(T, H, W) / max(H - 1, 1)
        ww = ww.expand(T, H, W) / max(W - 1, 1)
        out = torch.stack([tt, hh, ww], dim=-1).reshape(1, n_tokens, 3)
        self._coord_cache[key] = out
        return out

    def forward(self, src: torch.Tensor, dst: torch.Tensor,
                src_grid=None, dst_grid=None) -> torch.Tensor:
        B, Nd, C_dst = dst.shape
        Ns, C_src = src.shape[1], src.shape[-1]
        h = self.heads
        if self.token_level:
            # 真正的 token 级：src/dst 都投到 rank 维，dst token 按内容
            # cross-attend 到 src token；带宽 = Nd × rank，不再是单一全局向量。
            dh = self._dh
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
        if self.bypass_up is not None:
            xb = self.bypass_norm(dst) if self.bypass_norm is not None else dst
            bp = self.bypass_up(F.gelu(self.bypass_down(xb)))
            fused = dst + torch.tanh(self.gate) * msg + self._bypass_alpha() * bp
        else:
            fused = dst + torch.tanh(self.gate) * msg
        return self.norm(fused)

    def _bypass_alpha(self) -> torch.Tensor:
        """受限可训练融合系数：上界 alpha_max，初值 alpha0（小非零）。"""
        span = self.bypass_alpha_max - self.bypass_alpha0
        a = self.bypass_alpha0 + span * torch.tanh(self.bypass_alpha_raw)
        return a.clamp(0.0, self.bypass_alpha_max)


class StrandAdaLNZero(nn.Module):
    """链上 AdaLN-Zero 调制（零初始化残差分支）。

    输入链条件向量 cond [B, cond_dim]，输出 shift/scale [B, dim]。投影末层
    零初始化 → step0 shift=0、scale=0，归一化等价原 LayerNorm，旧 ckpt 热启动
    逐值不变。只做 scale/shift；残差门控仍沿用块内既有标量 s_gate/r_gate。
    """
    def __init__(self, dim: int, cond_dim: int):
        super().__init__()
        self.proj = nn.Linear(cond_dim, 2 * dim)
        nn.init.zeros_(self.proj.weight)
        nn.init.zeros_(self.proj.bias)

    def forward(self, cond: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        sh, sc = self.proj(cond).chunk(2, dim=-1)
        return sh, sc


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
                 fused_norm: bool = False, fused_norm_scope: str = "rendering",
                 cond_dim: int = 0, bypass_cfg: dict | None = None,
                 scf_cfg: dict | None = None, layer_idx: int = 0):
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
        # 2026-12-06 SDS-X：SCF 稀疏通信织网（默认开启；--no-sdsx 回退旧低秩通信）。
        # 只有显式 scf_cfg.enabled=False 才保留 comm_s2r/comm_r2s 旧路径。
        self.scf = None
        if scf_cfg is not None and bool(scf_cfg.get("enabled", True)):
            from sdsx import SDSXConfig, SparseCommunicationFabric
            _cfg = SDSXConfig.from_dict(scf_cfg)
            self.scf = SparseCommunicationFabric(
                s_dim, r_dim, _cfg, layer_idx=int(layer_idx))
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
        if self.coupled and self.scf is None:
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
                                             token_level=token_level,
                                             bypass_cfg=bypass_cfg)
            self.comm_r2s = LowRankCrossComm(r_dim, s_dim, comm_rank, gate_init,
                                             heads=_fit_heads(r_dim, 12),
                                             token_level=token_level,
                                             bypass_cfg=bypass_cfg)
        self.num_heads = int(num_heads)
        self.s_dim, self.r_dim = int(s_dim), int(r_dim)
        # AHT per-strand AdaLN：cond_dim>0 时才建参数；None 时前向回退纯 LayerNorm。
        self.s_adaln = self.r_adaln = None
        if int(cond_dim) > 0:
            self.s_adaln = StrandAdaLNZero(self.s_dim, int(cond_dim))
            self.r_adaln = StrandAdaLNZero(self.r_dim, int(cond_dim))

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
                ffn_modulation=None, tier_mod=None, hafb_aux_cond=None,
                sigma_s=None, sigma_r=None,
                cond_s=None, cond_r=None, control_plan=None):
        # AHT：各链独立时钟；None 时回退共享 sigma（基线逐 bit 等价）。
        sig_s = sigma_s if sigma_s is not None else sigma
        sig_r = sigma_r if sigma_r is not None else sigma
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
        # 链内自更新（AHT per-strand AdaLN：cond 给定时叠加零初始化 shift/scale；
        # 否则纯 LayerNorm，与基线逐值等价）。
        if self.s_adaln is not None and cond_s is not None:
            _sh, _sc = self.s_adaln(cond_s)
            _hs = self.s_norm1(s) * (1.0 + _sc.unsqueeze(1)) + _sh.unsqueeze(1)
        else:
            _hs = self.s_norm1(s)
        if self.r_adaln is not None and cond_r is not None:
            _sh, _sc = self.r_adaln(cond_r)
            _hr = self.r_norm1(r) * (1.0 + _sc.unsqueeze(1)) + _sh.unsqueeze(1)
        else:
            _hr = self.r_norm1(r)
        s_attn = self.s_attn(_hs, grid=s_grid, sigma=sig_s)
        r_attn = self.r_attn(_hr, grid=r_grid, sigma=sig_r)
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
            r = self.r_hafb(r, sigma=sig_r,
                            aux_cond=hafb_aux_cond, grid=r_grid)
        # HOM-3 Engine A：HGM-FFN 增量（零初始化 -> 恒等；默认未挂载）
        if self.r_hgm is not None:
            r = r + self.r_hgm(r, grid=r_grid)
        # 跨链通信：SCF 优先（默认）；只有显式关闭才走旧低秩双向通信。
        if self.coupled and self.scf is not None:
            s, r = self.scf(s, r, s_grid, r_grid, sigma=sig_s,
                            control_plan=control_plan)
        elif self.coupled:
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
                 gate_init: float = 0.3, token_level: bool = True,
                 gate_floor: float = 0.05, dual_cfg: dict | None = None,
                 legacy_dead_modules: bool = False):
        super().__init__()
        self.token_level = bool(token_level)
        # 2026-12-06 SDS-X：双流独立预测出口（默认开启；--no-sdsx 回退旧融合）。
        self.dual = None
        if dual_cfg is not None and bool(dual_cfg.get("enabled", True)):
            from sdsx.dual_prediction import DualStreamReadout
            self.dual = DualStreamReadout(
                s_dim, r_dim, dim,
                joint_rank=int(dual_cfg.get("joint_rank", 128)))
        # 2026-12-08：dual stream 启用时 s/r_proj(11.8M) 已被取代，
        # forward 的 dual 分支提前 return，这组旧融合投影恒不执行。
        # 默认不构造；--restore-dead-modules 或 dual 关闭（--no-sdsx 回滚）
        # 时保留构造，保证旧路径逐位可复现。
        _need_legacy_proj = bool(legacy_dead_modules) or self.dual is None
        self.s_proj = (nn.Linear(s_dim, dim, bias=False)
                       if _need_legacy_proj else None)
        self.r_proj = (nn.Linear(r_dim, dim, bias=False)
                       if _need_legacy_proj else None)
        # 全局汇聚的低秩残差（结构证据以 slot 摘要注入统一流）
        self.s_comm_down = nn.Linear(s_dim, comm_rank, bias=False)
        self.s_comm_up = nn.Linear(comm_rank, dim, bias=False)
        self.norm = nn.LayerNorm(dim)
        # 2026-12-05 拆分：上采样 S 残差与低秩摘要 S 分支各用独立门，关掉一个
        # 不再连带切断另一个。旧 ckpt 的单个 `gate` 键落到上采样门 `gate`。
        self.gate = nn.Parameter(torch.tensor(float(gate_init)))
        self.gate_comm = nn.Parameter(torch.tensor(float(gate_init)))
        # 死门下限：系数 = floor + (1-floor)·tanh(gate)。门被优化到 0 附近时
        # S 分支仍保留 floor 量级通路，梯度不会被标量门整路截断（同 SPB/NASR
        # 死门修复思路）；floor 给 0.05，避免把休眠分支强行开太宽。
        self.gate_floor = float(gate_floor)
        # comm_scale 初始为 1.0：旧 ckpt 缺这个键时乘 1 在 IEEE 下是恒等，
        # 所以 step-0 输出与修复前逐 bit 一致；把它置 0 即可只关摘要分支。
        self.comm_scale = nn.Parameter(torch.ones(1))
        if self.s_proj is not None:
            nn.init.xavier_uniform_(self.s_proj.weight)
            nn.init.xavier_uniform_(self.r_proj.weight)

    def _s_coef(self, gate: torch.Tensor) -> torch.Tensor:
        # 负 tanh 兜底：S 分支不接受负贡献，激活钳到非负，系数硬下限 = gate_floor。
        # 未钳位的原始系数走 _coef_raw 单独缓存，供门稳定项在负区仍取得到门梯度。
        t = torch.tanh(gate).clamp(min=0.0)
        return self.gate_floor + (1.0 - self.gate_floor) * t

    @staticmethod
    def _coef_raw(gate: torch.Tensor, floor: float) -> torch.Tensor:
        """未钳位系数（仅损失/监控取梯度用，不进前向融合）。"""
        return floor + (1.0 - floor) * torch.tanh(gate)

    def forward(self, s, r, grid, s_grid):
        # 双流独立预测：S / R / Joint 三路出口，缓存字段与旧 SDSUnify 对齐，
        # 保证 s_branch_viability() 与现有 loss 代码无需改动。
        if self.dual is not None:
            fused, _parts = self.dual(s, r, grid, s_grid)
            self._last_R_u = self.dual._last_R_u
            self._last_S_u = self.dual._last_S_u
            self._last_S_g = self.dual._last_S_g
            self._last_g_comm = self.dual._last_g_comm
            self._last_coef_up = self.dual._last_coef_up
            self._last_coef_up_raw = self.dual._last_coef_up_raw
            self._last_coef_comm = self.dual._last_coef_comm
            return fused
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
        # 链内投影 + 结构全局摘要残差；S 两个来源各走独立门 + 死门下限。
        R_u = self.r_proj(r)
        S_u = self.s_proj(sc)
        _s_coef = self._s_coef(self.gate)
        _coef_up_raw = self._coef_raw(self.gate, self.gate_floor)
        S_g = _s_coef * S_u
        fused = R_u + S_g
        # 摘要分支用独立缩放（comm_scale=0 只关摘要，不动上采样残差）。
        _g_comm = self._s_coef(self.gate_comm) * self.comm_scale.to(fused.dtype)
        if self.token_level:
            # N3：用已上采样到 fine 的 sc 作 token 级结构残差（每个 token 各自取证据），
            # 不再把 Ns 个 token 压成 1 个全局向量；无新参数。
            g = self.s_comm_up(self.s_comm_down(sc))  # [B,Nr,dim]
            fused = fused + _g_comm * g
        else:
            g = self.s_comm_up(self.s_comm_down(s.mean(dim=1)))  # [B,dim]
            # 2026-12-01 P2 修复：token_level=True 分支一致，gate=0 时结构摘要
            # 必须零注入；原实现漏乘 tanh(gate)，零门控下仍会强行注入摘要。
            fused = fused + _g_comm * g.unsqueeze(1)
        # 缓存分支中间量供 S 分支存活损失使用：S 侧保留计算图（不 detach），
        # R_u 仅作参考基准，在损失函数内部再 detach，避免辅助 loss 主动压低 R。
        self._last_R_u = R_u
        self._last_S_u = S_u
        self._last_S_g = S_g
        self._last_g_comm = g
        self._last_coef_up = _s_coef
        self._last_coef_up_raw = _coef_up_raw
        self._last_coef_comm = _g_comm
        return self.norm(fused)


def s_branch_viability(uni, rho_min: float, rho_max: float, g_target: float,
                       eps: float = 1e-6):
    """S 分支存活损失（2026-12-05）。

    返回 ``(l_viab, l_gate, stats)``；前向未缓存时返回 ``(None, None, {})``。

    - ``rho_s = RMS(S_g) / (RMS(stopgrad R_u) + eps)``，逐样本、逐空间维 RMS。
    - ``l_viab = relu(log(rho_min/rho))² + relu(log(rho/rho_max))²``，软上下界，
      不要求 S/R 相等；样本级罚分取中位数稳健聚合。
    - ``l_gate = relu(g_target - coef_raw)²``：只阻止上采样门重回近零，不锁定初值；
      系数取未钳位原始值，门为负时稳定项仍回传梯度把门推回区间。
    - S 分支张量保留梯度；R_u 在这里 detach，辅助 loss 不会为降损失压低 R。

    方案 2（2026-12-05）：**存活项梯度只作用于 S 投影，不回传上采样门标量**。
    算 rho 时把门系数 detach：lv 仍按当前门后贡献度量，但对 `gate` 无梯度，
    只经 `S_u` 流向 `s_proj`；门的开合交给 `gate_floor` 结构通路 + `l_gate`
    稳定项单独管，避免贡献比损失在单元素门上压过主损失方向。
    """
    Sg = getattr(uni, "_last_S_g", None)
    Ru = getattr(uni, "_last_R_u", None)
    Su = getattr(uni, "_last_S_u", None)
    if Sg is None or Ru is None:
        return None, None, {}

    def _rms(x: torch.Tensor) -> torch.Tensor:
        return x.float().pow(2).mean(dim=(1, 2)).clamp_min(eps).sqrt()

    coef_up = uni._last_coef_up
    # 未钳位原始系数：门稳定项在门为负时仍能回传梯度把门推回区间；
    # rho/存活项仍用前向兜底下限后的 coef_up。
    coef_raw = getattr(uni, "_last_coef_up_raw", coef_up)
    ru = _rms(Ru.detach())
    # 系数 detach：存活项不推动门标量；S_u 保留对 s_proj 的梯度。
    S_g_v = coef_up.detach() * Su
    rho = _rms(S_g_v) / (ru + eps)
    tmin = torch.as_tensor(rho_min, device=rho.device, dtype=rho.dtype)
    tmax = torch.as_tensor(rho_max, device=rho.device, dtype=rho.dtype)
    lo = torch.relu(torch.log(tmin / rho)).pow(2)
    hi = torch.relu(torch.log(rho / tmax)).pow(2)
    l_viab = (lo + hi).median()

    tgt = torch.as_tensor(g_target, device=coef_up.device, dtype=coef_up.dtype)
    l_gate = torch.relu(tgt - coef_raw).pow(2)

    stats = {
        "rho": float(rho.median().detach()),
        "rho_mean": float(rho.mean().detach()),
        "lo": float(lo.median().detach()),
        "hi": float(hi.median().detach()),
        "coef_up": float(coef_up.detach()),
        "coef_raw": float(coef_raw.detach()),
        "coef_comm": float(getattr(uni, "_last_coef_comm", coef_up).detach()),
        "as_ar": float((_rms(Su) / (ru + eps)).median().detach()),
    }
    return l_viab, l_gate, stats


# ============================================================================
# R2-G1 · J-07 opt-in：Unified SDS Communication Core (unified_comm=True)
# ----------------------------------------------------------------------------
# 这是**独立新增类**，不挂到 SDSCoreBlock/SDSUnify 的默认路径上：
#   - 默认 SDS 构造签名 / forward 签名 / state_dict key / 老 ckpt 均不变；
#   - write_gate/read_gate 初值由 gate_init 控制（默认 0），Phi 输出层与低秩读取
#     输出层零初始化 -> step0 输出与输入逐位相等；
#   - 回滚：不实例化本类（等价 unified_comm=False）；实例后把两个门置 0 或
#     调用 reset() 即回到恒等共享状态。
# 方程：C_{l+1} = C_l + Phi_l(P_S S_l, P_R R_l, C_l)
#       S_{l+1} = S_l + g_read * Read_S(C_{l+1})
#       R_{l+1} = R_l + g_read * Read_R(C_{l+1})
# ============================================================================
class UnifiedSDSComm(nn.Module):
    """J-07 opt-in 统一 SDS 跨链共享状态（双链低秩读写同一状态 C）。

    与 LowRankCrossComm 的区别：后者每次调用各自算一条独立摘要并即时注入；
    本类维护跨层持久的 slot 状态 C，S/R 只通过低秩接口读写它，避免重复摘要。
    """
    def __init__(self, s_dim: int, r_dim: int, state_dim: int = 128,
                 rank: int = 64, num_slots: int = 8, num_heads: int = 4,
                 gate_init: float = 0.0):
        super().__init__()
        self.s_dim, self.r_dim = int(s_dim), int(r_dim)
        self.state_dim, self.rank = int(state_dim), int(rank)
        self.num_slots = int(num_slots)
        h = min(int(num_heads), self.rank)
        while h > 1 and self.rank % h != 0:
            h -= 1
        self.heads = max(1, h)
        self.head_dim = self.rank // self.heads
        self._scale = float(self.rank) ** -0.5
        # 低秩写入接口 P_S / P_R / P_C（统一到 rank 维）
        self.p_s = nn.Linear(self.s_dim, self.rank, bias=False)
        self.p_r = nn.Linear(self.r_dim, self.rank, bias=False)
        self.p_c = nn.Linear(self.state_dim, self.rank, bias=False)
        self.slot_q = nn.Parameter(torch.randn(1, self.num_slots, self.rank) * 0.02)
        # Phi：slot 汇聚 -> 状态增量（输出层零初始化）
        self.phi = nn.Sequential(
            nn.Linear(self.rank, self.rank), nn.Tanh(),
            nn.Linear(self.rank, self.state_dim, bias=False))
        nn.init.zeros_(self.phi[-1].weight)
        # 低秩读取接口：同一 C 分别投影回 S/R 空间（输出层零初始化 -> 恒等）
        self.read_s = nn.Sequential(
            nn.Linear(self.state_dim, self.rank), nn.Tanh(),
            nn.Linear(self.rank, self.s_dim, bias=False))
        self.read_r = nn.Sequential(
            nn.Linear(self.state_dim, self.rank), nn.Tanh(),
            nn.Linear(self.rank, self.r_dim, bias=False))
        nn.init.zeros_(self.read_s[-1].weight)
        nn.init.zeros_(self.read_r[-1].weight)
        self.write_gate = nn.Parameter(torch.tensor(float(gate_init)))
        self.read_gate = nn.Parameter(torch.tensor(float(gate_init)))
        self.state = None

    def reset(self) -> None:
        """清空跨链共享状态（新序列/回滚时调用）。"""
        self.state = None

    def detach_state(self) -> None:
        """截断跨步计算图（推理/长序列滚动时调用）。"""
        if self.state is not None:
            self.state = self.state.detach()

    def forward(self, s: torch.Tensor, r: torch.Tensor):
        B, Ns, _ = s.shape
        Nr = r.shape[1]
        if (self.state is None or self.state.shape[0] != B or
                self.state.device != s.device or self.state.dtype != s.dtype):
            self.state = torch.zeros(B, self.num_slots, self.state_dim,
                                     device=s.device, dtype=s.dtype)
        C = self.state
        keys = torch.cat([self.p_s(s), self.p_r(r), self.p_c(C)], dim=1)
        q = self.slot_q.expand(B, -1, -1)
        attn = torch.softmax(q @ keys.transpose(-1, -2) * self._scale, dim=-1)
        agg = attn @ keys
        delta = self.phi(agg)
        C_new = C + torch.tanh(self.write_gate).to(C.dtype) * delta.to(C.dtype)
        self.state = C_new
        c_pool = C_new.mean(dim=1)
        g = torch.tanh(self.read_gate).to(s.dtype)
        ds = self.read_s(c_pool).unsqueeze(1).to(s.dtype)
        dr = self.read_r(c_pool).unsqueeze(1).to(r.dtype)
        return s + g * ds, r + g * dr
