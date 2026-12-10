"""
PyraGate-VLM v2.0 — VLM 接入（北大桥 + 多尺度分层注入）
=========================================================
参考本地北大桥（Qwen3-VL hidden -> Wan 条件空间）的精确定义：
  `backups/baseline_v1_20261121/custom_nodes_ComfyUI-WanVLMBridge/wan_vlm_bridge.py`

北大桥结构（逐行对齐 LoomVideo `src/models/transformers/loomvideo.py:30-58`）：
  Qwen3-VL hidden [B,L,4096]
    -> QwenRMSNorm(输入端, fp32 累加)
    -> Linear(4096, 4*3072=12288) -> GELU(tanh)
    -> Linear(12288, 3072)
    -> Wan 条件空间 [B,L,3072]

多尺度分层注入（白皮书 §4.3 / 用户选择）：
  - 低分辨率 stage：桥输出**全局池化** -> AdaLN cond（粗语义：构图/运动）
  - 高分辨率 stage：桥输出 **per-token** -> CrossAttn KV（细粒度：材质/笔触/身份）

权重可加载：gen_model.pth 里 `mllm_embedder.*` 5 个张量（bf16）。
纯 torch，不 import diffusers/comfy/transformers。可纯 CPU 运行。
"""

from typing import Optional, Tuple, List
import os as _g8_os

import torch
import torch.nn as nn
import torch.nn.functional as F

try:  # 老版本 torch 回退
    from torch.nn.attention import SDPBackend as _G8_SDPBackend
    from torch.nn.attention import sdpa_kernel as _g8_sdpa_kernel
except Exception:  # pragma: no cover
    _G8_SDPBackend = None
    _g8_sdpa_kernel = None

# ---------------------------------------------------------------------------
# G8 严格等价优化公共 helper（不进 state_dict，不改签名）
# ---------------------------------------------------------------------------
# 默认 0 = 严格等价原路径；1 = opt-in 探针。
_G8_KV_FUSE = _g8_os.environ.get("G8_KV_FUSE", "0") == "1"
_G8_SDPA_MATH = _g8_os.environ.get("G8_SDPA_MATH", "0") == "1"
_G8_W_CACHE: dict = {}
_G8_W_CACHE_MAX = 32


def _g8_wkey(tensors):
    return tuple((t.data_ptr(), int(t._version), tuple(t.shape),
                  str(t.dtype), str(t.device)) for t in tensors)


def _g8_cache_put(key, value):
    if len(_G8_W_CACHE) >= _G8_W_CACHE_MAX:
        _G8_W_CACHE.clear()
    _G8_W_CACHE[key] = value


def _g8_can_fuse(x, weights):
    if torch.is_autocast_enabled() or torch.is_autocast_cpu_enabled():
        return False
    in_dim = int(weights[0].shape[1])
    return all(w.ndim == 2 and int(w.shape[1]) == in_dim
               and w.dtype == x.dtype and w.device == x.device
               for w in weights)


def _g8_cat_linear(x, weights, biases, key):
    """同输入多 Linear -> 单次 GEMM；梯度散射回原参数，参数名/state_dict 不变。"""
    cached = _G8_W_CACHE.get(key)
    if cached is None:
        with torch.no_grad():
            outs = [int(w.shape[0]) for w in weights]
            W = torch.cat([w.detach() for w in weights], dim=0)
            b = None
            if biases is not None and any(v is not None for v in biases):
                b = torch.cat([
                    (v.detach() if v is not None
                     else torch.zeros(o, device=W.device, dtype=W.dtype))
                    for v, o in zip(biases, outs)], dim=0)
        starts, s = [], 0
        for o in outs:
            starts.append((s, s + o))
            s += o
        starts = tuple(starts)
        has_b = b is not None

        class _G8CatLinear(torch.autograd.Function):
            @staticmethod
            def forward(ctx, xx, *params):
                ctx.save_for_backward(xx)
                return F.linear(xx, W, b)

            @staticmethod
            def backward(ctx, go):
                (xx,) = ctx.saved_tensors
                gx = go.matmul(W)
                go2 = go.reshape(-1, go.shape[-1])
                xi = xx.reshape(-1, xx.shape[-1])
                gw = go2.transpose(0, 1).matmul(xi)
                grads = [gx] + [gw[so:si].contiguous() for so, si in starts]
                if has_b:
                    gb = go2.sum(0)
                    grads += [gb[so:si].contiguous() for so, si in starts]
                return tuple(grads)

        cached = (_G8CatLinear, has_b)
        _g8_cache_put(key, cached)
    Fn, has_b = cached
    if has_b:
        return Fn.apply(x, *weights, *biases)
    return Fn.apply(x, *weights)


def _g8_qwen_rms_norm(x, weight, eps):
    """Qwen3-VL RMSNorm 统一归约入口：fp32 rsqrt -> 回输入 dtype -> weight 乘。

    逐运算与原实现一致（含 bf16 输入被 weight 提升为 fp32 的行为）；QwenRMSNorm
    与 NorthBridge 共用，避免各自重写归约。
    """
    input_dtype = x.dtype
    xf = x.to(torch.float32)
    var = xf.pow(2).mean(-1, keepdim=True)
    xf = xf * torch.rsqrt(var + eps)
    return weight * xf.to(input_dtype)


def _g8_sdpa(q, k, v):
    """默认透传原 auto；G8_SDPA_MATH=1 时 opt-in 固定 math 后端（数值更稳）。"""
    if (_G8_SDPA_MATH and _g8_sdpa_kernel is not None
            and _G8_SDPBackend is not None):
        with _g8_sdpa_kernel([_G8_SDPBackend.MATH]):
            return F.scaled_dot_product_attention(q, k, v)
    return F.scaled_dot_product_attention(q, k, v)


# ---------------------------------------------------------------------------
# 北大桥本体（与本地参考实现逐行同构）
# ---------------------------------------------------------------------------

class QwenRMSNorm(nn.Module):
    """等价于 Qwen3VLTextRMSNorm：fp32 算 rsqrt，乘 weight 后转回输入 dtype。"""
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.variance_epsilon = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # 归约统一走 G8 helper（逐运算等价，dtype 提升行为不变）。
        return _g8_qwen_rms_norm(x, self.weight, self.variance_epsilon)


class NorthBridge(nn.Module):
    """北大桥：VLM hidden (4096) -> 主干条件空间 (3072)。
    结构与权重键与 LoomVideo gen_model.pth `mllm_embedder.*` 对齐。
    """
    BRIDGE_PREFIX = "mllm_embedder."

    def __init__(self, in_features: int = 4096, hidden_size: int = 3072,
                 out_features: Optional[int] = None, act_fn: str = "gelu_tanh"):
        super().__init__()
        if out_features is None:
            out_features = hidden_size
        self.in_features = in_features
        self.hidden_size = hidden_size
        self.out_features = out_features
        self.norm = QwenRMSNorm(in_features)
        self.linear_1 = nn.Linear(in_features, 4 * hidden_size, bias=True)
        self.act_1 = nn.GELU(approximate="tanh") if act_fn == "gelu_tanh" else nn.SiLU()
        self.linear_2 = nn.Linear(4 * hidden_size, out_features, bias=True)

    def forward(self, vlm_hidden: torch.Tensor) -> torch.Tensor:
        """vlm_hidden: [B, L, 4096] -> [B, L, 3072]"""
        # 归约走 QwenRMSNorm 内的共享 helper；linear_1/act_1/linear_2 之间是非线性，
        # 不可合并投影，保持逐运算等价。
        h = self.norm(vlm_hidden)
        h = self.linear_1(h)
        h = self.act_1(h)
        return self.linear_2(h)

    def expected_shapes(self):
        mid = 4 * self.hidden_size
        return {
            "norm.weight": (self.in_features,),
            "linear_1.weight": (mid, self.in_features),
            "linear_1.bias": (mid,),
            "linear_2.weight": (self.out_features, mid),
            "linear_2.bias": (self.out_features,),
        }

    @torch.no_grad()
    def load_from_gen_model(self, ckpt_path: str, dtype=torch.bfloat16, verbose=True):
        """从 gen_model.pth 只取桥的 5 个张量（mmap，避免搬动 9.7GB）。
        Returns report；严格校验形状，不符即报错不静默改结构。
        """
        import os
        if not os.path.isfile(ckpt_path):
            raise FileNotFoundError(ckpt_path)
        want = self.expected_shapes()
        sd = torch.load(ckpt_path, map_location="cpu", mmap=True, weights_only=True)
        if isinstance(sd, dict) and "state_dict" in sd and isinstance(sd["state_dict"], dict):
            sd = sd["state_dict"]
        picked, missing = {}, []
        for k, shape in want.items():
            full = self.BRIDGE_PREFIX + k
            if full not in sd:
                missing.append(full)
                continue
            t = sd[full]
            if tuple(t.shape) != tuple(shape):
                raise ValueError(f"桥权重形状不符: {full} 实际 {tuple(t.shape)} 期望 {shape}")
            picked[k] = t
        if missing:
            raise KeyError(f"gen_model.pth 缺少桥权重: {missing}")
        self.load_state_dict({k: v.to(dtype).clone() for k, v in picked.items()}, strict=True)
        self.to(device="cpu", dtype=dtype).eval()
        for p in self.parameters():
            p.requires_grad_(False)
        report = {"keys": {k: tuple(v.shape) for k, v in picked.items()},
                  "n_params": sum(p.numel() for p in self.parameters()), "dtype": str(dtype),
                  "size_mb": sum(p.numel() for p in self.parameters()) * 2 / 1024 / 1024}
        if verbose:
            print(f"[NorthBridge] strict load OK: {report['n_params']:,} params "
                  f"({report['size_mb']:.1f} MB {dtype})")
        del sd
        return report


# ---------------------------------------------------------------------------
# 多尺度条件注入器（白皮书 §4.3：低分辨率全局 / 高分辨率 per-token）
# ---------------------------------------------------------------------------

class CrossAttnInjector(nn.Module):
    """高分辨率注入：U-ViT token 作 Q，VLM per-token 特征作 K/V。
    门控零初始化 -> 初始恒等（延续 v1.2 ref=0 逐 bit 恒等纪律）。

    low_rank>0 时 q/k/v/o 用瓶颈投影 dim->r->dim（参数 4*d*r），
    实测 r=512 每层 12.6M vs 全秩 37.75M；12 层 + 桥 ≈164M。
    """
    def __init__(self, dim: int, num_heads: int, eps: float = 1e-6,
                 low_rank: int = 0):
        super().__init__()
        assert dim % num_heads == 0
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.low_rank = int(low_rank)
        self.norm_q = QwenRMSNorm(dim, eps)
        self.norm_k = QwenRMSNorm(dim, eps)
        if self.low_rank > 0 and self.low_rank < dim:
            # 低秩：down->up 两段，等效秩 r；注意力内维仍用 dim/num_heads（保持 head 结构）
            r = self.low_rank
            self.q = nn.Sequential(nn.Linear(dim, r, bias=False), nn.Linear(r, dim, bias=False))
            self.k = nn.Sequential(nn.Linear(dim, r, bias=False), nn.Linear(r, dim, bias=False))
            self.v = nn.Sequential(nn.Linear(dim, r, bias=False), nn.Linear(r, dim, bias=False))
            self.o = nn.Sequential(nn.Linear(dim, r, bias=False), nn.Linear(r, dim, bias=False))
        else:
            self.q = nn.Linear(dim, dim, bias=False)
            self.k = nn.Linear(dim, dim, bias=False)
            self.v = nn.Linear(dim, dim, bias=False)
            self.o = nn.Linear(dim, dim, bias=False)
        self.out_gate = nn.Parameter(torch.zeros(1))  # 零初始化：初始不注入

    def forward(self, x: torch.Tensor, vlm_cond: torch.Tensor) -> torch.Tensor:
        """x: [B,N,dim] U-ViT token; vlm_cond: [B,L,dim] 桥输出 per-token。"""
        B, N, C = x.shape
        L = vlm_cond.shape[1]
        k_proj = self.k(vlm_cond)
        v_proj = self.v(vlm_cond)
        if (isinstance(self.k, nn.Linear) and _G8_KV_FUSE
                and _g8_can_fuse(vlm_cond, [self.k.weight, self.v.weight])):
            # opt-in：dense K/V 同 vlm_cond 投影合并为单次 GEMM（数学等价）。
            # low_rank 分支是两段 Sequential，保留原路径。
            key = _g8_wkey([self.k.weight, self.v.weight])
            kv = _g8_cat_linear(vlm_cond, [self.k.weight, self.v.weight],
                                None, key)
            k_proj, v_proj = kv.chunk(2, dim=-1)
            k_proj = k_proj.contiguous()
            v_proj = v_proj.contiguous()
        q = self.norm_q(self.q(x)).view(B, N, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.norm_k(k_proj).view(B, L, self.num_heads, self.head_dim).transpose(1, 2)
        v = v_proj.view(B, L, self.num_heads, self.head_dim).transpose(1, 2)
        y = _g8_sdpa(q, k, v)                                 # [B,nh,N,hd]
        y = y.transpose(1, 2).reshape(B, N, C)
        return x + torch.tanh(self.out_gate).to(x.dtype) * self.o(y)

    def disable(self):
        with torch.no_grad():
            self.out_gate.zero_()


class VLMInjector(nn.Module):
    """多尺度分层注入管理器。
    - bridge: 北大桥（4096->3072），产出 per-token 条件
    - global_proj: 桥输出池化后投影到 AdaLN cond（低分辨率用）
    - cross_injectors: 高分辨率各 Block 的 CrossAttn 注入器列表

    stage 划分由 stage_ratio 决定：前 ratio 的 block 用全局（低分辨率），
    其余用 per-token cross-attn（高分辨率）。画风专家只在最高分辨率（白皮书 §5.4）。
    """
    def __init__(self, dim: int, num_heads: int, n_blocks: int,
                 vlm_dim: int = 4096, stage_ratio: float = 0.5,
                 bridge: Optional[NorthBridge] = None, low_rank: int = 0,
                 bridge_rank: int = 0, legacy_dead_modules: bool = False):
        super().__init__()
        self.dim = dim
        self.n_blocks = n_blocks
        self.stage_ratio = stage_ratio
        self.low_rank = int(low_rank)
        self.split_idx = int(n_blocks * stage_ratio)   # 前 split_idx 个 block = 低分辨率
        if bridge is not None:
            self.bridge = bridge
        elif int(bridge_rank) > 0:
            # 低秩北大桥：4*rank 中间维，参数 ≈ 4*d_in*rank + 4*rank*d_out。
            # 默认 bridge_rank=0 保持原 NorthBridge（可严格 load gen_model.pth）。
            self.bridge = NorthBridge(vlm_dim, hidden_size=int(bridge_rank),
                                      out_features=dim)
        else:
            self.bridge = NorthBridge(vlm_dim, dim)
        # 全局路径：池化桥输出 -> AdaLN cond 维度（注入到现有 cond）
        self.global_proj = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, dim))
        nn.init.zeros_(self.global_proj[-1].weight)
        nn.init.zeros_(self.global_proj[-1].bias)
        # 2026-12-08：cross_injectors(6.3M) 已被层内 cross_kv 取代，
        # 训练/采样当前都走 cross_kv 路径，这组独立注入器恒不执行。
        # 默认不构造；legacy_dead_modules=True（--restore-dead-modules）恢复。
        # inject_high/disable_all 已有 len() 保护，空列表安全。
        self.cross_injectors = nn.ModuleList([
            CrossAttnInjector(dim, num_heads, low_rank=self.low_rank)
            for _ in range(n_blocks - self.split_idx)
        ] if bool(legacy_dead_modules) else [])

    def global_cond(self, vlm_cond: torch.Tensor) -> torch.Tensor:
        """低分辨率粗语义：per-token 池化 -> [B,dim]，用于加进 AdaLN cond。"""
        return self.global_proj(vlm_cond.mean(dim=1))

    def inject_high(self, idx: int, x: torch.Tensor, vlm_cond: torch.Tensor) -> torch.Tensor:
        """高分辨率 per-token 注入：idx 为全局 block 序号。"""
        j = idx - self.split_idx
        if 0 <= j < len(self.cross_injectors):
            return self.cross_injectors[j](x, vlm_cond)
        return x

    def is_low_stage(self, idx: int) -> bool:
        return idx < self.split_idx

    def disable_all(self):
        for inj in self.cross_injectors:
            inj.disable()


# ===========================================================================
# R2-G6 新增：J-25 opt-in（默认路径一行未改；本类不进主干）
# ===========================================================================
def _j25_scalar(s, ref: torch.Tensor) -> torch.Tensor:
    """把 σ/γ 归一化到 [B,1]，dtype/device 跟随 ref。"""
    B = int(ref.shape[0])
    if s is None:
        return torch.ones(B, 1, device=ref.device, dtype=ref.dtype)
    if not torch.is_tensor(s):
        s = torch.as_tensor(float(s), device=ref.device, dtype=ref.dtype)
    else:
        s = s.to(device=ref.device, dtype=ref.dtype)
    if s.ndim == 0:
        s = s.reshape(1, 1)
    elif s.ndim != 2:
        s = s.reshape(-1, 1)
    if s.shape[0] == 1 and B != 1:
        s = s.expand(B, 1)
    if s.shape[0] != B:
        raise ValueError(f"scalar batch {s.shape[0]} != ref batch {B}")
    return s


class UnifiedMultiscaleSemanticBridge(nn.Module):
    """J-25 opt-in：统一接口，但三职责分离。

    ``self.bridge``  —— 北大桥投影（Global / Local 唯一共享投影，带版本缓存）；
    ``self.global_pool`` —— 低分辨率粗语义：池化 -> AdaLN cond（低成本）；
    ``self.local_read`` —— 高分辨率检索：per-token cross-attn 细粒度读取；
    ``self.gate`` —— σ/γ 可信度门控（零初始化 -> 起步恒等）。

    刻意**不**把 Bridge / Global / Local 合成一个大模块：三者是独立子模块，
    只共享 bridge 输出与其缓存。mode=global/local/both 可单独走某一职责。

    回滚：不实例化本类即可；或 inject=False（严格恒等、不建图）。
    """

    def __init__(self, dim: int = 3072, num_heads: int = 24, vlm_dim: int = 4096,
                 low_rank: int = 0, bridge: Optional[NorthBridge] = None,
                 gate_hidden: int = 64, inject: bool = True):
        super().__init__()
        self.dim = int(dim)
        self.inject = bool(inject)
        self.bridge = bridge if bridge is not None else NorthBridge(vlm_dim, dim)
        self.global_pool = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, dim))
        nn.init.zeros_(self.global_pool[-1].weight)
        nn.init.zeros_(self.global_pool[-1].bias)
        self.local_read = CrossAttnInjector(dim, num_heads, low_rank=low_rank)
        self.gate = nn.Sequential(
            nn.Linear(2, gate_hidden), nn.SiLU(), nn.Linear(gate_hidden, 2))
        nn.init.zeros_(self.gate[-1].weight)
        nn.init.zeros_(self.gate[-1].bias)
        self.gate_scale = nn.Parameter(torch.zeros(()))
        self._bridge_cache: dict = {}
        self.bridge_calls = 0
        self.global_calls = 0
        self.local_calls = 0

    @staticmethod
    def _sig(t):
        return (t.data_ptr(), int(t._version), tuple(t.shape),
                str(t.dtype), str(t.device))

    def _bridged(self, vlm_hidden: torch.Tensor) -> torch.Tensor:
        key = (self._sig(vlm_hidden),
               self._sig(self.bridge.norm.weight),
               self._sig(self.bridge.linear_1.weight),
               self._sig(self.bridge.linear_1.bias),
               self._sig(self.bridge.linear_2.weight),
               self._sig(self.bridge.linear_2.bias))
        out = self._bridge_cache.get(key)
        if out is None:
            self.bridge_calls += 1
            out = self.bridge(vlm_hidden)
            if len(self._bridge_cache) >= 4:
                self._bridge_cache.clear()
            self._bridge_cache[key] = out.detach()
            return out
        # 训练态直通重算：前向取缓存值，反向梯度走本次 bridge；
        # 推理态（无 grad）直接复用 detach 缓存，省去一次桥投影。
        if torch.is_grad_enabled() and (
                vlm_hidden.requires_grad
                or any(p.requires_grad for p in self.bridge.parameters())):
            fresh = self.bridge(vlm_hidden)
            return out + (fresh - fresh.detach())
        return out

    def forward(self, vlm_hidden: torch.Tensor, x: Optional[torch.Tensor] = None,
                sigma=None, gamma=None, mode: str = "both",
                inject: Optional[bool] = None) -> dict:
        if mode not in ("both", "global", "local"):
            raise ValueError(f"mode must be both/global/local, got {mode!r}")
        if inject is None:
            inject = self.inject
        if not inject:
            cond = (x.new_zeros(x.shape[0], self.dim) if x is not None else None)
            return {"x": x, "cond": cond, "global": None, "local": None,
                    "vlm_cond": None, "bridge_calls": 0}
        if mode == "local" and x is None:
            raise ValueError("mode=local 需要 x [B,N,dim] 作为 cross-attn query")
        vlm_cond = self._bridged(vlm_hidden)
        ref = vlm_cond
        g_feat = torch.cat([_j25_scalar(sigma, ref), _j25_scalar(gamma, ref)], dim=-1)
        gate = torch.tanh(self.gate(g_feat.to(dtype=self.gate[0].weight.dtype))
                          .to(dtype=ref.dtype)) * self.gate_scale.to(ref.dtype)
        gg, gl = gate[:, 0:1], gate[:, 1:2]
        out = {"vlm_cond": vlm_cond, "global": None, "local": None, "x": x}
        if mode in ("both", "global"):
            self.global_calls += 1
            out["global"] = self.global_pool(vlm_cond.mean(dim=1))  # [B,dim]
        if mode in ("both", "local"):
            self.local_calls += 1
            full = self.local_read(x, vlm_cond)                    # x + delta
            out["local"] = full - x
        out["cond"] = (gg * out["global"] if out["global"] is not None
                       else torch.zeros(x.shape[0], self.dim, device=x.device, dtype=x.dtype)
                       if x is not None else None)
        out["x"] = (x if out["local"] is None else
                    x + gl.unsqueeze(1).to(x.dtype) * out["local"].to(x.dtype))
        out["bridge_calls"] = self.bridge_calls
        return out
