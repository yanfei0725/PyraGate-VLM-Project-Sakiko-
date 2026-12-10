"""DPL Shadow 旁挂学习器（跟随主线同步更新，但不进正式输出、不污染主干梯度）。

设计红线（对齐 DPL P0 规范 + SDS/4b5sds 口径）：
  * DPL 不进入正式输出：pred 与主干 loss 完全不含 DPL。
  * 主干梯度不反传：DPL 输入来自 enc hidden 的 detach 快照，DPL backward 只更新
    DPL 自己的参数，绝不触及主干计算图。
  * 独立参数组 / 独立优化器 / 独立 lr / warmup / 独立梯度裁剪。
  * Loss = Huber(残差) + L1(时间差分) + MSE(采样关系)，关系目标只采样不稠密。
  * 梯度夹角审计 + 有效秩 / rho 监控，防学噪声与耦合放大失控。
  * 默认开启；PYRAGATE_DPL_SHADOW=0 / --no-dpl-shadow 回滚（此时零开销 no-op）。

输入：enc 末端 hidden [B,N,D] + grid=(F,H,W)（来自 4b5sds patchify）。
残差教师 R_struct：对 detach 的 hidden 取局部时空结构（时间差分 + 空间局部均值差）。
"""

from __future__ import annotations

import math
import os
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    from .dpl import DPLConfig, DPLCore
except ImportError:  # 直接 import 场景
    from dpl import DPLConfig, DPLCore

try:
    from .dpl_act import ACTConfig, DPLACT, act_enabled
except ImportError:  # 直接 import 场景
    from dpl_act import ACTConfig, DPLACT, act_enabled

__all__ = ["DPLShadowConfig", "DPLShadow"]


def _env_on(name: str, default: bool = True) -> bool:
    raw = str(os.environ.get(name, "1" if default else "0")).lower()
    return raw not in ("0", "false", "no", "off")


class DPLShadowConfig:
    def __init__(self, dim: int, grid: Tuple[int, int, int],
                 groups: int = 8, lr: float = 3e-4, warmup: int = 20,
                 clip: float = 1.0, lam_r: float = 1.0, lam_t: float = 0.5,
                 lam_q: float = 0.25, n_rel: int = 16,
                 log_every: int = 10, enabled: bool = True,
                 act: bool = True, act_proj: int = 256,
                 act_lam_var: float = 0.05, act_lam_cov: float = 0.05,
                 act_lam_orth: float = 0.01, act_lam_sigreg: float = 0.0,
                 act_rho_max: float = 0.9):
        a = max(1, int(DPLConfig.align))
        self.dim = ((int(dim) + a - 1) // a) * a
        self.grid = tuple(int(x) for x in grid)
        # G*group_dim <= dim，否则 DPLConfig 会拒绝（防御：任意 dim 下不报错）
        _gd = int(DPLConfig.group_dim)
        self.groups = max(1, min(int(groups), self.dim // _gd))
        self.lr = float(lr)
        self.warmup = max(0, int(warmup))
        self.clip = float(clip)
        self.lam_r, self.lam_t, self.lam_q = float(lam_r), float(lam_t), float(lam_q)
        self.n_rel = max(1, int(n_rel))
        self.log_every = max(1, int(log_every))
        self.enabled = bool(enabled) and _env_on("PYRAGATE_DPL_SHADOW", True)
        # 2026-12-08 ACT 抗塌缩：默认接进主线旁挂（此前只在独立脚本里，
        # 主线 eff_rank 3072→64 的塌缩没被约束）。回滚：--no-dpl-act /
        # PYRAGATE_DPL_ACT=0（此时 ACT loss 全 0，coupling gamma 回到 0.999）。
        self.act = bool(act) and act_enabled()
        self.act_proj = max(1, min(int(act_proj), self.dim))
        self.act_lam_var = float(act_lam_var)
        self.act_lam_cov = float(act_lam_cov)
        self.act_lam_orth = float(act_lam_orth)
        self.act_lam_sigreg = float(act_lam_sigreg)
        self.act_rho_max = float(act_rho_max)

    def summary(self) -> dict:
        return {"dim": self.dim, "grid": list(self.grid), "groups": self.groups,
                "lr": self.lr, "warmup": self.warmup, "clip": self.clip,
                "lam": [self.lam_r, self.lam_t, self.lam_q],
                "n_rel": self.n_rel, "enabled": self.enabled,
                "act": self.act, "act_proj": self.act_proj,
                "act_lam": [self.act_lam_var, self.act_lam_cov,
                            self.act_lam_orth, self.act_lam_sigreg],
                "act_rho_max": self.act_rho_max,
                "output_connected": False, "backbone_grad": False}


class DPLShadow:
    """独立的 DPL shadow 学习器；由主训练循环在每步末尾调用 self.step()。"""

    def __init__(self, cfg: DPLShadowConfig, device=None, dtype=None):
        self.cfg = cfg
        dcfg = DPLConfig(dim=cfg.dim, groups=cfg.groups,
                         act=cfg.act,          # 同源：loss 与 coupling gamma 同开同关
                         enabled=True)  # 内部恒开；总开关在 self.cfg.enabled
        self.core = DPLCore(dcfg)
        if device is not None:
            self.core = self.core.to(device)
        if dtype is not None:
            self.core = self.core.to(dtype)
        self.params = [p for p in self.core.parameters() if p.requires_grad]
        # 方案：输出投影小幅度非零初始化 + 状态门控"开门"，避免全零 + 门控互锁
        # 导致梯度死锁（与语义注入器死锁同源）。shadow 阶段不接正式前向，
        # 因此不需要 Step-0 恒等；alpha 必须有足够幅度才能拟合结构残差 r。
        with torch.no_grad():
            for m in self.core.modules():
                if hasattr(m, "out") and hasattr(m.out, "weight"):
                    w = m.out.weight
                    if float(w.abs().max()) == 0.0:
                        nn_init_uniform(w, 1e-3)
                if hasattr(m, "out") and hasattr(m.out, "bias") and m.out.bias is not None:
                    if float(m.out.bias.abs().max()) == 0.0:
                        m.out.bias.uniform_(-1e-4, 1e-4)
            # log_alpha: -6 -> 0（softplus(0)=0.693），输出增量幅度脱离死锁区
            if hasattr(self.core.update, "log_alpha"):
                self.core.update.log_alpha.fill_(0.0)
        # ACT 总装：与 DPLCore 同一 optimizer，独立参数组，不进主干 loss。
        # 保持 fp32（SIGReg 的复数投影 / LayerNorm 在 bf16 下口径不稳），
        # 体量约 22M 参数，远小于主干；仅投影头真正吃到梯度。
        self.act_mod = DPLACT(ACTConfig(
            dim=cfg.dim, proj_dim=cfg.act_proj,
            lam_var=cfg.act_lam_var, lam_cov=cfg.act_lam_cov,
            lam_orth=cfg.act_lam_orth, lam_sigreg=cfg.act_lam_sigreg,
            rho_max=cfg.act_rho_max, enabled=cfg.act),
            groups=cfg.groups, group_dim=int(DPLConfig.group_dim))
        if device is not None:
            self.act_mod = self.act_mod.to(device)
        self.params = self.params + [p for p in self.act_mod.parameters()
                                     if p.requires_grad]
        # 2026-12-09 语义条件通路（默认开、可回滚）：
        # 此前 shadow 只调 core(xg) 不传 cond → FunctionalRipple 的 cond_up 分支
        # 永远走 a = a_base（且 cond_up 是 zero-init，实测 50 步后仍 3072/3072 全零）。
        # 这里加一条外部条件投影：任意维条件（如 semantic_tokens 池化）
        # → cfg.dim，再交给 DPLCore.functional 的低秩 A_f(C) 调制。
        # 惰性建层：首次见到 cond 时按实际输入维建 Linear，非零初始化。
        # 回滚：PYRAGATE_DPL_COND=0（step 忽略 cond，行为与旧实现一致）。
        self.cond_on = _env_on("PYRAGATE_DPL_COND", True)
        self.cond_proj = None
        self._cond_in_dim = 0
        self.opt = torch.optim.AdamW(self.params, lr=cfg.lr, weight_decay=0.0)
        self.n_updates = 0
        self.last = {}

    def state_dict(self) -> dict:
        return {"core": self.core.state_dict(), "act": self.act_mod.state_dict(),
                "opt": self.opt.state_dict(),
                "n_updates": self.n_updates, "cfg": self.cfg.summary()}

    def load_state_dict(self, sd: dict):
        self.core.load_state_dict(sd["core"])
        # 老 sidecar 没有 act 分支：跳过，保持旧 ckpt 可加载（零行为变化）
        if "act" in sd:
            # 2026-12-10: dpl_act.py 已删除 Legacy 三件套
            # (spatial/mixer/coupling, 共 22.1M 参数)。老 ckpt 的 act 分支
            # 仍含这些前缀的键，strict=True 会 unexpected-key 报错；
            # 用 strict=False 加载并打印被忽略的键，保持历史 ckpt 兼容。
            _act_inc = self.act_mod.load_state_dict(sd["act"], strict=False)
            _unexpected = [k for k in _act_inc.unexpected_keys
                           if k.startswith(("spatial.", "mixer.", "coupling."))]
            if _unexpected:
                print(f"[dpl-shadow][act-compat] 忽略已删除的 Legacy 参数 "
                      f"{len(_unexpected)} 项（spatial/mixer/coupling）："
                      f"{_unexpected[:3]} …", flush=True)
        if "opt" in sd:
            try:
                self.opt.load_state_dict(sd["opt"])
            except (ValueError, RuntimeError):
                # 老 sidecar optimizer 参数组数量不同（无 ACT）：跳过，
                # 不误把主干动量带进来。
                pass
        self.n_updates = int(sd.get("n_updates", 0))

    def _lr_scale(self) -> float:
        if self.cfg.warmup <= 0:
            return 1.0
        return min(1.0, (self.n_updates + 1) / float(self.cfg.warmup))

    @staticmethod
    def _struct_residual(h: torch.Tensor) -> torch.Tensor:
        """h: [B,N,D] -> [B,F,H,W,D] 的局部时空结构残差，detach 教师。"""
        return h.detach()

    def _to_grid(self, x: torch.Tensor) -> torch.Tensor:
        b, n, d = x.shape
        f, hh, ww = self.cfg.grid
        if f * hh * ww != n:
            raise ValueError(f"DPLShadow grid={self.cfg.grid} 的 F*H*W={f*hh*ww} "
                             f"与 enc hidden N={n} 不符")
        return x.reshape(b, f, hh, ww, d)

    @staticmethod
    def _residual_target(xg: torch.Tensor) -> torch.Tensor:
        """局部时空结构残差：时间一阶差分 + 空间 3x3 局部均值差（detach）。"""
        x = xg.float()                              # [B,F,H,W,D]
        dt = x[:, 1:] - x[:, :-1]
        # 5D [B,F,H,W,D]：F.pad 从末维往前，补 F 维(dim1)需 8 元组 (D,D,W,W,H,H,F,F)
        dt = F.pad(dt, (0, 0, 0, 0, 0, 0, 0, 1))    # 补回 F
        blur = F.avg_pool3d(x, kernel_size=(1, 3, 3), stride=1,
                            padding=(0, 1, 1))
        ds = x - blur
        return (0.5 * dt + 0.5 * ds).detach()

    @staticmethod
    def _rel_pair(r: torch.Tensor, n: int):
        b, f, hh, ww, d = r.shape
        rv = r.reshape(b, f * hh * ww, d)
        nloc = rv.shape[1]
        idx = torch.randint(0, nloc, (b, n, 2), device=r.device)
        a = rv.gather(1, idx[:, :, 0].unsqueeze(-1).expand(-1, -1, d))
        c = rv.gather(1, idx[:, :, 1].unsqueeze(-1).expand(-1, -1, d))
        return idx, F.cosine_similarity(a, c, dim=-1).detach()

    @staticmethod
    def _rel_pred(p: torch.Tensor, idx: torch.Tensor) -> torch.Tensor:
        b, f, hh, ww, d = p.shape
        pv = p.reshape(b, f * hh * ww, d)
        a = pv.gather(1, idx[:, :, 0].unsqueeze(-1).expand(-1, -1, d))
        c = pv.gather(1, idx[:, :, 1].unsqueeze(-1).expand(-1, -1, d))
        return F.cosine_similarity(a, c, dim=-1)

    def _prep_cond(self, cond, ref: torch.Tensor):
        """把任意维的外部条件投影到 cfg.dim，返回 [B, D] 或 None。

        惰性建层：首次见到 cond 时按实际输入维建立 Linear 并做非零初始化，
        这样既支持 512 维 semantic_tokens 池化，也不写死上游维度。
        """
        if not self.cond_on or cond is None:
            return None
        c = cond.detach().to(ref.dtype)
        if c.ndim == 3:
            c = c.mean(dim=1)                      # [B,L,Dc] -> [B,Dc]
        if c.ndim != 2:
            return None
        d_in = int(c.shape[-1])
        if self.cond_proj is None or self._cond_in_dim != d_in:
            proj = nn.Linear(d_in, self.cfg.dim, bias=False).to(
                device=ref.device, dtype=ref.dtype)
            # 非零初始化：避免与 cond_up 的 zero-init 形成双重死锁
            with torch.no_grad():
                nn.init.normal_(proj.weight, std=1.0 / max(1.0, d_in ** 0.5))
            self.cond_proj = proj
            self._cond_in_dim = d_in
            self.params = self.params + [proj.weight]
            # 同步进优化器（新参数组，独立 lr 语义不变）
            self.opt = torch.optim.AdamW(self.params, lr=self.cfg.lr, weight_decay=0.0)
            print(f"[dpl-shadow] cond 通路建立: {d_in} -> {self.cfg.dim} "
                  f"(回滚 PYRAGATE_DPL_COND=0)", flush=True)
        return self.cond_proj(c)

    def step(self, enc_hidden: torch.Tensor, step: int = 0,
             cond=None) -> Optional[dict]:
        """跟随主线一步 shadow 更新。enc_hidden 必须已在调用处 detach。"""
        if not self.cfg.enabled:
            return None
        # 输入转成 DPL 参数 dtype（默认 fp32；可传 dtype=bf16 省显存）。
        # enc_hidden 已在主线 detach，与主干计算图彻底分离。
        _dt = self.params[0].dtype
        x = enc_hidden.detach().to(_dt)
        xg = self._to_grid(x)
        r = self._residual_target(xg)               # detach 教师
        idx, star = self._rel_pair(r, self.cfg.n_rel)

        self.opt.zero_grad(set_to_none=True)
        # 2026-12-09: 语义条件交给 FunctionalRipple 的 A_f(C) 低秩调制。
        # cond=None（或 PYRAGATE_DPL_COND=0）时行为与旧实现逐位一致。
        _cond = self._prep_cond(cond, xg)
        y = self.core(xg, cond=_cond, grid=self.cfg.grid, step=step)   # [B,F,H,W,D]
        delta = y - xg.detach()
        l_res = F.huber_loss(delta.float(), r, delta=1.0)
        l_tmp = F.l1_loss(delta.float()[:, 1:] - delta.float()[:, :-1],
                          r[:, 1:] - r[:, :-1])
        l_rel = F.mse_loss(self._rel_pred(delta.float(), idx), star)
        total = self.cfg.lam_r * l_res + self.cfg.lam_t * l_tmp + self.cfg.lam_q * l_rel
        # ACT 第二刀：VICReg 方差/协方差 + 群体正交 + SIGReg，直接约束双域传播，
        # 不再只记录 eff_rank 看着它塌。disabled 时 losses() 全 0（严格旧目标）。
        act_l = {"var": delta.sum() * 0.0, "cov": delta.sum() * 0.0,
                 "orth": delta.sum() * 0.0, "sigreg": delta.sum() * 0.0,
                 "inv": delta.sum() * 0.0}
        if self.cfg.act and self.act_mod.enabled:
            ps = getattr(self.core, "last_p_s", None)
            pf = getattr(self.core, "last_p_f", None)
            if ps is not None and pf is not None:
                act_l = self.act_mod.losses(ps, pf)
                total = (total
                         + self.cfg.act_lam_var * act_l["var"]
                         + self.cfg.act_lam_cov * act_l["cov"]
                         + self.cfg.act_lam_orth * act_l["orth"]
                         + self.cfg.act_lam_sigreg * act_l["sigreg"])
        total.backward()

        # 独立梯度裁剪（不与主干共享）
        gn = torch.nn.utils.clip_grad_norm_(self.params, self.cfg.clip)

        # warmup：缩放在 step 前对梯度做（等价缩 lr，但不动 opt 状态语义）
        if self._lr_scale() < 1.0:
            for p in self.params:
                if p.grad is not None:
                    p.grad.mul_(self._lr_scale())
        self.opt.step()
        self.n_updates += 1

        # 监控（每 log_every 步做一次，尽量轻量）
        out = {"step": int(step), "loss": float(total.detach()),
               "l_res": float(l_res.detach()), "l_tmp": float(l_tmp.detach()),
               "l_rel": float(l_rel.detach()), "gnorm": float(gn),
               "l_var": float(act_l["var"].detach()),
               "l_cov": float(act_l["cov"].detach()),
               "l_orth": float(act_l["orth"].detach()),
               "act": bool(self.cfg.act and self.act_mod.enabled),
               "updates": self.n_updates}
        if step % self.cfg.log_every == 0:
            with torch.no_grad():
                dv = float(delta.float().var())
                tel = getattr(self.core, "telemetry", {}) or {}
                out["out_var"] = dv
                out["rho_s"] = float(tel.get("rho_s", 0.0))
                out["rho_f"] = float(tel.get("rho_f", 0.0))
                out["act_rho"] = float(self.act_mod.rho().detach())
                out["coupling_warmup"] = float(tel.get("coupling_warmup", 1.0))
                # 有效秩。
                # 2026-12-09 口径修复（默认开、可回滚）：
                # 旧口径是「通道能量 > max*1e-3 的对角近似」，完全不看通道间
                # 相关性，严重高估多样性。实测 step2720：对角秩 1838/3072 看着
                # 健康，真实协方差谱有效秩只有 2.28/3072 —— 增量实际只活在
                # 二维子空间，日志长期误判为「未塌缩」。
                # 现在同时打两个：eff_rank（新口径，谱有效秩，四舍五入取整）
                # 与 eff_rank_diag（旧口径，保留供历史曲线对照）。
                # 谱有效秩 = (Σλ)² / Σλ²，对协方差特征值分布做有效维数估计。
                # 回滚：PYRAGATE_DPL_RANK_DIAG=1（eff_rank 回到旧对角口径）。
                v = delta.float().reshape(-1, delta.shape[-1])
                if v.shape[0] > 1:
                    energy = (v ** 2).mean(0)
                    out["eff_rank_diag"] = int((energy > energy.max() * 1e-3).sum())
                    if _env_on("PYRAGATE_DPL_RANK_DIAG", False):
                        out["eff_rank"] = out["eff_rank_diag"]
                    elif v.shape[1] <= 8192:
                        zc = v - v.mean(0, keepdim=True)
                        # 只在样本数足够时算谱（避免小 batch 谱估计失真）
                        cov = (zc.T @ zc) / max(1, zc.shape[0])
                        # 协方差对称：eigvalsh 走更快且数值更稳的路径
                        ev = torch.linalg.eigvalsh(cov).clamp_min(0)
                        tot = ev.sum()
                        sq = (ev ** 2).sum()
                        er = (tot ** 2) / sq.clamp_min(1e-30)
                        out["eff_rank"] = int(round(float(er)))
                        out["eff_rank_float"] = float(er)
                    else:
                        # 维度极大时退回对角口径（避免 8k×8k 谱分解拖慢训练）
                        out["eff_rank"] = out["eff_rank_diag"]
                        out["eff_rank_float"] = float(out["eff_rank_diag"])
        self.last = out
        return out


def nn_init_uniform(w: torch.Tensor, bound: float):
    with torch.no_grad():
        w.uniform_(-bound, bound)
