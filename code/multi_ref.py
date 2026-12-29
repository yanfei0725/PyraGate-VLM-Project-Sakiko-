# -*- coding: utf-8 -*-
"""NURA-SDS V1.1 P1 — 多参考输入数据结构与编码入口（零新增可训练参数）。

设计约束（v1.0.4 冻结基线）：
  - 不改 30 层主干、不加独立参考编码器，复用现有 VAE encode 与 WanModel.patch_embedding；
  - 默认（未提供多参考）时所有路径逐位等价 v1.0.4；
  - 每张参考只编码一次，缓存特征；按 role / identity_id / region 分流，不做平均池化（防身份串扰）。

供 unified_sample.py / unified_engine.py 及 P2(PoCo) / P3(Vera) 侧信息读取。
"""
from __future__ import annotations
from dataclasses import dataclass, field
from typing import List, Optional
import torch

VALID_ROLES = ("person", "scene", "object", "style", "video")


@dataclass
class BoundRef:
    """单张参考图 + 绑定元数据。region=[y0,x0,y1,x1] 归一化到 [0,1]，None=全图。"""
    path: Optional[str] = None                 # 图像路径（.npy[33,H,W,3] / .png/.jpg）
    role: str = "person"                       # person / scene / object / style / video
    identity_id: str = ""                      # 身份标签（同 id = 同一实体）
    region: Optional[tuple] = None             # (y0,x0,y1,x1) in [0,1]
    latent: Optional[torch.Tensor] = None      # 已编码 [1,48,1,30,44]，可预置
    tokens: Optional[torch.Tensor] = None      # patch_embedding 编码缓存 [330,3072]
    label: str = ""

    def __post_init__(self):
        if self.role not in VALID_ROLES:
            raise ValueError(f"[P1] unknown role {self.role!r}, expected one of {VALID_ROLES}")


@dataclass
class MultiRefPack:
    refs: List[BoundRef] = field(default_factory=list)

    def by_role(self, role: str) -> List[BoundRef]:
        return [r for r in self.refs if r.role == role]

    @property
    def identity_ids(self) -> List[str]:
        seen = []
        for r in self.refs:
            key = r.identity_id or r.label
            if key and key not in seen:
                seen.append(key)
        return seen

    @classmethod
    def from_json(cls, spec) -> "MultiRefPack":
        """spec: list[dict] 或 {'refs': [...]}，每项含 path/role/identity_id/region。"""
        if isinstance(spec, dict):
            spec = spec.get("refs", [])
        return cls(refs=[BoundRef(
            path=item.get("path"),
            role=item.get("role", "person"),
            identity_id=item.get("identity_id", ""),
            region=tuple(item["region"]) if item.get("region") else None,
            label=item.get("label", ""),
        ) for item in spec])


def encode_multi_ref(E, pack: MultiRefPack, ref_frame: int = 16):
    """把 pack 中每张参考图 VAE 编码一次 -> ref.latent [1,48,1,30,44]。
    复用 unified_engine.encode_ref_image；已预置 latent 的项跳过编码。
    """
    import numpy as np
    from PIL import Image
    from pathlib import Path
    import unified_engine as UE
    for r in pack.refs:
        if r.latent is not None or r.path is None:
            continue
        p = Path(r.path)
        if p.suffix == ".npy":
            img = np.load(p).astype(np.float32)[ref_frame]
        else:
            img = np.asarray(Image.open(p).convert("RGB"), dtype=np.float32) / 255.0
        r.latent = UE.encode_ref_image(E, img)
    return pack


def encode_ref_tokens(E, pack: MultiRefPack) -> MultiRefPack:
    """复用 WanModel.patch_embedding 把每张参考 latent 编码成 [330,3072] 并缓存（只编码一次）。
    不新增任何参数；供 P2/P3 侧信息消费。
    """
    dm = E["mp"].model.diffusion_model
    pe = dm.patch_embedding
    if hasattr(pe, "to"):
        pe = pe.to(next(dm.parameters()).device)
    for r in pack.refs:
        if r.tokens is not None or r.latent is None:
            continue
        x = r.latent.float().to(pe.weight.device, pe.weight.dtype)
        tok = pe(x)                                   # [1,3072,1,15,22]
        r.tokens = tok.squeeze(0).squeeze(1).permute(1, 2, 0).reshape(-1, tok.shape[1]).detach()
    return pack


# ---------- 全局侧信息（默认空 -> 所有 P2/P3 路径逐位等价 v1.0.4） ----------
class _SideInfo:
    def __init__(self):
        self.identity_phase = {}     # identity_id -> float phase (PoCo R_id)
        self.id_phase_tensor = None  # [B,S] 逐 token 身份相位张量 (PoCo R_id 生效载荷)
        self.layer_coeff = [0.0] * 30  # 30 层 Vera 分层系数，初值 0 = 逐位等价
        self.enabled = False

    def reset(self):
        self.identity_phase.clear()
        self.id_phase_tensor = None
        self.layer_coeff = [0.0] * 30
        self.enabled = False


SIDE = _SideInfo()


def set_identity_phase(mapping: dict):
    """PoCo 身份侧信息：{identity_id: phase}；空字典 -> 关闭 R_id（逐位等价）。"""
    SIDE.identity_phase = {str(k): float(v) for k, v in mapping.items()}
    SIDE.enabled = bool(SIDE.identity_phase) or any(c != 0.0 for c in SIDE.layer_coeff)


def set_layer_coeff(coeff):
    """Vera 分层系数：长度 30，初值 0 -> 逐位等价。"""
    if len(coeff) != 30:
        raise ValueError(f"[P1] layer_coeff 长度须为 30，实测 {len(coeff)}")
    SIDE.layer_coeff = [float(x) for x in coeff]
    SIDE.enabled = bool(SIDE.identity_phase) or any(c != 0.0 for c in SIDE.layer_coeff)
