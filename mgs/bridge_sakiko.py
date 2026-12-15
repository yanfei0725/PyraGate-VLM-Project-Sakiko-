"""MGS → Sakiko 条件桥（2026-12-16）。

背景（接入审计 docs/MGS_INTEGRATION_AUDIT_20261216.md）：
  MGS-G4 之前完全没接进 Sakiko 主路径——纯 numpy、零参数、编译期几何约束沙盒，
  输出 WorldIR + 草稿渲染帧，不产 VAE latent；训练数据也没有场景几何标注。
  本模块补上 world→latent 桥：MGS 结构输出第一次进入 Sakiko 生成流程。

诚实边界（必须读）
------------------
1. 这是 **training-free 推理侧结构先验**，走 sample_video.py 已有的
   --start-latent 入口。不改主干、不改 ckpt、不新增可训练参数。
2. **不是**把 MGS 变成生成主干，也不是"结构从此进入训练"。训练侧仍无场景
   标注，能接的只有推理初始条件。
3. MGS 渲染是 128×128 草稿级 ID/coverage 图，不是自然图像。重跑 VAE encode
   在本机 VAE2.2 上因输入通道约定失败（patchify 要求通道被 4 整除，RGB=3），
   因此本桥**不做重新编码**，而是把结构图 resize 到 latent 网格后作为
   **结构调制**叠加到起点 latent。这是结构先验，不是重建的真实物体外观。
4. 是否改善 rollout 未经多样本题看图验证，不得宣称。默认不启用。

用法
----
  python -m mgs.bridge_sakiko --scene apple_roll --out outputs/mgs_struct.pt
  python tools/sample_video.py ... --start-latent outputs/mgs_struct.pt
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]

# 训练 latent 实际尺寸（实测 model/latents_pool_b2_20261203）
C_LAT, T_LAT, H_LAT, W_LAT = 48, 4, 28, 48


def _render_scene(scene_name: str, frames: int = 32, H: int = 128, W: int = 128):
    """MGS 编译场景并渲染草稿帧，返回 list[RasterResult]。"""
    from .core.world_compiler import (CompileConfig, compile_world, render_frames,
                                      validate_world_contracts)
    from .verification import scenes as S
    fn = getattr(S, f"scene_{scene_name}", None)
    if fn is None:
        raise ValueError(f"unknown scene {scene_name}; available: "
                         + ", ".join(n[6:] for n in dir(S) if n.startswith("scene_")))
    world = compile_world(fn())
    errs = validate_world_contracts(world)
    if errs:
        raise RuntimeError(f"[mgs-bridge] scene contract failed: {errs}")
    return render_frames(world, CompileConfig(frames=frames, H=H, W=W))


def raster_to_structure(rframes, mode: str = "id") -> np.ndarray:
    """草稿帧 → [T,H,W] float32 in [0,1] 结构强度图。

    mode=id    : 实体 ID 映射到 [0,1]（结构分区）
    mode=cover : 主体空间覆盖图 = (ids>=0) 的空间掩码。
                 注意 f.coverage 是**全局标量**（整帧覆盖率，无空间维），
                 不能当空间掩码用；旧实现 broadcasting 成 [F] 一维导致
                 structure_latent 里 st.shape[-2/-1] 越界。改用 ids 掩码得到
                 真正的 [F,H,W] 空间结构。
    """
    out = []
    for f in rframes:
        ids = np.asarray(f.ids, dtype=np.float32)
        if mode == "id":
            m = float(ids.max()) if ids.size else 0.0
            s = np.clip(ids / max(1.0, m), 0, 1)
        else:
            # ids==-1 为背景；>=0 为实体占用。空间形状随 ids。
            s = (ids >= 0).astype(np.float32)
        out.append(s)
    return np.stack(out, axis=0)


def structure_latent(scene_name: str, out_path: str, frames: int = 32,
                     mode: str = "id", alpha: float = 0.3, seed: int = 11,
                     struct_H: int = H_LAT, struct_W: int = W_LAT):
    """MGS 场景 → 结构调制 latent → 落盘 dict（含 latent [1,48,4,28,48]）。

    latent = base_noise + alpha * (structure - mean)/std，其中 structure 是
    MGS 渲染结构图 resize 到 latent 网格并广播到 48 通道。std 归一到 ~1，
    与 sample_video 起点口径一致。alpha=0 退化为纯高斯（基线对照）。
    """
    import torch
    import torch.nn.functional as F

    rframes = _render_scene(scene_name, frames=frames)
    st = raster_to_structure(rframes, mode=mode)             # [F,H,W]
    # 时间锚点到 T_LAT，空间 resize 到 latent 网格
    idx = np.linspace(0, len(st) - 1, T_LAT).round().astype(int)
    st = st[idx]
    st_t = torch.from_numpy(st).float().view(1, 1, T_LAT, st.shape[-2], st.shape[-1])
    st_t = F.interpolate(st_t.reshape(1, T_LAT, st.shape[-2], st.shape[-1]),
                         size=(struct_H, struct_W), mode="bilinear",
                         align_corners=False).reshape(1, 1, T_LAT, struct_H, struct_W)
    st_t = (st_t - st_t.mean()) / st_t.std().clamp_min(1e-6)

    g = torch.Generator(device="cpu").manual_seed(seed)
    base = torch.randn(1, C_LAT, T_LAT, struct_H, struct_W, generator=g)
    lat = base + alpha * st_t.expand(1, C_LAT, T_LAT, struct_H, struct_W)
    lat = (lat - lat.mean()) / lat.std().clamp_min(1e-6)

    meta = dict(scene=scene_name, mode=mode, alpha=alpha, seed=seed,
                frames=frames, shape=list(lat.shape),
                note="MGS structural prior modulation on start-latent; "
                     "training-free; NOT VAE-reencoded appearance; unverified quality")
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"latent": lat, "meta": meta}, out)
    ids = np.asarray(rframes[0].ids)
    cov = float(np.asarray(rframes[0].coverage))
    print(f"[mgs-bridge] scene={scene_name} -> {out} latent={tuple(lat.shape)} "
          f"std={float(lat.std()):.4f} alpha={alpha} frame0_ids={int(ids.max())} cov={cov:.3f}")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scene", default="apple_roll")
    ap.add_argument("--out", default="outputs/mgs_struct_latent.pt")
    ap.add_argument("--frames", type=int, default=32)
    ap.add_argument("--mode", default="id", choices=["id", "cover"])
    ap.add_argument("--alpha", type=float, default=0.3,
                    help="结构调制强度；0=纯高斯基线对照")
    ap.add_argument("--seed", type=int, default=11)
    a = ap.parse_args()
    structure_latent(a.scene, a.out, frames=a.frames, mode=a.mode,
                     alpha=a.alpha, seed=a.seed)


if __name__ == "__main__":
    main()
