# -*- coding: utf-8 -*-
"""生成 partial 侧车（方案 B：只存指针，复用现有缓存）。

训练侧 `train_staged.py --dual-prior --partial-sidecar <path>` 按
`os.path.basename(_fpath)` 作为 sample_id 查本侧车，只读取
`pooled_text_path` 指向的 text_emb，**不读场景/token/几何**。
本脚本不复制任何缓存文件、不加载 GPU、不改 ckpt。

用法::

    python tools/build_partial_sidecar.py \\
        --latent-dir model/latents_pool_3993 \\
        --text-emb-dir model/text_todo5913 \\
        --out outputs/partial_sidecar_3993.jsonl

    # 只生成前 N 条做冒烟
    python tools/build_partial_sidecar.py ... --limit 32
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any, Dict, List, Optional

ROOT = Path(__file__).resolve().parents[1]


def _parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser()
    ap.add_argument("--latent-dir", required=True,
                    help="训练 latent 缓存目录，文件名即 sample_id（*.pt）")
    ap.add_argument("--text-emb-dir", required=True,
                    help="pooled text_emb 缓存目录（同名 *.pt，内含 text_emb 张量）")
    ap.add_argument("--scene-cache-dir", default="",
                    help="可选：已编译 CompiledScene 缓存目录（同名文件）；"
                         "只写指针，partial 条件不会读它")
    ap.add_argument("--out", required=True, help="输出 jsonl 路径")
    ap.add_argument("--limit", type=int, default=0, help="只处理前 N 条；0=全部")
    ap.add_argument("--strict", action="store_true",
                    help="缺 pooled text 时直接失败（默认只警告并跳过）")
    return ap.parse_args()


def _sample_ids(latent_dir: Path, limit: int) -> List[str]:
    ids = sorted(p.name for p in latent_dir.glob("*.pt"))
    return ids[:limit] if limit > 0 else ids


def build_records(args: argparse.Namespace) -> Dict[str, Any]:
    latent_dir = Path(args.latent_dir)
    text_dir = Path(args.text_emb_dir)
    scene_dir = Path(args.scene_cache_dir) if args.scene_cache_dir else None
    if not latent_dir.is_dir():
        raise ValueError(f"latent 目录不存在: {latent_dir}")
    if not text_dir.is_dir():
        raise ValueError(f"text_emb 目录不存在: {text_dir}")

    records = []
    skipped: List[str] = []
    for sid in _sample_ids(latent_dir, int(args.limit)):
        text_path = text_dir / sid
        if not text_path.is_file():
            if args.strict:
                raise FileNotFoundError(f"{sid}: 缺 pooled text 缓存 {text_path}")
            skipped.append(sid)
            continue
        scene_path = (scene_dir / sid) if scene_dir is not None else None
        rec = {
            "sample_id": sid,
            "pooled_text_path": str(text_path),
            "compiled_scene_path": str(scene_path) if scene_path and scene_path.exists() else None,
            "n_frames": None,
            "prompt": None,
        }
        records.append(rec)
    return {"records": records, "skipped": skipped,
            "n_latent": len(_sample_ids(latent_dir, int(args.limit)))}


def main() -> int:
    args = _parse_args()
    result = build_records(args)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    # 显式 LF，避免 Windows 默认 CRLF 影响逐字节比对。
    with out.open("wb") as fh:
        for rec in result["records"]:
            fh.write((json.dumps(rec, ensure_ascii=False, sort_keys=True) + "\n").encode("utf-8"))
    print(f"[sidecar] wrote {len(result['records'])}/{result['n_latent']} records -> {out}")
    if result["skipped"]:
        print(f"[sidecar] skipped {len(result['skipped'])} (missing pooled text), "
              f"e.g. {result['skipped'][:5]}")
    print("[sidecar] partial 条件只含 pooled_text_path；场景指针不会被训练侧读取")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
