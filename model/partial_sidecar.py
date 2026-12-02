# -*- coding: utf-8 -*-
"""partial 数据侧车（2026-12-02，按用户选定的 B 方案）。

B 方案：**复用现有 `CompiledScene` 缓存**，partial 样本只保留池化文本。
不额外跑 AST 编译、不复制一份场景数据——侧车只存"指针"，场景本体仍在那份缓存里。

为什么需要侧车而不是直接复用 batch：DPGL 要求同一批里同时存在
FULL / PARTIAL / UNCOND 三种任务，且三种任务必须**看到同一条视频**。
现有 dataloader 一个 batch 只产一份 `CompiledScene`，所以要把
"这条样本的 full 条件"和"同一条样本的 partial 条件"解耦成两套读取结果。

硬约束（fail-closed）：
- partial 条件里出现任何场景/几何/事件/VLM 字段 → 直接抛错，不静默丢弃
  （静默丢弃会让 partial 实际上变成 full，实验结论就废了）；
- 池化文本文件缺失 → 抛错，不用零向量顶替（零向量等价于 UNCOND，
  会把 partial 和 uncond 混成一个任务）；
- 侧车只读 jsonl，不改数据集、不改缓存。

用法::

    side = PartialSidecar("outputs/sidecar_v1.jsonl")
    side.add(sample_id="clip_0001",
             compiled_scene_path="cache/scene/clip_0001.pt",
             pooled_text_path="cache/text/clip_0001.pt")
    side.save()
    cond = side.partial_condition("clip_0001")     # 只有池化文本
    cond = side.full_condition("clip_0001")        # 带 CompiledScene
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Tuple

__all__ = [
    "FORBIDDEN_IN_PARTIAL",
    "PartialSidecarRecord",
    "PartialSidecar",
    "assert_no_scene_leak",
]

# partial 里一旦非空就说明布局泄漏了。
FORBIDDEN_IN_PARTIAL: Tuple[str, ...] = (
    "compiled_scene", "scene_graph", "scene_prior", "text_tokens", "text_mask",
    "vlm_hidden", "style_tokens", "ref_latent", "event_ids", "geometry",
    "crossmodal_budget",
)


@dataclass(frozen=True)
class PartialSidecarRecord:
    """一条样本的指针。`sample_id` 必须在整个侧车里唯一。"""

    sample_id: str
    compiled_scene_path: Optional[str] = None
    pooled_text_path: Optional[str] = None
    n_frames: Optional[int] = None
    prompt: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "sample_id": self.sample_id,
            "compiled_scene_path": self.compiled_scene_path,
            "pooled_text_path": self.pooled_text_path,
            "n_frames": self.n_frames,
            "prompt": self.prompt,
        }

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> "PartialSidecarRecord":
        sid = d.get("sample_id")
        if not isinstance(sid, str) or not sid:
            raise ValueError("record missing non-empty sample_id")
        n = d.get("n_frames")
        if n is not None and (not isinstance(n, int) or n <= 0):
            raise ValueError(f"n_frames must be a positive int, got {n!r}")
        return cls(
            sample_id=sid,
            compiled_scene_path=d.get("compiled_scene_path"),
            pooled_text_path=d.get("pooled_text_path"),
            n_frames=n,
            prompt=d.get("prompt"),
        )


def assert_no_scene_leak(cond: Mapping[str, Any], *, where: str = "partial") -> None:
    """partial 条件的守门人。任何场景类字段非空即抛错。"""
    leaked = {}
    for k in FORBIDDEN_IN_PARTIAL:
        if k not in cond:
            continue
        v = cond[k]
        if v is None:
            continue
        if isinstance(v, bool):
            if v:
                leaked[k] = v
            continue
        if isinstance(v, (int, float)):
            if float(v) != 0.0:
                leaked[k] = v
            continue
        # 容器/张量：非空就算泄漏
        try:
            if len(v) == 0:
                continue
        except TypeError:
            pass
        leaked[k] = type(v).__name__
    if leaked:
        raise ValueError(f"{where} condition leaks scene/geometry fields: {sorted(leaked)}")


class PartialSidecar:
    """jsonl 侧车索引。只读语义：加载后不改源文件，除非显式 save()。"""

    def __init__(self, path: str, *, strict_paths: bool = True) -> None:
        self.path = os.path.abspath(path)
        self.strict_paths = bool(strict_paths)
        self._records: Dict[str, PartialSidecarRecord] = {}
        self._order: List[str] = []

    # ---- 构建 ----
    def add(self, sample_id: str, *, compiled_scene_path: Optional[str] = None,
            pooled_text_path: Optional[str] = None,
            n_frames: Optional[int] = None,
            prompt: Optional[str] = None) -> PartialSidecarRecord:
        if not sample_id:
            raise ValueError("sample_id must be non-empty")
        if sample_id in self._records:
            raise ValueError(f"duplicate sample_id: {sample_id}")
        if pooled_text_path is None:
            raise ValueError(
                f"{sample_id}: pooled_text_path is required — partial 任务的唯一条件就是它，"
                "缺了只能退化成 UNCOND")
        if self.strict_paths:
            for name, p in (("compiled_scene_path", compiled_scene_path),
                            ("pooled_text_path", pooled_text_path)):
                if p is not None and not os.path.exists(p):
                    raise FileNotFoundError(f"{sample_id}: {name} not found: {p}")
        rec = PartialSidecarRecord(sample_id=sample_id,
                                   compiled_scene_path=compiled_scene_path,
                                   pooled_text_path=pooled_text_path,
                                   n_frames=n_frames, prompt=prompt)
        self._records[sample_id] = rec
        self._order.append(sample_id)
        return rec

    def extend(self, records: Iterable[PartialSidecarRecord]) -> None:
        for r in records:
            self.add(r.sample_id, compiled_scene_path=r.compiled_scene_path,
                     pooled_text_path=r.pooled_text_path,
                     n_frames=r.n_frames, prompt=r.prompt)

    # ---- 持久化（追加安全：先全量校验再落盘） ----
    def save(self, path: Optional[str] = None) -> str:
        target = os.path.abspath(path or self.path)
        rows = [self._records[s].to_dict() for s in self._order]
        # 先序列化全部，任何一条失败都不落盘，避免写出半截文件。
        payload = "\n".join(json.dumps(r, ensure_ascii=False) for r in rows)
        os.makedirs(os.path.dirname(target) or ".", exist_ok=True)
        tmp = target + ".tmp"
        with open(tmp, "w", encoding="utf-8", newline="\n") as f:
            f.write(payload + ("\n" if payload else ""))
        os.replace(tmp, target)
        return target

    @classmethod
    def load(cls, path: str, *, strict_paths: bool = False) -> "PartialSidecar":
        side = cls(path, strict_paths=strict_paths)
        if not os.path.exists(path):
            raise FileNotFoundError(path)
        with open(path, "r", encoding="utf-8") as f:
            for ln, line in enumerate(f, 1):
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = PartialSidecarRecord.from_dict(json.loads(line))
                except Exception as exc:
                    raise ValueError(f"{path}:{ln} bad record: {exc}") from exc
                if rec.sample_id in side._records:
                    raise ValueError(f"{path}:{ln} duplicate sample_id {rec.sample_id}")
                side._records[rec.sample_id] = rec
                side._order.append(rec.sample_id)
        return side

    # ---- 读取 ----
    def __len__(self) -> int:
        return len(self._records)

    def __contains__(self, sample_id: object) -> bool:
        return sample_id in self._records

    def get(self, sample_id: str) -> PartialSidecarRecord:
        if sample_id not in self._records:
            raise KeyError(f"unknown sample_id: {sample_id}")
        return self._records[sample_id]

    def ids(self) -> Tuple[str, ...]:
        return tuple(self._order)

    def _load_tensor(self, path: str) -> Any:
        import torch
        obj = torch.load(path, map_location="cpu", weights_only=False)
        return obj

    def partial_condition(self, sample_id: str) -> Dict[str, Any]:
        """partial 任务的条件：**只有池化文本**，其余全部显式 None/0。"""
        rec = self.get(sample_id)
        if not rec.pooled_text_path:
            raise ValueError(f"{sample_id}: missing pooled_text_path")
        if not os.path.exists(rec.pooled_text_path):
            raise FileNotFoundError(
                f"{sample_id}: pooled_text_path not found: {rec.pooled_text_path}")
        pooled = self._load_tensor(rec.pooled_text_path)
        cond = {
            "text_emb": pooled,
            "text_tokens": None,
            "text_mask": None,
            "compiled_scene": None,
            "scene_graph": None,
            "vlm_hidden": None,
            "style_tokens": None,
            "ref_latent": None,
            "crossmodal_budget": 0.0,
            "task": "partial",
            "sample_id": sample_id,
        }
        assert_no_scene_leak(cond, where=f"partial[{sample_id}]")
        return cond

    def full_condition(self, sample_id: str, *,
                       scene_loader: Optional[Callable[[str], Any]] = None,
                       extras: Optional[Mapping[str, Any]] = None) -> Dict[str, Any]:
        """full 任务的条件：池化文本 + 缓存里的 CompiledScene（可选加载）。"""
        rec = self.get(sample_id)
        cond: Dict[str, Any] = {
            "text_emb": (self._load_tensor(rec.pooled_text_path)
                         if rec.pooled_text_path and os.path.exists(rec.pooled_text_path)
                         else None),
            "compiled_scene": None,
            "task": "full",
            "sample_id": sample_id,
        }
        if rec.compiled_scene_path:
            if scene_loader is not None:
                cond["compiled_scene"] = scene_loader(rec.compiled_scene_path)
            elif os.path.exists(rec.compiled_scene_path):
                cond["compiled_scene"] = self._load_tensor(rec.compiled_scene_path)
        if extras:
            cond.update(extras)
        if cond["text_emb"] is None:
            raise ValueError(f"{sample_id}: full condition requires pooled text")
        return cond

    def stats(self) -> Dict[str, Any]:
        with_scene = sum(1 for s in self._order
                         if self._records[s].compiled_scene_path)
        return {
            "n_records": len(self._records),
            "n_with_scene": with_scene,
            "n_partial_capable": len(self._records),
            "path": self.path,
        }
