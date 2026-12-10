"""PAE · 视频时间轴桥（路径 B：把视频帧级事件落进统一归一化时间）。

设计约束（与 program.py 一致）：
  * 纯 stdlib dataclass，无 torch、无随机源、import 无副作用；
  * **只读** UEIR / 视频事件，不写 UEIR、不写世界状态、不改视频主干；
  * 所有对外返回**新的** AudioProgram（dataclasses.replace），原对象逐字段不变；
  * 时间统一归一化 [0,1]；秒数只在 fps/duration 元数据出现。

为什么需要它：
  UEIR.Temporal 已经是归一化时间轴，SoundEvent.onset/duration 也引用它，
  但训练/采样侧拿到的是**帧索引**（CLIP 特征帧 / Motion 帧 / 主干 latent 帧）。
  本模块提供唯一的帧→归一化换算入口，把帧标注写进 Program 的事件时间，
  让 AudioMixer.align_to_video 有一个确定的、可复现的时间基准。

关键口径：n_frames 帧均分 [t0, t1)。帧 f 的事件:
  onset = t0 + (f0 / n_frames) * (t1 - t0)
  end   = t0 + (f1 / n_frames) * (t1 - t0)
  duration = end - onset
帧 0 落在 t0，帧 n_frames 落在 t1（半开区间），因此 n_frames=1 时整段为 [t0,t1)。
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

from .program import AudioProgram, SoundEvent

__all__ = [
    "frame_to_norm",
    "VideoTimeline",
    "FrameAnnotation",
    "bind_video_timeline",
    "project_events_to_frames",
]


def _f(value: Any, default: float = 0.0) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return float(default)


def frame_to_norm(frame: float, n_frames: int, t0: float = 0.0,
                  t1: float = 1.0) -> float:
    """帧索引 → 归一化时间。n_frames 帧均分 [t0,t1)，帧可越界（不裁剪，便于检测漂移）。"""
    n = max(1, int(n_frames))
    lo, hi = float(t0), float(t1)
    return lo + (_f(frame) / n) * (hi - lo)


@dataclass(frozen=True)
class FrameAnnotation:
    """一条帧级事件标注：event_id 对应 AudioProgram 里的 SoundEvent.event。"""

    event_id: str
    frame_start: int
    frame_end: int
    intensity: Optional[float] = None
    sync_group: str = ""

    def __post_init__(self) -> None:
        end = max(int(self.frame_start), int(self.frame_end))
        object.__setattr__(self, "event_id", str(self.event_id))
        object.__setattr__(self, "frame_start", int(self.frame_start))
        object.__setattr__(self, "frame_end", end)
        object.__setattr__(self, "sync_group", str(self.sync_group))


@dataclass
class VideoTimeline:
    """视频侧时间基准：帧数 + 元数据 + 归一化窗口。纯值对象，无学习参数。"""

    n_frames: int = 1
    fps: float = 24.0
    duration: float = 6.0
    t0: float = 0.0
    t1: float = 1.0
    sync_group: str = ""

    def __post_init__(self) -> None:
        self.n_frames = max(1, int(self.n_frames))
        self.fps = max(1e-9, _f(self.fps, 24.0))
        self.duration = max(0.0, _f(self.duration, 6.0))
        self.t0, self.t1 = float(self.t0), float(self.t1)
        self.sync_group = str(self.sync_group)

    @property
    def frame_seconds(self) -> float:
        """单帧时长（秒）。由 duration/n_frames 决定，与 fps 元数据独立，避免口径冲突。"""
        return self.duration / self.n_frames

    def frame_range(self, f0: int, f1: int) -> Tuple[float, float]:
        lo = frame_to_norm(f0, self.n_frames, self.t0, self.t1)
        hi = frame_to_norm(max(int(f0), int(f1)), self.n_frames, self.t0, self.t1)
        return lo, hi

    def to_event(self, annotation: FrameAnnotation, **kwargs: Any) -> SoundEvent:
        """帧标注 → 新 SoundEvent（归一化时间）。kwargs 可补 source/event_type 等字段。"""
        onset, end = self.frame_range(annotation.frame_start, annotation.frame_end)
        data: Dict[str, Any] = dict(kwargs)
        data.setdefault("event", annotation.event_id)
        data.setdefault("onset", onset)
        data.setdefault("duration", max(0.0, end - onset))
        if annotation.sync_group:
            data.setdefault("sync_group", annotation.sync_group)
        elif self.sync_group:
            data.setdefault("sync_group", self.sync_group)
        if annotation.intensity is not None:
            data["intensity"] = float(annotation.intensity)
        data.setdefault("provenance", {"video_frame": [annotation.frame_start,
                                                       annotation.frame_end],
                                       "n_frames": self.n_frames,
                                       "fps": self.fps})
        return SoundEvent(**data)


def bind_video_timeline(program: AudioProgram, timeline: VideoTimeline,
                        annotations: Iterable[FrameAnnotation],
                        match_by: str = "event") -> AudioProgram:
    """把帧标注写进 Program 的事件时间；未匹配事件逐字段保留。

    match_by="event" 用 SoundEvent.event 对齐 event_id；
    match_by="source" 用 SoundEvent.source 对齐。
    返回新对象，原 program 不变。provenance 记录绑定的帧口径。
    """
    idx: Dict[str, FrameAnnotation] = {}
    for a in annotations:
        key = str(a.event_id)
        idx[key] = a  # 重复 id 取最后一条，确定性

    def _key(e: SoundEvent) -> str:
        return str(e.event if match_by == "event" else e.source)

    bound: List[SoundEvent] = []
    hits = 0
    for e in program.sound_events:
        a = idx.get(_key(e))
        if a is None:
            bound.append(e)
            continue
        onset, end = timeline.frame_range(a.frame_start, a.frame_end)
        prov = dict(e.provenance)
        prov["video_frame"] = [a.frame_start, a.frame_end]
        prov["video_n_frames"] = timeline.n_frames
        if a.sync_group or timeline.sync_group:
            prov["video_sync_group"] = a.sync_group or timeline.sync_group
        kw: Dict[str, Any] = {"onset": onset, "duration": max(0.0, end - onset),
                              "provenance": prov}
        if a.intensity is not None:
            kw["intensity"] = float(a.intensity)
        if a.sync_group or timeline.sync_group:
            kw["sync_group"] = a.sync_group or timeline.sync_group
        bound.append(replace(e, **kw))
        hits += 1

    prov = dict(program.provenance)
    edits = list(prov.get("edits", []))
    edits.append({"action": "bind_video_timeline",
                  "matched": hits,
                  "n_frames": timeline.n_frames,
                  "fps": timeline.fps})
    prov["edits"] = edits
    prov["timeline"] = {"n_frames": timeline.n_frames, "fps": timeline.fps,
                        "t0": timeline.t0, "t1": timeline.t1,
                        "sync_group": timeline.sync_group}
    return replace(program, sound_events=tuple(bound), provenance=prov)


def project_events_to_frames(program: AudioProgram, timeline: VideoTimeline) -> List[FrameAnnotation]:
    """反向：把 Program 的归一化事件区间投影回帧索引（只读，便于 A/B 核对）。"""
    out: List[FrameAnnotation] = []
    n = timeline.n_frames
    span = max(1e-12, timeline.t1 - timeline.t0)
    for e in program.sound_events:
        f0 = int(round(((e.onset - timeline.t0) / span) * n))
        f1 = int(round((((e.onset + e.duration) - timeline.t0) / span) * n))
        out.append(FrameAnnotation(event_id=e.event, frame_start=f0,
                                   frame_end=max(f0, f1),
                                   intensity=e.intensity,
                                   sync_group=e.sync_group))
    return out
