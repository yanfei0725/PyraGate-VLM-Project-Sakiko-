"""Audio Program：UEIR 的音频可执行视图（HELIOS-X HX4 / PAE）。

对应设计文档 §4 的五段式规格：SCENE / MUSIC / SOUND_EVENTS / SYNC，
外加 version + provenance 实现「可读 / 可编辑 / 可执行 / 可追踪 / 可同步」。

硬约束：
  * 纯 stdlib dataclass，无 torch、无随机性、无 import 副作用。
  * AudioProgramCompiler 零参数：相同 UEIR 必定编译出相同 AudioProgram。
  * 只读 UEIR，不写 UEIR、不写世界状态、不改视频主干。
  * 时间统一为归一化 [0,1]；秒数只在 MUSIC.duration / SYNC.duration 出现。
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field, replace
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

__all__ = [
    "AudioScene",
    "AudioMusic",
    "SoundEvent",
    "AudioSync",
    "AudioProgram",
    "ProgramChange",
    "AudioProgramCompiler",
    "compile_audio_program",
]


def _f(value: Any, default: float = 0.0) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return float(default)


def _builtin(value: Any) -> Any:
    """递归把 dataclass/asdict 产物收敛成 JSON 友好的纯内置类型。"""
    if isinstance(value, dict):
        return {str(k): _builtin(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [_builtin(v) for v in value]
    return value


@dataclass
class AudioScene:
    """SCENE：只引用 UEIR 实体 id，不复制世界状态。"""

    scene_id: str = "scene"
    entity_ids: Tuple[str, ...] = ()
    entity_types: Dict[str, str] = field(default_factory=dict)
    ref: str = ""

    def __post_init__(self) -> None:
        self.scene_id = str(self.scene_id)
        self.entity_ids = tuple(str(e) for e in self.entity_ids)
        self.entity_types = {str(k): str(v) for k, v in self.entity_types.items()}
        self.ref = str(self.ref)


@dataclass
class AudioMusic:
    """MUSIC：BGM 结构程序（不是 MIDI）；字段照设计文档 §4。"""

    style: str = "ambient"
    mood: str = "neutral"
    tempo: float = 120.0          # BPM
    intensity: float = 0.5        # [0,1]
    duration: float = 6.0         # 秒
    key: str = "C"
    scale: str = "major"

    def __post_init__(self) -> None:
        self.style = str(self.style)
        self.mood = str(self.mood)
        self.tempo = max(1.0, _f(self.tempo, 120.0))
        self.intensity = min(1.0, max(0.0, _f(self.intensity, 0.5)))
        self.duration = max(0.0, _f(self.duration, 6.0))
        self.key = str(self.key)
        self.scale = str(self.scale)


@dataclass
class SoundEvent:
    """SOUND_EVENTS 单项：onset/duration 引用 UEIR.Temporal 归一化时间。"""

    source: str = ""
    event: str = ""
    onset: float = 0.0
    duration: float = 0.0
    sync_group: str = ""
    event_type: str = "UNKNOWN"
    intensity: float = 1.0
    pan: float = 0.0
    provenance: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.source = str(self.source)
        self.event = str(self.event)
        self.onset = _f(self.onset)
        self.duration = max(0.0, _f(self.duration))
        self.sync_group = str(self.sync_group)
        self.event_type = str(self.event_type)
        self.intensity = _f(self.intensity, 1.0)
        self.pan = min(1.0, max(-1.0, _f(self.pan)))
        self.provenance = {str(k): v for k, v in self.provenance.items()}

    @property
    def end(self) -> float:
        return self.onset + self.duration


@dataclass
class AudioSync:
    """SYNC：reference=WORLD_TIMELINE / align=EVENT_ONSET（设计文档 §4）。"""

    reference: str = "WORLD_TIMELINE"
    align: str = "EVENT_ONSET"
    fps: float = 24.0
    duration: float = 6.0         # 秒
    time_unit: str = "seconds"
    sync_group: str = ""
    tolerance: float = 1e-3

    def __post_init__(self) -> None:
        self.reference = str(self.reference)
        self.align = str(self.align)
        self.fps = max(1e-9, _f(self.fps, 24.0))
        self.duration = max(0.0, _f(self.duration, 6.0))
        self.time_unit = str(self.time_unit)
        self.sync_group = str(self.sync_group)
        self.tolerance = max(0.0, _f(self.tolerance, 1e-3))

    @property
    def total_frames(self) -> float:
        return self.fps * self.duration


@dataclass
class AudioProgram:
    """可读 / 可编辑 / 可追踪的五段式音频程序容器。

    编辑接口一律返回新程序（不改原对象），并把编辑动作追加到 provenance，
    保证任何一版程序都能追溯到确定性编译来源。
    """

    scene: AudioScene = field(default_factory=AudioScene)
    music: AudioMusic = field(default_factory=AudioMusic)
    sound_events: Tuple[SoundEvent, ...] = ()
    sync: AudioSync = field(default_factory=AudioSync)
    version: int = 0
    provenance: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.sound_events = tuple(self.sound_events)
        self.version = int(self.version)
        self.provenance = {str(k): v for k, v in self.provenance.items()}

    # ---------- 读 ----------
    @property
    def event_ids(self) -> Tuple[str, ...]:
        return tuple(e.event for e in self.sound_events)

    def to_dict(self) -> Dict[str, Any]:
        return _builtin(asdict(self))

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "AudioProgram":
        d = dict(data)
        scene = AudioScene(**dict(d.get("scene") or {}))
        music = AudioMusic(**dict(d.get("music") or {}))
        sync = AudioSync(**dict(d.get("sync") or {}))
        events = tuple(SoundEvent(**dict(e)) for e in (d.get("sound_events") or ()))
        return cls(
            scene=scene,
            music=music,
            sound_events=events,
            sync=sync,
            version=int(d.get("version") or 0),
            provenance=dict(d.get("provenance") or {}),
        )

    def to_text(self) -> str:
        """设计文档 §4 的可读文本形态。"""
        ids = ", ".join(self.scene.entity_ids) or "-"
        lines = [
            "AUDIO_PROGRAM {",
            f"  SCENE: {ids}",
            f"  MUSIC {{ style: {self.music.style}, mood: {self.music.mood}, "
            f"tempo: {self.music.tempo:g}, intensity: {self.music.intensity:g}, "
            f"duration: {self.music.duration:g} }}",
            "  SOUND_EVENTS {",
        ]
        for e in self.sound_events:
            lines.append(
                f"    - source: {e.source}, event: {e.event}, "
                f"onset: {e.onset:.6g}, duration: {e.duration:.6g}, "
                f"sync_group: {e.sync_group}"
            )
        if not self.sound_events:
            lines.append("    - (none)")
        lines += [
            "  }",
            f"  SYNC {{ reference: {self.sync.reference}, align: {self.sync.align} }}",
            "}",
        ]
        return "\n".join(lines)

    def trace(self, event_id: Optional[str] = None) -> Dict[str, Any]:
        """可追踪：返回程序级或单个事件的溯源信息（只读副本）。"""
        if event_id is None:
            return dict(self.provenance)
        for e in self.sound_events:
            if e.event == event_id:
                return dict(e.provenance)
        return {}

    # ---------- 编辑 ----------
    def with_events(self, events: Iterable[SoundEvent]) -> "AudioProgram":
        return replace(self, sound_events=tuple(events))

    def add_event(self, event: SoundEvent, note: str = "add_event") -> "AudioProgram":
        record = list(self.provenance.get("edits", []))
        record.append({"action": note, "event": event.event})
        prov = dict(self.provenance)
        prov["edits"] = record
        return replace(self, sound_events=self.sound_events + (event,), provenance=prov)

    def remove_event(self, event_id: str) -> "AudioProgram":
        kept = tuple(e for e in self.sound_events if e.event != event_id)
        record = list(self.provenance.get("edits", []))
        record.append({"action": "remove_event", "event": event_id})
        prov = dict(self.provenance)
        prov["edits"] = record
        return replace(self, sound_events=kept, provenance=prov)

    def edit_music(self, **changes: Any) -> "AudioProgram":
        record = list(self.provenance.get("edits", []))
        record.append({"action": "edit_music", "changes": _builtin(changes)})
        prov = dict(self.provenance)
        prov["edits"] = record
        return replace(self, music=replace(self.music, **changes), provenance=prov)


@dataclass(frozen=True)
class ProgramChange:
    """AudioProgramCompiler.diff 的可追踪增量项。"""

    domain: str       # scene / music / event / sync / version
    object_id: str
    action: str       # added / removed / modified


class AudioProgramCompiler:
    """确定性 UEIR -> Audio Program 编译器。

    没有 __init__ 超参、没有学习参数、没有随机源；同一 UEIR 反复编译结果逐字段相等。
    不依赖 helios_x.ueir 的具体类，走鸭子类型（兼容任何具同名字段的 UEIR）。
    """

    def compile(self, ueir: Any, world: Any = None) -> AudioProgram:
        temporal = getattr(ueir, "temporal", None)
        fps = _f(getattr(temporal, "fps", 24.0), 24.0)
        duration = _f(getattr(temporal, "duration", 6.0), 6.0)

        sync_group = str(getattr(temporal, "sync_group", "") or "")
        for mod in (getattr(ueir, "modalities", None) or ()):
            if str(getattr(mod, "kind", "")) != "audio":
                continue
            ref = getattr(mod, "temporal_ref", None)
            g = str(getattr(ref, "sync_group", "") or "") if ref is not None else ""
            if g:
                sync_group = g
            break

        entities = getattr(ueir, "entities", None) or {}
        entity_ids = tuple(sorted(str(k) for k in entities))
        entity_types = {
            eid: str(getattr(entities[eid], "entity_type", "object"))
            for eid in entity_ids
        }

        events = getattr(ueir, "events", None) or {}
        version = int(getattr(ueir, "version", 0) or 0)
        sound_events: List[SoundEvent] = []
        for eid in sorted(str(k) for k in events):
            ev = events[eid]
            tr = tuple(getattr(ev, "time_range", (0.0, 1.0)) or (0.0, 1.0))
            onset = _f(tr[0])
            end = _f(tr[1]) if len(tr) > 1 else onset
            sound_events.append(SoundEvent(
                source=str(getattr(ev, "actor", "") or ""),
                event=eid,
                event_type=str(getattr(ev, "event_type", "UNKNOWN")),
                onset=onset,
                duration=max(0.0, end - onset),
                sync_group=sync_group,
                intensity=_f(getattr(ev, "confidence", 1.0), 1.0),
                provenance={"ueir_event": eid, "ueir_version": version},
            ))

        scene = AudioScene(
            scene_id="scene",
            entity_ids=entity_ids,
            entity_types=entity_types,
            ref="ueir://entities",
        )
        music = self._infer_music(sound_events, entity_types, duration)
        sync = AudioSync(
            reference="WORLD_TIMELINE",
            align="EVENT_ONSET",
            fps=fps,
            duration=duration,
            sync_group=sync_group,
        )
        prov: Dict[str, Any] = {
            "source": "deterministic_compile",
            "ueir_version": version,
            "entity_ids": list(entity_ids),
            "event_ids": [e.event for e in sound_events],
            "sync_group": sync_group,
        }
        return AudioProgram(
            scene=scene,
            music=music,
            sound_events=tuple(sound_events),
            sync=sync,
            version=version,
            provenance=prov,
        )

    @staticmethod
    def _infer_music(
        events: Sequence[SoundEvent],
        entity_types: Mapping[str, str],
        duration: float,
    ) -> AudioMusic:
        """确定性启发式：无事件给静态氛围；有事件给节奏密度与强度。"""
        n = len(events)
        if n == 0:
            return AudioMusic(style="ambient", mood="neutral", tempo=120.0,
                              intensity=0.4, duration=duration)
        style = "environment" if "environment" in set(entity_types.values()) else "rhythmic"
        density = n / max(duration, 1e-6)
        tempo = min(240.0, max(40.0, float(round(60.0 * density))))
        intensity = sum(min(1.0, max(0.0, e.intensity)) for e in events) / n
        return AudioMusic(style=style, mood="neutral", tempo=tempo,
                          intensity=intensity, duration=duration)

    @staticmethod
    def diff(old: AudioProgram, new: AudioProgram) -> List[ProgramChange]:
        """追踪两版程序的结构化差异（用于编辑/重编译的可追踪性）。"""
        changes: List[ProgramChange] = []
        if old.scene != new.scene:
            changes.append(ProgramChange("scene", old.scene.scene_id, "modified"))
        if old.music != new.music:
            changes.append(ProgramChange("music", "music", "modified"))
        if old.sync != new.sync:
            changes.append(ProgramChange("sync", "sync", "modified"))
        if old.version != new.version:
            changes.append(ProgramChange("version", "version", "modified"))
        o = {e.event: e for e in old.sound_events}
        n = {e.event: e for e in new.sound_events}
        for eid in sorted(set(o) - set(n)):
            changes.append(ProgramChange("event", eid, "removed"))
        for eid in sorted(set(n) - set(o)):
            changes.append(ProgramChange("event", eid, "added"))
        for eid in sorted(set(o) & set(n)):
            if o[eid] != n[eid]:
                changes.append(ProgramChange("event", eid, "modified"))
        return changes


def compile_audio_program(ueir: Any, world: Any = None) -> AudioProgram:
    """零参数确定性编译入口。"""
    return AudioProgramCompiler().compile(ueir, world)
