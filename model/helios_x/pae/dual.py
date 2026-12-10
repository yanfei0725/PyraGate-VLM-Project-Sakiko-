"""Native + External 双路径统一入口（HELIOS-X HX4 / PAE）。

六条原则（设计文档 §5，作为本模块接口契约）：

1. Native-First：render() 永远先构造 native 路径；没有外部模型也能出真实波形。
2. External-Optional：loader 可注入、可缺省；外部模型不是运行依赖，缺失即回退 native。
3. Program-Native：两路径消费同一份 AudioProgram（compile() 从 UEIR 零参数确定性编译）；
   音频既可隐空间生成，也可通过可编辑程序表达。
4. Shared Semantics：音视频共享 entity_id / event / sync_group / 归一化时间轴，
   由 program.sync(reference=WORLD_TIMELINE, align=EVENT_ONSET) 承载。
5. Progressive Capability：先有可工作声音（oscillator/acoustic/rhythm），再逐步加 texture、
   decoder、外部音色；texture_level/use_decoder 默认关闭。
6. Memory-Bounded：原生轻量小 dim；外部按需加载、render 完成即卸载；mixer 轨道每次清空。

import 无副作用；默认 mode="native"，不接外部模型、不改老行为。
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any, Optional, Sequence

import torch

from .external import ExternalAudioPath, ExternalMode
from .mixer import AudioMixer
from .native import AlignmentResult, NativeAudioEngine
from .program import AudioProgram, AudioProgramCompiler

__all__ = ["DualRenderResult", "PAEDualPath"]


@dataclass
class DualRenderResult:
    """双路径渲染结果：程序、波形、实际模式、对齐报告。"""

    program: AudioProgram
    waveform: torch.Tensor
    mode: ExternalMode
    used_external: bool
    note: str
    alignment: Optional[AlignmentResult] = None
    sample_rate: int = 16000


class PAEDualPath:
    """Native+External 统一入口；六原则见模块 docstring 与 PRINCIPLES。"""

    PRINCIPLES = (
        "Native-First",
        "External-Optional",
        "Program-Native",
        "Shared Semantics",
        "Progressive Capability",
        "Memory-Bounded",
    )

    def __init__(
        self,
        program_compiler: Optional[AudioProgramCompiler] = None,
        native_engine: Optional[NativeAudioEngine] = None,
        external_path: Optional[ExternalAudioPath] = None,
        mixer: Optional[AudioMixer] = None,
        sample_rate: int = 16000,
        dim: int = 32,
        mode: Any = ExternalMode.NATIVE,
        loader: Any = None,
    ) -> None:
        self.sample_rate = int(sample_rate)
        self.compiler = program_compiler or AudioProgramCompiler()
        self.native = native_engine or NativeAudioEngine(dim=dim, sample_rate=self.sample_rate)
        self.external = external_path or ExternalAudioPath(
            loader=loader, mode=mode, sample_rate=self.sample_rate
        )
        self.mixer = mixer or AudioMixer(sample_rate=self.sample_rate)

    # ---------- Program-Native ----------
    def compile(self, ueir: Any) -> AudioProgram:
        """零参数确定性编译：两路径共享同一份程序语义。"""
        return self.compiler.compile(ueir)

    @property
    def mode(self) -> ExternalMode:
        return self.external.mode

    def set_mode(self, mode: Any) -> "PAEDualPath":
        self.external.set_mode(mode)
        return self

    def available_external(self) -> bool:
        return self.external.available()

    def release(self) -> None:
        """Memory-Bounded：显式卸载外部模型。"""
        self.external.release()

    # ---------- 统一渲染 ----------
    def render(
        self,
        ueir: Any = None,
        program: Optional[AudioProgram] = None,
        mode: Any = None,
        video_events: Optional[Sequence[Any]] = None,
        sample_rate: Optional[int] = None,
        batch_size: int = 1,
        device: Any = None,
        dtype: Any = None,
        unload_after: bool = True,
        texture_level: float = 0.0,
        use_decoder: bool = False,
        **external_kwargs: Any,
    ) -> DualRenderResult:
        """从 UEIR（或已有程序）渲染统一音视频输出。"""
        if program is None:
            if ueir is None:
                raise ValueError("render 需要 ueir 或 program 之一")
            program = self.compile(ueir)
        if mode is not None:
            self.external.set_mode(mode)
        sr = int(sample_rate or self.sample_rate)

        # Shared Semantics：视频事件通过统一时间轴修正音频事件 onset
        alignment: Optional[AlignmentResult] = None
        if video_events:
            audio_events = [
                {"event": e.event, "event_type": e.event_type, "onset": e.onset,
                 "sync_group": e.sync_group or program.sync.sync_group,
                 "intensity": e.intensity}
                for e in program.sound_events
            ]
            alignment = self.mixer.alignment_report(
                audio_events, video_events, timeline=program.sync
            )
            adjusted = alignment.adjusted_onsets
            program = program.with_events([
                replace(e, onset=adjusted[i] if i < len(adjusted) else e.onset)
                for i, e in enumerate(program.sound_events)
            ])

        # Native-First：native_renderer 是外部路径唯一必须可用的入口
        def native_renderer(prog: AudioProgram) -> torch.Tensor:
            return self.native(
                prog, sample_rate=sr, batch_size=batch_size, device=device, dtype=dtype,
                texture_level=texture_level, use_decoder=use_decoder,
            )

        ext = self.external.render(
            program, native_renderer, sample_rate=sr,
            unload_after=unload_after, **external_kwargs
        )

        # Memory-Bounded：轨道每次重建，不累积
        self.mixer.clear()
        self.mixer.add_track("pae_audio", ext.waveform, onset=0.0, gain=1.0,
                             sync_group=program.sync.sync_group)
        wave = self.mixer.mix(total_duration=program.sync.duration, sample_rate=sr,
                              batch_size=batch_size, device=device, dtype=dtype)
        return DualRenderResult(
            program=program,
            waveform=wave,
            mode=ext.mode,
            used_external=ext.used_external,
            note=ext.note,
            alignment=alignment,
            sample_rate=sr,
        )
