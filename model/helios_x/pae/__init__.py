"""HELIOS-X PAE · 原生双路径音频扩展（HX4）。

全量公共 API 导出；import 无副作用（不读文件、不建模型权重、不改老行为）。
默认 mode=native、无外部 loader、学习型模块零初始化。
"""

from .program import (
    AudioMusic,
    AudioProgram,
    AudioProgramCompiler,
    AudioScene,
    AudioSync,
    ProgramChange,
    SoundEvent,
    compile_audio_program,
)
from .native import (
    DEFAULT_DIM,
    MECHANISM_LEARNED,
    MECHANISM_NEURAL,
    MECHANISM_PROGRAM,
    PARAM_BUDGET,
    AcousticEventSynth,
    AlignmentResult,
    AudioDecoder,
    AudioTextureGen,
    NativeAudioEngine,
    NoteEvent,
    OscillatorWaveform,
    RhythmMusicGen,
    TemporalAudioController,
    WaveformSpec,
    parameter_count,
)
from .external import (
    CallableLoader,
    ExternalAudioModel,
    ExternalAudioPath,
    ExternalMode,
    ExternalModelLoader,
    ExternalResult,
    NullLoader,
    StaticLoader,
)
from .mixer import AudioMixer, MixTrack, VolumeCurve
from .dual import DualRenderResult, PAEDualPath
# 2026-12-11：交付包 B/C 合入生产。默认可用、构造时冻结（见采样端接线）。
from .timeline import (
    FrameAnnotation,
    VideoTimeline,
    bind_video_timeline,
    frame_to_norm,
    project_events_to_frames,
)
from .video_cond import Video2ProgramHead, video_cond_enabled

__all__ = [
    # program
    "AudioScene", "AudioMusic", "SoundEvent", "AudioSync", "AudioProgram",
    "ProgramChange", "AudioProgramCompiler", "compile_audio_program",
    # native
    "MECHANISM_PROGRAM", "MECHANISM_LEARNED", "MECHANISM_NEURAL",
    "PARAM_BUDGET", "DEFAULT_DIM", "WaveformSpec", "NoteEvent", "AlignmentResult",
    "OscillatorWaveform", "AcousticEventSynth", "RhythmMusicGen",
    "AudioTextureGen", "TemporalAudioController", "AudioDecoder",
    "NativeAudioEngine", "parameter_count",
    # external
    "ExternalMode", "ExternalAudioModel", "ExternalModelLoader", "NullLoader",
    "CallableLoader", "StaticLoader", "ExternalResult", "ExternalAudioPath",
    # mixer
    "VolumeCurve", "MixTrack", "AudioMixer",
    # dual
    "DualRenderResult", "PAEDualPath",
    # timeline (B) / video_cond (C)
    "FrameAnnotation", "VideoTimeline", "bind_video_timeline",
    "frame_to_norm", "project_events_to_frames",
    "Video2ProgramHead", "video_cond_enabled",
]

__version__ = "1.0.0-hx4"
