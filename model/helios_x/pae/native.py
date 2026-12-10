"""PAE 六个原生模块（HELIOS-X HX4 / PAE，设计文档 §2）。

模块 / 计算机制：
  OscillatorWaveform   程序合成   program_synthesis（可微可参数化）
  AcousticEventSynth   程序合成 + 学习型   hybrid
  RhythmMusicGen       学习型生成   learned_generation
  AudioTextureGen      学习型生成   learned_generation
  TemporalAudioController 轻量时序计算   temporal_computation
  AudioDecoder         神经解码   neural_decoding

三种计算机制：程序合成 / 学习型生成 / 神经解码，全部纯 torch 实现。
波形统一约定：torch.Tensor [B, T]（单声道），内部表示 [B, T, D]。
无 torchaudio / librosa / soundfile；无全局 RNG；import 无副作用。

参数预算是设计区间（25–54M，见 HELIOS_X_PAE_NATIVE_REVISION.md §4），**非实测**：
本实现用可配置小 dim（默认 32）搭骨架，学习型模块最后一层零初始化，
接入时残差严格为 0，不改老输出。不提供任何预训练权重。
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F

from .program import AudioProgram, AudioSync, SoundEvent

__all__ = [
    "MECHANISM_PROGRAM", "MECHANISM_LEARNED", "MECHANISM_NEURAL",
    "PARAM_BUDGET", "DEFAULT_DIM", "WaveformSpec", "NoteEvent", "AlignmentResult",
    "OscillatorWaveform", "AcousticEventSynth", "RhythmMusicGen",
    "AudioTextureGen", "TemporalAudioController", "AudioDecoder",
    "NativeAudioEngine", "parameter_count",
]

MECHANISM_PROGRAM = "program_synthesis"
MECHANISM_LEARNED = "learned_generation"
MECHANISM_NEURAL = "neural_decoding"

# 设计预算（区间，非实测结果）；实现用 DEFAULT_DIM 小骨架，不硬塞满。
PARAM_BUDGET: Dict[str, Tuple[int, int]] = {
    "audio_program_core": (3_000_000, 6_000_000),
    "native_acoustic_generator": (8_000_000, 15_000_000),
    "rhythm_music_generator": (4_000_000, 8_000_000),
    "audio_decoder": (8_000_000, 20_000_000),
    "temporal_alignment": (2_000_000, 5_000_000),
    "total": (25_000_000, 54_000_000),
}
DEFAULT_DIM = 32
_TWO_PI = 2.0 * math.pi


# ---------------------------------------------------------------------------
# 纯 torch 工具（确定性的「噪声」用黄金比例相位哈希，不用全局 RNG）
# ---------------------------------------------------------------------------
def _ctx(device: Any = None, dtype: Any = None) -> Tuple[torch.device, torch.dtype]:
    return (torch.device(device) if device is not None else torch.device("cpu"),
            dtype or torch.float32)


def _n_samples(duration: float, sample_rate: int) -> int:
    return max(1, int(round(float(duration) * float(sample_rate))))


def _noise(n: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    x = torch.arange(n, device=device, dtype=dtype) * 0.6180339887498949 + 0.5
    return 2.0 * torch.remainder(x, 1.0) - 1.0


def oscillate(
    t: torch.Tensor,
    freq: float,
    waveform: str = "sine",
    phase: float = 0.0,
    n_harmonics: int = 6,
) -> torch.Tensor:
    """确定性振荡器：sine / noise / harmonic / triangle / square。"""
    w = waveform.lower()
    if w == "noise":
        return _noise(t.numel(), t.device, t.dtype)
    ang = _TWO_PI * float(freq) * t + float(phase)
    if w == "harmonic":
        h = max(1, int(n_harmonics))
        out = torch.zeros_like(t)
        norm = 0.0
        for k in range(1, h + 1):
            out = out + torch.sin(ang * k) / k
            norm += 1.0 / k
        return out / norm
    if w == "triangle":
        return (2.0 / math.pi) * torch.asin(torch.sin(ang))
    if w == "square":
        return torch.sign(torch.sin(ang))
    return torch.sin(ang)


def apply_envelope(
    wave: torch.Tensor,
    attack: float = 0.0,
    decay: float = 0.0,
    sustain: float = 1.0,
    release: float = 0.0,
    sample_rate: int = 16000,
) -> torch.Tensor:
    """ADSR 包络；全 0 时恒等。wave: [B, T] 或 [T]。"""
    n = wave.shape[-1]
    a, d, r = max(0, int(attack * sample_rate)), max(0, int(decay * sample_rate)), \
        max(0, int(release * sample_rate))
    if a == 0 and d == 0 and r == 0:
        return wave
    idx = torch.arange(n, device=wave.device, dtype=wave.dtype)
    body = torch.where(
        idx < a,
        idx / float(max(1, a)),
        torch.where(
            idx < a + d,
            1.0 - (1.0 - float(sustain)) * (idx - a) / float(max(1, d)),
            torch.full_like(idx, float(sustain)),
        ),
    )
    env = torch.where(idx >= n - r, body * (n - idx) / float(max(1, r)), body)
    if wave.dim() == 1:
        return wave * env
    return wave * env.unsqueeze(0)


def lowpass(wave: torch.Tensor, cutoff: float, sample_rate: int, taps: int = 32) -> torch.Tensor:
    """一阶指数核 FIR 低通（可微），wave: [B, T]。cutoff<=0 或 >=Nyquist 时恒等。"""
    cutoff = float(cutoff)
    if cutoff <= 0.0 or cutoff >= float(sample_rate) / 2.0:
        return wave
    n = wave.shape[-1]
    length = min(2 * int(taps) + 1, n)
    k = torch.arange(length, device=wave.device, dtype=wave.dtype)
    kernel = torch.exp(-_TWO_PI * cutoff * k / float(sample_rate))
    kernel = kernel / kernel.sum().clamp_min(1e-12)
    x = wave if wave.dim() == 2 else wave.unsqueeze(0)
    y = F.conv1d(x.unsqueeze(1), kernel.view(1, 1, -1), padding=length - 1)[..., :n]
    return y.reshape(n) if wave.dim() == 1 else y


def _fit(wave: torch.Tensor, n: int) -> torch.Tensor:
    """把 [B,T] 波形裁/补到 n 个采样点。"""
    cur = wave.shape[-1]
    if cur == n:
        return wave
    if cur > n:
        return wave[..., :n]
    pad = torch.zeros(*wave.shape[:-1], n - cur, device=wave.device, dtype=wave.dtype)
    return torch.cat([wave, pad], dim=-1)


def _zero_last(module: nn.Module) -> None:
    """最后一层零初始化：接入时残差为 0，不改老输出。"""
    last = None
    for child in module.modules():
        if isinstance(child, (nn.Linear, nn.Conv1d)):
            last = child
    if last is not None:
        nn.init.zeros_(last.weight)
        if last.bias is not None:
            nn.init.zeros_(last.bias)


def _field(obj: Any, name: str, default: Any) -> Any:
    if isinstance(obj, Mapping):
        return obj.get(name, default)
    return getattr(obj, name, default)


@dataclass
class WaveformSpec:
    """程序合成的声源规格（可编辑、可追踪）。"""

    freq: float = 220.0
    duration: float = 0.25
    waveform: str = "sine"
    amplitude: float = 1.0
    phase: float = 0.0
    n_harmonics: int = 6
    attack: float = 0.0
    decay: float = 0.0
    sustain: float = 1.0
    release: float = 0.0
    cutoff: float = 0.0
    sample_rate: int = 16000


@dataclass
class NoteEvent:
    """节拍/音符结构（秒制 onset/duration，freq Hz，velocity [0,1]）。"""

    onset: float
    duration: float
    freq: float
    velocity: float
    degree: int = 0


@dataclass
class AlignmentResult:
    """TemporalAudioController 对齐结果（归一化时间）。"""

    adjusted_onsets: Tuple[float, ...] = ()
    align_errors: Tuple[float, ...] = ()
    matched_ids: Tuple[str, ...] = ()
    sync_group: str = ""
    drift: float = 0.0


# ---------------------------------------------------------------------------
# 1. Oscillator & Waveform Unit —— 程序合成
# ---------------------------------------------------------------------------
class OscillatorWaveform(nn.Module):
    """正弦 / 噪声 / 谐波 / 波表 + ADSR 包络 + 低通滤波；无学习参数。"""

    mechanism = MECHANISM_PROGRAM

    def __init__(self, n_harmonics: int = 6, filter_taps: int = 32) -> None:
        super().__init__()
        self.n_harmonics = max(1, int(n_harmonics))
        self.filter_taps = max(1, int(filter_taps))

    def forward(
        self,
        freq: float = 220.0,
        duration: float = 0.25,
        sample_rate: int = 16000,
        waveform: str = "sine",
        amplitude: float = 1.0,
        phase: float = 0.0,
        n_harmonics: Optional[int] = None,
        attack: float = 0.0,
        decay: float = 0.0,
        sustain: float = 1.0,
        release: float = 0.0,
        cutoff: float = 0.0,
        batch_size: int = 1,
        device: Any = None,
        dtype: Any = None,
        spec: Optional[WaveformSpec] = None,
    ) -> torch.Tensor:
        if spec is not None:
            freq, duration, waveform = spec.freq, spec.duration, spec.waveform
            amplitude, phase = spec.amplitude, spec.phase
            n_harmonics = spec.n_harmonics
            attack, decay, sustain, release = spec.attack, spec.decay, spec.sustain, spec.release
            cutoff, sample_rate = spec.cutoff, spec.sample_rate
        dev, dt = _ctx(device, dtype)
        n = _n_samples(duration, sample_rate)
        t = torch.arange(n, device=dev, dtype=dt) / float(sample_rate)
        h = self.n_harmonics if n_harmonics is None else int(n_harmonics)
        wave = oscillate(t, freq, waveform, phase, h)
        wave = apply_envelope(wave, attack, decay, sustain, release, sample_rate)
        wave = wave * float(amplitude)
        if cutoff > 0.0:
            wave = lowpass(wave, cutoff, sample_rate, self.filter_taps)
        return wave.unsqueeze(0).expand(int(batch_size), -1).contiguous()

    def render(self, spec: WaveformSpec, batch_size: int = 1,
               device: Any = None, dtype: Any = None) -> torch.Tensor:
        return self(spec=spec, batch_size=batch_size, device=device, dtype=dtype)

    # 细粒度可调用部件
    def sine(self, freq: float, duration: float, sample_rate: int = 16000,
             **kwargs: Any) -> torch.Tensor:
        return self(freq=freq, duration=duration, sample_rate=sample_rate,
                    waveform="sine", **kwargs)

    def noise(self, duration: float, sample_rate: int = 16000,
              **kwargs: Any) -> torch.Tensor:
        return self(duration=duration, sample_rate=sample_rate, waveform="noise", **kwargs)

    def harmonic(self, freq: float, duration: float, sample_rate: int = 16000,
                 **kwargs: Any) -> torch.Tensor:
        return self(freq=freq, duration=duration, sample_rate=sample_rate,
                    waveform="harmonic", **kwargs)


# ---------------------------------------------------------------------------
# 2. Acoustic Event Synthesizer —— 程序合成 + 学习型音色
# ---------------------------------------------------------------------------
_EVENT_KINDS = ("footstep", "collision", "mechanical", "ambience")


def _event_kind(event: Any) -> str:
    explicit = str(_field(event, "kind", ""))
    if explicit in _EVENT_KINDS:
        return explicit
    text = f"{_field(event, 'event_type', '')} {_field(event, 'event', '')} {_field(event, 'source', '')}".lower()
    if any(k in text for k in ("step", "walk", "foot", "跑", "走")):
        return "footstep"
    if any(k in text for k in ("collide", "impact", "hit", "push", "撞", "碰")):
        return "collision"
    if any(k in text for k in ("machine", "engine", "gear", "motor", "机械")):
        return "mechanical"
    return "ambience"


class AcousticEventSynth(nn.Module):
    """脚步 / 碰撞 / 机械 / 环境声：程序合成主体 + 零初始化学习型音色残差。"""

    mechanism = "hybrid"  # program_synthesis + learned_generation

    def __init__(self, dim: int = DEFAULT_DIM) -> None:
        super().__init__()
        self.oscillator = OscillatorWaveform()
        self.color_head = nn.Sequential(
            nn.Linear(4, int(dim)), nn.Tanh(), nn.Linear(int(dim), 1)
        )
        _zero_last(self.color_head)  # 初始 color == 1，纯程序合成输出

    def render_kind(
        self,
        kind: str,
        duration: float,
        sample_rate: int = 16000,
        device: Any = None,
        dtype: Any = None,
    ) -> torch.Tensor:
        dev, dt = _ctx(device, dtype)
        n = _n_samples(duration, sample_rate)
        t = torch.arange(n, device=dev, dtype=dt) / float(sample_rate)
        if kind == "footstep":
            body = oscillate(t, 62.0, "sine") * torch.exp(-t * 26.0)
            click = oscillate(t, 0.0, "noise") * torch.exp(-t * 55.0)
            wave = 0.65 * body + 0.45 * click
        elif kind == "collision":
            ring = (torch.sin(_TWO_PI * 185.0 * t)
                    + 0.45 * torch.sin(_TWO_PI * 437.0 * t)) * torch.exp(-t * 14.0)
            wave = 0.6 * ring + 0.4 * _noise(n, dev, dt) * torch.exp(-t * 24.0)
        elif kind == "mechanical":
            harmonics = sum(
                torch.sin(_TWO_PI * (55.0 * k) * t) / k for k in range(1, 5)
            )
            wave = harmonics * (1.0 + 0.2 * torch.sin(_TWO_PI * 6.0 * t)) * torch.exp(-t * 2.5)
        else:  # ambience
            wave = lowpass(_noise(n, dev, dt), 900.0, sample_rate)
            wave = wave * (1.0 - torch.exp(-t * 5.0)) * torch.exp(-t * 0.8)
        return _fit(wave.unsqueeze(0), n).squeeze(0)

    def forward(
        self,
        events: Optional[Sequence[Any]] = None,
        total_duration: float = 1.0,
        sample_rate: int = 16000,
        batch_size: int = 1,
        device: Any = None,
        dtype: Any = None,
        timeline: Optional[AudioSync] = None,
    ) -> torch.Tensor:
        dev, dt = _ctx(device, dtype)
        if timeline is not None:
            total_duration = float(_field(timeline, "duration", total_duration))
        n = _n_samples(total_duration, sample_rate)
        buf = torch.zeros(int(batch_size), n, device=dev, dtype=dt)
        for event in (events or ()):
            kind = _event_kind(event)
            onset = min(1.0, max(0.0, float(_field(event, "onset", 0.0))))
            dur = max(0.01, float(_field(event, "duration", 0.1)))
            intensity = float(_field(event, "intensity", 1.0))
            start = min(n, int(round(onset * n)))
            length = min(n - start, _n_samples(min(dur, total_duration), sample_rate))
            if length <= 0:
                continue
            wave = self.render_kind(kind, length / float(sample_rate), sample_rate, dev, dt)[:length]
            row = [onset, dur / max(total_duration, 1e-6), intensity,
                   float(_EVENT_KINDS.index(kind)) / float(len(_EVENT_KINDS))]
            cond = torch.tensor([list(row) for _ in range(int(batch_size))],
                                device=dev, dtype=dt)
            color = 1.0 + self.color_head(cond).squeeze(-1)  # [B]，零初始化 -> 1
            buf[:, start:start + length] += wave.unsqueeze(0) * color.unsqueeze(-1)
        return buf


# ---------------------------------------------------------------------------
# 3. Rhythm & Music Generator —— 学习型生成（基础节拍确定性可听 + 零初始化微调）
# ---------------------------------------------------------------------------
_KEY_BASE = {"C": 261.626, "D": 293.665, "E": 329.628, "F": 349.228,
             "G": 391.995, "A": 440.0, "B": 493.883}
_SCALE_SEMITONES = (0, 2, 4, 5, 7, 9, 11)
_DEGREE_PATTERN = (0, 4, 2, 5, 3, 6, 1, 4)


class RhythmMusicGen(nn.Module):
    """节拍 / 音符 / 和弦 / 旋律：结构程序确定性给出，velocity 由零初始化小头微调。"""

    mechanism = MECHANISM_LEARNED

    def __init__(self, dim: int = DEFAULT_DIM) -> None:
        super().__init__()
        self.velocity_head = nn.Sequential(
            nn.Linear(5, int(dim)), nn.Tanh(), nn.Linear(int(dim), 8)
        )
        _zero_last(self.velocity_head)

    def generate_events(
        self,
        tempo: float = 120.0,
        duration: float = 1.0,
        style: str = "ambient",
        mood: str = "neutral",
        intensity: float = 0.5,
        key: str = "C",
        sample_rate: int = 16000,
        device: Any = None,
        dtype: Any = None,
    ) -> List[NoteEvent]:
        dev, dt = _ctx(device, dtype)
        beat = 60.0 / max(1.0, float(tempo))
        n = max(1, int(float(duration) / beat))
        root = _KEY_BASE.get(str(key)[:1].upper(), 261.626)
        if len(str(key)) > 1 and str(key)[1] == "#":
            root *= 2.0 ** (1.0 / 12.0)
        style_code = {"ambient": 0, "rhythmic": 1, "environment": 2, "cinematic": 3}.get(
            str(style).lower(), 0)
        mood_code = {"neutral": 0, "bright": 1, "dark": 2}.get(str(mood).lower(), 0)
        cond = torch.tensor([[tempo / 240.0, intensity, style_code / 4.0,
                              mood_code / 4.0, duration / 10.0]], device=dev, dtype=dt)
        residual = self.velocity_head(cond).squeeze(0)  # [8]，零初始化 -> 0
        notes: List[NoteEvent] = []
        for i in range(n):
            degree = _DEGREE_PATTERN[i % len(_DEGREE_PATTERN)]
            semitone = _SCALE_SEMITONES[degree % len(_SCALE_SEMITONES)]
            freq = root * (2.0 ** (semitone / 12.0))
            velocity = float(intensity) * (0.7 if i % 4 else 1.0)
            if i < residual.numel():
                velocity += float(residual[i].detach().cpu())
            notes.append(NoteEvent(
                onset=i * beat,
                duration=beat * 0.85,
                freq=freq,
                velocity=min(1.0, max(0.0, velocity)),
                degree=degree,
            ))
        return notes

    def render_notes(
        self,
        notes: Sequence[NoteEvent],
        duration: float,
        sample_rate: int = 16000,
        batch_size: int = 1,
        device: Any = None,
        dtype: Any = None,
    ) -> torch.Tensor:
        dev, dt = _ctx(device, dtype)
        n = _n_samples(duration, sample_rate)
        buf = torch.zeros(int(batch_size), n, device=dev, dtype=dt)
        for note in notes:
            start = min(n, int(round(float(note.onset) * sample_rate)))
            length = min(n - start, _n_samples(float(note.duration), sample_rate))
            if length <= 0:
                continue
            t = torch.arange(length, device=dev, dtype=dt) / float(sample_rate)
            tone = torch.sin(_TWO_PI * float(note.freq) * t)
            tone = tone + 0.3 * torch.sin(_TWO_PI * float(note.freq) * 0.5 * t)
            env = (1.0 - torch.exp(-t * 90.0)) * torch.exp(-t * 6.0)
            buf[:, start:start + length] += (tone * env * float(note.velocity)).unsqueeze(0)
        return buf

    def forward(
        self,
        tempo: float = 120.0,
        duration: float = 1.0,
        sample_rate: int = 16000,
        style: str = "ambient",
        mood: str = "neutral",
        intensity: float = 0.5,
        key: str = "C",
        batch_size: int = 1,
        device: Any = None,
        dtype: Any = None,
    ) -> torch.Tensor:
        notes = self.generate_events(tempo, duration, style, mood, intensity, key,
                                     sample_rate, device, dtype)
        return self.render_notes(notes, duration, sample_rate, batch_size, device, dtype)


# ---------------------------------------------------------------------------
# 4. Audio Texture Generator —— 学习型生成（频谱纹理）
# ---------------------------------------------------------------------------
class AudioTextureGen(nn.Module):
    """音色 / 频谱纹理：确定性基底 + 零初始化频谱系数残差。"""

    mechanism = MECHANISM_LEARNED

    def __init__(self, feature_dim: int = 8, dim: int = DEFAULT_DIM, n_bands: int = 4) -> None:
        super().__init__()
        self.feature_dim = int(feature_dim)
        self.n_bands = max(1, int(n_bands))
        self.spec_head = nn.Sequential(
            nn.Linear(self.feature_dim, int(dim)),
            nn.Tanh(),
            nn.Linear(int(dim), self.n_bands),
        )
        _zero_last(self.spec_head)

    def spectral_texture(self, features: torch.Tensor) -> torch.Tensor:
        """内部频谱表示 [B, n_bands]；零初始化时只有确定性基底。"""
        base = torch.linspace(1.0, 0.5, self.n_bands,
                              device=features.device, dtype=features.dtype)
        return base.unsqueeze(0).expand(features.shape[0], -1) + self.spec_head(features)

    def forward(
        self,
        features: Optional[torch.Tensor] = None,
        duration: float = 1.0,
        sample_rate: int = 16000,
        texture: str = "noise_bed",
        batch_size: int = 1,
        device: Any = None,
        dtype: Any = None,
    ) -> torch.Tensor:
        dev, dt = _ctx(device, dtype)
        b = int(batch_size) if features is None else features.shape[0]
        if features is None:
            features = torch.zeros(b, self.feature_dim, device=dev, dtype=dt)
        features = features.to(device=dev, dtype=dt)
        n = _n_samples(duration, sample_rate)
        t = torch.arange(n, device=dev, dtype=dt) / float(sample_rate)
        coeffs = self.spectral_texture(features)  # [B,K]
        noise = _noise(n, dev, dt)
        y = torch.zeros(b, n, device=dev, dtype=dt)
        for k in range(self.n_bands):
            freq = 110.0 * (k + 1)
            if texture == "spectral":
                band = torch.sin(_TWO_PI * freq * t + float(k))
            elif texture == "grain":
                band = noise * (0.5 + 0.5 * torch.sin(_TWO_PI * (3.0 + 7.0 * k) * t))
            else:
                band = lowpass(noise, 220.0 * (k + 1), sample_rate)
            y = y + coeffs[:, k:k + 1] * band.unsqueeze(0)
        return y / float(self.n_bands)


# ---------------------------------------------------------------------------
# 5. Temporal Audio Controller —— 轻量时序 / 音视频同步
# ---------------------------------------------------------------------------
class TemporalAudioController(nn.Module):
    """事件对齐、视频同步、时间轴控制；学习版微移位零初始化。"""

    mechanism = "temporal_computation"

    def __init__(self, dim: int = DEFAULT_DIM) -> None:
        super().__init__()
        self.shift_head = nn.Sequential(nn.Linear(4, int(dim)), nn.Tanh(), nn.Linear(int(dim), 1))
        _zero_last(self.shift_head)

    def forward(
        self,
        audio_events: Sequence[Any],
        video_events: Sequence[Any],
        timeline: Optional[AudioSync] = None,
        tolerance: Optional[float] = None,
        device: Any = None,
        dtype: Any = None,
    ) -> AlignmentResult:
        dev, dt = _ctx(device, dtype)
        tol = (float(tolerance) if tolerance is not None
               else float(_field(timeline, "tolerance", 1e-3)))
        sync_group = str(_field(timeline, "sync_group", "") or "")
        vmap: Dict[Tuple[str, str], float] = {}
        for v in (video_events or ()):
            key = (str(_field(v, "sync_group", "")), str(_field(v, "event_type", "")))
            vmap.setdefault(key, float(_field(v, "onset", 0.0)))
            name = str(_field(v, "event", "") or _field(v, "name", ""))
            if name:
                vmap.setdefault(("", name), float(_field(v, "onset", 0.0)))
        adjusted: List[float] = []
        errors: List[float] = []
        matched: List[str] = []
        drift_sum = 0.0
        for a in (audio_events or ()):
            a_on = float(_field(a, "onset", 0.0))
            key = (str(_field(a, "sync_group", "")), str(_field(a, "event_type", "")))
            name = str(_field(a, "event", "") or _field(a, "name", ""))
            v_on = vmap.get(key, vmap.get(("", name), None))
            if v_on is None:
                adjusted.append(a_on)
                errors.append(0.0)
                matched.append("")
                continue
            err = abs(a_on - v_on)
            conf = float(_field(a, "intensity", 1.0))
            cond = torch.tensor([[err, a_on, v_on, conf]], device=dev, dtype=dt)
            delta = self.shift_head(cond).squeeze(-1)  # 零初始化 -> 0
            # 匹配即对齐到视频时间轴；tolerance 只决定是否叠加微调残差
            value = v_on + (float(delta.detach().cpu()) if err <= tol else 0.0)
            matched.append(name)
            adjusted.append(value)
            errors.append(err)
            drift_sum += a_on - v_on
        n_audio = max(1, len(adjusted))
        return AlignmentResult(
            adjusted_onsets=tuple(adjusted),
            align_errors=tuple(errors),
            matched_ids=tuple(matched),
            sync_group=sync_group,
            drift=drift_sum / n_audio,
        )

    @staticmethod
    def apply_time_warp(waveform: torch.Tensor, speed: float) -> torch.Tensor:
        """线性插值变速；speed>1 变短，speed<1 变长。"""
        speed = max(1e-3, float(speed))
        n = max(1, int(round(waveform.shape[-1] / speed)))
        x = waveform if waveform.dim() == 2 else waveform.unsqueeze(0)
        return F.interpolate(x.unsqueeze(1), size=n, mode="linear",
                             align_corners=False).squeeze(1)

    @staticmethod
    def sync_offset(waveform: torch.Tensor, offset_seconds: float,
                    sample_rate: int = 16000) -> torch.Tensor:
        """按秒平移（正=延后），空位补零。"""
        shift = int(round(float(offset_seconds) * float(sample_rate)))
        n = waveform.shape[-1]
        if shift == 0:
            return waveform
        if abs(shift) >= n:
            return torch.zeros_like(waveform)
        x = waveform if waveform.dim() == 2 else waveform.unsqueeze(0)
        pad = torch.zeros(x.shape[0], abs(shift), device=x.device, dtype=x.dtype)
        y = torch.cat([pad, x], dim=-1)[..., :n] if shift > 0 \
            else torch.cat([x, pad], dim=-1)[..., -n:]
        return y

    @staticmethod
    def video_sync(video_time: float, audio_time: float) -> float:
        """返回 audio - video 漂移（秒）；0 为同步。"""
        return float(audio_time) - float(video_time)

    def align(self, audio_events: Sequence[Any], video_events: Sequence[Any],
              timeline: Optional[AudioSync] = None) -> AlignmentResult:
        return self(audio_events, video_events, timeline)


# ---------------------------------------------------------------------------
# 6. Audio Decoder —— 神经解码（内部表示 -> 波形）
# ---------------------------------------------------------------------------
class AudioDecoder(nn.Module):
    """上采样 + 零初始化残差卷积；初始等价于确定性上采样解码。"""

    mechanism = MECHANISM_NEURAL

    def __init__(self, feature_dim: int = DEFAULT_DIM, upsample_factor: int = 8,
                 kernel_size: int = 3) -> None:
        super().__init__()
        self.feature_dim = int(feature_dim)
        self.upsample_factor = max(1, int(upsample_factor))
        self.residual = nn.Conv1d(1, 1, int(kernel_size), padding=int(kernel_size) // 2)
        _zero_last(self.residual)

    def encode(self, waveform: torch.Tensor, factor: Optional[int] = None,
               feature_dim: Optional[int] = None) -> torch.Tensor:
        """[B,T] -> [B,T',D] 内部表示（池化 + 特征维复制）。"""
        f = int(factor or self.upsample_factor)
        d = int(feature_dim or self.feature_dim)
        x = waveform if waveform.dim() == 2 else waveform.unsqueeze(0)
        pooled = F.avg_pool1d(x.unsqueeze(1), kernel_size=f, stride=f, ceil_mode=True)
        t = pooled.shape[-1]
        return pooled.squeeze(1).unsqueeze(1).expand(-1, d, -1).transpose(1, 2).contiguous()

    def forward(self, latent: torch.Tensor, sample_rate: int = 16000,
                upsample_factor: Optional[int] = None) -> torch.Tensor:
        """[B,T',D] -> [B,T]；T = T' * factor。"""
        f = int(upsample_factor or self.upsample_factor)
        x = latent.mean(dim=-1) if latent.dim() == 3 else latent
        if x.dim() == 1:
            x = x.unsqueeze(0)
        t = x.shape[-1]
        up = F.interpolate(x.unsqueeze(1), size=max(1, t * f), mode="linear",
                           align_corners=False)
        return (up + self.residual(up)).squeeze(1)


# ---------------------------------------------------------------------------
# 原生引擎：把六模块编排成一条默认可工作的 native 路径
# ---------------------------------------------------------------------------
class NativeAudioEngine(nn.Module):
    """Native-First 引擎：无外部模型也能产出真实波形。

    默认 texture_level=0 / use_decoder=False，保证渐进式接入时输出不被改变。
    """

    def __init__(self, dim: int = DEFAULT_DIM, sample_rate: int = 16000) -> None:
        super().__init__()
        self.oscillator = OscillatorWaveform()
        self.acoustic = AcousticEventSynth(dim=dim)
        self.rhythm = RhythmMusicGen(dim=dim)
        self.texture = AudioTextureGen(dim=dim)
        self.temporal = TemporalAudioController(dim=dim)
        self.decoder = AudioDecoder(feature_dim=dim)
        self.sample_rate = int(sample_rate)

    def forward(
        self,
        program: AudioProgram,
        sample_rate: Optional[int] = None,
        batch_size: int = 1,
        device: Any = None,
        dtype: Any = None,
        texture_level: float = 0.0,
        use_decoder: bool = False,
    ) -> torch.Tensor:
        sr = int(sample_rate or self.sample_rate)
        dev, dt = _ctx(device, dtype)
        duration = float(program.sync.duration or program.music.duration)
        n = _n_samples(duration, sr)
        music = self.rhythm(
            tempo=program.music.tempo, duration=duration, sample_rate=sr,
            style=program.music.style, mood=program.music.mood,
            intensity=program.music.intensity, key=program.music.key,
            batch_size=batch_size, device=dev, dtype=dt,
        )
        events = self.acoustic(
            program.sound_events, total_duration=duration, sample_rate=sr,
            batch_size=batch_size, device=dev, dtype=dt, timeline=program.sync,
        )
        wave = _fit(music + events, n)
        if float(texture_level) != 0.0:
            tex = self.texture(duration=duration, sample_rate=sr,
                               batch_size=batch_size, device=dev, dtype=dt)
            wave = wave + float(texture_level) * _fit(tex, n)
        if use_decoder:
            latent = self.decoder.encode(wave)
            wave = _fit(self.decoder(latent), n)
        return wave

    def render(self, program: AudioProgram, **kwargs: Any) -> torch.Tensor:
        return self(program, **kwargs)

    def decode_latent(self, latent: torch.Tensor, sample_rate: Optional[int] = None) -> torch.Tensor:
        return self.decoder(latent, sample_rate=int(sample_rate or self.sample_rate))


def parameter_count(module: nn.Module) -> int:
    """统计可训练参数量（设计预算对照工具，非实测性能）。"""
    return sum(p.numel() for p in module.parameters())
