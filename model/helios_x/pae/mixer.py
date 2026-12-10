"""Audio Alignment & Mixer（HELIOS-X HX4 / PAE，修订文档 §1 底部汇合点）。

能力：视频同步、事件对齐、混音、音量曲线、时间轴控制。
输入/输出波形统一 [B, T]（channels=2 时 [B, 2, T]）；纯 torch，无第三方音频库。
默认不接入任何生产链路；对齐器来自 native.py 的 TemporalAudioController。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, List, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F

from .native import AlignmentResult, TemporalAudioController, _fit, _n_samples

__all__ = ["VolumeCurve", "MixTrack", "AudioMixer"]


@dataclass
class VolumeCurve:
    """归一化时间 -> 增益的分段线性音量曲线（纯函数，无参数）。"""

    points: Tuple[Tuple[float, float], ...] = ((0.0, 1.0), (1.0, 1.0))

    def __post_init__(self) -> None:
        pts = [(float(t), float(g)) for t, g in self.points]
        self.points = tuple(sorted(pts, key=lambda p: p[0]))

    @classmethod
    def fade_in_out(cls, fade_in: float = 0.1, fade_out: float = 0.1,
                    peak: float = 1.0) -> "VolumeCurve":
        fi = min(0.5, max(0.0, float(fade_in)))
        fo = min(0.5, max(0.0, float(fade_out)))
        return cls(((0.0, 0.0), (fi, float(peak)),
                    (1.0 - fo, float(peak)), (1.0, 0.0)))

    def gain_at(self, t: float) -> float:
        t = float(t)
        pts = self.points
        if t <= pts[0][0]:
            return pts[0][1]
        if t >= pts[-1][0]:
            return pts[-1][1]
        for (t0, g0), (t1, g1) in zip(pts[:-1], pts[1:]):
            if t0 <= t <= t1:
                span = max(1e-12, t1 - t0)
                return g0 + (g1 - g0) * (t - t0) / span
        return pts[-1][1]

    def gains(self, duration: float, sample_rate: int = 16000,
              device: Any = None, dtype: Any = None) -> torch.Tensor:
        """[T] 逐采样点增益。"""
        n = _n_samples(duration, sample_rate)
        dt = dtype or torch.float32
        t = torch.arange(n, device=device, dtype=dt) / float(max(1e-9, n - 1))
        out = torch.zeros_like(t)
        for (t0, g0), (t1, g1) in zip(self.points[:-1], self.points[1:]):
            span = max(1e-12, t1 - t0)
            val = float(g0) + (float(g1) - float(g0)) * (t - float(t0)) / span
            lo = torch.tensor(float(t0), device=device, dtype=dt)
            out = torch.where((t >= lo) & (t <= float(t1)), val, out)
        # 覆盖首点之前与末点之后的常量区间
        out = torch.where(t < float(self.points[0][0]),
                          torch.full_like(t, self.points[0][1]), out)
        out = torch.where(t > float(self.points[-1][0]),
                          torch.full_like(t, self.points[-1][1]), out)
        return out


@dataclass
class MixTrack:
    """一条可混音轨道：onset 为归一化 [0,1]，gain 为线性增益，pan∈[-1,1]。"""

    name: str
    waveform: torch.Tensor
    onset: float = 0.0
    gain: float = 1.0
    pan: float = 0.0
    sync_group: str = ""
    muted: bool = False

    def __post_init__(self) -> None:
        self.name = str(self.name)
        self.onset = float(self.onset)
        self.gain = float(self.gain)
        self.pan = min(1.0, max(-1.0, float(self.pan)))
        self.sync_group = str(self.sync_group)
        self.muted = bool(self.muted)


class AudioMixer:
    """把 native/external 轨道按统一时间轴对齐、加音量曲线并混音。"""

    def __init__(
        self,
        sample_rate: int = 16000,
        volume_curve: Optional[VolumeCurve] = None,
        aligner: Optional[TemporalAudioController] = None,
    ) -> None:
        self.sample_rate = int(sample_rate)
        self.volume_curve = volume_curve or VolumeCurve()
        self.aligner = aligner or TemporalAudioController()
        self.tracks: List[MixTrack] = []

    # ---------- 轨道管理 ----------
    def add_track(self, name: str, waveform: torch.Tensor, onset: float = 0.0,
                  gain: float = 1.0, pan: float = 0.0,
                  sync_group: str = "", muted: bool = False) -> MixTrack:
        track = MixTrack(name=name, waveform=waveform, onset=onset, gain=gain,
                         pan=pan, sync_group=sync_group, muted=muted)
        self.tracks.append(track)
        return track

    def clear(self) -> None:
        self.tracks.clear()

    def set_volume_curve(self, curve: VolumeCurve) -> "AudioMixer":
        self.volume_curve = curve
        return self

    # ---------- 时间轴控制 ----------
    def align_to_video(
        self,
        video_events: Sequence[Any],
        timeline: Any = None,
        tracks: Optional[Sequence[MixTrack]] = None,
        tolerance: Optional[float] = None,
    ) -> List[MixTrack]:
        """按视频事件/同步组把轨道 onset 对齐；返回新轨道列表，不改原对象。"""
        source = list(self.tracks if tracks is None else tracks)
        audio_events = [
            {"event": t.name, "event_type": t.sync_group or t.name,
             "onset": t.onset, "sync_group": t.sync_group, "intensity": t.gain}
            for t in source
        ]
        from dataclasses import replace as _replace
        result: List[MixTrack] = []
        aligned = self.aligner(audio_events, video_events, timeline=timeline,
                               tolerance=tolerance)
        for idx, track in enumerate(source):
            onset = aligned.adjusted_onsets[idx] if idx < len(aligned.adjusted_onsets) else track.onset
            result.append(_replace(track, onset=onset))
        return result

    def align_to_timeline(self, video_events: Sequence[Any], timeline: Any = None) -> List[MixTrack]:
        return self.align_to_video(video_events, timeline)

    def alignment_report(self, audio_events: Sequence[Any],
                         video_events: Sequence[Any], timeline: Any = None) -> AlignmentResult:
        """只取对齐报告，不改轨道。"""
        return self.aligner(audio_events, video_events, timeline=timeline)

    @staticmethod
    def crop(waveform: torch.Tensor, start: float, end: float,
             sample_rate: int = 16000) -> torch.Tensor:
        a = max(0, int(round(float(start) * float(sample_rate))))
        b = max(a, int(round(float(end) * float(sample_rate))))
        return waveform[..., a:b]

    @staticmethod
    def time_stretch(waveform: torch.Tensor, speed: float) -> torch.Tensor:
        return TemporalAudioController.apply_time_warp(waveform, speed)

    @staticmethod
    def sync_offset(waveform: torch.Tensor, offset_seconds: float,
                    sample_rate: int = 16000) -> torch.Tensor:
        return TemporalAudioController.sync_offset(waveform, offset_seconds, sample_rate)

    # ---------- 混音 ----------
    def mix(
        self,
        total_duration: Optional[float] = None,
        sample_rate: Optional[int] = None,
        batch_size: int = 1,
        device: Any = None,
        dtype: Any = None,
        channels: int = 1,
        normalize: bool = False,
        tracks: Optional[Sequence[MixTrack]] = None,
    ) -> torch.Tensor:
        sr = int(sample_rate or self.sample_rate)
        dt = dtype or torch.float32
        dev = torch.device(device) if device is not None else torch.device("cpu")
        source = [t for t in (list(self.tracks) if tracks is None else tracks) if not t.muted]
        ends = [float(t.onset) + t.waveform.shape[-1] / float(sr) for t in source]
        duration = float(total_duration) if total_duration is not None \
            else (max(ends) if ends else 1.0)
        duration = max(duration, max(ends) if ends else 0.0)
        n = _n_samples(duration, sr)
        c = 2 if int(channels) == 2 else 1
        shape = (int(batch_size), c, n) if c == 2 else (int(batch_size), n)
        buf = torch.zeros(*shape, device=dev, dtype=dt)
        if not source:
            return buf
        curve = self.volume_curve.gains(duration, sr, dev, dt)
        for track in source:
            w = track.waveform.to(device=dev, dtype=dt)
            if w.dim() == 1:
                w = w.unsqueeze(0)
            elif w.dim() == 3:
                w = w.mean(dim=1)
            start = min(n, max(0, int(round(float(track.onset) * duration * sr))))
            length = min(n - start, w.shape[-1])
            if length <= 0:
                continue
            seg = _fit(w[..., :length], length)
            gain = track.gain * curve[start:start + length]
            value = seg * gain.unsqueeze(0)
            if value.shape[0] == 1 and buf.shape[0] > 1:
                value = value.expand(buf.shape[0], -1)
            if c == 2:
                left = 1.0 - max(0.0, track.pan)
                right = 1.0 + min(0.0, track.pan)
                buf[:, 0, start:start + length] += value * left
                buf[:, 1, start:start + length] += value * right
            else:
                buf[:, start:start + length] += value
        if normalize:
            peak = buf.abs().amax()
            if float(peak) > 1e-12:
                buf = buf / peak
        return buf
