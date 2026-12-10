"""PAE · Video → Program head（路径 C：让主干画面真正驱动音频）。

补的是主干缺的那块能力：**把画面语义翻译成 AudioProgram 的微调**，
不是替主干生成波形，也不碰主干 forward。

输入：主干现成的 tap
  * `model._last_enc_feature`         [B, dim]  （enc 末端，train_staged.py:6512 已在读）
  * 或 `feature_pool[idx]`            [B, dim]  （sakiko.py:6065 起各层池化）

输出：新的 AudioProgram（dataclasses.replace），只改以下连续字段：
  * music.tempo / music.intensity
  * 每个 sound_event 的 onset / duration / intensity / pan

硬约束：
  * **零初始化**：两个 head 的最后一层 Linear 全零 → 初期 delta 全 0 → 输出与输入 Program
    逐字段相同（不是"接近"，是完全相同）。可先用它验证接入不改老输出。
  * 不改 scene / sync / version / event 集合 / 事件 id —— 只改数值字段。
  * 不改 PAE 的波形生成路径（native / external / mixer 全部照常）。
  * 回滚开关 PYRAGATE_PAE_VIDEO_COND=0 时 forward 直接返回原对象。
  * 不写 UEIR、不写主干、不写世界状态；import 无副作用。

用法（训练/采样循环侧，不进主干 forward）：
    head = Video2ProgramHead(dim=3072)
    prog = compiler.compile(ueir)
    prog2 = head(model._last_enc_feature, [prog])[0]
    wave = dual.render(program=prog2)
"""

from __future__ import annotations

import os
from dataclasses import replace
from typing import Any, List, Mapping, Optional, Sequence

import torch
import torch.nn as nn

from .program import AudioProgram

__all__ = ["Video2ProgramHead", "video_cond_enabled"]


def video_cond_enabled() -> bool:
    return str(os.environ.get("PYRAGATE_PAE_VIDEO_COND", "1")).strip().lower() \
        not in ("0", "false", "no", "off")


def _zero_last(module: nn.Module) -> None:
    last = None
    for child in module.modules():
        if isinstance(child, nn.Linear):
            last = child
    if last is not None:
        nn.init.zeros_(last.weight)
        if last.bias is not None:
            nn.init.zeros_(last.bias)


def _mlp(dim: int, hidden: int, out: int) -> nn.Sequential:
    m = nn.Sequential(nn.Linear(dim, hidden), nn.SiLU(), nn.Linear(hidden, out))
    _zero_last(m)
    return m


class Video2ProgramHead(nn.Module):
    """主干 enc 特征 → AudioProgram 连续字段微调。零初始化起步恒等。

    Args:
      dim: 主干 hidden 维度（生产 3072）
      hidden: 内部宽度（默认 256，约 1.6M 参数；512 约 3.3M）
      music_scale: tempo 最大相对变化（默认 0.25 → ±25%）
      intensity_scale: intensity 最大绝对变化（默认 0.3）
      event_scale: 事件 onset/duration 最大归一化变化（默认 0.05）
      pan_scale: 声像最大变化（默认 0.5）
    """

    def __init__(self, dim: int = 3072, hidden: int = 256,
                 music_scale: float = 0.25, intensity_scale: float = 0.3,
                 event_scale: float = 0.05, pan_scale: float = 0.5) -> None:
        super().__init__()
        self.dim = int(dim)
        self.music_scale = float(music_scale)
        self.intensity_scale = float(intensity_scale)
        self.event_scale = float(event_scale)
        self.pan_scale = float(pan_scale)
        # 2 = tempo(相对) / intensity(绝对)
        self.music_head = _mlp(self.dim, int(hidden), 2)
        # 4 = onset / duration / intensity / pan
        self.event_head = _mlp(self.dim, int(hidden), 4)
        self.enabled = bool(video_cond_enabled())

    def extra_repr(self) -> str:
        return (f"dim={self.dim} enabled={self.enabled} "
                f"music_scale={self.music_scale} event_scale={self.event_scale}")

    def forward(self, enc_feature: torch.Tensor,
                programs: Sequence[AudioProgram]) -> List[AudioProgram]:
        """enc_feature [B, dim]；programs 长度必须 == B。返回同长度新 Program 列表。"""
        if not self.enabled or len(programs) == 0:
            return list(programs)

        h = enc_feature
        if h.dim() == 1:
            h = h.unsqueeze(0)
        if h.dim() != 2 or h.shape[1] != self.dim:
            raise ValueError(f"enc_feature 期望 [B,{self.dim}]，得到 {tuple(h.shape)}")
        if h.shape[0] != len(programs):
            raise ValueError(
                f"batch 不一致: enc_feature B={h.shape[0]} programs={len(programs)}")

        out_dtype = h.dtype
        # 零初始化时 tanh(0)=0 → delta 全 0 → 逐字段恒等
        md = torch.tanh(self.music_head(h)).to(torch.float32)   # [B,2]
        ed = torch.tanh(self.event_head(h)).to(torch.float32)   # [B,4]

        result: List[AudioProgram] = []
        for b, prog in enumerate(programs):
            dt = float(md[b, 0].item()) * self.music_scale
            di = float(md[b, 1].item()) * self.intensity_scale
            do = float(ed[b, 0].item()) * self.event_scale
            dd = float(ed[b, 1].item()) * self.event_scale
            ei = float(ed[b, 2].item()) * self.intensity_scale
            dp = float(ed[b, 3].item()) * self.pan_scale

            # ★ 恒等短路：零初始化（所有 delta 恰为 0）时不写任何 provenance，
            #   也不 replace 子对象，保证输出 Program 与输入逐字段完全相同。
            #   provenance 也是"字段"——写一条 video_cond 记录就破坏了恒等承诺。
            if dt == 0.0 and di == 0.0 and do == 0.0 and dd == 0.0 \
                    and ei == 0.0 and dp == 0.0:
                result.append(replace(prog))
                continue

            new_tempo = max(1.0, prog.music.tempo * (1.0 + dt))
            new_int = min(1.0, max(0.0, prog.music.intensity + di))
            music = replace(prog.music, tempo=new_tempo, intensity=new_int)

            events = []
            for e in prog.sound_events:
                new_dur = max(0.0, e.duration * (1.0 + dd))
                new_onset = min(1.0, max(0.0, e.onset + do))
                events.append(replace(
                    e,
                    onset=new_onset,
                    duration=new_dur,
                    intensity=max(0.0, e.intensity + ei),
                    pan=min(1.0, max(-1.0, e.pan + dp)),
                ))

            prov = dict(prog.provenance)
            edits = list(prov.get("edits", []))
            edits.append({"action": "video_cond",
                          "music": [round(dt, 6), round(di, 6)],
                          "events": len(events)})
            prov["edits"] = edits
            prov["video_cond"] = {"enabled": True, "dim": self.dim}
            result.append(replace(prog, music=music,
                                  sound_events=tuple(events), provenance=prov))
        return result

    def apply_one(self, enc_feature: torch.Tensor, program: AudioProgram) -> AudioProgram:
        """单样本便捷入口。enc_feature 可为 [dim] 或 [1,dim]。"""
        return self.forward(enc_feature, [program])[0]

    def delta_stat(self, enc_feature: torch.Tensor) -> Mapping[str, float]:
        """诊断：返回当前 head 的原始 tanh 输出幅度（零初始化时应全 0）。便于验证恒等。"""
        h = enc_feature.unsqueeze(0) if enc_feature.dim() == 1 else enc_feature
        with torch.no_grad():
            md = torch.tanh(self.music_head(h)).float().abs().max().item()
            ed = torch.tanh(self.event_head(h)).float().abs().max().item()
        return {"music_max": md, "event_max": ed}
