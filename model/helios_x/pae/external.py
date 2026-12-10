"""External Audio Path：统一能力协议（HELIOS-X HX4 / PAE，设计文档 §3）。

四模式：
  NATIVE       PAE 直接输出基础音效 / BGM（不加载任何外部模型）
  EXTERNAL     Audio Program -> 外部模型条件 -> 外部波形（缺失则回退 native）
  HYBRID       native 负责节奏/事件/时间/结构，external 负责高质量音色
  POSTPROCESS  native 负责同步/混音/音量曲线，external 只做后处理

External-Optional：外部模型是**非运行依赖**。loader 可注入；没有 loader 或
load() 返回 None 时所有模式都回退到 native 路径，绝不 import 第三方音频库。
Memory-Bounded：默认每次 render 后卸载（unload_after=True），也可用 with 语句
跨多次 render 保持加载并在退出时统一卸载。
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Any, Callable, Optional, Protocol, runtime_checkable

import torch

__all__ = [
    "ExternalMode", "ExternalAudioModel", "ExternalModelLoader",
    "NullLoader", "CallableLoader", "StaticLoader", "ExternalResult",
    "ExternalAudioPath",
]


class ExternalMode(str, Enum):
    """四模式枚举（值是稳定字符串，便于程序文本/配置序列化）。"""

    NATIVE = "native"
    EXTERNAL = "external"
    HYBRID = "hybrid"
    POSTPROCESS = "postprocess"

    @classmethod
    def coerce(cls, value: Any) -> "ExternalMode":
        if isinstance(value, cls):
            return value
        try:
            return cls(str(value).lower())
        except ValueError as exc:
            raise ValueError(f"未知 ExternalMode: {value!r}") from exc


@runtime_checkable
class ExternalAudioModel(Protocol):
    """外部模型的最小契约；PAE 只依赖这两个方法，不依赖任何具体库。"""

    def generate(self, program: Any, **kwargs: Any) -> Any:
        """Audio Program -> 波形（Tensor / 序列）。"""
        ...

    def postprocess(self, waveform: Any, **kwargs: Any) -> Any:
        """波形 -> 后处理波形（可选能力）。"""
        ...


@runtime_checkable
class ExternalModelLoader(Protocol):
    """按需加载/卸载的可注入 loader 协议。"""

    def load(self, spec: Any) -> Optional[ExternalAudioModel]:
        ...

    def unload(self, spec: Any) -> None:
        ...


class NullLoader:
    """默认 loader：永远没有外部模型，native 路径完全独立。"""

    def load(self, spec: Any = None) -> None:
        return None

    def unload(self, spec: Any = None) -> None:
        return None


class CallableLoader:
    """把一对 callable 适配成 ExternalModelLoader。"""

    def __init__(self, load_fn: Callable[[Any], Any],
                 unload_fn: Optional[Callable[[Any], None]] = None) -> None:
        self.load_fn = load_fn
        self.unload_fn = unload_fn

    def load(self, spec: Any = None) -> Optional[ExternalAudioModel]:
        return self.load_fn(spec)

    def unload(self, spec: Any = None) -> None:
        if self.unload_fn is not None:
            self.unload_fn(spec)


class StaticLoader:
    """测试/注入用：load 返回一个内存中的模型对象。"""

    def __init__(self, model: Any) -> None:
        self.model = model
        self.load_count = 0
        self.unload_count = 0

    def load(self, spec: Any = None) -> Any:
        self.load_count += 1
        return self.model

    def unload(self, spec: Any = None) -> None:
        self.unload_count += 1


@dataclass
class ExternalResult:
    """路径执行结果：波形 + 实际模式 + 是否真的用了外部模型。"""

    waveform: torch.Tensor
    mode: ExternalMode
    used_external: bool
    loaded: bool
    note: str = ""


class ExternalAudioPath:
    """Native / External / Hybrid / Postprocess 四模式统一执行器。"""

    def __init__(
        self,
        loader: Optional[ExternalModelLoader] = None,
        mode: Any = ExternalMode.NATIVE,
        model_spec: Any = None,
        sample_rate: int = 16000,
    ) -> None:
        self.loader: ExternalModelLoader = loader if loader is not None else NullLoader()
        self.mode = ExternalMode.coerce(mode)
        self.model_spec = model_spec
        self.sample_rate = int(sample_rate)
        self._model: Optional[ExternalAudioModel] = None

    # ---------- 模式与生命周期 ----------
    @property
    def mode(self) -> ExternalMode:
        return self._mode

    @mode.setter
    def mode(self, value: Any) -> None:
        self._mode = ExternalMode.coerce(value)

    def set_mode(self, mode: Any) -> "ExternalAudioPath":
        self.mode = mode
        return self

    def _acquire(self) -> Optional[ExternalAudioModel]:
        if self._model is None:
            try:
                self._model = self.loader.load(self.model_spec)
            except Exception:  # 外部模型不可用不能打断 native 路径
                self._model = None
        return self._model

    def _release(self) -> None:
        if self._model is not None:
            try:
                self.loader.unload(self.model_spec)
            finally:
                self._model = None

    def release(self) -> None:
        """卸载外部模型，释放显存。"""
        self._release()

    def available(self) -> bool:
        """探测外部模型是否可用；探测完立即卸载（不改变常驻显存）。"""
        ok = self._acquire() is not None
        self._release()
        return ok

    def __enter__(self) -> "ExternalAudioPath":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.release()

    # ---------- 波形归一化 ----------
    @staticmethod
    def _as_waveform(value: Any, like: torch.Tensor) -> torch.Tensor:
        if not isinstance(value, torch.Tensor):
            value = torch.as_tensor(value)
        if value.dim() == 1:
            value = value.unsqueeze(0)
        elif value.dim() > 2:
            value = value.reshape(value.shape[0], -1)
        value = value.to(device=like.device, dtype=like.dtype)
        n = like.shape[-1]
        if value.shape[-1] > n:
            value = value[..., :n]
        elif value.shape[-1] < n:
            pad = torch.zeros(value.shape[0], n - value.shape[-1],
                              device=value.device, dtype=value.dtype)
            value = torch.cat([value, pad], dim=-1)
        if value.shape[0] != like.shape[0]:
            value = value[:1].expand(like.shape[0], -1).contiguous()
        return value

    # ---------- 四模式执行 ----------
    def render(
        self,
        program: Any,
        native_renderer: Callable[[Any], torch.Tensor],
        sample_rate: Optional[int] = None,
        unload_after: bool = True,
        **kwargs: Any,
    ) -> ExternalResult:
        """按当前模式生成波形。

        native_renderer 是唯一必需的 native 入口（dual.py 注入），返回 [B,T]。
        外部模型缺失/异常一律回退 native；模式字段始终反映**请求**的模式。
        """
        sr = int(sample_rate or self.sample_rate)
        mode = self.mode
        native: Optional[torch.Tensor] = None
        used_external = False
        loaded = False
        note = ""
        try:
            if mode is ExternalMode.NATIVE:
                native = native_renderer(program)
                note = "native_only"
            elif mode is ExternalMode.EXTERNAL:
                model = self._acquire()
                if model is None:
                    native = native_renderer(program)
                    note = "external_unavailable_fallback_native"
                else:
                    native = self._as_waveform(model.generate(program, sample_rate=sr, **kwargs),
                                               native_renderer(program))
                    used_external = True
                    note = "external_generated"
            elif mode is ExternalMode.HYBRID:
                base = native_renderer(program)
                model = self._acquire()
                if model is None:
                    native = base
                    note = "hybrid_fallback_native"
                else:
                    ext = self._as_waveform(model.generate(program, sample_rate=sr, **kwargs), base)
                    native = base + ext
                    used_external = True
                    note = "hybrid_native_structure_external_timbre"
            else:  # POSTPROCESS
                base = native_renderer(program)
                model = self._acquire()
                if model is None or not hasattr(model, "postprocess"):
                    native = base
                    note = "postprocess_unavailable_identity"
                else:
                    native = self._as_waveform(model.postprocess(base, sample_rate=sr, **kwargs), base)
                    used_external = True
                    note = "external_postprocess"
        finally:
            loaded = self._model is not None
            if unload_after:
                self._release()
        assert native is not None  # 所有分支都赋值；仅用于类型收窄
        return ExternalResult(
            waveform=native,
            mode=mode,
            used_external=used_external,
            loaded=loaded,
            note=note,
        )
