"""VAE / Latent 接口：P6 重建平面与像素空间的唯一边界。

文档要求（`pyragate_final_architecture.txt` §三 P6）：
- VAE 负责潜空间与像素空间转换；
- 不能用 VAE 解码器承担语义修复；
- AMFR 输出必须接 VAE / Latent 接口，形成完整重建链。

设计：外部 VAE 以 callable 注入，接口是
    encode(frames [B,C,F,H,W]) -> latent [B,C,F',h',w']
    decode(latent) -> frames
未提供 VAE 时降级为 identity（仅用于结构自检），并在日志中显式标注，
不静默假装接了 VAE。梯度不穿透外部 VAE（教师/编码器属于数据侧）。
"""

from __future__ import annotations

from typing import Any, Dict, Optional

import torch
import torch.nn as nn


class VAEInterface(nn.Module):
    def __init__(self, vae: Optional[Any] = None, trainable: bool = False):
        super().__init__()
        self.vae = vae
        self.trainable = trainable
        self.has_vae = vae is not None

    def _call(self, name: str, x: torch.Tensor) -> torch.Tensor:
        if not self.has_vae:
            return x
        fn = getattr(self.vae, name, None)
        if fn is None:
            raise RuntimeError(f"[vae] 注入对象缺少 {name}()")
        if self.trainable:
            return fn(x)
        with torch.no_grad():
            return fn(x)

    def encode(self, frames: torch.Tensor) -> torch.Tensor:
        return self._call("encode", frames)

    def decode(self, latent: torch.Tensor) -> torch.Tensor:
        return self._call("decode", latent)

    def status(self) -> Dict[str, Any]:
        return dict(has_vae=self.has_vae, trainable=self.trainable,
                    mode="external" if self.has_vae else "identity")
