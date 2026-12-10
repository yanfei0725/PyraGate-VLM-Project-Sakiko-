#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Structured Semantic Conditioning（方向 A，2026-12-07）。

把普通自然语言 prompt 转成固定字段的结构化条件：

    ENTITY:
      category: person
      identity: basketball player
    APPEARANCE:
      color: unspecified
      shape: unspecified
      surface: unspecified
    SPATIAL:
      object_count: 1
      foreground: true
    ACTION:
      dribble
    ORIGINAL_PROMPT:
      <原文>

设计纪律：
  - 只用确定性规则，不调用 VLM/LLM、不消耗 RNG、零新增模型参数；
  - 每个字段都尽量溯源到原文命中片段；没命中写 unspecified，不编造；
  - 结构化文本追加在原文之前，原文保留，避免规则漏抽时丢信息；
  - 训练离线缓存与采样端必须调用同一个 render()，保证同源。

默认开启；回滚：--no-structured-condition（训练缓存/采样两端都有）。
"""
from __future__ import annotations

import re
from dataclasses import dataclass, asdict
from typing import Dict, Iterable, Tuple

__all__ = ["StructuredPrompt", "parse_structured_prompt",
           "render_structured_prompt", "structured_prompt", "field_diff"]


# ---- 词典（英文为主；训练池 200/200 是英文，中文词表保留兼容）----
_CATEGORIES: Tuple[Tuple[str, Tuple[str, ...]], ...] = (
    ("person", ("person", "man", "woman", "player", "athlete", "gladiator",
                "人", "男子", "女子", "运动员", "角斗士")),
    ("animal", ("animal", "fox", "dog", "cat", "bird", "horse", "tiger",
                "动物", "狐狸", "狗", "猫", "鸟", "马", "老虎")),
    ("fruit", ("fruit", "apple", "banana", "orange", "水果", "苹果", "香蕉")),
    ("vehicle", ("car", "vehicle", "bicycle", "bus", "train", "车", "自行车")),
    ("scene", ("arena", "stadium", "room", "street", "forest", "beach",
               "竞技场", "体育场", "房间", "街道", "森林", "沙滩")),
    ("object", ("ball", "basketball", "object", "balloon", "球", "物体")),
)

_COLORS: Tuple[Tuple[str, Tuple[str, ...]], ...] = (
    ("red", ("red", "crimson", "红色", "红")),
    ("orange", ("orange", "amber", "橙色", "橙")),
    ("yellow", ("yellow", "golden", "黄色", "黄")),
    ("green", ("green", "emerald", "绿色", "绿")),
    ("blue", ("blue", "azure", "cyan", "蓝色", "蓝")),
    ("purple", ("purple", "violet", "magenta", "紫色", "紫")),
    ("pink", ("pink", "粉色", "粉")),
    ("black", ("black", "dark", "黑色", "黑")),
    ("white", ("white", "ivory", "白色", "白")),
    ("brown", ("brown", "tan", "棕色", "棕")),
)

_SHAPES: Tuple[Tuple[str, Tuple[str, ...]], ...] = (
    ("rounded", ("round", "rounded", "spherical", "circular", "圆形", "球形", "圆")),
    ("rectangular", ("rectangular", "square", "box", "方形", "矩形", "方")),
    ("elongated", ("long", "elongated", "slender", "细长", "长")),
    ("irregular", ("irregular", "rough-edged", "不规则")),
)

_SURFACES: Tuple[Tuple[str, Tuple[str, ...]], ...] = (
    ("smooth", ("smooth", "glossy", "shiny", "光滑", "光亮")),
    ("rough", ("rough", "textured", "matte", "粗糙", "磨砂")),
    ("metallic", ("metallic", "chrome", "金属", "镀铬")),
    ("wooden", ("wooden", "wood", "木质", "木")),
)

_ACTIONS: Tuple[Tuple[str, Tuple[str, ...]], ...] = (
    ("dribble", ("dribbl", "篮球运球", "运球")),
    ("run", ("run", "running", "跑步", "奔跑", "跑")),
    ("walk", ("walk", "walking", "行走", "走")),
    ("jump", ("jump", "jumping", "跳")),
    ("sit", ("sit", "sitting", "坐")),
    ("stand", ("stand", "standing", "站")),
    ("throw", ("throw", "throwing", "投", "扔")),
    ("hold", ("hold", "holding", "拿", "持")),
    ("fight", ("fight", "fighting", "battle", "战斗", "搏斗")),
    ("cheer", ("cheer", "cheering", "欢呼", "庆祝")),
)

_COUNT_PATTERNS: Tuple[Tuple[str, str], ...] = (
    (r"\b(two|a pair of|both)\b|两个|一双", "2"),
    (r"\bthree\b|三个", "3"),
    (r"\b(four|several|multiple|many|crowd|group of)\b|四个|多个|一群", "many"),
    (r"\b(one|single|a |an |the only)\b|一个|一只|一位", "1"),
)

_FOREGROUND_TRUE = re.compile(
    r"\b(foreground|close[- ]?up|in front|near camera|prominent)\b|"
    r"前景|近景|特写|靠近镜头", re.I)
_FOREGROUND_FALSE = re.compile(
    r"\b(background|far away|distant|behind)\b|背景|远处|后方", re.I)


def _low(text: str) -> str:
    return text.lower()


def _first_keyword(text: str, table: Iterable[Tuple[str, Tuple[str, ...]]],
                   default: str = "unspecified") -> str:
    low = _low(text)
    for name, kws in table:
        for kw in kws:
            kw = _low(kw)
            hit = (re.search(r"\b" + re.escape(kw) + r"\b", low)
                   if kw.isascii() else (kw in low))
            if hit:
                return name
    return default


def _identity(text: str) -> str:
    """取第一个名词短语；宁可短，不把动作/场景卷进身份。"""
    low = _low(text)
    # 视频描述常见套话先剥掉，否则 identity 会变成 "video features"。
    low = re.sub(
        r"^(?:in\s+the\s+)?(?:video|image|scene|footage|clip)[,:\s]+", "",
        low).strip()
    low = re.sub(
        r"^(?:the\s+)?(?:video|image|scene|footage|clip)\s+"
        r"(?:features|shows|depicts|presents|is|contains)\s+", "", low).strip()
    low = re.sub(r"^(?:a\s+)?scene\s+(?:from|of)\s+", "", low).strip()
    # 已知复合身份优先（比通用名词短语更可辨识）。
    for phrase in ("basketball player", "professional player", "roman gladiator",
                   "ancient roman arena", "crowded arena", "motorcycle", "arena",
                   "basketball uniform"):
        if re.search(r"\b" + re.escape(phrase) + r"\b", low):
            return phrase
    _stop = {"video", "image", "scene", "frame", "footage", "clip"}
    for m in re.finditer(
            r"\b(?:a|an|the)\s+([a-z][\w-]+(?:\s+[a-z][\w-]+){0,3})", low):
        piece = m.group(1)
        cut = len(piece)
        for pat in (r"\b(?:with|wearing|holding|running|walking|standing|on|in|at)\b",):
            mm = re.search(pat, piece)
            if mm:
                cut = min(cut, mm.start())
        piece = piece[:cut].strip()
        if piece and piece not in _stop:
            return piece
    zh = re.search(r"(?:一只|一个|一位|一群)([^\s，,。.;；]{1,10})", text)
    if zh:
        return zh.group(1)
    return "unspecified"


def _object_count(text: str) -> str:
    low = _low(text)
    for pat, value in _COUNT_PATTERNS:
        if re.search(pat, low):
            return value
    return "unspecified"


def _foreground(text: str) -> str:
    if _FOREGROUND_TRUE.search(text):
        return "true"
    if _FOREGROUND_FALSE.search(text):
        return "false"
    return "unspecified"


def _action(text: str) -> str:
    low = _low(text)
    for name, kws in _ACTIONS:
        for kw in kws:
            kw = _low(kw)
            # 英文词用前缀/词界匹配（dribbl* 要命中 dribbling），中文直接子串。
            hit = (re.search(r"\b" + re.escape(kw) + r"\w*", low)
                   if kw.isascii() else (kw in low))
            if hit:
                return name
    return "none"


@dataclass(frozen=True)
class StructuredPrompt:
    entity_category: str
    entity_identity: str
    appearance_color: str
    appearance_shape: str
    appearance_surface: str
    spatial_object_count: str
    spatial_foreground: str
    action: str
    original: str

    def as_dict(self) -> Dict[str, str]:
        return asdict(self)

    def nonempty_fields(self) -> Tuple[str, ...]:
        d = self.as_dict()
        return tuple(k for k, v in d.items()
                     if k != "original" and v not in ("unspecified", "none"))


def parse_structured_prompt(prompt: str) -> StructuredPrompt:
    text = str(prompt or "").strip()
    return StructuredPrompt(
        entity_category=_first_keyword(text, _CATEGORIES),
        entity_identity=_identity(text),
        appearance_color=_first_keyword(text, _COLORS),
        appearance_shape=_first_keyword(text, _SHAPES),
        appearance_surface=_first_keyword(text, _SURFACES),
        spatial_object_count=_object_count(text),
        spatial_foreground=_foreground(text),
        action=_action(text),
        original=text,
    )


def render_structured_prompt(p: StructuredPrompt) -> str:
    return (
        "ENTITY:\n"
        f"  category: {p.entity_category}\n"
        f"  identity: {p.entity_identity}\n"
        "APPEARANCE:\n"
        f"  color: {p.appearance_color}\n"
        f"  shape: {p.appearance_shape}\n"
        f"  surface: {p.appearance_surface}\n"
        "SPATIAL:\n"
        f"  object_count: {p.spatial_object_count}\n"
        f"  foreground: {p.spatial_foreground}\n"
        "ACTION:\n"
        f"  {p.action}\n"
        "ORIGINAL_PROMPT:\n"
        f"  {p.original}"
    )


def structured_prompt(prompt: str, enabled: bool = True) -> str:
    """训练/采样共用的唯一入口。enabled=False 严格返回原文。"""
    if not enabled:
        return str(prompt or "")
    return render_structured_prompt(parse_structured_prompt(prompt))


def field_diff(a: str, b: str) -> Dict[str, bool]:
    """两条 prompt 在结构化字段上的差异，供诊断『条件控制是否有效』。"""
    pa, pb = parse_structured_prompt(a), parse_structured_prompt(b)
    da, db = pa.as_dict(), pb.as_dict()
    return {k: da[k] != db[k] for k in da if k != "original"}


def _selfcheck() -> None:
    a = "A basketball player in a red jersey dribbling a ball in the arena"
    b = "An ancient Roman arena with a crowd under bright sunlight"
    sa, sb = parse_structured_prompt(a), parse_structured_prompt(b)
    assert sa.entity_category == "person", sa
    assert sa.appearance_color == "red", sa
    assert sa.action == "dribble", sa
    assert sb.entity_category == "scene", sb
    assert sb.spatial_object_count == "many", sb
    assert any(field_diff(a, b).values()), field_diff(a, b)
    text = structured_prompt(a)
    for key in ("ENTITY:", "APPEARANCE:", "SPATIAL:", "ACTION:", a):
        assert key in text, key
    assert structured_prompt(a, enabled=False) == a
    print("[structured_prompt] selfcheck OK")
    print(text)


if __name__ == "__main__":
    _selfcheck()
