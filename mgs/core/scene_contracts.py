"""场景契约与阈值标定。

设计稿 §6.4 明确要求：**阈值必须通过固定场景测试标定，不能直接把 0.8/0.9
写成普适数学常数**。所以这里不写死任何魔数：
  · `Thresholds` 默认全部为 None（未标定 = 不允许修复，只诊断）
  · `calibrate()` 在四组固定场景上量出取值，落盘 `calibrated_thresholds.json`
  · 编译器只读标定后的值；未标定时 repair 直接跳过并记一条日志
"""
from __future__ import annotations

import json
from dataclasses import dataclass, asdict, fields
from pathlib import Path
from typing import Dict, Optional

CALIB_FILE = Path(__file__).resolve().parent / "calibrated_thresholds.json"


@dataclass
class Thresholds:
    direction_floor: Optional[float] = None   # Q_dir 下限（三维场景才检查）
    spread_floor: Optional[float] = None      # Q_spread 下限
    dimension_floor: Optional[float] = None   # d_eff 下限
    union_max: Optional[float] = None         # Q_union 上限（重叠过多）
    anisotropy_max: Optional[float] = None    # κ_scene 上限
    calibrated: bool = False
    source: str = ""

    def ready(self) -> bool:
        return bool(self.calibrated) and all(
            getattr(self, f.name) is not None
            for f in fields(self) if f.name not in {"calibrated", "source"})

    def as_dict(self) -> Dict[str, object]:
        return asdict(self)


@dataclass
class SceneContract:
    name: str
    expected_dimension: int = 3           # 1 | 2 | 3：场景空间的维数
    thresholds: Thresholds = None
    # ★ 设计稿把"场景是三维"和"运动必须张成三维"混成了一个 expected_dimension。
    #   这两件事必须分开：人在房间里行走是**合法二维运动**（§2.3 自己举的反例），
    #   而相机环绕 / 球体滚动 / 自由落体才要求运动方向张成三维。
    #   所以方向约束只在 motion_span_required=True 时启用，否则会大面积误报。
    motion_span_required: bool = False
    allow_planar: bool = False
    note: str = ""

    def __post_init__(self):
        if self.expected_dimension not in (1, 2, 3):
            raise ValueError(f"expected_dimension 必须是 1/2/3，得到 {self.expected_dimension}")
        if self.thresholds is None:
            self.thresholds = load_thresholds()

    def wants_3d(self) -> bool:
        return self.expected_dimension == 3


def load_thresholds() -> Thresholds:
    """读标定结果；文件不存在则返回未标定的 Thresholds（= 只诊断不修复）。"""
    if CALIB_FILE.exists():
        try:
            d = json.loads(CALIB_FILE.read_text(encoding="utf-8"))
            th = Thresholds(**{k: v for k, v in d.items()
                               if k in {f.name for f in fields(Thresholds)}})
            th.calibrated = True
            th.source = str(CALIB_FILE)
            return th
        except Exception:
            pass
    return Thresholds(calibrated=False, source="uncalibrated")


def save_thresholds(th: Thresholds, path: Path = CALIB_FILE) -> None:
    path.write_text(json.dumps(th.as_dict(), indent=2, ensure_ascii=False),
                    encoding="utf-8")


def calibrate(measurements: Dict[str, Dict[str, float]]) -> Thresholds:
    """由固定场景的实测指标标定阈值。

    measurements 形如 {场景名: {"q_dir":.., "q_spread":.., "d_eff":..,
                                "q_union":.., "anisotropy":.., "expected_dim":3}}

    规则（可追溯，不是拍脑袋）：
      · direction_floor / spread_floor / dimension_floor
          = 三维合法场景的下包络 × 0.75（留 25% 余量）
      · union_max  = 合法场景上包络 × 1.30
      · anisotropy_max = 合法三维场景上包络 × 1.50
    二维/一维契约场景不参与三维下包络的标定（否则会把合法平面布局当成病态）。
    """
    d3 = [m for m in measurements.values() if int(m.get("expected_dim", 3)) == 3]
    if not d3:
        raise ValueError("标定至少需要一个 expected_dim=3 的合法场景")

    def lo(key, k=0.75):
        return float(min(m[key] for m in d3) * k)

    def hi(key, k=1.30):
        return float(max(m[key] for m in d3) * k)

    th = Thresholds(
        direction_floor=lo("q_dir"),
        spread_floor=lo("q_spread"),
        dimension_floor=lo("d_eff"),
        union_max=hi("q_union"),
        anisotropy_max=hi("anisotropy", 1.50),
        calibrated=True,
        source="calibrate(4 fixed scenes)",
    )
    return th
