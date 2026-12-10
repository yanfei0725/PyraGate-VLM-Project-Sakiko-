"""HELIOS-X UEIR 类型系统（HX1）。

公共 API 全量导出；import 无副作用（不读环境变量、不写文件、不实例化权重）。
默认不接入任何生产链路。
"""

from .types import (
    CAUSAL_CONDITIONS,
    DEFAULT_DURATION,
    DEFAULT_FPS,
    ENTITY_TYPES,
    MODALITY_KINDS,
    PROVENANCES,
    RELATION_KINDS,
    RELATION_PREDICATES,
    STATE_TYPES,
    AttributeType,
    AttributeValue,
    Change,
    StateDelta,
    UEIR,
    UEIRAttribute,
    UEIRCausality,
    UEIRCoordinateFrame,
    UEIREntity,
    UEIREvent,
    UEIRGeometry,
    UEIRIssue,
    UEIRModality,
    UEIRRelation,
    UEIRState,
    UEIRTemporal,
    normalize_time_range,
)
from .schema import DEFAULT_ATTRIBUTE_TYPES, UEIRSchema
from .compiler import CompiledPlan, UEIRCompiler
from .verifier import UEIRVerifier

__all__ = [
    # types
    "DEFAULT_FPS", "DEFAULT_DURATION", "STATE_TYPES", "ENTITY_TYPES",
    "RELATION_KINDS", "RELATION_PREDICATES", "PROVENANCES",
    "CAUSAL_CONDITIONS", "MODALITY_KINDS", "AttributeValue", "AttributeType",
    "normalize_time_range", "UEIRIssue", "Change", "StateDelta",
    "UEIRCoordinateFrame", "UEIREntity", "UEIRAttribute", "UEIRGeometry",
    "UEIRRelation", "UEIRState", "UEIREvent", "UEIRCausality", "UEIRTemporal",
    "UEIRModality", "UEIR",
    # schema / compiler / verifier
    "UEIRSchema", "DEFAULT_ATTRIBUTE_TYPES", "UEIRCompiler", "CompiledPlan",
    "UEIRVerifier",
]

__version__ = "1.0.0-hx1"
