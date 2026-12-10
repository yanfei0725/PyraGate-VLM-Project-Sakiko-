"""HELIOS-X HX2 · 唯一世界状态（四快照收敛）。

公共 API 全量导出；import 无副作用（不读环境变量、不写文件、不实例化权重）。
默认不接入任何生产链路。
"""

from .delta import (
    DELTA_ACTIONS,
    ENTITY_FIELDS,
    GENERATED_SNAPSHOT,
    SNAPSHOTS,
    StateDelta,
    StateDeltaBatch,
    diff_entity_state,
    iter_deltas,
    make_attr_deltas,
)
from .state import (
    STATE_DIM,
    CoordinateFrame,
    EntityState,
    PersistentWorldStateGraph,
    Timebase,
    WorldSnapshot,
)
from .migration import (
    ATTR_PROVENANCE_PRIORITY,
    ORPHAN_TYPE_SOURCES,
    RELATION_ALIASES,
    MigrationResult,
    apply_migration,
    migrate_all,
    migrate_entity_attributes,
    migrate_relations,
    migrate_scene_ir_states,
    migrate_timebase_and_frame,
    migrate_to_ueir,
    migrate_usm_states,
    migrate_version,
    normalize_relation,
    orphan_type_sources,
)

__all__ = [
    "SNAPSHOTS", "GENERATED_SNAPSHOT", "ENTITY_FIELDS", "DELTA_ACTIONS",
    "StateDelta", "StateDeltaBatch", "iter_deltas", "diff_entity_state",
    "make_attr_deltas",
    "STATE_DIM", "Timebase", "CoordinateFrame", "EntityState", "WorldSnapshot",
    "PersistentWorldStateGraph",
    "ORPHAN_TYPE_SOURCES", "ATTR_PROVENANCE_PRIORITY", "RELATION_ALIASES",
    "MigrationResult", "normalize_relation", "orphan_type_sources",
    "migrate_usm_states", "migrate_scene_ir_states", "migrate_entity_attributes",
    "migrate_relations", "migrate_timebase_and_frame", "migrate_version",
    "migrate_all", "apply_migration", "migrate_to_ueir",
]

__version__ = "1.0.0-hx2"
