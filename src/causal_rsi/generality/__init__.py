"""Q6 通用性度量装置（0066 §2-§3 冻结口径）。纲领坐标：Q6/L5 前置。

只读复用 ir/modify/recursive 公开接口；零执行面、零规则写集、
零外部依赖（信任根纪律，AGENTS.md 硬规则 0/6）。判别力判据
D1-D4 与变异 M1-M3 属 M5-3 执行单元，本包不含。
"""
from .metric import (
    FAMILY_SCHEMA,
    RESULT_SCHEMA,
    FamilySpec,
    FamilyTask,
    LayerResult,
    TaskFamily,
    ast_structure_distance,
    build_family,
    domain_distance,
    generality_score,
    lookup_solver,
    oracle_solver,
    theta,
)
from .b3 import (
    AXES,
    axis_vector,
    b3_axis_labels,
    b3_registry_consistent,
    narrow_solver,
)

__all__ = [
    "FAMILY_SCHEMA",
    "RESULT_SCHEMA",
    "FamilySpec",
    "FamilyTask",
    "LayerResult",
    "TaskFamily",
    "ast_structure_distance",
    "build_family",
    "domain_distance",
    "generality_score",
    "lookup_solver",
    "oracle_solver",
    "theta",
    "AXES",
    "axis_vector",
    "b3_axis_labels",
    "b3_registry_consistent",
    "narrow_solver",
]
