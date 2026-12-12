"""M3 接地接口线（Q4/L4）：可插拔、非训练依赖的接地涌现抽取。"""
from .emerge import (
    EmergeOutcome,
    GroundingSample,
    GroundingSource,
    emerge_concept,
)

__all__ = [
    "EmergeOutcome",
    "GroundingSample",
    "GroundingSource",
    "emerge_concept",
]
