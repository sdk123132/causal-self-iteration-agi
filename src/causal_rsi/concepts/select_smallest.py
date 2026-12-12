"""M5-131：S1 选择规则——全部通过四关的候选中取 AST 最小者（docs/0223）。

纪律：
- 只用候选自身规模，不读真值、不使用留出点、不新增观测；
- 不改预算、不改四关、不改 `decompose.py`；
- 本模块默认不被任何既有路径 import（由契约 S4 见证）。
"""
from __future__ import annotations

from collections.abc import Mapping

from ..ir.graph import CausalIR
from ..modify.evidence import Evidence
from ..modify.propose import CandidatePatch
from ..modify.validate import ValidationConfig, _ast_size, validate


def select_smallest_ast(
    graph: CausalIR,
    evidence: tuple[Evidence, ...],
    probes: Mapping[str, Mapping[str, object]],
    candidates: tuple[CandidatePatch, ...],
    config: ValidationConfig | None = None,
) -> CandidatePatch | None:
    """返回通过四关且 AST 最小的候选；无通过者返回 None。"""
    if type(graph) is not CausalIR:
        raise TypeError("select_smallest_ast 仅接受 CausalIR")
    checked = ValidationConfig() if config is None else config
    passing = [
        cand for cand in candidates
        if validate(graph, cand, evidence, probes, checked).passed
    ]
    if not passing:
        return None
    return min(passing, key=lambda cand: (_ast_size(cand.body), cand.candidate_id))


__all__ = ["select_smallest_ast"]
