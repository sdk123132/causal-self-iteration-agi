"""M5-16 多 gap 的只读证据条件目标选择。纲领坐标：Q7+Q1/L2。"""
from __future__ import annotations

from collections.abc import Iterable

from ..ir.graph import CausalIR
from .detect import DetectionGap, detect
from .evidence import Evidence


def rank_gaps(
    graph: CausalIR,
    evidence: Iterable[Evidence],
) -> tuple[DetectionGap, ...]:
    """按失配范围、目标拓扑位置与证据 id 对真实 gap 确定性排序。"""
    gaps = detect(graph, evidence)
    positions = {nid: index for index, nid in enumerate(graph.topological_order)}
    return tuple(sorted(
        gaps,
        key=lambda gap: (-len(gap.actual), positions[gap.target], gap.evidence_id),
    ))


def select_gap(
    graph: CausalIR,
    evidence: Iterable[Evidence],
    *,
    external_prompt: bool = False,
) -> DetectionGap | None:
    """选择当前失配范围最大的真实 gap；外部提示不得参与选择。"""
    if type(external_prompt) is not bool:
        raise TypeError("external_prompt 必须是 bool")
    gaps = rank_gaps(graph, evidence)
    return None if not gaps else gaps[0]


__all__ = ["rank_gaps", "select_gap"]
