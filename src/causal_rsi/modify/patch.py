"""M1 候选补丁的纯函数物化，不修改原图。纲领坐标：Q1/L1。"""
from __future__ import annotations

from ..ir.graph import CausalIR
from ..ir.node import Node
from .propose import CandidatePatch


def materialize_candidate(graph: CausalIR, candidate: CandidatePatch) -> CausalIR:
    """在新图快照中替换一个节点 body；结构合法性仍由 CausalIR 统一检查。"""
    if type(graph) is not CausalIR or type(candidate) is not CandidatePatch:
        raise TypeError("materialize_candidate 仅接受 CausalIR 与 CandidatePatch")
    target = graph.node(candidate.target)
    replacement = Node(
        target.nid,
        target.kind,
        target.inputs,
        candidate.body,
        target.meta,
    )
    return CausalIR(
        replacement if node.nid == candidate.target else node
        for node in graph.nodes
    )


__all__ = ["materialize_candidate"]
