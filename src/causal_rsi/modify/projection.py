"""M1 完整审计 IR 的 variable-only 数值求值投影。纲领坐标：Q1/L1。"""
from __future__ import annotations

from ..ir.graph import CausalIR


def variable_projection(graph: CausalIR) -> CausalIR:
    """返回变量节点快照组成的新图；完整图及其只读 rule 节点保持不变。"""
    if type(graph) is not CausalIR:
        raise TypeError("variable_projection 仅接受 CausalIR")
    return CausalIR(node for node in graph.nodes if node.kind == "variable")


__all__ = ["variable_projection"]
