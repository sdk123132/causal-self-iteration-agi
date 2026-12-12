"""CausalIR 的 M0 表达式与统一节点契约。"""

from .expr import (
    Expr,
    If,
    Lit,
    OP_ARITY,
    Op,
    Var,
    expr_from_dict,
    expr_from_json,
    expr_to_dict,
    expr_to_json,
)
from .graph import CausalIR
from .history import CausalIRHistory, CausalIRVersion
from .node import Node

__all__ = [
    "CausalIR",
    "CausalIRHistory",
    "CausalIRVersion",
    "Expr",
    "If",
    "Lit",
    "Node",
    "OP_ARITY",
    "Op",
    "Var",
    "expr_from_dict",
    "expr_from_json",
    "expr_to_dict",
    "expr_to_json",
]
