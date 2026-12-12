"""M0 只读递归接口：rule 节点占位，不包含 M1 修改逻辑。纲领坐标：Q1/L0。"""
from __future__ import annotations

from ..ir.expr import Lit
from ..ir.graph import CausalIR
from ..ir.node import Node
from ..modify.rule import (
    DEFAULT_TEMPLATE_ORDER,
    _EXECUTABLE_META_V4,
    _EXECUTABLE_META_V5,
    _EXECUTABLE_META_V6,
    _EXECUTABLE_META_V7,
    _EXECUTABLE_META_V8,
    _EXECUTABLE_META_V9,
    _EXECUTABLE_META_V10,
    _EXECUTABLE_META_V11,
    _parse_template_order,
)


def install_readonly_recursive_interface(graph: CausalIR) -> CausalIR:
    """在新图快照中加入只读 propose/validate rule 节点，原图保持不变。"""
    if type(graph) is not CausalIR:
        raise TypeError("install_readonly_recursive_interface 仅接受 CausalIR")
    nodes = list(graph.nodes)
    for interface in ("propose", "validate"):
        nodes.append(Node(
            interface,
            "rule",
            (),
            Lit("read-only-interface"),
            {"interface": interface, "read_only": True, "version": 1},
        ))
    return CausalIR(nodes)


def install_executable_propose_interface(
    graph: CausalIR,
    *,
    order: str = DEFAULT_TEMPLATE_ORDER,
    allow_multiplicative_target: bool = False,
    covered_counterexample_monotonic: bool = False,
    affine_target_enabled: bool = False,
    multivariable_target_enabled: bool = False,
    single_input_fallback_enabled: bool = False,
) -> CausalIR:
    """显式安装受限可执行 propose；各扩张旗标与单输入回退均默认关闭。"""
    if type(graph) is not CausalIR:
        raise TypeError("install_executable_propose_interface 仅接受 CausalIR")
    if type(allow_multiplicative_target) is not bool:
        raise TypeError("allow_multiplicative_target 必须是 bool")
    if type(covered_counterexample_monotonic) is not bool:
        raise TypeError("covered_counterexample_monotonic 必须是 bool")
    if type(affine_target_enabled) is not bool:
        raise TypeError("affine_target_enabled 必须是 bool")
    if type(multivariable_target_enabled) is not bool or type(single_input_fallback_enabled) is not bool:
        raise TypeError("multivariable_target_enabled 必须是 bool" if type(multivariable_target_enabled) is not bool else "single_input_fallback_enabled 必须是 bool")
    if covered_counterexample_monotonic and not allow_multiplicative_target:
        raise ValueError("covered_counterexample_monotonic 需要 allow_multiplicative_target=True")
    if affine_target_enabled and not allow_multiplicative_target:
        raise ValueError("affine_target_enabled 需要 allow_multiplicative_target=True")
    if (multivariable_target_enabled and not allow_multiplicative_target) or (single_input_fallback_enabled and not multivariable_target_enabled):
        raise ValueError("multivariable_target_enabled 需要 allow_multiplicative_target=True" if multivariable_target_enabled and not allow_multiplicative_target else "single_input_fallback_enabled 需要 multivariable_target_enabled=True")
    if multivariable_target_enabled and affine_target_enabled:
        raise ValueError("multivariable_target_enabled 与 affine_target_enabled 的组合未预注册")
    _parse_template_order(order)
    if multivariable_target_enabled and covered_counterexample_monotonic:
        propose_meta = dict(_EXECUTABLE_META_V10 if single_input_fallback_enabled else _EXECUTABLE_META_V8)
    elif multivariable_target_enabled:
        propose_meta = dict(_EXECUTABLE_META_V9 if single_input_fallback_enabled else _EXECUTABLE_META_V7)
    elif affine_target_enabled and covered_counterexample_monotonic:
        propose_meta = dict(_EXECUTABLE_META_V6)
    elif affine_target_enabled:
        propose_meta = dict(_EXECUTABLE_META_V5)
    elif covered_counterexample_monotonic:
        propose_meta = dict(_EXECUTABLE_META_V4)
    elif allow_multiplicative_target:
        propose_meta = {
            "interface": "propose",
            "read_only": False,
            "semantics": "ordered_template_v2",
            "version": 3,
        }
    else:
        propose_meta = {
            "interface": "propose",
            "read_only": False,
            "semantics": "ordered_template_v1",
            "version": 2,
        }
    nodes = list(graph.nodes)
    nodes.extend((
        Node(
            "propose",
            "rule",
            (),
            Lit(order),
            propose_meta,
        ),
        Node(
            "validate",
            "rule",
            (),
            Lit("read-only-interface"),
            {"interface": "validate", "read_only": True, "version": 1},
        ),
    ))
    return CausalIR(nodes)


QUADRATIC_TEMPLATE_ORDER = "quadratic_fit,counterexample_offset,affine_fit"


def install_quadratic_propose_interface(
    graph: CausalIR,
    *,
    order: str = QUADRATIC_TEMPLATE_ORDER,
) -> CausalIR:
    """0123 方案C：安装 V11 降阶二次 propose 接口。

    独立函数，不复用也不修改 install_executable_propose_interface，
    故旧图（V2–V10）执行路径零新增行、旧成本锚点零漂移。
    V11 单输入目标走 quadratic_fit 两点拟合（propose._propose_reduced_quadratic）。
    """
    if type(graph) is not CausalIR:
        raise TypeError("install_quadratic_propose_interface 仅接受 CausalIR")
    if type(order) is not str or order != QUADRATIC_TEMPLATE_ORDER:
        raise ValueError(f"V11 仅支持冻结顺序 {QUADRATIC_TEMPLATE_ORDER!r}")
    _parse_template_order(order)
    nodes = list(graph.nodes)
    nodes.extend((
        Node(
            "propose",
            "rule",
            (),
            Lit(order),
            dict(_EXECUTABLE_META_V11),
        ),
        Node(
            "validate",
            "rule",
            (),
            Lit("read-only-interface"),
            {"interface": "validate", "read_only": True, "version": 1},
        ),
    ))
    return CausalIR(nodes)


__all__ = [
    "QUADRATIC_TEMPLATE_ORDER",
    "install_executable_propose_interface",
    "install_quadratic_propose_interface",
    "install_readonly_recursive_interface",
]
