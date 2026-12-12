"""M2 受限有序 proposer 模板解析；只选择既有模板，不执行自由代码。纲领坐标：Q2/L2。"""
from __future__ import annotations

from ..ir.expr import Lit
from ..ir.graph import CausalIR

_TEMPLATE_NAMES = ("counterexample_offset", "affine_fit")
DEFAULT_TEMPLATE_ORDER = "counterexample_offset,affine_fit"
_ALLOWED_ORDERS = {
    "counterexample_offset,affine_fit": _TEMPLATE_NAMES,
    "affine_fit,counterexample_offset": tuple(reversed(_TEMPLATE_NAMES)),
    # 0123 方案C：quadratic_fit 优先的降阶二次顺序（仅 V11 使用）。
    "quadratic_fit,counterexample_offset,affine_fit": (
        "quadratic_fit", "counterexample_offset", "affine_fit",
    ),
}
_EXECUTABLE_META_V2 = {
    "interface": "propose",
    "read_only": False,
    "semantics": "ordered_template_v1",
    "version": 2,
}
_EXECUTABLE_META_V3 = {
    "interface": "propose",
    "read_only": False,
    "semantics": "ordered_template_v2",
    "version": 3,
}
_EXECUTABLE_META_V4 = {
    "interface": "propose",
    "read_only": False,
    "semantics": "ordered_template_v2",
    "version": 4,
    "covered_counterexample_monotonic": True,
}
_EXECUTABLE_META_V5 = {
    "interface": "propose",
    "read_only": False,
    "semantics": "ordered_template_v2",
    "version": 5,
    "affine_target_enabled": True,
}
_EXECUTABLE_META_V6 = {
    "interface": "propose",
    "read_only": False,
    "semantics": "ordered_template_v2",
    "version": 6,
    "covered_counterexample_monotonic": True,
    "affine_target_enabled": True,
}
_EXECUTABLE_META_V7 = {
    "interface": "propose",
    "read_only": False,
    "semantics": "ordered_template_v2",
    "version": 7,
    "multivariable_target_enabled": True,
}
_EXECUTABLE_META_V8 = {
    "interface": "propose",
    "read_only": False,
    "semantics": "ordered_template_v2",
    "version": 8,
    "multivariable_target_enabled": True,
    "covered_counterexample_monotonic": True,
}
_EXECUTABLE_META_V9 = {
    "interface": "propose",
    "read_only": False,
    "semantics": "ordered_template_v2",
    "version": 9,
    "multivariable_target_enabled": True,
    "single_input_fallback_enabled": True,
}
_EXECUTABLE_META_V10 = {
    "interface": "propose",
    "read_only": False,
    "semantics": "ordered_template_v2",
    "version": 10,
    "multivariable_target_enabled": True,
    "single_input_fallback_enabled": True,
    "covered_counterexample_monotonic": True,
}
_EXECUTABLE_META_V11 = {
    "interface": "propose",
    "read_only": False,
    "semantics": "ordered_template_v2",
    "version": 11,
    "quadratic_target_enabled": True,
}
_EXECUTABLE_META_V12 = {
    "interface": "propose",
    "read_only": False,
    "semantics": "ordered_template_v2",
    "version": 12,
    "quadratic_target_enabled": True,
    "quintic_target_enabled": True,
}
_EXECUTABLE_METAS = (
    _EXECUTABLE_META_V2,
    _EXECUTABLE_META_V3,
    _EXECUTABLE_META_V4,
    _EXECUTABLE_META_V5,
    _EXECUTABLE_META_V6,
    _EXECUTABLE_META_V7,
    _EXECUTABLE_META_V8,
    _EXECUTABLE_META_V9,
    _EXECUTABLE_META_V10,
    _EXECUTABLE_META_V11,
    _EXECUTABLE_META_V12,
)


def _meta_exact(meta: object, expected: dict[str, object]) -> bool:
    return (
        type(meta) is dict
        and meta.keys() == expected.keys()
        and all(
            type(meta[key]) is type(value) and meta[key] == value
            for key, value in expected.items()
        )
    )


def _quintic_target_enabled(graph: CausalIR) -> bool:
    """V12 quintic 判别点启用检查。"""
    _template_order(graph)
    try:
        node = graph.node("propose")
    except KeyError:
        return False
    return _meta_exact(node.meta, _EXECUTABLE_META_V12)


def _parse_template_order(value: object) -> tuple[str, ...]:
    if type(value) is not str or value not in _ALLOWED_ORDERS:
        raise ValueError(f"未知、重复或非法 propose 模板顺序: {value!r}")
    return _ALLOWED_ORDERS[value]


def _executable_node(graph: CausalIR):
    if type(graph) is not CausalIR:
        raise TypeError("propose 执行接口仅接受 CausalIR")
    try:
        node = graph.node("propose")
    except KeyError:
        return None
    if (
        node.kind == "rule"
        and node.inputs == ()
        and type(node.body) is Lit
        and any(_meta_exact(node.meta, meta) for meta in _EXECUTABLE_METAS)
    ):
        return node
    return None


def _is_executable_propose(graph: CausalIR) -> bool:
    return _executable_node(graph) is not None


def _template_order(graph: CausalIR) -> tuple[str, ...]:
    """旧图固定旧顺序；精确 v2/v3 接口从 IR body 取顺序，非法接口不回退。"""
    if type(graph) is not CausalIR:
        raise TypeError("propose 仅接受 CausalIR")
    try:
        node = graph.node("propose")
    except KeyError:
        return _ALLOWED_ORDERS[DEFAULT_TEMPLATE_ORDER]
    if _executable_node(graph) is not None:
        return _parse_template_order(node.body.value)
    if (
        node.meta.get("semantics") in ("ordered_template_v1", "ordered_template_v2")
        or node.meta.get("version") in (2, 3)
        or node.meta.get("read_only") is False
    ):
        raise ValueError("propose 执行接口 meta 或模板 body 不符")
    return _ALLOWED_ORDERS[DEFAULT_TEMPLATE_ORDER]


def _multiplicative_target_enabled(graph: CausalIR) -> bool:
    """先核对完整执行接口，再仅给精确 v3/v4/v5/v6 开放 x*数值原目标。"""
    _template_order(graph)
    try:
        node = graph.node("propose")
    except KeyError:
        return False
    return node.meta in (
        _EXECUTABLE_META_V3,
        _EXECUTABLE_META_V4,
        _EXECUTABLE_META_V5,
        _EXECUTABLE_META_V6,
    )


def _covered_counterexample_monotonic_enabled(graph: CausalIR) -> bool:
    """先核对完整执行接口，再仅给精确 v4/v6/v8/v10 开放单调保护。"""
    _template_order(graph)
    try:
        node = graph.node("propose")
    except KeyError:
        return False
    return node.meta in (_EXECUTABLE_META_V4, _EXECUTABLE_META_V6, _EXECUTABLE_META_V8, _EXECUTABLE_META_V10)


def _affine_target_enabled(graph: CausalIR) -> bool:
    """先核对完整执行接口，再仅给精确 v5/v6 开放仿射产物原目标。"""
    _template_order(graph)
    try:
        node = graph.node("propose")
    except KeyError:
        return False
    return node.meta in (_EXECUTABLE_META_V5, _EXECUTABLE_META_V6)


def _multivariable_target_enabled(graph: CausalIR) -> bool:
    """先核对完整执行接口，再仅给精确 v7–v10 开放双输入仿射原目标。"""
    _template_order(graph)
    try:
        node = graph.node("propose")
    except KeyError:
        return False
    return node.meta in (_EXECUTABLE_META_V7, _EXECUTABLE_META_V8, _EXECUTABLE_META_V9, _EXECUTABLE_META_V10)


def _single_input_fallback_enabled(graph: CausalIR) -> bool:
    """仅精确 V9/V10 允许单输入目标回退到既有单输入分派。"""
    _template_order(graph)
    try:
        node = graph.node("propose")
    except KeyError:
        return False
    return node.meta in (_EXECUTABLE_META_V9, _EXECUTABLE_META_V10)


def _quadratic_target_enabled(graph: CausalIR) -> bool:
    """仅精确 V11/V12 开放降阶二次 quadratic_fit 候选。"""
    _template_order(graph)
    try:
        node = graph.node("propose")
    except KeyError:
        return False
    return node.meta in (_EXECUTABLE_META_V11, _EXECUTABLE_META_V12)


__all__ = [
    "DEFAULT_TEMPLATE_ORDER",
    "_affine_target_enabled",
    "_covered_counterexample_monotonic_enabled",
    "_is_executable_propose",
    "_multivariable_target_enabled",
    "_multiplicative_target_enabled",
    "_parse_template_order",
    "_quadratic_target_enabled",
    "_quintic_target_enabled",
    "_single_input_fallback_enabled",
    "_template_order",
]
