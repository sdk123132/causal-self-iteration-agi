"""0122 §0.4：theta() 纯追加 validation_config/allow_rule_modification 契约。

纲领坐标：Q6 前置/L2。见证旧调用零漂移＋新参数生效＋非法类型拒绝。
"""
from __future__ import annotations

import pytest

from causal_rsi.ir import CausalIR, Lit, Node, Op, Var
from causal_rsi.modify import Evidence, ValidationConfig
from causal_rsi.generality.metric import theta
from causal_rsi.recursive import install_executable_propose_interface


def _graph(order="counterexample_offset,affine_fit"):
    base = CausalIR([
        Node("x", "variable", (), Lit(0), {}),
        Node("y", "variable", ("x",), Op("add", (Var("x"), Lit(2))), {}),
        Node("z", "variable", ("y",), Op("mul", (Var("y"), Lit(2))), {}),
    ])
    return install_executable_propose_interface(
        base, order=order, allow_multiplicative_target=True,
        affine_target_enabled=True,
    )


def _evidence():
    return (
        Evidence("h1", "history", {"x": 1}, {"y": 3, "z": 6}),
        Evidence("c1", "counterexample", {"x": 3}, {"y": 7, "z": 14}),
    )


def _probes():
    return {"p1": {"x": 4}}


def test_theta_default_call_unchanged():
    # 旧调用零漂移见证：默认（rule=True）首轮 applied 的是 propose rule 而非 y，
    # final y 仍 x+2≠目标 → applied_solution_mismatch（theta 真实行为）。
    # 新接口显式默认参数须与旧调用逐字节相等。
    target = Op("add", (Op("mul", (Var("x"), Lit(2))), Lit(1)))
    old = theta(_graph(), _evidence(), _probes(), target)
    new = theta(
        _graph(), _evidence(), _probes(), target,
        validation_config=None, allow_rule_modification=True,
    )
    assert old.to_json() == new.to_json()
    assert old.reason == "applied_solution_mismatch"


def test_theta_explicit_default_config_equals_implicit():
    target = Op("add", (Op("mul", (Var("x"), Lit(2))), Lit(1)))
    implicit = theta(_graph(), _evidence(), _probes(), target)
    explicit = theta(
        _graph(), _evidence(), _probes(), target,
        validation_config=ValidationConfig(),
    )
    assert implicit.to_json() == explicit.to_json()


def test_theta_custom_config_is_used():
    # 收紧预算使仿射解（11 节点）超 max_total_ast_nodes=9 → 不再 applied
    target = Op("add", (Op("mul", (Var("x"), Lit(2))), Lit(1)))
    tight = ValidationConfig(max_total_ast_nodes=9, max_node_ast_nodes=5, max_total_ops=3)
    result = theta(_graph(), _evidence(), _probes(), target, validation_config=tight)
    assert result.passed is False
    assert result.reason != "applied_solution_match"


def test_theta_allow_rule_modification_false_direct_path():
    # direct 路径（rule=False）：仿射变量候选仍可 applied
    target = Op("add", (Op("mul", (Var("x"), Lit(2))), Lit(1)))
    result = theta(
        _graph(), _evidence(), _probes(), target,
        allow_rule_modification=False,
    )
    assert result.passed is True
    assert result.reason == "applied_solution_match"


def test_theta_rejects_non_config_and_non_bool():
    target = Op("add", (Op("mul", (Var("x"), Lit(2))), Lit(1)))
    with pytest.raises(TypeError):
        theta(_graph(), _evidence(), _probes(), target, validation_config="bad")
    with pytest.raises(TypeError):
        theta(_graph(), _evidence(), _probes(), target, allow_rule_modification=1)
