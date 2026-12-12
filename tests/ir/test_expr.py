"""M0-1 表达式白名单、序列化、结构相等和不可变契约。"""
from dataclasses import FrozenInstanceError
import json

import pytest

from causal_rsi.ir import (
    If,
    Lit,
    Op,
    Var,
    expr_from_dict,
    expr_from_json,
    expr_to_dict,
)


def sample_expr() -> If:
    return If(
        Op("ge", (Var("x"), Lit(0))),
        Op("add", (Var("x"), Lit(1))),
        Lit(None),
    )


def test_nested_expression_dict_and_canonical_json_roundtrip() -> None:
    expr = sample_expr()

    assert expr_from_dict(expr.to_dict()) == expr
    assert expr_from_json(expr.to_json()) == expr
    assert expr_from_json(expr.to_json()).to_json() == expr.to_json()
    assert expr.to_json() == json.dumps(
        expr.to_dict(), ensure_ascii=False, sort_keys=True, separators=(",", ":")
    )


def test_structural_equality_respects_order_tags_and_literal_types() -> None:
    assert Op("add", (Lit(1), Var("x"))) == Op("add", (Lit(1), Var("x")))
    assert Op("add", (Lit(1), Var("x"))) != Op("add", (Var("x"), Lit(1)))
    assert Op("add", (Lit(1), Lit(2))) != Op("mul", (Lit(1), Lit(2)))
    assert Lit(1) != Lit(True)
    assert Lit(1) != Lit(1.0)
    assert Lit(0.0) != Lit(-0.0)
    assert Lit(0.0).to_json() != Lit(-0.0).to_json()
    assert sample_expr() == sample_expr()


@pytest.mark.parametrize(
    "factory,error",
    [
        (lambda: Lit([1, 2]), TypeError),
        (lambda: Lit(float("nan")), ValueError),
        (lambda: Lit(float("inf")), ValueError),
        (lambda: Var(""), ValueError),
        (lambda: Var(3), TypeError),
        (lambda: Op("exec", (Lit(1),)), ValueError),
        (lambda: Op("add", (Lit(1),)), ValueError),
        (lambda: Op("add", [Lit(1), Lit(2)]), TypeError),
        (lambda: Op("add", (Lit(1), object())), TypeError),
        (lambda: If(Lit(True), Lit(1), object()), TypeError),
    ],
)
def test_direct_construction_rejects_non_whitelist_structures(factory, error) -> None:
    with pytest.raises(error):
        factory()


@pytest.mark.parametrize(
    "payload,error",
    [
        ({"type": "call", "name": "eval"}, ValueError),
        ({"type": "var", "name": "x", "code": "..."}, ValueError),
        ({"type": "lit"}, ValueError),
        ({"type": "op", "op": "add", "args": "not-a-list"}, TypeError),
        ({"type": "op", "op": "unknown", "args": []}, ValueError),
        ({"name": "x"}, ValueError),
        ([], TypeError),
    ],
)
def test_deserialization_rejects_unknown_or_malformed_structures(payload, error) -> None:
    with pytest.raises(error):
        expr_from_dict(payload)


def test_json_deserialization_rejects_ambiguous_or_nonstandard_input() -> None:
    with pytest.raises(ValueError, match="重复键"):
        expr_from_json('{"type":"lit","value":1,"value":2}')
    with pytest.raises(ValueError):
        expr_from_json('{"type":"lit","value":NaN}')
    with pytest.raises(ValueError):
        expr_from_json("[]")


def test_expression_tree_is_recursively_immutable() -> None:
    expr = sample_expr()

    with pytest.raises(FrozenInstanceError):
        expr.cond = Lit(False)
    with pytest.raises(FrozenInstanceError):
        expr.cond.op = "lt"
    with pytest.raises(FrozenInstanceError):
        expr.cond.args[0].name = "changed"
    with pytest.raises(TypeError):
        expr.cond.args[0] = Lit(9)


def test_serializer_rejects_expression_subclass_outside_exact_whitelist() -> None:
    class ExtendedVar(Var):
        pass

    extended = ExtendedVar("x")
    with pytest.raises(TypeError, match="非法 Expr"):
        expr_to_dict(extended)
