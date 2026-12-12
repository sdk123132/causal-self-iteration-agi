"""M0 最终门禁：统一 IR 中只读 propose/validate 接口。纲领坐标：Q1/L0。"""

import pytest

from causal_rsi.ir import CausalIR, CausalIRHistory, Lit, Node, Op, Var
from causal_rsi.reason import predict
from causal_rsi.recursive import install_readonly_recursive_interface


def scm() -> CausalIR:
    return CausalIR([
        Node("sum", "variable", ("x", "y"), Op("add", (Var("x"), Var("y"))), {}),
        Node("y", "variable", (), Lit(3), {}),
        Node("x", "variable", (), Lit(2), {}),
    ])


def test_rule_nodes_are_present_without_mutating_the_scm() -> None:
    original = scm()
    original_json = original.to_json()

    extended = install_readonly_recursive_interface(original)

    assert original.to_json() == original_json
    assert extended.content_hash() != original.content_hash()
    assert extended.node("propose").kind == "rule"
    assert extended.node("validate").kind == "rule"
    assert extended.node("propose").meta == {
        "interface": "propose",
        "read_only": True,
        "version": 1,
    }
    assert extended.node("validate").meta["read_only"] is True
    assert extended.node("propose").body == Lit("read-only-interface")


def test_extended_ir_serialization_hash_and_input_order_are_deterministic() -> None:
    left = install_readonly_recursive_interface(scm())
    right = install_readonly_recursive_interface(CausalIR(reversed(scm().nodes)))

    assert left.to_json() == right.to_json()
    assert left.content_hash() == right.content_hash()
    assert CausalIR.from_json(left.to_json()) == left


def test_rule_interface_joins_version_diff_history_and_replay() -> None:
    original = scm()
    extended = install_readonly_recursive_interface(original)
    history = CausalIRHistory(original)
    history.append(extended)

    delta = history.diff(original.content_hash(), extended.content_hash())
    assert [item["nid"] for item in delta["added"]] == ["propose", "validate"]
    assert delta["removed"] == []
    assert delta["changed"] == []
    assert history.replay() == extended
    assert history.replay(original.content_hash()) == original


def test_rule_nodes_do_not_enter_numeric_prediction() -> None:
    extended = install_readonly_recursive_interface(scm())

    with pytest.raises(ValueError, match="仅支持 variable 节点.*propose.*validate"):
        predict(extended)


def test_duplicate_interface_installation_is_rejected_atomically() -> None:
    extended = install_readonly_recursive_interface(scm())
    before = extended.to_json()

    with pytest.raises(ValueError, match="重复节点 id.*propose"):
        install_readonly_recursive_interface(extended)
    assert extended.to_json() == before


def test_installed_rule_nodes_remain_defensive_snapshots() -> None:
    extended = install_readonly_recursive_interface(scm())
    exposed = extended.node("propose")
    exposed.meta["read_only"] = False
    exposed.body = Lit("changed")

    assert extended.node("propose").meta["read_only"] is True
    assert extended.node("propose").body == Lit("read-only-interface")
