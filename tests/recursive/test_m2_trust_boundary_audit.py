"""docs/0015 的第一层信任根与固定装置边界机器核对。纲领坐标：Q2/L2。"""

import ast
from pathlib import Path

import pytest

from causal_rsi.ir import CausalIR, Lit, Node, Op, Var
from causal_rsi.modify import (
    CandidatePatch,
    Evidence,
    ValidationConfig,
    self_modify_once,
    validate,
    variable_projection,
)
from causal_rsi.modify.apply import apply_candidate
from causal_rsi.modify.patch import materialize_candidate
from causal_rsi.reason import predict
from causal_rsi.recursive import install_executable_propose_interface


ROOT = Path(__file__).resolve().parents[2]
OLD_ORDER = "counterexample_offset,affine_fit"
NEW_ORDER = "affine_fit,counterexample_offset"


def graph(order=OLD_ORDER):
    return install_executable_propose_interface(CausalIR([
        Node("x", "variable", (), Lit(0), {}),
        Node("y", "variable", ("x",), Op("add", (Var("x"), Lit(1))), {}),
        Node("z", "variable", ("y",), Op("mul", (Var("y"), Lit(2))), {}),
    ]), order=order)


def evidence():
    return (
        Evidence("h1", "history", {"x": 0}, {"y": 1, "z": 2}),
        Evidence("c1", "counterexample", {"x": 2}, {"y": 5, "z": 10}),
    )


def probes():
    return {"p_minus": {"x": -1}, "p_plus": {"x": 3}}


def run(current):
    return self_modify_once(
        current,
        evidence(),
        probes(),
        enabled=True,
        allow_rule_modification=True,
        validation_config=ValidationConfig(),
    )


def test_runtime_has_no_direct_dynamic_python_execution_calls():
    """只核对运行时的直接动态执行调用，不把它夸大为进程内沙箱证明。"""
    forbidden = {"eval", "exec", "compile"}
    offenders = []
    for path in sorted((ROOT / "src" / "causal_rsi").rglob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Name)
                and node.func.id in forbidden
            ):
                offenders.append(f"{path.relative_to(ROOT)}:{node.lineno}:{node.func.id}")
    assert offenders == []


def test_materialization_is_not_authority_and_validate_apply_reject_other_rule():
    original = graph()
    forbidden = CandidatePatch("forbidden_validate", "validate", Lit("tampered"))

    # 纯物化器可以构造诊断快照；这不等于获得闭环 apply 权限。
    snapshot = materialize_candidate(original, forbidden)
    assert snapshot.node("validate").body == Lit("tampered")
    assert original.node("validate").body == Lit("read-only-interface")

    report = validate(original, forbidden, evidence(), probes())
    assert not report.passed
    assert report.gates[3].reason == "rule_target_forbidden"
    with pytest.raises(ValueError, match="重算四关未全过"):
        apply_candidate(original, report, evidence(), probes())


def test_trusted_apply_recomputes_single_propose_body_change_without_rule_flag_acl():
    original = graph()
    candidate = CandidatePatch("audit_reorder", "propose", Lit(NEW_ORDER))
    assert set(candidate.to_dict()) == {"candidate_id", "target", "body"}
    with pytest.raises((TypeError, ValueError)):
        CandidatePatch.from_dict({**candidate.to_dict(), "meta": {"read_only": True}})

    report = validate(original, candidate, evidence(), probes())
    assert report.passed
    # apply_candidate 没有 rule flag 参数；授权边界是受信调用方与受信重算，不是全局 ACL。
    applied = apply_candidate(original, report, evidence(), probes())
    diff = original.diff(applied)
    assert not diff["added"] and not diff["removed"]
    assert [item["nid"] for item in diff["changed"]] == ["propose"]
    changed = diff["changed"][0]
    assert changed["before"]["kind"] == changed["after"]["kind"] == "rule"
    assert changed["before"]["inputs"] == changed["after"]["inputs"] == []
    assert changed["before"]["meta"] == changed["after"]["meta"]
    assert applied.node("propose").body == Lit(NEW_ORDER)
    assert applied.node("validate") == original.node("validate")
    assert applied.node("y") == original.node("y")


def test_fixed_device_local_termination_and_reverse_rejection_only():
    r0 = run(graph())
    trusted_a = CausalIR.from_json(graph(NEW_ORDER).to_json())
    assert trusted_a.to_json() == r0.final_graph.to_json()
    assert r0.candidates[-1].candidate_id == "prefer_first_valid_affine_fit"

    r1 = run(trusted_a)
    terminal = run(CausalIR.from_json(r1.final_graph.to_json()))
    assert (r0.status, r1.status, terminal.status) == ("applied", "applied", "no_gap")
    assert r0.final_graph.diff(graph())["changed"][0]["nid"] == "propose"
    assert r1.final_graph.diff(trusted_a)["changed"][0]["nid"] == "y"
    assert terminal.candidates == () and terminal.applied_graph is None
    assert terminal.final_graph == r1.final_graph
    assert predict(variable_projection(r1.final_graph), {"x": 3}).values == {
        "x": 3, "y": 7, "z": 14
    }

    reverse = CandidatePatch("reverse_regression", "propose", Lit(OLD_ORDER))
    reverse_report = validate(trusted_a, reverse, evidence(), probes())
    assert not reverse_report.passed
    assert reverse_report.gates[1].reason == "first_valid_candidate_regressed"
    # 该证书只覆盖固定图、证据与探针，不是任意外部迭代的一般终止证明。
