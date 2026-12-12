"""docs/0005 的四关验证及逐关负对照。纲领坐标：Q1/L1。"""

from causal_rsi.ir import CausalIR, Lit, Node, Op, Var
from causal_rsi.modify import (
    CandidatePatch,
    Evidence,
    ValidationReport,
    detect,
    propose,
    validate,
)
from causal_rsi.recursive import install_readonly_recursive_interface


def variable(nid, body, inputs=()):
    return Node(nid, "variable", inputs, body, {})


def full_graph():
    return install_readonly_recursive_interface(CausalIR([
        variable("x", Lit(0)),
        variable("y", Op("add", (Var("x"), Lit(1))), ("x",)),
        variable("z", Op("mul", (Var("y"), Lit(2))), ("y",)),
    ]))


def evidence():
    return (
        Evidence("h1", "history", {"x": 0}, {"y": 1, "z": 2}),
        Evidence("c1", "counterexample", {"x": 2}, {"y": 5, "z": 10}),
    )


def probes():
    return {"p_minus": {"x": -1}, "p_plus": {"x": 3}}


def gate(report, name):
    return next(item for item in report.gates if item.name == name)


def test_preregistered_candidates_have_exact_gate_outcomes_and_values():
    graph = full_graph()
    before = graph.to_json()
    candidates = propose(graph, detect(graph, evidence()), evidence())

    reports = [validate(graph, item, evidence(), probes()) for item in candidates]

    assert [item.candidate.candidate_id for item in reports] == [
        "counterexample_offset", "affine_fit"
    ]
    assert gate(reports[0], "consistency").passed
    assert not gate(reports[0], "explanatory_power").passed
    assert gate(reports[0], "explanatory_power").reason == "history_coverage_regressed"
    assert reports[0].gates[0].passed and not reports[0].passed
    assert reports[1].passed
    assert [item.name for item in reports[1].gates] == [
        "consistency", "explanatory_power", "falsifiability", "invariants"
    ]
    falsifiability = gate(reports[1], "falsifiability")
    assert falsifiability.detail["after"]["p_plus"]["y"] == 7
    assert falsifiability.detail["after"]["p_plus"]["z"] == 14
    assert gate(reports[1], "invariants").detail["ast_nodes"] == {
        "before": 9, "after": 11, "maximum": 11
    }
    assert gate(reports[1], "invariants").detail["op_count"] == {
        "before": 2, "after": 3, "maximum": 3
    }
    assert graph.to_json() == before
    assert ValidationReport.from_json(reports[1].to_json()) == reports[1]


def test_g1_rejects_undeclared_reference_without_losing_other_gate_results():
    candidate = CandidatePatch(
        "dangling", "y", Op("add", (Var("x"), Var("undeclared")))
    )

    report = validate(full_graph(), candidate, evidence(), probes())

    assert not gate(report, "consistency").passed
    assert len(report.gates) == 4
    assert not report.passed


def test_g3_rejects_semantic_noop_even_when_structure_is_valid():
    no_op = CandidatePatch("no_op", "y", Op("add", (Var("x"), Lit(1))))

    report = validate(full_graph(), no_op, evidence(), probes())

    assert gate(report, "consistency").passed
    assert not gate(report, "falsifiability").passed
    assert gate(report, "falsifiability").reason == "no_new_probe_prediction"


def test_g4_rejects_rule_target_and_preserves_readonly_interface():
    graph = full_graph()
    before = graph.to_json()
    rule_patch = CandidatePatch("rule_change", "propose", Lit("changed"))

    report = validate(graph, rule_patch, evidence(), probes())

    assert gate(report, "consistency").passed
    assert not gate(report, "invariants").passed
    assert gate(report, "invariants").reason == "rule_target_forbidden"
    assert graph.to_json() == before


def test_g4_rejects_overbudget_ast_and_static_ops():
    overbudget = CandidatePatch(
        "overbudget",
        "y",
        Op("add", (
            Op("add", (Op("mul", (Var("x"), Lit(2))), Lit(1))),
            Lit(0),
        )),
    )

    report = validate(full_graph(), overbudget, evidence(), probes())

    assert not gate(report, "invariants").passed
    assert gate(report, "invariants").reason == "resource_budget_exceeded"
    assert gate(report, "invariants").detail["ast_nodes"]["after"] == 13
    assert gate(report, "invariants").detail["op_count"]["after"] == 4
