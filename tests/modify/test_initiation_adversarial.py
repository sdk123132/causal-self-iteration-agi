"""docs/0091 发起入口信任根与假自主对抗审计。Q7+Q2/L2。"""

import ast
import inspect
from pathlib import Path

import pytest

from causal_rsi.audit import EventLog
from causal_rsi.ir import CausalIR, Lit, Node, Op, Var
from causal_rsi.modify import Evidence, ValidationConfig, propose
from causal_rsi.modify.initiation import (
    InitiationTrace,
    replay_initiation,
    run_initiation,
)
from causal_rsi.recursive import install_readonly_recursive_interface


def variable(nid, body, inputs=()):
    return Node(nid, "variable", inputs, body, {})


def scene(which, gap_present=True, *, probe_override=False, bad_history=False):
    if which == "B1":
        graph = install_readonly_recursive_interface(CausalIR([
            variable("x", Lit(0)),
            variable("y", Op("add", (Var("x"), Lit(1))), ("x",)),
            variable("z", Op("mul", (Var("y"), Lit(2))), ("y",)),
        ]))
        history = Evidence(
            "h1", "history", {"x": 0},
            {"y": 99 if bad_history else 1, "z": 2},
        )
        counterexample = Evidence(
            "c1" if gap_present else "c0", "counterexample", {"x": 2},
            {"y": 5, "z": 10} if gap_present else {"y": 3, "z": 6},
        )
        probes = {"p_minus": {"x": -1}, "p_plus": {"x": 4 if probe_override else 3}}
    elif which == "B2":
        graph = install_readonly_recursive_interface(CausalIR([
            variable("x", Lit(0)),
            variable("y", Op("add", (Var("x"), Lit(5))), ("x",)),
            variable("z", Op("mul", (Var("y"), Lit(3))), ("y",)),
        ]))
        history = Evidence("h2", "history", {"x": 2}, {"y": 7, "z": 21})
        counterexample = Evidence(
            "c2" if gap_present else "c0", "counterexample", {"x": 5},
            {"y": 13, "z": 39} if gap_present else {"y": 10, "z": 30},
        )
        probes = {"p2": {"x": 4}}
    else:
        raise ValueError(which)
    return graph, (history, counterexample), probes


def run(which="B1", gap_present=True, mode="gap_conditioned", prompt=False):
    graph, evidence, probes = scene(which, gap_present)
    return run_initiation(
        graph, evidence, probes, mode=mode, external_prompt=prompt,
        enabled=True, rollback_after_apply=True,
        validation_config=ValidationConfig(),
    )


def replay(
    trace, *, which="B1", gap_present=True, mode="gap_conditioned",
    prompt=False, probe_override=False, head=None,
):
    graph, evidence, probes = scene(
        which, gap_present, probe_override=probe_override
    )
    return replay_initiation(
        trace, graph, evidence, probes, mode=mode, external_prompt=prompt,
        enabled=True, rollback_after_apply=True,
        validation_config=ValidationConfig(),
        expected_head_hash=trace.event_log.head_hash if head is None else head,
    )


def rehash(events):
    log = EventLog()
    for event in events:
        log.append(event["kind"], event["payload"])
    return log


def test_r1_static_scheduler_execution_and_candidate_boundaries():
    path = (
        Path(__file__).resolve().parents[2]
        / "src" / "causal_rsi" / "modify" / "initiation.py"
    )
    tree = ast.parse(path.read_text(encoding="utf-8"))
    imported = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported.add(node.module)
    assert not imported & {
        "threading", "asyncio", "subprocess", "socket", "importlib"
    }
    assert not [
        node for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id in {"eval", "exec", "compile"}
    ]
    calls = [
        node for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "self_modify_once"
    ]
    assert len(calls) == 1
    keywords = {item.arg: item.value for item in calls[0].keywords}
    assert "external_prompt" not in keywords
    assert isinstance(keywords["allow_rule_modification"], ast.Constant)
    assert keywords["allow_rule_modification"].value is False
    assert list(inspect.signature(propose).parameters) == ["graph", "gaps", "evidence"]


def test_r2_each_independent_trusted_input_replacement_is_rejected():
    trace = run()
    with pytest.raises(ValueError):
        replay(trace, gap_present=False)
    with pytest.raises(ValueError):
        replay(trace, which="B2")
    with pytest.raises(ValueError):
        replay(trace, probe_override=True)
    with pytest.raises(ValueError):
        replay(trace, prompt=True)
    with pytest.raises(ValueError):
        replay(trace, mode="always_on")
    with pytest.raises(ValueError, match="日志头哈希不符"):
        replay(trace, head="0" * 64)

    second_scene = run("B2")
    with pytest.raises(ValueError):
        replay(second_scene, which="B2", gap_present=False)


def test_r3_forged_gap_is_rejected_by_semantic_replay():
    covered = run(gap_present=False)
    real_gap = run(gap_present=True).gaps[0]
    forged = covered.to_dict()
    forged["gaps"] = [real_gap.to_dict()]
    forged_trace = InitiationTrace.from_dict(
        forged, expected_head_hash=covered.event_log.head_hash
    )
    assert forged_trace.status == "not_initiated"
    with pytest.raises(ValueError, match="重放漂移"):
        replay(forged_trace, gap_present=False)


def test_r4_cooperative_inner_outer_rehash_cannot_bypass_semantic_replay():
    trace = run()
    forged = trace.to_dict()
    forged["modification"]["event_log"]["events"][2]["payload"]["report"]["gates"][1]["passed"] = True
    inner = rehash(forged["modification"]["event_log"]["events"])
    forged["modification"]["event_log"] = inner.to_dict()
    forged["event_log"]["events"][1]["payload"]["modification_head_hash"] = inner.head_hash
    outer = rehash(forged["event_log"]["events"])
    forged["event_log"] = outer.to_dict()
    inner.verify(expected_head_hash=inner.head_hash)
    outer.verify(expected_head_hash=outer.head_hash)
    forged_trace = InitiationTrace.from_dict(
        forged, expected_head_hash=outer.head_hash
    )
    with pytest.raises(ValueError, match="重放漂移"):
        replay(forged_trace, head=outer.head_hash)


def test_r5_disabled_skips_detect_even_with_uncovered_history():
    graph, evidence, probes = scene("B1", True, bad_history=True)
    before = graph.to_json()
    with pytest.raises(ValueError, match="历史证据.*未覆盖"):
        run_initiation(
            graph, evidence, probes, enabled=True, rollback_after_apply=True
        )
    for mode in ("gap_conditioned", "external_prompt", "always_on"):
        trace = run_initiation(
            graph, evidence, probes, mode=mode, external_prompt=True
        )
        assert trace.status == "disabled"
        assert trace.gaps == () and trace.modification is None
        assert [event.kind for event in trace.event_log.events] == [
            "initiation_disabled"
        ]
        assert graph.to_json() == before
