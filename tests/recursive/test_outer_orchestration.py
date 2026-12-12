"""M5-88 契约：方案 A1 外层编排（docs/0173）。

先红后绿：本文件先于实现落盘（实现前读数 10 failed in 0.59s）。
只断言装置性质、默认关闭、读取面与两道地板；**不**把"应当成功"写成判据——
外层在冻结装置下能否转正属实验结果，由结果文档登记，不由此文件代替。
"""

from __future__ import annotations

import ast
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from causal_rsi.ir import CausalIR, Lit, Node, Op, Var  # noqa: E402
from causal_rsi.modify import Evidence, self_modify_once, validate  # noqa: E402
from causal_rsi.modify.validate import ValidationConfig, _ast_size  # noqa: E402


def _load():
    """导入外层编排模块；不存在则红（实现前读数）。"""
    import importlib
    try:
        return importlib.import_module("causal_rsi.modify.orchestrate")
    except ImportError as exc:
        pytest.fail(f"实现前红：causal_rsi.modify.orchestrate 不存在（{exc}）")


def _const_graph(c=3, var="x"):
    """承载图：y = 常数 c，z = 2*y。"""
    return CausalIR([
        Node(var, "variable", (), Lit(0), {}),
        Node("y", "variable", (var,), Lit(c), {}),
        Node("z", "variable", ("y",), Op("mul", (Var("y"), Lit(2))), {}),
    ])


def _ev(eid, role, x, y, var="x"):
    return Evidence(eid, role, {var: x}, {"y": y, "z": 2 * y})


PROBES = {"p0": {"x": 0}, "p4": {"x": 4}, "p6": {"x": 6}}


def _two_counterexamples():
    """两段皆常数世界（x<2→3，x≥2→7）：一条 history ＋两条反例。"""
    return (
        _const_graph(3),
        (_ev("h1", "history", 1, 3),
         _ev("c1", "counterexample", 3, 7),
         _ev("c2", "counterexample", 5, 7)),
    )


def _one_counterexample():
    """一条 history ＋一条反例。"""
    return (
        _const_graph(3),
        (_ev("h1", "history", 1, 3), _ev("c1", "counterexample", 3, 7)),
    )


# ---------- 默认关闭与单开关 ----------

def test_single_switch_default_off():
    mod = _load()
    assert mod._OUTER_DECOMPOSITION is False
    import inspect
    params = inspect.signature(mod.self_modify_with_decomposition).parameters
    switches = [name for name in params if "decompos" in name or "outer" in name]
    assert switches == ["outer_decomposition"], switches
    assert params["outer_decomposition"].default is False


# ---------- F2：关臂与既有闭环逐字节等价 ----------

def test_off_arm_identical_to_inner_loop():
    mod = _load()
    graph, evidence = _two_counterexamples()
    inner = self_modify_once(graph, evidence, PROBES, enabled=True)
    outer = mod.self_modify_with_decomposition(
        graph, evidence, PROBES, enabled=True, outer_decomposition=False
    )
    assert type(outer) is type(inner)
    assert outer.to_json() == inner.to_json()


# ---------- F3：非失败状态不接管 ----------

def test_no_trigger_on_non_failure_statuses():
    mod = _load()
    graph, evidence = _one_counterexample()
    trace = mod.self_modify_with_decomposition(
        graph, evidence, PROBES, enabled=False, outer_decomposition=True
    )
    assert trace.status == "disabled"
    graph2, evidence2 = _one_counterexample()
    trace2 = mod.self_modify_with_decomposition(
        graph2, evidence2, PROBES, enabled=True, outer_decomposition=True
    )
    assert not hasattr(trace2, "split_points")


# ---------- 地板①：触发条件与分解前置互斥 ----------

def test_trigger_and_precondition_are_mutually_exclusive():
    """默认旗标下：≥2 反例 ⇒ 既有闭环 propose_failed（多 gap 约束）；
    仅 1 反例 ⇒ 分解前置不成立。两者无法同时满足，故接管分支不可达。"""
    mod = _load()
    from causal_rsi.concepts.decompose import should_decompose

    graph_a, ev_a = _two_counterexamples()
    inner_a = self_modify_once(graph_a, ev_a, PROBES, enabled=True)
    assert inner_a.status == "propose_failed", inner_a.status
    outer_a = mod.self_modify_with_decomposition(
        graph_a, ev_a, PROBES, enabled=True, outer_decomposition=True
    )
    assert type(outer_a) is type(inner_a)
    assert outer_a.to_json() == inner_a.to_json()

    graph_b, ev_b = _one_counterexample()
    inner_b = self_modify_once(graph_b, ev_b, PROBES, enabled=True)
    precondition_b = should_decompose(
        inner_b.original_graph, inner_b.evidence, failure_reason="counterexample_not_explained"
    )
    assert precondition_b is False
    assert not (inner_b.status == "no_valid_candidate" and precondition_b)


# ---------- 地板②：任何分解候选都越节点预算 ----------

def test_minimal_decompose_candidate_exceeds_node_budget():
    mod = _load()
    from causal_rsi.concepts.decompose import decompose

    graph, evidence = _one_counterexample()
    candidates = decompose(graph, evidence)
    assert candidates, "分解应给出候选"
    config = ValidationConfig()
    body = candidates[0].body
    assert _ast_size(body) > config.max_node_ast_nodes
    report = validate(graph, candidates[0], evidence, PROBES, config)
    assert report.passed is False
    reasons = {gate.reason for gate in report.gates if not gate.passed}
    assert "resource_budget_exceeded" in reasons, reasons


# ---------- 组合轨迹的规范化（不主张管线已跑通） ----------

def test_composed_trace_roundtrip_synthetic():
    mod = _load()
    trace = mod.ComposedTrace(
        "decomposed_rejected",
        {
            "enabled": True,
            "rollback_after_apply": False,
            "allow_rule_modification": False,
            "outer_decomposition": True,
        },
        "counterexample_not_explained",
        (2,),
        {},
        (),
        (),
        None,
        None,
        '{"x": 1}',
    )
    restored = mod.ComposedTrace.from_json(trace.to_json())
    assert restored.to_json() == trace.to_json()
    assert restored.status == "decomposed_rejected"


# ---------- F4 的静态部分：replay 不调用公开入口 ----------

def test_replay_is_type_strict_and_does_not_call_entry():
    mod = _load()
    with pytest.raises(TypeError):
        mod.replay_composed(object(), _const_graph(3), (), PROBES)
    source = Path(mod.__file__).read_text(encoding="utf-8")
    tree = ast.parse(source)
    target = next(
        node for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name == "replay_composed"
    )
    names = {n.id for n in ast.walk(target) if isinstance(n, ast.Name)}
    assert "self_modify_with_decomposition" not in names


# ---------- F5/O3：无预置形态名 ----------

def test_no_preset_names_or_grid():
    mod = _load()
    source = Path(mod.__file__).read_text(encoding="utf-8")
    for token in ("piecewise", "segmented", "breakpoint", "分段", "折点"):
        assert token not in source, token


# ---------- F6/O5：不复制四关 ----------

def test_no_duplicated_gates():
    mod = _load()
    source = Path(mod.__file__).read_text(encoding="utf-8")
    for token in ("explanatory_power", "falsifiability", "consistency", "invariants"):
        assert token not in source, token
    assert ".passed" in source


# ---------- O1：不读任务侧答案/族参数/种子 ----------

def test_read_surface_has_no_ground_truth():
    mod = _load()
    source = Path(mod.__file__).read_text(encoding="utf-8")
    for token in ("expected", "seed", "family", "truth", "world"):
        assert token not in source, token
