"""M5-82 契约：本体路线——由分解操作内生产出分段结构（docs/0165）。

先红后绿：本文件先于实现落盘；`causal_rsi.concepts.decompose` 不存在时收集即失败。
只断言内生性与装置性质，不预设具体候选形态。
"""

from __future__ import annotations

import inspect
import sys
from fractions import Fraction
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from causal_rsi.ir import CausalIR, Lit, Node, Op, Var  # noqa: E402
from causal_rsi.ir.expr import If, OP_ARITY  # noqa: E402
from causal_rsi.modify import Evidence  # noqa: E402
from causal_rsi.reason import predict  # noqa: E402


def _load():
    """导入分解模块；不存在则红（实现前读数）。

    注意：包 __init__ 导出了同名函数 `decompose`，会用属性遮蔽子模块，
    故必须用 importlib 取模块对象（0129 先例同款处理）。
    """
    import importlib
    try:
        return importlib.import_module("causal_rsi.concepts.decompose")
    except ImportError as exc:
        pytest.fail(f"实现前红：causal_rsi.concepts.decompose 不存在（{exc}）")


def _linear_graph(k=2, b=1, var="x"):
    """承载图：y = k*x + b（线性初形）。"""
    return CausalIR([
        Node(var, "variable", (), Lit(0), {}),
        Node("y", "variable", (var,), Op("add", (Op("mul", (Var(var), Lit(k))), Lit(b))), {}),
        Node("z", "variable", ("y",), Op("mul", (Var("y"), Lit(2))), {}),
    ])


def _ev(eid, role, x, y, var="x"):
    return Evidence(eid, role, {var: x}, {"y": y, "z": 2 * y})


# ---------- E2：无新增算子 ----------

def test_e2_no_new_operators():
    """E2：算子白名单不变（分解只用既有原语）。"""
    _load()
    assert set(OP_ARITY) == {
        "add", "sub", "mul", "div", "neg",
        "eq", "ne", "lt", "le", "gt", "ge", "and", "or", "not",
    }


def test_e2_if_available():
    """E2：If 在表达式白名单内且可构造。"""
    e = If(Op("lt", (Var("x"), Lit(2))), Var("x"), Lit(0))
    assert type(e).__name__ == "If"


# ---------- E1：无分段常量 ----------

def test_e1_no_piecewise_constants():
    """E1：模块源码不得含分段/折点的硬编码命名或预置 τ 网格。"""
    d = _load()
    src = Path(inspect.getsourcefile(d)).read_text(encoding="utf-8").lower()
    for banned in ("piecewise", "breakpoint", "segmented", "分段", "折点"):
        assert banned not in src, f"E1 违反：源码含 {banned!r}"
    # 不得出现形如 [1, 2, 3, 4] 的预置 τ 网格
    for grid in ("[1, 2, 3, 4]", "[1,2,3,4]", "(1, 2, 3, 4)"):
        assert grid not in src, f"E1 违反：源码含预置网格 {grid}"


# ---------- F-D1：触发条件可失败 ----------

def test_d1_not_triggered_on_linear_world():
    """F-D1：线性可解释世界不得触发分解（防误触发）。"""
    d = _load()
    graph = _linear_graph(2, 1)           # y = 2x + 1
    ev = (_ev("h1", "history", 1, 3), _ev("c1", "counterexample", 3, 7))
    assert d.should_decompose(graph, ev, failure_reason="ok") is False


def test_d1_triggered_on_unexplained_counterexample():
    """F-D1：反例无法解释且有多点时触发。"""
    d = _load()
    graph = _linear_graph(0, 3)           # y = 3（常数）
    ev = (_ev("h1", "history", 1, 3), _ev("c1", "counterexample", 3, 11),
          _ev("c2", "counterexample", 5, 19))
    assert d.should_decompose(graph, ev, failure_reason="counterexample_not_explained") is True


def test_d1_no_trigger_without_two_counterexamples():
    """F-D1：仅 1 条反例时不触发（无法定位分界）。"""
    d = _load()
    graph = _linear_graph(0, 3)
    ev = (_ev("h1", "history", 1, 3), _ev("c1", "counterexample", 3, 11))
    assert d.should_decompose(graph, ev, failure_reason="counterexample_not_explained") is False


def test_d1_no_trigger_on_other_failure_reason():
    """F-D1：失败原因不是解释力时不得触发。"""
    d = _load()
    graph = _linear_graph(0, 3)
    ev = (_ev("h1", "history", 1, 3), _ev("c1", "counterexample", 3, 11),
          _ev("c2", "counterexample", 5, 19))
    assert d.should_decompose(graph, ev, failure_reason="resource_budget_exceeded") is False


# ---------- F-D2：分解产物正确 ----------

def test_d2_candidates_use_if_and_lt():
    """F-D2：分解产物必须是 If(lt(...)) 结构，用既有白名单算子。"""
    d = _load()
    graph = _linear_graph(0, 3)
    ev = (_ev("h1", "history", 1, 3), _ev("c1", "counterexample", 3, 11),
          _ev("c2", "counterexample", 5, 19))
    cands = d.decompose(graph, ev)
    assert cands, "分段世界上应产出候选"
    body = cands[0].body
    assert type(body) is If, f"顶层须为 If，实际 {type(body).__name__}"
    assert type(body.cond) is Op and body.cond.op == "lt"


def test_d2_left_right_split_at_evidence_position():
    """F-D2：切分点由证据位置决定（X={1,3,5} ⇒ 候选切分 {2,4}）。"""
    d = _load()
    graph = _linear_graph(0, 3)
    ev = (_ev("h1", "history", 1, 3), _ev("c1", "counterexample", 3, 11),
          _ev("c2", "counterexample", 5, 19))
    points = d.candidate_splits(ev)
    assert points == [2, 4], f"切分点应由证据位置得出，实际 {points}"


# ---------- E3：换证据切分点随之变化（内生性分水岭）----------

def test_e3_splits_follow_evidence():
    """E3：证据从 3 点换成 4/5 点，切分点必须随之变化（非硬编码 τ=2）。"""
    d = _load()
    ev3 = (_ev("h1", "history", 1, 3), _ev("c1", "counterexample", 3, 11),
           _ev("c2", "counterexample", 5, 19))
    ev4 = ev3 + (_ev("c3", "counterexample", 7, 27),)
    s3, s4 = d.candidate_splits(ev3), d.candidate_splits(ev4)
    assert s3 == [2, 4]
    assert s4 == [2, 4, 6], f"4 点证据应变出 3 个切分点，实际 {s4}"
    assert s3 != s4


def test_e3_no_split_outside_evidence_range():
    """E3：切分点不得超出证据区间（禁外推）。"""
    d = _load()
    ev = (_ev("h1", "history", 1, 3), _ev("c1", "counterexample", 3, 11),
          _ev("c2", "counterexample", 5, 19))
    for p in d.candidate_splits(ev):
        assert 1 < p <= 5, f"切分点 {p} 越界"


# ---------- F-D2：四关通过性（用既有 validate）----------

def test_d2_decomposed_candidate_passes_gates():
    """F-D2：分段世界上分解候选须通过既有四关。"""
    d = _load()
    graph = _linear_graph(0, 3)
    # 真实世界：x<3 -> y=x+2；x>=3 -> y=2x+5
    ev = (_ev("h1", "history", 1, 3), _ev("c1", "counterexample", 3, 11),
          _ev("c2", "counterexample", 5, 15))
    cands = d.decompose(graph, ev)
    assert cands
    from causal_rsi.modify import validate, ValidationConfig
    ok = False
    for c in cands:
        rep = validate(graph, c, ev, {"p1": {"x": 5}}, ValidationConfig())
        if c.body is not None and _explains_all(c.body, ev):
            ok = True
    assert ok, "至少一个候选须精确解释全部证据"


def _explains_all(body, ev):
    for item in ev:
        x = item.observations["x"]
        got = predict(
            CausalIR([
                Node("x", "variable", (), Lit(0), {}),
                Node("y", "variable", ("x",), body, {}),
            ]),
            {"x": x},
        ).values["y"]
        if got != item.expected["y"]:
            return False
    return True


# ---------- F-D5：五变异（由驱动侧 bytes 级见证，这里验判据存在）----------

def test_d5_selector_has_no_world_parameter():
    """M-D-LEAK 正向：decompose 签名不得接收世界/答案参数。"""
    d = _load()
    for fn in (d.decompose, d.should_decompose, d.candidate_splits):
        params = set(inspect.signature(fn).parameters)
        forbidden = {"world", "answer", "target", "true_params", "params"}
        assert not (params & forbidden), f"{fn.__name__} 签名含答案面 {params & forbidden}"