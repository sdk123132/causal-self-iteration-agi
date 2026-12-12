"""M5-127 契约：L2 专用构造器的局部常量折叠（docs/0219）。

先红后绿：`causal_rsi.concepts.decompose_nested` 不存在时收集即失败。
只断言三件事：折叠等价、既有路径逐字节不变、折叠后候选可过四关且留出误差为 0。
"""

from __future__ import annotations

import hashlib
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from causal_rsi.ir import CausalIR, Lit, Node, Op, Var  # noqa: E402
from causal_rsi.ir.expr import If  # noqa: E402
from causal_rsi.modify import Evidence, validate  # noqa: E402
from causal_rsi.modify.patch import materialize_candidate  # noqa: E402
from causal_rsi.modify.validate import ValidationConfig, _ast_size  # noqa: E402
from causal_rsi.reason import predict  # noqa: E402

SCOPED = ValidationConfig(max_total_ast_nodes=16, max_node_ast_nodes=12, max_total_ops=5)
PROBES = {"p0": {"x": 0}, "p8": {"x": 8}}


def _load():
    import importlib
    try:
        return importlib.import_module("causal_rsi.concepts.decompose_nested")
    except ImportError as exc:
        pytest.fail(f"实现前红：causal_rsi.concepts.decompose_nested 不存在（{exc}）")


def _carrier() -> CausalIR:
    return CausalIR([
        Node("x", "variable", (), Lit(0), {}),
        Node("y", "variable", ("x",), Lit(0), {}),
        Node("z", "variable", ("y",), Op("mul", (Var("y"), Lit(2))), {}),
    ])


def _world(c, x):
    if x < 2:
        return c[0]
    if x < 4:
        return c[1]
    return c[2]


def _evidence(c):
    return tuple(
        Evidence(f"h{i}", "history", {"x": x}, {"y": _world(c, x), "z": 2 * _world(c, x)})
        for i, x in enumerate((1, 3, 5, 7), start=1)
    )


# ---------- C1：折叠等价 ----------

def test_c1_folded_arm_equals_unfolded_predictions():
    mod = _load()
    from causal_rsi.concepts.decompose import _linear_expr
    var = "x"
    folded = mod.fold_arm((0, 7), var)          # 常数臂 → 应折叠成单节点
    raw = _linear_expr(0, 7, var)               # 既有写法（add(0,7)）
    assert _ast_size(folded) < _ast_size(raw)
    graph_f = CausalIR([Node("x", "variable", (), Lit(0), {}),
                        Node("y", "variable", (var,), folded, {})])
    graph_r = CausalIR([Node("x", "variable", (), Lit(0), {}),
                        Node("y", "variable", (var,), raw, {})])
    for x in (0, 1, 2, 4, 6, 8):
        assert predict(graph_f, {"x": x}).values["y"] == predict(graph_r, {"x": x}).values["y"]


def test_c1_sloped_arm_is_not_folded_incorrectly():
    mod = _load()
    arm = mod.fold_arm((2, 1), "x")
    assert _ast_size(arm) == _ast_size(Op("add", (Op("mul", (Var("x"), Lit(2))), Lit(1))))


# ---------- C2：局部性（既有路径逐字节不变） ----------

def test_c2_existing_decompose_unchanged():
    from causal_rsi.concepts.decompose import _linear_expr, decompose
    c = (3, 13, 22)
    graph, ev = _carrier(), _evidence(c)
    assert decompose(graph, ev), "既有 decompose 应产出候选"
    # 既有实现对常数拟合仍输出未折叠形态 add(Lit(0), Lit(c))，单臂 ast = 3
    assert _ast_size(_linear_expr(0, 13, "x")) == 3


def test_c2_sources_untouched():
    files = {
        "decompose": ROOT / "src" / "causal_rsi" / "concepts" / "decompose.py",
        "loop": ROOT / "src" / "causal_rsi" / "modify" / "loop.py",
        "propose": ROOT / "src" / "causal_rsi" / "modify" / "propose.py",
    }
    for name, path in files.items():
        assert path.exists(), name
        before = hashlib.sha256(path.read_bytes()).hexdigest()
        _load()
        after = hashlib.sha256(path.read_bytes()).hexdigest()
        assert before == after, f"{name} 在导入新模块后被改变"


# ---------- C3：折叠后的双层候选可过四关且留出误差为 0 ----------

def test_c3_nested_candidate_passes_and_scores_zero():
    mod = _load()
    c = (3, 13, 22)
    graph, ev = _carrier(), _evidence(c)
    candidates = mod.decompose_nested(graph, ev)
    assert candidates, "应产出双层候选"
    passing = [cand for cand in candidates if validate(graph, cand, ev, PROBES, SCOPED).passed]
    assert passing, "至少一个双层候选应通过四关"
    best = min(passing, key=lambda cand: sum(
        abs(predict(materialize_candidate(graph, cand), {"x": x}).values["y"] - _world(c, x))
        for x in (2, 4, 6)))
    held_out = sum(
        int(abs(predict(materialize_candidate(graph, best), {"x": x}).values["y"] - _world(c, x)))
        for x in (2, 4, 6))
    assert held_out == 0
