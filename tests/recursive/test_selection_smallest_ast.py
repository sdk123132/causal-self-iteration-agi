"""M5-131 契约：S1 选择规则（全部通过者中取 AST 最小），docs/0223。

先红后绿：`causal_rsi.concepts.select_smallest` 不存在时收集即失败。
"""

from __future__ import annotations

import hashlib
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from causal_rsi.ir import CausalIR, Lit, Node, Op, Var  # noqa: E402
from causal_rsi.modify import Evidence, validate  # noqa: E402
from causal_rsi.modify.patch import materialize_candidate  # noqa: E402
from causal_rsi.modify.validate import ValidationConfig, _ast_size  # noqa: E402
from causal_rsi.concepts.decompose import decompose  # noqa: E402
from causal_rsi.concepts.decompose_nested import decompose_nested  # noqa: E402
from causal_rsi.reason import predict  # noqa: E402

SCOPED = ValidationConfig(max_total_ast_nodes=16, max_node_ast_nodes=12, max_total_ops=5)
PROBES = {"p0": {"x": 0}, "p8": {"x": 8}}
HELDOUT = (2, 4, 6)


def _load():
    import importlib
    try:
        return importlib.import_module("causal_rsi.concepts.select_smallest")
    except ImportError as exc:
        pytest.fail(f"实现前红：causal_rsi.concepts.select_smallest 不存在（{exc}）")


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
    return tuple(Evidence(f"h{i}", "history", {"x": x}, {"y": _world(c, x), "z": 2 * _world(c, x)})
                 for i, x in enumerate((1, 3, 5, 7), start=1))


def _errs(graph, c):
    return sum(int(abs(predict(graph, {"x": x}).values["y"] - _world(c, x))) for x in HELDOUT)


# ---------- S1：取 AST 最小 ----------

def test_s1_picks_smallest_ast():
    mod = _load()
    c = (3, 13, 22)
    graph, ev = _carrier(), _evidence(c)
    candidates = tuple(decompose(graph, ev)) + tuple(decompose_nested(graph, ev))
    picked = mod.select_smallest_ast(graph, ev, PROBES, candidates, SCOPED)
    assert picked is not None
    passing = [cand for cand in candidates if validate(graph, cand, ev, PROBES, SCOPED).passed]
    assert picked in passing or picked.candidate_id in {cand.candidate_id for cand in passing}
    assert _ast_size(picked.body) == min(_ast_size(cand.body) for cand in passing)


# ---------- S2：选中的正确结构误差为 0 ----------

def test_s2_selected_candidate_scores_zero():
    mod = _load()
    c = (3, 13, 22)
    graph, ev = _carrier(), _evidence(c)
    candidates = tuple(decompose(graph, ev)) + tuple(decompose_nested(graph, ev))
    picked = mod.select_smallest_ast(graph, ev, PROBES, candidates, SCOPED)
    assert picked is not None
    assert _errs(materialize_candidate(graph, picked), c) == 0


# ---------- S3：保真 ----------

def test_s3_fidelity_holds():
    mod = _load()
    c = (3, 13, 22)
    graph, ev = _carrier(), _evidence(c)
    candidates = tuple(decompose(graph, ev)) + tuple(decompose_nested(graph, ev))
    picked = mod.select_smallest_ast(graph, ev, PROBES, candidates, SCOPED)
    applied = materialize_candidate(graph, picked)
    for item in ev:
        assert predict(applied, item.observations).values["y"] == item.expected["y"]


# ---------- S4：局部性 ----------

def test_s4_existing_sources_untouched():
    files = [
        ROOT / "src" / "causal_rsi" / "concepts" / "decompose.py",
        ROOT / "src" / "causal_rsi" / "modify" / "loop.py",
        ROOT / "src" / "causal_rsi" / "modify" / "propose.py",
    ]
    before = [hashlib.sha256(p.read_bytes()).hexdigest() for p in files]
    _load()
    after = [hashlib.sha256(p.read_bytes()).hexdigest() for p in files]
    assert before == after


def test_s4_not_imported_by_existing_paths():
    mod = _load()
    assert mod.__name__ == "causal_rsi.concepts.select_smallest"
    for rel in ("modify/loop.py", "modify/orchestrate.py", "modify/orchestrate_query.py"):
        text = (ROOT / "src" / "causal_rsi" / rel).read_text(encoding="utf-8")
        assert "select_smallest" not in text

# ---------- S1′：必须忽略"更小但不通过四关"的候选 ----------

def test_s1_ignores_smaller_non_passing_candidate():
    mod = _load()
    from causal_rsi.modify.propose import CandidatePatch
    c = (3, 13, 22)
    graph, ev = _carrier(), _evidence(c)
    # 极小但错误：常数 999 只有 1 个节点，必然解释不了任何证据
    tiny_wrong = CandidatePatch("zz_tiny_wrong", "y", Lit(999))
    passing = [cand for cand in decompose(graph, ev) + decompose_nested(graph, ev)
               if validate(graph, cand, ev, PROBES, SCOPED).passed]
    assert passing, "本用例需要至少一个通过者"
    picked = mod.select_smallest_ast(graph, ev, PROBES, (tiny_wrong,) + tuple(passing), SCOPED)
    assert picked is not None
    assert picked.candidate_id != "zz_tiny_wrong"
