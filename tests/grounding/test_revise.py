"""M3-13：L4 持续修正差距补齐契约测试（按 docs/0058 §4 冻结）。

纲领坐标：Q4/L4（主）；Q7 装置判别力先行；Q2 信任根边界延续。
冻结流池 _POOL=(2,3,4,5,6,7,8)：n_prop=2/n_hold=3/hold_seed=0 时
提议段 x=(2,3)、留出段 x=(4,5,6)。世界源全部写在本测试文件内。
"""
from __future__ import annotations

import ast
from pathlib import Path

import pytest

from causal_rsi.concepts.guard import ConceptCandidate, ConceptVerdict
from causal_rsi.concepts.loop import replay_concept_loop, run_concept_loop
from causal_rsi.grounding import GroundingSample, emerge_concept
from causal_rsi.ir.expr import Op, Var, expr_to_dict
from causal_rsi.ir.node import Node

_POOL = (2, 3, 4, 5, 6, 7, 8)


class _StreamSource:
    """环境侧世界源：按冻结 x 池与 y 函数产出确定性样本流。"""

    def __init__(self, y_fn) -> None:
        self._y_fn = y_fn

    def __call__(self, n_prop: int, n_hold: int, hold_seed: int):
        if n_prop < 1 or n_hold < 1:
            return ()
        prop_xs = _POOL[:n_prop]
        hold_all = _POOL[n_prop:]
        rotate = hold_seed % len(hold_all)
        hold_xs = (hold_all[rotate:] + hold_all[:rotate])[:n_hold]
        samples = [
            GroundingSample({"x": x}, {"x": x}, {"y": self._y_fn(x)})
            for x in prop_xs
        ]
        samples += [
            GroundingSample({"x": x}, {"x": x}, {"y": self._y_fn(x)})
            for x in hold_xs
        ]
        return tuple(samples)


_square_world = _StreamSource(lambda x: x * x)
_cubic_world = _StreamSource(lambda x: x * x * x)


class _EmptySource:
    """NC-R1：空流。"""

    def __call__(self, n_prop: int, n_hold: int, hold_seed: int):
        return ()


def _phase_one_installed():
    """阶段一：平方世界初始接地，返回 emerge 产出与 loop 结果（M1 信念图）。"""
    outcome = emerge_concept(_square_world, "y")
    assert outcome.status == "emerged"
    result = run_concept_loop(
        outcome.original, outcome.candidate, outcome.materialized,
        outcome.proposal_evidence, outcome.heldout, outcome.ladder_points,
    )
    assert result.terminal_state == "installed_verified"
    return outcome, result


# ------------------------------------------------------------------- R1


def test_r1_revision_loop_seven_events_exact_payloads() -> None:
    """R1：世界翻转后的修正闭环七事件逐 payload 精确对照（gap/阶梯反映旧图）。"""
    _, first = _phase_one_installed()
    base_graph = first_event_installed_graph()
    revised = emerge_concept(_cubic_world, "y", base_graph=base_graph)
    assert revised.status == "emerged"
    assert revised.original.content_hash() == base_graph.content_hash()
    result = run_concept_loop(
        revised.original, revised.candidate, revised.materialized,
        revised.proposal_evidence, revised.heldout, revised.ladder_points,
    )
    assert result.terminal_state == "installed_verified"
    events = result.event_log.events
    assert [event.kind for event in events] == [
        "gap_detected", "candidate_proposed", "concept_verdict",
        "concept_installed", "ladder1_prediction",
        "ladder2_intervention", "ladder3_counterfactual",
    ]
    # gap 读数反映旧接地变量 m2 的失配（actual=x²），而非 fresh G0 的 x。
    assert events[0].payload == {
        "target": "y",
        "mismatches": [
            {"eid": "p1_2_8", "actual": 4, "expected": 8},
            {"eid": "p2_3_27", "actual": 9, "expected": 27},
        ],
    }
    assert events[1].payload == {"candidate": revised.candidate.to_dict()}
    assert events[1].payload["candidate"]["new_variable"] == "m3"
    assert events[2].payload == {
        "verdict": ConceptVerdict(
            "concept_candidate_restricted",
            {
                "s2_affine_body": False,
                "s3_heldout_supported": True,
                "s4_affine_reachable": False,
            },
            {},
        ).to_dict()
    }
    assert events[3].payload == {
        "original_hash": revised.original.content_hash(),
        "installed_hash": revised.materialized.content_hash(),
        "new_variable": "m3",
        "rewire_target": "y",
    }
    assert events[4].payload == {
        "observation": {"x": 3}, "baseline": 9, "installed": 27, "independent": 27,
    }
    assert events[5].payload == {
        "actions": {"x": 4}, "baseline": 16, "installed": 64, "independent": 64,
    }
    assert events[6].payload == {
        "factual": {"x": 2}, "actions": {"x": 6}, "factual_y": 8,
        "baseline": 36, "installed": 216, "independent": 216,
    }
    assert result.ladder == {
        "l1": {"baseline": 9, "installed": 27, "independent": 27},
        "l2": {"baseline": 16, "installed": 64, "independent": 64},
        "l3": {"factual_y": 8, "baseline": 36, "installed": 216, "independent": 216},
    }


def first_event_installed_graph():
    """阶段一的物化图（M1 信念图）：x + m2: mul(x,x) + y: Var(m2)。"""
    outcome = emerge_concept(_square_world, "y")
    return outcome.materialized


def test_r1_zero_drift_and_semantic_replay() -> None:
    """R1：修正路径零漂移＋语义重放精确相等。"""
    base_graph = first_event_installed_graph()
    first = emerge_concept(_cubic_world, "y", base_graph=base_graph)
    second = emerge_concept(_cubic_world, "y", base_graph=base_graph)
    assert first.to_json() == second.to_json()
    inputs = (
        first.original, first.candidate, first.materialized,
        first.proposal_evidence, first.heldout, first.ladder_points,
    )
    run_a = run_concept_loop(*inputs)
    run_b = run_concept_loop(*inputs)
    assert run_a.event_log.head_hash == run_b.event_log.head_hash
    assert run_a.to_json() == run_b.to_json()
    replayed = replay_concept_loop(
        *inputs,
        recorded=run_a.event_log,
        expected_head_hash=run_a.event_log.head_hash,
    )
    assert replayed.to_json() == run_a.to_json()
    assert replayed.event_log.to_json() == run_a.event_log.to_json()


# ------------------------------------------------------------------- R2


def test_r2_replacement_semantics() -> None:
    """R2：y 改写为 Var(m3)、m2 保留、diff 恰单点新增＋单目标改写。"""
    base_graph = first_event_installed_graph()
    revised = emerge_concept(_cubic_world, "y", base_graph=base_graph)
    m2_before = base_graph.node("m2")
    m2_after = revised.materialized.node("m2")
    assert m2_after == m2_before
    diff = base_graph.diff(revised.materialized)
    assert diff["removed"] == []
    assert [item["nid"] for item in diff["added"]] == ["m3"]
    assert [item["nid"] for item in diff["changed"]] == ["y"]
    assert diff["changed"][0]["after"]["body"] == {
        "type": "var", "name": "m3",
    }
    y_node = revised.materialized.node("y")
    assert isinstance(y_node.body, Var) and y_node.body.name == "m3"
    assert y_node.inputs == ("m3",)
    # 新增节点定义体与候选定义一致。
    assert expr_to_dict(revised.materialized.node("m3").body) == expr_to_dict(
        revised.candidate.definition
    )
    # m2 与 m3 定义体区分（防止假替换）。
    assert expr_to_dict(revised.materialized.node("m2").body) == {
        "type": "op", "op": "mul",
        "args": [{"type": "var", "name": "x"}, {"type": "var", "name": "x"}],
    }


# ------------------------------------------------------------------- R3


def test_r3_directionality_rejected_and_backslide() -> None:
    """R3：(i) 立方候选喂平方流留出失配→rejected_by_guard；(ii) 回摆显式 ValueError。"""
    # (i) 方向性拒绝：立方候选 + 立方提议证据 + 平方留出证据。
    square = emerge_concept(_square_world, "y")
    cubic = emerge_concept(_cubic_world, "y")
    mismatched = run_concept_loop(
        square.original, cubic.candidate, cubic.materialized,
        cubic.proposal_evidence, square.heldout, cubic.ladder_points,
    )
    assert mismatched.terminal_state == "rejected_by_guard"
    assert "rejected_no_support" in (mismatched.verdict_json or "")
    # (ii) 世界回摆：平方流 + 含 m2 的 M1 -> 显式 ValueError 词汇冲突。
    base_graph = first_event_installed_graph()
    with pytest.raises(ValueError, match="m2"):
        emerge_concept(_square_world, "y", base_graph=base_graph)


# ------------------------------------------------------------------- R4


def test_r4_input_immutability_and_fresh_path_unchanged() -> None:
    """R4：base_graph 调用方图前后零变化；默认参数路径与 fresh 产出精确一致。"""
    base_graph = first_event_installed_graph()
    before = base_graph.content_hash()
    before_json = base_graph.to_json()
    revised = emerge_concept(_cubic_world, "y", base_graph=base_graph)
    assert base_graph.content_hash() == before
    assert base_graph.to_json() == before_json
    assert revised.original.content_hash() == before
    # 默认参数（不传 base_graph）与显式 None 等价，且等于 fresh 路径产出。
    fresh = emerge_concept(_cubic_world, "y")
    via_none = emerge_concept(_cubic_world, "y", base_graph=None)
    assert via_none.to_json() == fresh.to_json()


# ------------------------------------------------------------------- R5/R6


_GROUNDING_DIR = (
    Path(__file__).resolve().parents[2] / "src" / "causal_rsi" / "grounding"
)
_EMERGE_PY = _GROUNDING_DIR / "emerge.py"
_INIT_PY = _GROUNDING_DIR / "__init__.py"


def _import_faces(path: Path):
    tree = ast.parse(path.read_text(encoding="utf-8"))
    absolute: set[str] = set()
    relative: set[tuple[int, str | None]] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                absolute.add(alias.name.split(".")[0])
        elif isinstance(node, ast.ImportFrom):
            if node.level == 0:
                absolute.add((node.module or "").split(".")[0])
            else:
                relative.add((node.level, node.module))
    return absolute, relative


def test_r5_non_training_import_face() -> None:
    """R5：import 面仍仅标准库＋既有 ir/concepts（0054 J5 冻结集合不变）。"""
    absolute, relative = _import_faces(_EMERGE_PY)
    assert absolute <= {"__future__", "collections", "fractions"}
    assert relative <= {
        (2, "concepts.guard"), (2, "concepts.loop"),
        (2, "ir.expr"), (2, "ir.graph"), (2, "ir.node"),
    }
    for path in (_EMERGE_PY, _INIT_PY):
        text = path.read_text(encoding="utf-8")
        for banned in ("random", "numpy", "torch", "eval(", "exec("):
            assert banned not in text, f"{path.name} 含禁依赖: {banned}"


def test_r6_trust_root_continuation() -> None:
    """R6：零引用 _ALLOWED_ORDERS/rule 可写集/修改面/v2–v6 旗标。"""
    banned = (
        "_ALLOWED_ORDERS",
        "allow_rule_modification",
        "affine_target_enabled",
        "covered_counterexample_monotonic",
        "modify",
        "version",
    )
    for path in (_EMERGE_PY, _INIT_PY):
        text = path.read_text(encoding="utf-8")
        for token in banned:
            assert token not in text, f"{path.name} 引用禁面: {token}"


# ----------------------------------------------------------------- 负对照


def test_nc_r1_empty_stream_with_base_raises() -> None:
    """NC-R1：空流（带 base_graph）-> 显式 ValueError。"""
    base_graph = first_event_installed_graph()
    with pytest.raises(ValueError, match="提议段为空"):
        emerge_concept(_EmptySource(), "y", base_graph=base_graph)


def test_nc_r2_no_matching_stream_base_unchanged() -> None:
    """NC-R2：y=2^x 无匹配 -> no_emergent_candidate 且 base_graph 零变化。"""
    base_graph = first_event_installed_graph()
    before = base_graph.content_hash()
    outcome = emerge_concept(
        _StreamSource(lambda x: 2 ** x), "y", base_graph=base_graph
    )
    assert outcome.status == "no_emergent_candidate"
    assert outcome.candidate is None
    assert outcome.materialized is None
    assert outcome.original is None
    assert base_graph.content_hash() == before


def test_nc_r3_tampered_revision_candidate_rejected() -> None:
    """NC-R3：篡改修正候选 rewire_body -> 既有 guard ValueError 拒绝。"""
    base_graph = first_event_installed_graph()
    revised = emerge_concept(_cubic_world, "y", base_graph=base_graph)
    tampered = ConceptCandidate(
        revised.candidate.candidate_id,
        revised.candidate.new_variable,
        revised.candidate.definition,
        revised.candidate.rewire_target,
        Op("add", (Var("m3"), Var("x"))),
    )
    with pytest.raises(ValueError, match="rewire_body 不符"):
        run_concept_loop(
            revised.original, tampered, revised.materialized,
            revised.proposal_evidence, revised.heldout, revised.ladder_points,
        )
