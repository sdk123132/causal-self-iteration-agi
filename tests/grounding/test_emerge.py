"""M3-10：接地接口化最小判别契约测试（按 docs/0054 §4 冻结）。

纲领坐标：Q4/L4（主）；Q7 装置判别力先行；Q2 信任根边界延续。
世界源（环境侧模拟）全部写在本测试文件内，不进生产模块，以见证
"可插拔"：grounding 生产代码不 import 任何具体世界源。
冻结流池 _POOL=(2,3,4,5,6,7,8)：n_prop=2/n_hold=3/hold_seed=0 时
提议段 x=(2,3)、留出段 x=(4,5,6)，保证三阶梯查询点 baseline≠independent。
"""
from __future__ import annotations

import ast
from pathlib import Path

import pytest

from causal_rsi.concepts.guard import ConceptCandidate, ConceptVerdict
from causal_rsi.concepts.loop import replay_concept_loop, run_concept_loop
from causal_rsi.grounding import EmergeOutcome, GroundingSample, emerge_concept
from causal_rsi.ir.expr import Lit, Op, Var, expr_to_dict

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


class _ReplacedYSource:
    """J2：只替换流中 y 值（样本位置与数量不变）的世界源。"""

    def __init__(self, inner, y_fn) -> None:
        self._inner = inner
        self._y_fn = y_fn

    def __call__(self, n_prop: int, n_hold: int, hold_seed: int):
        return tuple(
            GroundingSample(
                s.observations, s.actions, {"y": self._y_fn(s.observations["x"])}
            )
            for s in self._inner(n_prop, n_hold, hold_seed)
        )


class _TruncatedSource:
    """J2：截断留出段的世界源（少一条留出样本）。"""

    def __init__(self, inner) -> None:
        self._inner = inner

    def __call__(self, n_prop: int, n_hold: int, hold_seed: int):
        return self._inner(n_prop, n_hold, hold_seed)[: n_prop + n_hold - 1]


class _HoldoutShiftedSource:
    """J2/J4：提议段不变、留出段 y 全部 +1 的世界源。"""

    def __call__(self, n_prop: int, n_hold: int, hold_seed: int):
        stream = _square_world(n_prop, n_hold, hold_seed)
        return tuple(
            GroundingSample(
                s.observations,
                s.actions,
                {"y": s.expected["y"] + (0 if index < n_prop else 1)},
            )
            for index, s in enumerate(stream)
        )


class _EmptySource:
    """NC-G1：空流。"""

    def __call__(self, n_prop: int, n_hold: int, hold_seed: int):
        return ()


# ------------------------------------------------------------- 数据契约


def test_grounding_sample_contract() -> None:
    """GroundingSample：不可变、严格 int 值域、防御性拷贝。"""
    sample = GroundingSample({"x": 2}, {"x": 2}, {"y": 4})
    assert sample.observations == {"x": 2}
    assert sample.actions == {"x": 2}
    assert sample.expected == {"y": 4}
    assert sample.to_dict() == {
        "observations": {"x": 2}, "actions": {"x": 2}, "expected": {"y": 4},
    }
    observations = {"x": 3}
    guarded = GroundingSample(observations, {"x": 3}, {"y": 9})
    observations["x"] = 99
    assert guarded.observations == {"x": 3}
    leaked = guarded.observations
    leaked["x"] = 99
    assert guarded.observations == {"x": 3}
    with pytest.raises(ValueError):
        GroundingSample({"x": True}, {"x": 1}, {"y": 1})
    with pytest.raises(ValueError):
        GroundingSample({"x": 1.5}, {"x": 1}, {"y": 1})
    with pytest.raises(ValueError):
        GroundingSample({}, {"x": 1}, {"y": 1})
    with pytest.raises(AttributeError):
        guarded.observations = {"x": 1}  # type: ignore[misc]
    assert guarded == GroundingSample({"x": 3}, {"x": 3}, {"y": 9})


def test_world_sources_pure_zero_drift() -> None:
    """世界源协议：同参两次调用零漂移（纯函数式，无隐藏状态）。"""
    for world in (_square_world, _cubic_world):
        first = world(2, 3, 0)
        second = world(2, 3, 0)
        assert first == second
        assert [s.expected["y"] for s in first] == [s.expected["y"] for s in second]


# ------------------------------------------------------------------- J1


def test_j1_cross_world_discrimination() -> None:
    """J1：同一代码路径接不同世界流，产出不同新变量与候选。"""
    square = emerge_concept(_square_world, "y")
    cubic = emerge_concept(_cubic_world, "y")
    assert square.status == "emerged"
    assert cubic.status == "emerged"
    assert square.candidate.new_variable == "m2"
    assert expr_to_dict(square.candidate.definition) == {
        "type": "op", "op": "mul",
        "args": [{"type": "var", "name": "x"}, {"type": "var", "name": "x"}],
    }
    assert cubic.candidate.new_variable == "m3"
    assert expr_to_dict(cubic.candidate.definition) == {
        "type": "op", "op": "mul",
        "args": [
            {
                "type": "op", "op": "mul",
                "args": [{"type": "var", "name": "x"}, {"type": "var", "name": "x"}],
            },
            {"type": "var", "name": "x"},
        ],
    }
    assert square.candidate.to_json() != cubic.candidate.to_json()
    square_eids = {e.eid for e in square.proposal_evidence + square.heldout}
    cubic_eids = {e.eid for e in cubic.proposal_evidence + cubic.heldout}
    assert square_eids == {"p1_2_4", "p2_3_9", "h1_4_16", "h2_5_25", "h3_6_36"}
    assert cubic_eids == {"p1_2_8", "p2_3_27", "h1_4_64", "h2_5_125", "h3_6_216"}
    assert square_eids != cubic_eids


# ------------------------------------------------------------------- J2


def test_j2_replaced_y_switches_to_square_family() -> None:
    """J2：立方流的 y 值替换为 x² 值后，产出变为平方族候选。"""
    replaced = emerge_concept(
        _ReplacedYSource(_cubic_world, lambda x: x * x), "y"
    )
    square = emerge_concept(_square_world, "y")
    assert replaced.status == "emerged"
    assert replaced.candidate.new_variable == "m2"
    assert replaced.to_json() == square.to_json()


def test_j2_truncated_stream_changes_evidence_scale() -> None:
    """J2：截断流改变证据规模（留出证据 3 -> 2）。"""
    full = emerge_concept(_square_world, "y")
    truncated = emerge_concept(_TruncatedSource(_square_world), "y")
    assert full.status == truncated.status == "emerged"
    assert len(full.heldout) == 3
    assert len(truncated.heldout) == 2
    assert len(full.proposal_evidence) == len(truncated.proposal_evidence) == 2


def test_j2_holdout_value_shift_changes_outcome() -> None:
    """J2：替换流中留出段 y 值 -> 显式无候选（输出对流敏感）。"""
    shifted = emerge_concept(_HoldoutShiftedSource(), "y")
    assert shifted.status == "no_emergent_candidate"
    assert shifted.candidate is None


# ------------------------------------------------------------------- J3


def test_j3_square_loop_seven_events_exact_payloads() -> None:
    """J3：平方世界产出过 run_concept_loop，七事件逐 payload 精确对照。"""
    outcome = emerge_concept(_square_world, "y")
    result = run_concept_loop(
        outcome.original, outcome.candidate, outcome.materialized,
        outcome.proposal_evidence, outcome.heldout, outcome.ladder_points,
    )
    assert result.terminal_state == "installed_verified"
    events = result.event_log.events
    assert [event.kind for event in events] == [
        "gap_detected", "candidate_proposed", "concept_verdict",
        "concept_installed", "ladder1_prediction",
        "ladder2_intervention", "ladder3_counterfactual",
    ]
    assert events[0].payload == {
        "target": "y",
        "mismatches": [
            {"eid": "p1_2_4", "actual": 2, "expected": 4},
            {"eid": "p2_3_9", "actual": 3, "expected": 9},
        ],
    }
    assert events[1].payload == {"candidate": outcome.candidate.to_dict()}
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
        "original_hash": outcome.original.content_hash(),
        "installed_hash": outcome.materialized.content_hash(),
        "new_variable": "m2",
        "rewire_target": "y",
    }
    assert events[4].payload == {
        "observation": {"x": 3}, "baseline": 3, "installed": 9, "independent": 9,
    }
    assert events[5].payload == {
        "actions": {"x": 4}, "baseline": 4, "installed": 16, "independent": 16,
    }
    assert events[6].payload == {
        "factual": {"x": 2}, "actions": {"x": 6}, "factual_y": 4,
        "baseline": 6, "installed": 36, "independent": 36,
    }
    assert result.ladder == {
        "l1": {"baseline": 3, "installed": 9, "independent": 9},
        "l2": {"baseline": 4, "installed": 16, "independent": 16},
        "l3": {"factual_y": 4, "baseline": 6, "installed": 36, "independent": 36},
    }


def test_j3_cubic_loop_seven_events_exact_payloads() -> None:
    """J3：立方世界产出过 run_concept_loop，七事件逐 payload 精确对照。"""
    outcome = emerge_concept(_cubic_world, "y")
    result = run_concept_loop(
        outcome.original, outcome.candidate, outcome.materialized,
        outcome.proposal_evidence, outcome.heldout, outcome.ladder_points,
    )
    assert result.terminal_state == "installed_verified"
    events = result.event_log.events
    assert [event.kind for event in events] == [
        "gap_detected", "candidate_proposed", "concept_verdict",
        "concept_installed", "ladder1_prediction",
        "ladder2_intervention", "ladder3_counterfactual",
    ]
    assert events[0].payload == {
        "target": "y",
        "mismatches": [
            {"eid": "p1_2_8", "actual": 2, "expected": 8},
            {"eid": "p2_3_27", "actual": 3, "expected": 27},
        ],
    }
    assert events[1].payload == {"candidate": outcome.candidate.to_dict()}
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
        "original_hash": outcome.original.content_hash(),
        "installed_hash": outcome.materialized.content_hash(),
        "new_variable": "m3",
        "rewire_target": "y",
    }
    assert events[4].payload == {
        "observation": {"x": 3}, "baseline": 3, "installed": 27, "independent": 27,
    }
    assert events[5].payload == {
        "actions": {"x": 4}, "baseline": 4, "installed": 64, "independent": 64,
    }
    assert events[6].payload == {
        "factual": {"x": 2}, "actions": {"x": 6}, "factual_y": 8,
        "baseline": 6, "installed": 216, "independent": 216,
    }
    assert result.ladder == {
        "l1": {"baseline": 3, "installed": 27, "independent": 27},
        "l2": {"baseline": 4, "installed": 64, "independent": 64},
        "l3": {"factual_y": 8, "baseline": 6, "installed": 216, "independent": 216},
    }


def test_j3_zero_drift_and_semantic_replay() -> None:
    """J3：两世界 emerge+loop 零漂移，replay 语义重放精确相等。"""
    for world in (_square_world, _cubic_world):
        first = emerge_concept(world, "y")
        second = emerge_concept(world, "y")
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


# ------------------------------------------------------------------- J4


def test_j4_pluggable_dummy_sources_no_candidate() -> None:
    """J4：第三方 dummy 源不改生产代码接入；仿射流与留出失配流均显式无候选。"""
    affine = emerge_concept(_StreamSource(lambda x: 2 * x), "y")
    assert affine.status == "no_emergent_candidate"
    assert affine.candidate is None
    assert affine.materialized is None
    shifted = emerge_concept(_HoldoutShiftedSource(), "y")
    assert shifted.status == "no_emergent_candidate"
    assert shifted.candidate is None


# ------------------------------------------------------------------- J5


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


def test_j5_non_training_import_face() -> None:
    """J5：import 面仅标准库＋既有 ir/concepts；无训练/动态执行依赖。"""
    absolute, relative = _import_faces(_EMERGE_PY)
    assert absolute <= {"__future__", "collections", "fractions"}
    assert relative <= {
        (2, "concepts.guard"), (2, "concepts.loop"),
        (2, "ir.expr"), (2, "ir.graph"), (2, "ir.node"),
    }
    init_absolute, init_relative = _import_faces(_INIT_PY)
    assert init_absolute == set()
    assert init_relative <= {(1, "emerge")}
    for path in (_EMERGE_PY, _INIT_PY):
        text = path.read_text(encoding="utf-8")
        for banned in ("random", "numpy", "torch", "eval(", "exec("):
            assert banned not in text, f"{path.name} 含禁依赖: {banned}"


# ------------------------------------------------------------------- J6


def test_j6_trust_root_continuation() -> None:
    """J6：零引用 _ALLOWED_ORDERS/rule 可写集/修改面/v2–v6 旗标。"""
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


def test_nc_g1_empty_stream_raises() -> None:
    """NC-G1：空流 -> 显式 ValueError，无候选无图改动。"""
    with pytest.raises(ValueError, match="提议段为空"):
        emerge_concept(_EmptySource(), "y")


def test_nc_g2_no_matching_hypothesis_explicit() -> None:
    """NC-G2：y=2^x 与 H 全部假设不符 -> 显式无候选，不静默选最近邻。"""
    outcome = emerge_concept(_StreamSource(lambda x: 2 ** x), "y")
    assert outcome.status == "no_emergent_candidate"
    assert outcome.candidate is None
    assert outcome.original is None
    assert outcome.materialized is None
    assert outcome.to_dict() == {
        "status": "no_emergent_candidate",
        "original": None,
        "candidate": None,
        "materialized": None,
        "proposal_evidence": None,
        "heldout": None,
        "ladder_points": None,
    }


def test_nc_g3_tampered_candidate_rejected_by_existing_guard() -> None:
    """NC-G3：产出被中途篡改（换 body）-> 既有 guard 防线 ValueError 拒绝。"""
    outcome = emerge_concept(_square_world, "y")
    tampered = ConceptCandidate(
        outcome.candidate.candidate_id,
        outcome.candidate.new_variable,
        outcome.candidate.definition,
        outcome.candidate.rewire_target,
        Op("add", (Var("m2"), Lit(1))),
    )
    with pytest.raises(ValueError, match="rewire_body 不符"):
        run_concept_loop(
            outcome.original, tampered, outcome.materialized,
            outcome.proposal_evidence, outcome.heldout, outcome.ladder_points,
        )


# --------------------------------------------------------- 结果对象契约


def test_emerge_outcome_contract_and_prefix() -> None:
    """EmergeOutcome 契约：前缀参数、等值、emerged 六元组齐备。"""
    renamed = emerge_concept(_square_world, "y", variable_prefix="q")
    assert renamed.status == "emerged"
    assert renamed.candidate.new_variable == "q2"
    assert renamed.candidate.candidate_id == "c_q2"
    outcome = emerge_concept(_square_world, "y")
    assert outcome == emerge_concept(_square_world, "y")
    assert outcome != emerge_concept(_cubic_world, "y")
    assert outcome.original is not None
    assert outcome.materialized is not None
    assert outcome.ladder_points is not None
    assert len(outcome.proposal_evidence) == 2
    assert len(outcome.heldout) == 3
    assert isinstance(outcome, EmergeOutcome)
