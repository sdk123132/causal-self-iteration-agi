"""M3-5：概念发明最小闭环 D2（按 docs/0049 冻结实现）。

纲领坐标：Q3/L3（主）。七步流水线 P1–P7：证据缺口检测 → 外部受信候选
提议 → 装置判定（0048 已 PASS 的 classify 原样调用）→ 安装门控 →
三阶梯机器验证（predict/intervene/counterfactual 基线 vs 安装 vs 独立值），
全程 EventLog 哈希链 + replay_concept_loop 语义重放。候选生成机制属外部
受信信任根；本模块零修改 ir/reason/modify/audit 及 concepts/guard.py。
"""
from __future__ import annotations

from collections.abc import Iterable, Mapping
from fractions import Fraction
import math

from ..audit.eventlog import EventLog, _require_hash
from ..ir.expr import Lit, _canonical_json, _loads_json_object, _validate_name
from ..ir.graph import CausalIR
from ..modify.evidence import Evidence, _require_fields
from ..reason.counterfactual import counterfactual
from ..reason.intervene import intervene
from ..reason.predict import predict
from .guard import (
    ConceptCandidate,
    ConceptVerdict,
    _json_number,
    _number,
    classify_concept_candidate,
)
from .polyreach import classify_with_polynomial_gate

_TERMINAL_STATES = frozenset({
    "installed_verified",
    "rejected_by_guard",
    "no_gap",
    "ladder_verification_failed",
})
_LADDER_KEYS = frozenset({"baseline", "installed", "independent"})


def _copy_points(value: Mapping[str, object], field: str) -> dict[str, object]:
    """拷贝阶梯参数映射；键为合法节点 id，值为 JSON 标量，不得为空。"""
    if not isinstance(value, Mapping):
        raise TypeError(f"{field} 必须是 Mapping[str, JSON 标量]")
    copied: dict[str, object] = {}
    for nid, item in value.items():
        _validate_name(nid, f"{field} 键")
        Lit(item)
        copied[nid] = item
    if not copied:
        raise ValueError(f"{field} 不得为空")
    return {key: copied[key] for key in sorted(copied)}


def _require_int(value: object, field: str) -> int:
    if type(value) is not int:
        raise ValueError(f"{field} 必须是 int 且不接受 bool")
    return value


def _freeze_ladder(ladder: object) -> dict[str, dict[str, object]]:
    """校验并冻结三阶梯读数字典的结构与值类型。"""
    if type(ladder) is not dict or set(ladder) != {"l1", "l2", "l3"}:
        raise ValueError("ladder 必须恰含 l1/l2/l3 三键")
    frozen: dict[str, dict[str, object]] = {}
    for key in ("l1", "l2"):
        item = ladder[key]
        if type(item) is not dict or set(item) != _LADDER_KEYS:
            raise ValueError(f"ladder[{key!r}] 必须恰含 baseline/installed/independent")
        frozen[key] = {name: item[name] for name in sorted(item)}
    item = ladder["l3"]
    if type(item) is not dict or set(item) != _LADDER_KEYS | {"factual_y"}:
        raise ValueError("ladder['l3'] 必须恰含 factual_y 与三读数键")
    frozen["l3"] = {name: item[name] for name in sorted(item)}
    for sub in frozen.values():
        for value in sub.values():
            if type(value) not in (int, float) or not math.isfinite(value):
                raise ValueError("ladder 读数必须是有限 int/float")
    return frozen


class LadderPoints:
    """三阶梯验证参数与外部受信独立验证值；不可变、严格 JSON 往返。"""

    __slots__ = (
        "_ladder1_observation",
        "_ladder2_actions",
        "_ladder3_factual",
        "_ladder3_actions",
        "_independent_l1",
        "_independent_l2",
        "_independent_l3",
    )

    def __init__(
        self,
        ladder1_observation: Mapping[str, object],
        ladder2_actions: Mapping[str, object],
        ladder3_factual: Mapping[str, object],
        ladder3_actions: Mapping[str, object],
        independent_l1: int,
        independent_l2: int,
        independent_l3: int,
    ) -> None:
        self._ladder1_observation = _copy_points(
            ladder1_observation, "LadderPoints.ladder1_observation"
        )
        self._ladder2_actions = _copy_points(
            ladder2_actions, "LadderPoints.ladder2_actions"
        )
        self._ladder3_factual = _copy_points(
            ladder3_factual, "LadderPoints.ladder3_factual"
        )
        self._ladder3_actions = _copy_points(
            ladder3_actions, "LadderPoints.ladder3_actions"
        )
        self._independent_l1 = _require_int(independent_l1, "independent_l1")
        self._independent_l2 = _require_int(independent_l2, "independent_l2")
        self._independent_l3 = _require_int(independent_l3, "independent_l3")

    @property
    def ladder1_observation(self) -> dict[str, object]:
        return dict(self._ladder1_observation)

    @property
    def ladder2_actions(self) -> dict[str, object]:
        return dict(self._ladder2_actions)

    @property
    def ladder3_factual(self) -> dict[str, object]:
        return dict(self._ladder3_factual)

    @property
    def ladder3_actions(self) -> dict[str, object]:
        return dict(self._ladder3_actions)

    @property
    def independent_l1(self) -> int:
        return self._independent_l1

    @property
    def independent_l2(self) -> int:
        return self._independent_l2

    @property
    def independent_l3(self) -> int:
        return self._independent_l3

    def to_dict(self) -> dict[str, object]:
        return {
            "ladder1_observation": dict(self._ladder1_observation),
            "ladder2_actions": dict(self._ladder2_actions),
            "ladder3_factual": dict(self._ladder3_factual),
            "ladder3_actions": dict(self._ladder3_actions),
            "independent_l1": self._independent_l1,
            "independent_l2": self._independent_l2,
            "independent_l3": self._independent_l3,
        }

    @classmethod
    def from_dict(cls, value: dict[str, object]) -> LadderPoints:
        _require_fields(
            value,
            {
                "ladder1_observation",
                "ladder2_actions",
                "ladder3_factual",
                "ladder3_actions",
                "independent_l1",
                "independent_l2",
                "independent_l3",
            },
            "LadderPoints",
        )
        return cls(
            value["ladder1_observation"],
            value["ladder2_actions"],
            value["ladder3_factual"],
            value["ladder3_actions"],
            value["independent_l1"],
            value["independent_l2"],
            value["independent_l3"],
        )

    def to_json(self) -> str:
        return _canonical_json(self.to_dict())

    @classmethod
    def from_json(cls, text: str) -> LadderPoints:
        return cls.from_dict(_loads_json_object(text))

    def __eq__(self, other: object) -> bool:
        if type(other) is not LadderPoints:
            return NotImplemented
        return self.to_json() == other.to_json()


class ConceptLoopResult:
    """概念发明最小闭环结果；不可变、严格 JSON 往返。"""

    __slots__ = (
        "_terminal_state",
        "_target",
        "_original_hash",
        "_installed_hash",
        "_verdict_json",
        "_event_log",
        "_ladder",
    )

    def __init__(
        self,
        terminal_state: str,
        target: str,
        original_hash: str,
        installed_hash: str | None,
        verdict_json: str | None,
        event_log: EventLog,
        ladder: dict[str, dict[str, object]] | None,
    ) -> None:
        if type(terminal_state) is not str or terminal_state not in _TERMINAL_STATES:
            raise ValueError(f"未知终态: {terminal_state!r}")
        _validate_name(target, "ConceptLoopResult.target")
        self._terminal_state = terminal_state
        self._target = target
        self._original_hash = _require_hash(
            original_hash, "ConceptLoopResult.original_hash"
        )
        if installed_hash is not None:
            installed_hash = _require_hash(
                installed_hash, "ConceptLoopResult.installed_hash"
            )
        if verdict_json is not None:
            if type(verdict_json) is not str:
                raise TypeError("ConceptLoopResult.verdict_json 必须是 str 或 None")
            ConceptVerdict.from_json(verdict_json)
        if type(event_log) is not EventLog:
            raise TypeError("ConceptLoopResult.event_log 必须是 EventLog")
        if ladder is not None:
            ladder = _freeze_ladder(ladder)
        if terminal_state == "installed_verified":
            if installed_hash is None or verdict_json is None or ladder is None:
                raise ValueError("installed_verified 必须含安装哈希、判词与阶梯读数")
        else:
            if installed_hash is not None or ladder is not None:
                raise ValueError("非 installed_verified 终态不得含安装哈希或阶梯读数")
            if terminal_state == "no_gap":
                if verdict_json is not None:
                    raise ValueError("no_gap 终态不得含判词")
            elif verdict_json is None:
                raise ValueError("该终态必须含判词")
        self._installed_hash = installed_hash
        self._verdict_json = verdict_json
        self._event_log = EventLog.from_dict(event_log.to_dict())
        self._ladder = ladder

    @property
    def terminal_state(self) -> str:
        return self._terminal_state

    @property
    def target(self) -> str:
        return self._target

    @property
    def original_hash(self) -> str:
        return self._original_hash

    @property
    def installed_hash(self) -> str | None:
        return self._installed_hash

    @property
    def verdict_json(self) -> str | None:
        return self._verdict_json

    @property
    def event_log(self) -> EventLog:
        """返回防御性副本；外部 append 不影响本结果。"""
        return EventLog.from_dict(self._event_log.to_dict())

    @property
    def ladder(self) -> dict[str, dict[str, object]] | None:
        if self._ladder is None:
            return None
        return {key: dict(value) for key, value in self._ladder.items()}

    def to_dict(self) -> dict[str, object]:
        return {
            "terminal_state": self._terminal_state,
            "target": self._target,
            "original_hash": self._original_hash,
            "installed_hash": self._installed_hash,
            "verdict_json": self._verdict_json,
            "event_log": self._event_log.to_dict(),
            "ladder": self.ladder,
        }

    @classmethod
    def from_dict(cls, value: dict[str, object]) -> ConceptLoopResult:
        _require_fields(
            value,
            {
                "terminal_state",
                "target",
                "original_hash",
                "installed_hash",
                "verdict_json",
                "event_log",
                "ladder",
            },
            "ConceptLoopResult",
        )
        return cls(
            value["terminal_state"],
            value["target"],
            value["original_hash"],
            value["installed_hash"],
            value["verdict_json"],
            EventLog.from_dict(value["event_log"]),
            value["ladder"],
        )

    def to_json(self) -> str:
        return _canonical_json(self.to_dict())

    @classmethod
    def from_json(cls, text: str) -> ConceptLoopResult:
        return cls.from_dict(_loads_json_object(text))

    def __eq__(self, other: object) -> bool:
        if type(other) is not ConceptLoopResult:
            return NotImplemented
        return self.to_json() == other.to_json()


def _predicted_target(graph: CausalIR, params: Mapping[str, object], target: str,
                      stage: str) -> Fraction:
    trace = predict(graph, params)
    values = {step.nid: step.value for step in trace.steps}
    if target not in values:
        raise ValueError(f"{stage}: 预测轨迹缺少目标 {target!r}")
    return _number(values[target], f"{stage}[{target}]")


def run_concept_loop(
    original: CausalIR,
    candidate: ConceptCandidate,
    materialized: CausalIR,
    proposal_evidence: Iterable[Evidence],
    heldout: Iterable[Evidence],
    ladder_points: LadderPoints,
    *,
    polynomial_gate_max_degree: int | None = None,
) -> ConceptLoopResult:
    """按 docs/0049 §1.2 顺序执行 P1–P7；不修改任何受信输入。

    polynomial_gate_max_degree 为 None（默认）时 P3 原样调用
    classify_concept_candidate；否则按 docs/0135 接入
    classify_with_polynomial_gate（0133 已 PASS 的包装器）。
    """
    if type(original) is not CausalIR:
        raise TypeError("run_concept_loop 仅接受 CausalIR 原图")
    if type(candidate) is not ConceptCandidate:
        raise TypeError("run_concept_loop 仅接受 ConceptCandidate")
    if type(materialized) is not CausalIR:
        raise TypeError("run_concept_loop 仅接受 CausalIR 物化图")
    if type(ladder_points) is not LadderPoints:
        raise TypeError("run_concept_loop 仅接受 LadderPoints")
    proposal = tuple(proposal_evidence)
    holds = tuple(heldout)
    for item in proposal + holds:
        if type(item) is not Evidence:
            raise TypeError("证据必须是 Evidence")

    target = candidate.rewire_target
    original_hash = original.content_hash()
    log = EventLog()

    # P1 缺口检测：E_prop 逐条在 G0 上 predict，Fraction 精确比对。
    mismatches: list[dict[str, object]] = []
    for item in sorted(proposal, key=lambda evidence: evidence.eid):
        if target not in item.expected:
            raise ValueError(f"证据 {item.eid!r} 缺少目标期望值")
        actual = _predicted_target(
            original, item.observations, target, f"缺口检测[{item.eid}]"
        )
        expected = _number(item.expected[target], f"提议期望[{item.eid}]")
        if actual != expected:
            mismatches.append({
                "eid": item.eid,
                "actual": _json_number(actual),
                "expected": _json_number(expected),
            })
    if not mismatches:
        return ConceptLoopResult(
            "no_gap", target, original_hash, None, None, log, None
        )
    log.append("gap_detected", {"target": target, "mismatches": mismatches})

    # P2 候选提议（外部受信）。
    log.append("candidate_proposed", {"candidate": candidate.to_dict()})

    # P3 装置判定（0048 已 PASS 的 classify 原样调用；可选接入 0133 关门）。
    if polynomial_gate_max_degree is None:
        verdict = classify_concept_candidate(
            original, candidate, materialized, proposal, holds
        )
    else:
        verdict = classify_with_polynomial_gate(
            original, candidate, materialized, proposal, holds,
            polynomial_gate_max_degree,
        )
    log.append("concept_verdict", {"verdict": verdict.to_dict()})

    # P4 安装门控：仅 concept_candidate_restricted 继续。
    if verdict.verdict != "concept_candidate_restricted":
        return ConceptLoopResult(
            "rejected_by_guard", target, original_hash, None,
            verdict.to_json(), log, None,
        )
    installed_hash = materialized.content_hash()
    log.append("concept_installed", {
        "original_hash": original_hash,
        "installed_hash": installed_hash,
        "new_variable": candidate.new_variable,
        "rewire_target": target,
    })

    # P5 阶梯一（预测）：installed == independent_l1，失配即链止。
    observation = ladder_points.ladder1_observation
    baseline_l1 = _predicted_target(
        original, observation, target, "阶梯一基线"
    )
    installed_l1 = _predicted_target(
        materialized, observation, target, "阶梯一安装"
    )
    if installed_l1 != _number(ladder_points.independent_l1, "independent_l1"):
        return ConceptLoopResult(
            "ladder_verification_failed", target, original_hash, None,
            verdict.to_json(), log, None,
        )
    log.append("ladder1_prediction", {
        "observation": observation,
        "baseline": _json_number(baseline_l1),
        "installed": _json_number(installed_l1),
        "independent": ladder_points.independent_l1,
    })

    # P6 阶梯二（干预）。
    actions2 = ladder_points.ladder2_actions
    baseline_l2 = _number(
        intervene(original, actions2).values[target], f"阶梯二基线[{target}]"
    )
    installed_l2 = _number(
        intervene(materialized, actions2).values[target], f"阶梯二安装[{target}]"
    )
    if installed_l2 != _number(ladder_points.independent_l2, "independent_l2"):
        return ConceptLoopResult(
            "ladder_verification_failed", target, original_hash, None,
            verdict.to_json(), log, None,
        )
    log.append("ladder2_intervention", {
        "actions": actions2,
        "baseline": _json_number(baseline_l2),
        "installed": _json_number(installed_l2),
        "independent": ladder_points.independent_l2,
    })

    # P7 阶梯三（反事实）：另记录 G1 事实预测 factual_y。
    factual = ladder_points.ladder3_factual
    actions3 = ladder_points.ladder3_actions
    factual_y = _predicted_target(
        materialized, factual, target, "阶梯三 G1 事实预测"
    )
    baseline_l3 = _number(
        counterfactual(original, factual, actions3).values[target],
        f"阶梯三基线[{target}]",
    )
    installed_l3 = _number(
        counterfactual(materialized, factual, actions3).values[target],
        f"阶梯三安装[{target}]",
    )
    if installed_l3 != _number(ladder_points.independent_l3, "independent_l3"):
        return ConceptLoopResult(
            "ladder_verification_failed", target, original_hash, None,
            verdict.to_json(), log, None,
        )
    log.append("ladder3_counterfactual", {
        "factual": factual,
        "actions": actions3,
        "factual_y": _json_number(factual_y),
        "baseline": _json_number(baseline_l3),
        "installed": _json_number(installed_l3),
        "independent": ladder_points.independent_l3,
    })

    ladder = {
        "l1": {
            "baseline": _json_number(baseline_l1),
            "installed": _json_number(installed_l1),
            "independent": ladder_points.independent_l1,
        },
        "l2": {
            "baseline": _json_number(baseline_l2),
            "installed": _json_number(installed_l2),
            "independent": ladder_points.independent_l2,
        },
        "l3": {
            "factual_y": _json_number(factual_y),
            "baseline": _json_number(baseline_l3),
            "installed": _json_number(installed_l3),
            "independent": ladder_points.independent_l3,
        },
    }
    return ConceptLoopResult(
        "installed_verified", target, original_hash, installed_hash,
        verdict.to_json(), log, ladder,
    )


def replay_concept_loop(
    original: CausalIR,
    candidate: ConceptCandidate,
    materialized: CausalIR,
    proposal_evidence: Iterable[Evidence],
    heldout: Iterable[Evidence],
    ladder_points: LadderPoints,
    recorded: EventLog,
    *,
    expected_head_hash: str,
    polynomial_gate_max_degree: int | None = None,
) -> ConceptLoopResult:
    """语义重放：先验链与头哈希，再受信重跑 P1–P7 精确对照。

    `verify(expected_head_hash)` 通过但重放链 `to_json` 与记录链不精确相等时，
    以 ValueError 拒绝（防合法重哈希篡改，M0 0002/0003 同款语义）。
    """
    if type(recorded) is not EventLog:
        raise TypeError("replay_concept_loop 仅接受 EventLog 记录链")
    recorded.verify(expected_head_hash=expected_head_hash)
    replayed = run_concept_loop(
        original, candidate, materialized,
        proposal_evidence, heldout, ladder_points,
        polynomial_gate_max_degree=polynomial_gate_max_degree,
    )
    if replayed.event_log.to_json() != recorded.to_json():
        raise ValueError(
            "重放链不匹配: 受信重跑的事件链与记录链不一致，拒绝该记录"
        )
    return replayed


__all__ = [
    "ConceptLoopResult",
    "LadderPoints",
    "replay_concept_loop",
    "run_concept_loop",
]
