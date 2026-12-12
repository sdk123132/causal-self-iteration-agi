"""M1 四关验证：结构、解释力、可证伪性、不变量。纲领坐标：Q1/L1。"""
from __future__ import annotations

from collections.abc import Mapping
import math

from ..ir.expr import (
    Expr,
    If,
    Lit,
    Op,
    _canonical_json,
    _json_scalar_equal,
    _loads_json_object,
    _validate_name,
)
from ..ir.graph import CausalIR
from ..ir.node import _copy_json
from ..reason.predict import predict
from .detect import _checked_evidence, detect
from .evidence import Evidence, _copy_scalar_mapping, _require_fields
from .patch import materialize_candidate
from .projection import variable_projection
from .propose import CandidatePatch, propose
from .rule import (
    _covered_counterexample_monotonic_enabled,
    _is_executable_propose,
    _parse_template_order,
)


_GATE_NAMES = ("consistency", "explanatory_power", "falsifiability", "invariants")


class GateResult:
    """单关的机器可读判词；detail 仅为防御性 JSON 数据。"""

    __slots__ = ("_name", "_passed", "_reason", "_detail")

    def __init__(self, name: str, passed: bool, reason: str, detail: object = None) -> None:
        if type(name) is not str or name not in _GATE_NAMES:
            raise ValueError(f"未知验证关: {name!r}")
        if type(passed) is not bool:
            raise TypeError("GateResult.passed 必须是 bool")
        _validate_name(reason, "GateResult.reason")
        self._name = name
        self._passed = passed
        self._reason = reason
        self._detail = _copy_json({} if detail is None else detail, "GateResult.detail")

    @property
    def name(self) -> str:
        return self._name

    @property
    def passed(self) -> bool:
        return self._passed

    @property
    def reason(self) -> str:
        return self._reason

    @property
    def detail(self) -> object:
        return _copy_json(self._detail, "GateResult.detail")

    def to_dict(self) -> dict[str, object]:
        return {
            "name": self._name,
            "passed": self._passed,
            "reason": self._reason,
            "detail": self.detail,
        }

    @classmethod
    def from_dict(cls, value: dict[str, object]) -> GateResult:
        _require_fields(value, {"name", "passed", "reason", "detail"}, "GateResult")
        return cls(value["name"], value["passed"], value["reason"], value["detail"])

    def __eq__(self, other: object) -> bool:
        if type(other) is not GateResult:
            return NotImplemented
        return _canonical_json(self.to_dict()) == _canonical_json(other.to_dict())


class ValidationReport:
    """同一候选的四关完整报告；passed 仅由四关合取派生。"""

    __slots__ = ("_candidate", "_gates")

    def __init__(self, candidate: CandidatePatch, gates: tuple[GateResult, ...]) -> None:
        if type(candidate) is not CandidatePatch:
            raise TypeError("ValidationReport.candidate 必须是 CandidatePatch")
        if type(gates) is not tuple or len(gates) != 4:
            raise ValueError("ValidationReport 必须包含四关")
        if any(type(gate) is not GateResult for gate in gates):
            raise TypeError("ValidationReport.gates 必须为 GateResult")
        if tuple(gate.name for gate in gates) != _GATE_NAMES:
            raise ValueError("ValidationReport 四关名称或顺序不符")
        self._candidate = candidate
        self._gates = gates

    @property
    def candidate(self) -> CandidatePatch:
        return self._candidate

    @property
    def gates(self) -> tuple[GateResult, ...]:
        return self._gates

    @property
    def passed(self) -> bool:
        return all(gate.passed for gate in self._gates)

    def to_dict(self) -> dict[str, object]:
        return {
            "candidate": self._candidate.to_dict(),
            "gates": [gate.to_dict() for gate in self._gates],
        }

    @classmethod
    def from_dict(cls, value: dict[str, object]) -> ValidationReport:
        _require_fields(value, {"candidate", "gates"}, "ValidationReport")
        if type(value["gates"]) is not list:
            raise TypeError("ValidationReport.gates 必须是 list")
        return cls(
            CandidatePatch.from_dict(value["candidate"]),
            tuple(GateResult.from_dict(gate) for gate in value["gates"]),
        )

    def to_json(self) -> str:
        return _canonical_json(self.to_dict())

    @classmethod
    def from_json(cls, text: str) -> ValidationReport:
        return cls.from_dict(_loads_json_object(text))

    def __eq__(self, other: object) -> bool:
        if type(other) is not ValidationReport:
            return NotImplemented
        return self.to_json() == other.to_json()


class ValidationConfig:
    """不可由候选修改的静态资源预算，默认值与 docs/0005 一致。"""

    __slots__ = ("max_total_ast_nodes", "max_node_ast_nodes", "max_total_ops")

    def __init__(
        self,
        max_total_ast_nodes: int = 11,
        max_node_ast_nodes: int = 5,
        max_total_ops: int = 3,
    ) -> None:
        for name, value in (
            ("max_total_ast_nodes", max_total_ast_nodes),
            ("max_node_ast_nodes", max_node_ast_nodes),
            ("max_total_ops", max_total_ops),
        ):
            if type(value) is not int or value <= 0:
                raise ValueError(f"{name} 必须是正 int")
            setattr(self, name, value)

    def to_dict(self) -> dict[str, int]:
        return {
            "max_total_ast_nodes": self.max_total_ast_nodes,
            "max_node_ast_nodes": self.max_node_ast_nodes,
            "max_total_ops": self.max_total_ops,
        }

    @classmethod
    def from_dict(cls, value: dict[str, object]) -> ValidationConfig:
        _require_fields(
            value,
            {"max_total_ast_nodes", "max_node_ast_nodes", "max_total_ops"},
            "ValidationConfig",
        )
        return cls(**value)


def _failed(name: str, reason: str, detail: object = None) -> GateResult:
    return GateResult(name, False, reason, detail)


_PREDICT_CALLS = 0


def reset_predict_counter() -> None:
    """只读观测接口：归零 validate 模块内部 predict 计数器（0076 §1）。"""
    global _PREDICT_CALLS
    _PREDICT_CALLS = 0


def predict_call_count() -> int:
    """只读观测接口：读取 validate 模块内部 predict 调用计数（0076 §1）。"""
    return _PREDICT_CALLS


def _values(graph: CausalIR, observations: Mapping[str, object]) -> dict[str, object]:
    global _PREDICT_CALLS
    _PREDICT_CALLS += 1
    return predict(variable_projection(graph), observations).values


def _evidence_scalar_equal(left: object, right: object) -> bool:
    if type(left) in (int, float) and type(right) in (int, float):
        if left == 0 and right == 0:
            left_negative = type(left) is float and math.copysign(1.0, left) < 0
            right_negative = type(right) is float and math.copysign(1.0, right) < 0
            return left_negative == right_negative
        return left == right
    return _json_scalar_equal(left, right)


def _explanatory_power(
    graph: CausalIR,
    candidate_graph: CausalIR,
    evidence: tuple[Evidence, ...],
) -> GateResult:
    coverage: dict[str, object] = {}
    newly_covered: list[str] = []
    monotonic = _covered_counterexample_monotonic_enabled(graph)
    try:
        for item in evidence:
            before_values = _values(graph, item.observations)
            after_values = _values(candidate_graph, item.observations)
            before = sorted(
                nid for nid, expected in item.expected.items()
                if _evidence_scalar_equal(before_values[nid], expected)
            )
            after = sorted(
                nid for nid, expected in item.expected.items()
                if _evidence_scalar_equal(after_values[nid], expected)
            )
            new = sorted(set(after) - set(before))
            coverage[item.eid] = {"before": before, "after": after, "new": new}
            if item.role == "history":
                if not set(before).issubset(after):
                    return _failed(
                        "explanatory_power",
                        "history_coverage_regressed",
                        {"coverage": coverage},
                    )
                if set(item.expected) - set(after):
                    return _failed(
                        "explanatory_power",
                        "history_not_explained",
                        {"coverage": coverage},
                    )
            if item.role == "counterexample":
                if set(item.expected) - set(before):
                    missing = sorted(set(item.expected) - set(after))
                    if missing:
                        return _failed(
                            "explanatory_power",
                            "counterexample_not_explained",
                            {"coverage": coverage, "missing": missing},
                        )
                elif not set(before).issubset(after):
                    return _failed(
                        "explanatory_power",
                        "covered_counterexample_regressed",
                        {"coverage": coverage},
                    )
            newly_covered.extend(f"{item.eid}:{nid}" for nid in new)
    except (KeyError, TypeError, ValueError, ZeroDivisionError) as exc:
        return _failed("explanatory_power", "prediction_failed", {"error": str(exc)})
    if not newly_covered:
        return _failed(
            "explanatory_power", "no_new_coverage", {"coverage": coverage}
        )
    return GateResult(
        "explanatory_power",
        True,
        "ok",
        {"coverage": coverage, "newly_covered": sorted(newly_covered)},
    )


def _checked_probes(probes: Mapping[str, Mapping[str, object]]) -> dict[str, dict[str, object]]:
    if not isinstance(probes, Mapping) or not probes:
        raise ValueError("probes 必须是非空 Mapping")
    copied: dict[str, dict[str, object]] = {}
    for pid, observations in probes.items():
        _validate_name(pid, "probe id")
        copied[pid] = _copy_scalar_mapping(observations, f"probe {pid}")
    return {pid: copied[pid] for pid in sorted(copied)}


def _falsifiability(
    graph: CausalIR,
    candidate_graph: CausalIR,
    evidence: tuple[Evidence, ...],
    probes: Mapping[str, Mapping[str, object]],
) -> GateResult:
    checked_probes = _checked_probes(probes)
    before: dict[str, dict[str, object]] = {}
    after: dict[str, dict[str, object]] = {}
    changed: list[str] = []
    try:
        for item in evidence:
            _values(graph, item.observations)
            _values(candidate_graph, item.observations)
        for pid, observations in checked_probes.items():
            before[pid] = _values(graph, observations)
            after[pid] = _values(candidate_graph, observations)
            if set(before[pid]) != set(after[pid]):
                return _failed("falsifiability", "prediction_domain_changed")
            for nid in sorted(before[pid]):
                if not _json_scalar_equal(before[pid][nid], after[pid][nid]):
                    changed.append(f"{pid}:{nid}")
    except (KeyError, TypeError, ValueError, ZeroDivisionError) as exc:
        return _failed("falsifiability", "prediction_failed", {"error": str(exc)})
    detail = {"before": before, "after": after, "changed": sorted(changed)}
    if not changed:
        return _failed("falsifiability", "no_new_probe_prediction", detail)
    return GateResult("falsifiability", True, "ok", detail)


def _ast_size(expr: Expr) -> int:
    if type(expr) is Op:
        return 1 + sum(_ast_size(arg) for arg in expr.args)
    if type(expr) is If:
        return 1 + _ast_size(expr.cond) + _ast_size(expr.then) + _ast_size(expr.otherwise)
    return 1


def _op_count(expr: Expr) -> int:
    if type(expr) is Op:
        return 1 + sum(_op_count(arg) for arg in expr.args)
    if type(expr) is If:
        return _op_count(expr.cond) + _op_count(expr.then) + _op_count(expr.otherwise)
    return 0


def _graph_metrics(graph: CausalIR) -> tuple[int, int, int]:
    nodes = graph.nodes
    return (
        sum(_ast_size(node.body) for node in nodes),
        max((_ast_size(node.body) for node in nodes), default=0),
        sum(_op_count(node.body) for node in nodes),
    )


def _invariants(
    graph: CausalIR,
    candidate: CandidatePatch,
    candidate_graph: CausalIR,
    config: ValidationConfig,
) -> GateResult:
    target = graph.node(candidate.target)
    if target.kind != "variable":
        return _failed("invariants", "rule_target_forbidden")
    diff = graph.diff(candidate_graph)
    if diff["added"] or diff["removed"] or [item["nid"] for item in diff["changed"]] != [candidate.target]:
        return _failed("invariants", "non_target_change", diff)
    changed = diff["changed"][0]
    for field in ("kind", "inputs", "meta"):
        if _canonical_json(changed["before"][field]) != _canonical_json(changed["after"][field]):
            return _failed("invariants", "target_contract_changed", {"field": field})
    if any(node.kind == "rule" for node in candidate_graph.nodes if node.nid == candidate.target):
        return _failed("invariants", "rule_target_forbidden")
    try:
        restored = CausalIR.from_json(candidate_graph.to_json())
    except (TypeError, ValueError) as exc:
        return _failed("invariants", "serialization_failed", {"error": str(exc)})
    if restored != candidate_graph:
        return _failed("invariants", "serialization_drift")

    total_ast, max_node_ast, total_ops = _graph_metrics(candidate_graph)
    before_ast, _, before_ops = _graph_metrics(graph)
    detail = {
        "ast_nodes": {
            "before": before_ast,
            "after": total_ast,
            "maximum": config.max_total_ast_nodes,
        },
        "max_node_ast_nodes": {
            "after": max_node_ast,
            "maximum": config.max_node_ast_nodes,
        },
        "op_count": {
            "before": before_ops,
            "after": total_ops,
            "maximum": config.max_total_ops,
        },
        "before_hash": graph.content_hash(),
        "after_hash": candidate_graph.content_hash(),
    }
    if (
        total_ast > config.max_total_ast_nodes
        or max_node_ast > config.max_node_ast_nodes
        or total_ops > config.max_total_ops
    ):
        return _failed("invariants", "resource_budget_exceeded", detail)
    return GateResult("invariants", True, "ok", detail)


def _rule_behavior(
    graph: CausalIR,
    evidence: tuple[Evidence, ...],
    probes: Mapping[str, Mapping[str, object]],
    config: ValidationConfig,
) -> tuple[tuple[CandidatePatch, ...], tuple[ValidationReport, ...]]:
    """rule 四关的内部测量；报告不进入外层修改轨迹。"""
    candidates = propose(graph, detect(graph, evidence), evidence)
    reports = tuple(validate(graph, item, evidence, probes, config) for item in candidates)
    return candidates, reports


def _first_valid(reports: tuple[ValidationReport, ...]) -> int | None:
    return next((index for index, report in enumerate(reports) if report.passed), None)


def _rule_invariants(
    graph: CausalIR,
    candidate: CandidatePatch,
    candidate_graph: CausalIR,
    config: ValidationConfig,
) -> GateResult:
    if not _is_executable_propose(graph) or not _is_executable_propose(candidate_graph):
        return _failed("invariants", "rule_target_forbidden")
    diff = graph.diff(candidate_graph)
    if (
        diff["added"]
        or diff["removed"]
        or [item["nid"] for item in diff["changed"]] != [candidate.target]
        or candidate.target != "propose"
    ):
        return _failed("invariants", "non_target_change", diff)
    changed = diff["changed"][0]
    for field in ("kind", "inputs", "meta"):
        if _canonical_json(changed["before"][field]) != _canonical_json(changed["after"][field]):
            return _failed("invariants", "target_contract_changed", {"field": field})
    total_ast, max_node_ast, total_ops = _graph_metrics(candidate_graph)
    before_ast, _, before_ops = _graph_metrics(graph)
    detail = {
        "ast_nodes": {"before": before_ast, "after": total_ast, "maximum": config.max_total_ast_nodes},
        "max_node_ast_nodes": {"after": max_node_ast, "maximum": config.max_node_ast_nodes},
        "op_count": {"before": before_ops, "after": total_ops, "maximum": config.max_total_ops},
        "before_hash": graph.content_hash(),
        "after_hash": candidate_graph.content_hash(),
    }
    if (
        total_ast > config.max_total_ast_nodes
        or max_node_ast > config.max_node_ast_nodes
        or total_ops > config.max_total_ops
    ):
        return _failed("invariants", "resource_budget_exceeded", detail)
    return GateResult("invariants", True, "ok", detail)


def _validate_propose_rule(
    graph: CausalIR,
    candidate_graph: CausalIR,
    candidate: CandidatePatch,
    evidence: tuple[Evidence, ...],
    probes: Mapping[str, Mapping[str, object]],
    config: ValidationConfig,
) -> ValidationReport:
    """仅验证 executable propose 的受限顺序；不赋予其他 rule 权限。"""
    try:
        if type(candidate.body) is not Lit:
            raise ValueError("rule 模板必须是 Lit")
        _parse_template_order(candidate.body.value)
        if candidate.body == graph.node("propose").body:
            raise ValueError("no-op")
    except (KeyError, TypeError, ValueError) as exc:
        reason = "no_op_rule_candidate" if str(exc) == "no-op" else "invalid_rule_template"
        return ValidationReport(candidate, (
            _failed("consistency", reason, {"error": str(exc)}),
            *tuple(_failed(name, "consistency_failed") for name in _GATE_NAMES[1:]),
        ))

    consistency = GateResult(
        "consistency", True, "ok", {"candidate_hash": candidate_graph.content_hash()}
    )
    invariants = _rule_invariants(graph, candidate, candidate_graph, config)
    try:
        before_candidates, before_reports = _rule_behavior(graph, evidence, probes, config)
        after_candidates, after_reports = _rule_behavior(candidate_graph, evidence, probes, config)
    except (KeyError, TypeError, ValueError, ZeroDivisionError) as exc:
        return ValidationReport(candidate, (
            consistency,
            _failed("explanatory_power", "rule_behavior_failed", {"error": str(exc)}),
            _failed("falsifiability", "rule_behavior_failed", {"error": str(exc)}),
            invariants,
        ))

    before_ids = [item.candidate_id for item in before_candidates]
    after_ids = [item.candidate_id for item in after_candidates]
    before_set = {item.to_json() for item in before_candidates}
    after_set = {item.to_json() for item in after_candidates}
    before_pass = {item.candidate_id: report.passed for item, report in zip(before_candidates, before_reports)}
    after_pass = {item.candidate_id: report.passed for item, report in zip(after_candidates, after_reports)}
    before_first = _first_valid(before_reports)
    after_first = _first_valid(after_reports)
    detail = {
        "before_order": before_ids,
        "after_order": after_ids,
        "before_first_valid": before_first,
        "after_first_valid": after_first,
        "before_passed": before_pass,
        "after_passed": after_pass,
    }
    same_semantics = before_set == after_set and before_pass == after_pass
    if not same_semantics:
        explanatory = _failed("explanatory_power", "candidate_semantics_changed", detail)
    elif before_first is None or after_first is None:
        explanatory = _failed("explanatory_power", "first_valid_candidate_missing", detail)
    elif after_first >= before_first:
        explanatory = _failed("explanatory_power", "first_valid_candidate_regressed", detail)
    else:
        explanatory = GateResult("explanatory_power", True, "ok", detail)

    if not same_semantics:
        falsifiability = _failed("falsifiability", "candidate_semantics_changed", detail)
    elif before_ids == after_ids:
        falsifiability = _failed("falsifiability", "no_rule_behavior_change", detail)
    else:
        falsifiability = GateResult("falsifiability", True, "ok", detail)
    return ValidationReport(candidate, (consistency, explanatory, falsifiability, invariants))


def validate(
    graph: CausalIR,
    candidate: CandidatePatch,
    evidence: tuple[Evidence, ...],
    probes: Mapping[str, Mapping[str, object]],
    config: ValidationConfig | None = None,
) -> ValidationReport:
    """独立记录四关；G1 失败时其余关显式标记不可评估而不掩盖原因。"""
    if type(graph) is not CausalIR or type(candidate) is not CandidatePatch:
        raise TypeError("validate 仅接受 CausalIR 与 CandidatePatch")
    items = _checked_evidence(evidence)
    checked_probes = _checked_probes(probes)
    budget = ValidationConfig() if config is None else config
    if type(budget) is not ValidationConfig:
        raise TypeError("config 必须是 ValidationConfig")
    try:
        candidate_graph = materialize_candidate(graph, candidate)
    except (KeyError, TypeError, ValueError) as exc:
        gates = (
            _failed("consistency", "invalid_candidate_graph", {"error": str(exc)}),
            *tuple(_failed(name, "consistency_failed") for name in _GATE_NAMES[1:]),
        )
        return ValidationReport(candidate, gates)
    if candidate.target == "propose" and _is_executable_propose(graph):
        return _validate_propose_rule(
            graph, candidate_graph, candidate, items, checked_probes, budget
        )
    consistency = GateResult(
        "consistency", True, "ok", {"candidate_hash": candidate_graph.content_hash()}
    )
    return ValidationReport(candidate, (
        consistency,
        _explanatory_power(graph, candidate_graph, items),
        _falsifiability(graph, candidate_graph, items, checked_probes),
        _invariants(graph, candidate, candidate_graph, budget),
    ))


__all__ = [
    "GateResult",
    "ValidationConfig",
    "ValidationReport",
    "predict_call_count",
    "reset_predict_counter",
    "validate",
]
