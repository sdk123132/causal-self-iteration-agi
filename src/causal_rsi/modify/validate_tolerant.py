"""0709 B1：容差四关变体（独立模块，不改信任根 validate.py 源哈希）。

复用信任根 validate.py 的原语（falsifiability/invariants/consistency），仅把
`explanatory_power` 的「精确覆盖」换成「数值容差覆盖」（`_TOL` 全局，默认 0 = 精确）。
运行时通过 `loop.validate = validate` 注入，使生产 self_modify_once 在浮点/连续域可用。
"""
from __future__ import annotations

from collections.abc import Mapping

from ..ir.expr import _validate_name
from ..ir.graph import CausalIR
from .detect import _checked_evidence
from .evidence import Evidence
from .patch import materialize_candidate
from .propose import CandidatePatch
from .rule import _covered_counterexample_monotonic_enabled
from .validate import (
    GateResult,
    ValidationConfig,
    ValidationReport,
    _checked_probes,
    _evidence_scalar_equal,
    _falsifiability,
    _failed,
    _invariants,
    _values,
)

_TOL = 0.0


def set_tolerance(tol: float) -> None:
    """设置 explanatory_power 的数值覆盖容差（默认 0 = 精确）。"""
    global _TOL
    if type(tol) not in (int, float) or tol < 0:
        raise ValueError("容差必须非负数值")
    _TOL = float(tol)


def _covered_equal(left, right):
    if _TOL > 0 and type(left) in (int, float) and type(right) in (int, float):
        return abs(float(left) - float(right)) <= _TOL
    return _evidence_scalar_equal(left, right)


def _explanatory_power_tol(graph, candidate_graph, evidence):
    coverage: dict[str, object] = {}
    newly_covered: list[str] = []
    monotonic = _covered_counterexample_monotonic_enabled(graph)
    try:
        for item in evidence:
            before_values = _values(graph, item.observations)
            after_values = _values(candidate_graph, item.observations)
            before = sorted(nid for nid, expected in item.expected.items() if _covered_equal(before_values[nid], expected))
            after = sorted(nid for nid, expected in item.expected.items() if _covered_equal(after_values[nid], expected))
            new = sorted(set(after) - set(before))
            coverage[item.eid] = {"before": before, "after": after, "new": new}
            if item.role == "history" and not set(before).issubset(after):
                return _failed("explanatory_power", "history_coverage_regressed", {"coverage": coverage})
            if item.role == "counterexample":
                if set(item.expected) - set(before):
                    missing = sorted(set(item.expected) - set(after))
                    if missing:
                        return _failed("explanatory_power", "counterexample_not_explained", {"coverage": coverage, "missing": missing})
                elif monotonic and not set(before).issubset(after):
                    return _failed("explanatory_power", "covered_counterexample_regressed", {"coverage": coverage})
            newly_covered.extend(f"{item.eid}:{nid}" for nid in new)
    except (KeyError, TypeError, ValueError, ZeroDivisionError) as exc:
        return _failed("explanatory_power", "prediction_failed", {"error": str(exc)})
    if not newly_covered:
        return _failed("explanatory_power", "no_new_coverage", {"coverage": coverage})
    return GateResult("explanatory_power", True, "ok", {"coverage": coverage, "newly_covered": sorted(newly_covered)})


def validate(graph, candidate, evidence, probes, config=None) -> ValidationReport:
    """与信任根 validate 同签名；explanatory_power 用容差覆盖。"""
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
            *tuple(_failed(name, "consistency_failed") for name in ("explanatory_power", "falsifiability", "invariants")),
        )
        return ValidationReport(candidate, gates)
    consistency = GateResult("consistency", True, "ok", {"candidate_hash": candidate_graph.content_hash()})
    return ValidationReport(candidate, (
        consistency,
        _explanatory_power_tol(graph, candidate_graph, items),
        _falsifiability(graph, candidate_graph, items, checked_probes),
        _invariants(graph, candidate, candidate_graph, budget),
    ))


__all__ = ["set_tolerance", "validate"]
