"""M5-109 (d′) 弃权层：查询作「检验」而非「证据」（docs/0199）。

不修改既有闭环与 propose 路径：本模块只调用既有原语，
在 `no_valid_candidate` 之后先看一次观测，再决定「落地还是弃权」。
默认关闭（必须显式调用）。
"""
from __future__ import annotations

from collections.abc import Mapping

from ..ir.graph import CausalIR
from ..concepts.decompose import decompose
from ..reason.predict import predict
from .apply import apply_candidate
from .evidence import Evidence
from .loop import ModificationTrace, self_modify_once
from .orchestrate import ComposedTrace, _failure_reason, _splits_of
from .validate import ValidationConfig, validate

_OUTER_QUERY = False


def _obs(graph: CausalIR, x: object) -> object:
    return predict(graph, {"x": x}).values["y"]


def self_modify_with_query(
    graph: CausalIR,
    evidence: tuple[Evidence, ...],
    probes: Mapping[str, Mapping[str, object]],
    *,
    query_x: object,
    query_y: object,
    enabled: bool = True,
    rollback_after_apply: bool = False,
    allow_rule_modification: bool = False,
    validation_config: ValidationConfig | None = None,
) -> ModificationTrace | ComposedTrace:
    """先跑既有闭环；只在 no_valid_candidate 时，用一次外部观测决定落地或弃权。"""
    inner = self_modify_once(
        graph,
        evidence,
        probes,
        enabled=enabled,
        rollback_after_apply=rollback_after_apply,
        allow_rule_modification=allow_rule_modification,
        validation_config=validation_config,
    )
    if inner.status != "no_valid_candidate":
        return inner

    config = ValidationConfig() if validation_config is None else validation_config
    origin = inner.original_graph
    items = inner.evidence
    candidates = decompose(origin, items)
    if not candidates:
        return inner

    baseline_gap = abs(float(_obs(origin, query_x)) - float(query_y))
    scored = []
    for candidate in candidates:
        report = validate(origin, candidate, items, probes, config)
        if not report.passed:
            continue
        applied = apply_candidate(origin, report, items, probes, config)
        candidate_gap = abs(float(_obs(applied, query_x)) - float(query_y))
        scored.append((baseline_gap - candidate_gap, candidate, report, applied))

    if not scored:
        return inner
    scored.sort(key=lambda item: (-item[0], item[1].candidate_id))
    best_gain, best_candidate, best_report, best_applied = scored[0]
    if best_gain <= 0:
        return inner

    flags = {
        "enabled": inner.enabled,
        "rollback_after_apply": bool(rollback_after_apply),
        "allow_rule_modification": bool(inner.allow_rule_modification),
        "outer_decomposition": True,
        "query_x": query_x,
        "query_y": query_y,
        "query_gain": best_gain,
    }
    final = best_applied
    status = "decomposed_applied"
    if rollback_after_apply:
        from .apply import rollback_candidate
        final = rollback_candidate(best_applied, origin, best_applied.content_hash())
        status = "decomposed_rolled_back"
    return ComposedTrace(
        status,
        flags,
        _failure_reason(inner),
        _splits_of(candidates),
        inner.to_dict(),
        tuple(candidate.to_dict() for candidate in candidates),
        tuple(validate(origin, candidate, items, probes, config).to_dict() for candidate in candidates),
        best_candidate.candidate_id,
        best_applied.to_json(),
        final.to_json(),
    )


__all__ = ["self_modify_with_query"]
