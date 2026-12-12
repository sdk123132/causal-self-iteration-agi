"""M1 修改轨迹重放及 M2 不调用主循环的独立递归状态机。纲领坐标：Q1/L1、Q2/L2。"""
from __future__ import annotations

from collections.abc import Mapping

from ..audit.eventlog import EventLog
from ..ir.expr import Lit
from ..ir.graph import CausalIR
from .apply import apply_candidate, rollback_candidate
from .detect import _checked_evidence, detect
from .evidence import Evidence
from .loop import ModificationTrace, _multiple_valid_passed_ids, self_modify_once
from .propose import CandidatePatch, propose
from .rule import _is_executable_propose
from .validate import ValidationConfig, _checked_probes, validate


# 0115 R2：与 loop.py 同构的模块级绑定；旗标关＝基线逐位路径。
_hash = CausalIR.content_hash
# 0123/0124：与 loop.py 同构的候选生成绑定，默认＝propose 本身（零漂移）。
_propose_fn = propose


def _replay_recursive(
    trusted_graph: CausalIR,
    trusted_evidence: tuple[Evidence, ...],
    trusted_probes: Mapping[str, Mapping[str, object]],
    *,
    enabled: bool,
    rollback_after_apply: bool,
    validation_config: ValidationConfig | None,
    abstain_on_multiple_valid: bool = False,
) -> ModificationTrace:
    """独立推导 v2 阶段；复用受信原语但不调用 self_modify_once。"""
    if type(trusted_graph) is not CausalIR:
        raise TypeError("recursive replay 仅接受 CausalIR")
    if type(enabled) is not bool or type(rollback_after_apply) is not bool:
        raise TypeError("recursive replay flag 必须是 bool")
    items = _checked_evidence(trusted_evidence)
    probes = _checked_probes(trusted_probes)
    config = ValidationConfig() if validation_config is None else validation_config
    if type(config) is not ValidationConfig:
        raise TypeError("config 必须是 ValidationConfig")
    original = CausalIR.from_json(trusted_graph.to_json())
    log = EventLog()

    def finish(status, gaps=(), candidates=(), validations=(), applied=None, final=None):
        return ModificationTrace(
            original,
            items,
            probes,
            enabled,
            rollback_after_apply,
            config,
            status,
            gaps,
            candidates,
            validations,
            applied,
            original if final is None else final,
            log,
            True,
            abstain_on_multiple_valid,
        )

    policy_payload = (
        {"abstain_on_multiple_valid": True} if abstain_on_multiple_valid else {})
    if not enabled:
        log.append("self_modify_disabled", {
            "original_hash": _hash(original), **policy_payload})
        return finish("disabled")

    gaps = detect(original, items)
    log.append("detect", {
        "original_hash": _hash(original),
        "gaps": [gap.to_dict() for gap in gaps],
        **policy_payload,
    })
    if not gaps:
        log.append("no_gap", {"original_hash": _hash(original)})
        return finish("no_gap", gaps=gaps)

    try:
        candidates = _propose_fn(original, gaps, items)
    except (TypeError, ValueError, KeyError) as exc:
        log.append("propose_failed", {
            "original_hash": _hash(original),
            "error": str(exc),
        })
        return finish("propose_failed", gaps=gaps)
    log.append("propose", {
        "original_hash": _hash(original),
        "candidates": [candidate.to_dict() for candidate in candidates],
    })
    validations = tuple(
        validate(original, candidate, items, probes, config)
        for candidate in candidates
    )
    for report in validations:
        log.append("validate", {
            "original_hash": _hash(original),
            "report": report.to_dict(),
        })

    ordinary_passed_ids = (
        _multiple_valid_passed_ids(validations) if abstain_on_multiple_valid else [])
    if ordinary_passed_ids:
        log.append("abstain_multiple_valid", {
            "original_hash": _hash(original),
            "candidate_ids": [candidate.candidate_id for candidate in candidates],
            "passed_candidate_ids": ordinary_passed_ids,
            "passed_count": len(ordinary_passed_ids),
        })
        return finish("abstained_multiple_valid", gaps, candidates, validations)

    accepted = None
    if _is_executable_propose(original):
        passing = [index for index, report in enumerate(validations) if report.passed]
        if passing and passing[0] == 1 and candidates[1].candidate_id == "affine_fit":
            rule_candidate = CandidatePatch(
                "prefer_first_valid_affine_fit",
                "propose",
                Lit("affine_fit,counterexample_offset"),
            )
            log.append("propose_rule", {
                "original_hash": _hash(original),
                "candidate": rule_candidate.to_dict(),
            })
            rule_report = validate(original, rule_candidate, items, probes, config)
            candidates = (*candidates, rule_candidate)
            validations = (*validations, rule_report)
            log.append("validate", {
                "original_hash": _hash(original),
                "report": rule_report.to_dict(),
            })
            if rule_report.passed:
                accepted = rule_report

    if accepted is None:
        accepted = next((report for report in validations if report.passed), None)
    if accepted is None:
        log.append("no_valid_candidate", {
            "original_hash": _hash(original),
            "candidate_ids": [candidate.candidate_id for candidate in candidates],
        })
        return finish("no_valid_candidate", gaps, candidates, validations)

    try:
        applied = apply_candidate(original, accepted, items, probes, config)
    except (TypeError, ValueError, KeyError) as exc:
        log.append("rollback", {
            "from_hash": _hash(original),
            "to_hash": _hash(original),
            "reason": "apply_failed",
            "error": str(exc),
        })
        return finish("rolled_back", gaps, candidates, validations, final=original)
    log.append("apply", {
        "before_hash": _hash(original),
        "after_hash": _hash(applied),
        "candidate": accepted.candidate.to_dict(),
    })
    if not rollback_after_apply:
        return finish("applied", gaps, candidates, validations, applied, applied)

    final = rollback_candidate(applied, original, _hash(applied))
    log.append("rollback", {
        "from_hash": _hash(applied),
        "to_hash": _hash(original),
    })
    return finish("rolled_back", gaps, candidates, validations, applied, final)


def replay_modification(
    trace: ModificationTrace,
    trusted_graph: CausalIR,
    trusted_evidence: tuple[Evidence, ...],
    trusted_probes: Mapping[str, Mapping[str, object]],
    *,
    enabled: bool | None = None,
    rollback_after_apply: bool | None = None,
    validation_config: ValidationConfig | None = None,
    allow_rule_modification: bool = False,
    expected_head_hash: str | None = None,
    abstain_on_multiple_valid: bool | None = None,
) -> ModificationTrace:
    """仅从独立受信输入重建；省略的执行旗标与配置从轨迹恢复，显式冲突拒绝。"""
    if type(trace) is not ModificationTrace:
        raise TypeError("replay_modification 仅接受 ModificationTrace")
    if type(allow_rule_modification) is not bool:
        raise TypeError("allow_rule_modification 必须是 bool")
    if enabled is not None and type(enabled) is not bool:
        raise TypeError("replay enabled 必须是 bool 或 None")
    if rollback_after_apply is not None and type(rollback_after_apply) is not bool:
        raise TypeError("replay rollback_after_apply 必须是 bool 或 None")
    if abstain_on_multiple_valid is not None and type(abstain_on_multiple_valid) is not bool:
        raise TypeError("replay abstain_on_multiple_valid 必须是 bool 或 None")
    if (
        validation_config is not None
        and type(validation_config) is not ValidationConfig
    ):
        raise TypeError("replay validation_config 必须是 ValidationConfig 或 None")
    if expected_head_hash is None:
        trace.event_log.verify()
    else:
        trace.event_log.verify(expected_head_hash=expected_head_hash)
    if trace.allow_rule_modification != allow_rule_modification:
        raise ValueError("replay rule flag 与 trace schema/版本不符")
    recorded_abstain = trace.abstain_on_multiple_valid
    if abstain_on_multiple_valid is not None and \
            abstain_on_multiple_valid != recorded_abstain:
        raise ValueError("replay abstain_on_multiple_valid 与 trace schema/版本不符")
    effective_abstain = (recorded_abstain if abstain_on_multiple_valid is None
                         else abstain_on_multiple_valid)
    recorded_enabled = trace.enabled
    recorded_rollback = trace.rollback_after_apply
    recorded_config = trace.validation_config
    if enabled is not None and enabled is not recorded_enabled:
        raise ValueError("replay enabled 与轨迹不符")
    if (
        rollback_after_apply is not None
        and rollback_after_apply is not recorded_rollback
    ):
        raise ValueError("replay rollback_after_apply 与轨迹不符")
    if (
        validation_config is not None
        and validation_config.to_dict() != recorded_config.to_dict()
    ):
        raise ValueError("replay validation_config 与轨迹不符")
    effective_enabled = recorded_enabled if enabled is None else enabled
    effective_rollback = (
        recorded_rollback if rollback_after_apply is None else rollback_after_apply
    )
    effective_config = recorded_config if validation_config is None else validation_config
    if allow_rule_modification:
        if expected_head_hash is None:
            raise ValueError("递归 replay 必须提供独立受信 expected_head_hash")
        replayed = _replay_recursive(
            trusted_graph,
            trusted_evidence,
            trusted_probes,
            enabled=effective_enabled,
            rollback_after_apply=effective_rollback,
            validation_config=effective_config,
            abstain_on_multiple_valid=effective_abstain,
        )
    else:
        replayed = self_modify_once(
            trusted_graph,
            trusted_evidence,
            trusted_probes,
            enabled=effective_enabled,
            rollback_after_apply=effective_rollback,
            validation_config=effective_config,
            abstain_on_multiple_valid=effective_abstain,
        )
    if replayed.to_json() != trace.to_json():
        raise ValueError("modification 重放漂移：受信输入、事件、四关报告或图快照不一致")
    return replayed


__all__ = ["replay_modification"]
