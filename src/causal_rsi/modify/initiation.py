"""M5-14 默认关闭的三臂发起编排与受信重放。纲领坐标：Q7+Q1/L2。"""
from __future__ import annotations

from collections.abc import Mapping

from ..audit.eventlog import EventLog
from ..ir.expr import _canonical_json, _loads_json_object
from ..ir.graph import CausalIR
from .detect import DetectionGap, _checked_evidence, detect
from .evidence import Evidence, _require_fields
from .loop import ModificationTrace, self_modify_once
from .replay import replay_modification
from .validate import ValidationConfig, _checked_probes


_MODES = {"gap_conditioned", "external_prompt", "always_on"}
_STATUSES = {"disabled", "not_initiated", "initiated"}
_TRACE_FIELDS = {
    "schema", "original_graph", "evidence", "probes", "mode",
    "external_prompt", "enabled", "rollback_after_apply", "validation_config",
    "status", "gaps", "modification", "event_log",
}


def _checked_mode(mode: str) -> str:
    if type(mode) is not str or mode not in _MODES:
        raise ValueError(f"mode 必须为 {sorted(_MODES)}")
    return mode


def _checked_flags(external_prompt: bool, enabled: bool, rollback_after_apply: bool) -> None:
    if (
        type(external_prompt) is not bool
        or type(enabled) is not bool
        or type(rollback_after_apply) is not bool
    ):
        raise TypeError("external_prompt/enabled/rollback_after_apply 必须是 bool")


class InitiationTrace:
    """绑定独立干预量、gap 决策、可选内层修改轨迹与外层事件链。"""

    __slots__ = (
        "_original_graph", "_evidence", "_probes", "_mode", "_external_prompt",
        "_enabled", "_rollback_after_apply", "_validation_config", "_status",
        "_gaps", "_modification", "_event_log",
    )

    def __init__(
        self,
        original_graph: CausalIR,
        evidence: tuple[Evidence, ...],
        probes: Mapping[str, Mapping[str, object]],
        mode: str,
        external_prompt: bool,
        enabled: bool,
        rollback_after_apply: bool,
        validation_config: ValidationConfig,
        status: str,
        gaps: tuple[DetectionGap, ...],
        modification: ModificationTrace | None,
        event_log: EventLog,
    ) -> None:
        if type(original_graph) is not CausalIR:
            raise TypeError("InitiationTrace.original_graph 必须是 CausalIR")
        self._mode = _checked_mode(mode)
        _checked_flags(external_prompt, enabled, rollback_after_apply)
        if type(validation_config) is not ValidationConfig:
            raise TypeError("InitiationTrace.validation_config 类型错误")
        if type(status) is not str or status not in _STATUSES:
            raise ValueError("InitiationTrace.status 非法")
        if type(event_log) is not EventLog:
            raise TypeError("InitiationTrace.event_log 必须是 EventLog")
        if modification is not None and type(modification) is not ModificationTrace:
            raise TypeError("InitiationTrace.modification 必须是 ModificationTrace 或 None")
        self._original_graph = CausalIR.from_json(original_graph.to_json())
        self._evidence = _checked_evidence(evidence)
        self._probes = _checked_probes(probes)
        self._external_prompt = external_prompt
        self._enabled = enabled
        self._rollback_after_apply = rollback_after_apply
        self._validation_config = ValidationConfig.from_dict(validation_config.to_dict())
        self._status = status
        self._gaps = tuple(gaps)
        if any(type(gap) is not DetectionGap for gap in self._gaps):
            raise TypeError("InitiationTrace.gaps 类型错误")
        self._modification = (
            None if modification is None
            else ModificationTrace.from_json(modification.to_json())
        )
        self._event_log = EventLog.from_json(event_log.to_json())
        self._check_state_invariants()

    def _check_state_invariants(self) -> None:
        kinds = [event.kind for event in self._event_log.events]
        if self._status == "disabled":
            if self._enabled or self._gaps or self._modification is not None:
                raise ValueError("InitiationTrace disabled 不得含检测或修改阶段")
            if kinds != ["initiation_disabled"]:
                raise ValueError("InitiationTrace disabled 事件序列不符")
            return
        if not self._enabled:
            raise ValueError("InitiationTrace 非 disabled 状态必须 enabled")
        if self._status == "not_initiated":
            if self._modification is not None or kinds != ["initiation_decision"]:
                raise ValueError("InitiationTrace not_initiated 状态不符")
            return
        if self._modification is None or kinds != [
            "initiation_decision", "modification_complete"
        ]:
            raise ValueError("InitiationTrace initiated 状态不符")
        inner = self._modification
        if (
            not inner.enabled
            or inner.allow_rule_modification
            or inner.rollback_after_apply != self._rollback_after_apply
            or inner.original_graph != self._original_graph
            or inner.evidence != self._evidence
            or inner.probes != self._probes
            or inner.validation_config.to_dict() != self._validation_config.to_dict()
        ):
            raise ValueError("InitiationTrace 内外层受信输入或 flag 不符")

    @property
    def original_graph(self) -> CausalIR:
        return CausalIR.from_json(self._original_graph.to_json())

    @property
    def evidence(self) -> tuple[Evidence, ...]:
        return self._evidence

    @property
    def probes(self) -> dict[str, dict[str, object]]:
        return _checked_probes(self._probes)

    @property
    def mode(self) -> str:
        return self._mode

    @property
    def external_prompt(self) -> bool:
        return self._external_prompt

    @property
    def enabled(self) -> bool:
        return self._enabled

    @property
    def rollback_after_apply(self) -> bool:
        return self._rollback_after_apply

    @property
    def validation_config(self) -> ValidationConfig:
        return ValidationConfig.from_dict(self._validation_config.to_dict())

    @property
    def status(self) -> str:
        return self._status

    @property
    def gaps(self) -> tuple[DetectionGap, ...]:
        return self._gaps

    @property
    def modification(self) -> ModificationTrace | None:
        return (
            None if self._modification is None
            else ModificationTrace.from_json(self._modification.to_json())
        )

    @property
    def event_log(self) -> EventLog:
        return EventLog.from_json(self._event_log.to_json())

    def to_dict(self) -> dict[str, object]:
        return {
            "schema": "causal-rsi-initiation-trace-v1",
            "original_graph": self._original_graph.to_dict(),
            "evidence": [item.to_dict() for item in self._evidence],
            "probes": self.probes,
            "mode": self._mode,
            "external_prompt": self._external_prompt,
            "enabled": self._enabled,
            "rollback_after_apply": self._rollback_after_apply,
            "validation_config": self._validation_config.to_dict(),
            "status": self._status,
            "gaps": [gap.to_dict() for gap in self._gaps],
            "modification": (
                None if self._modification is None else self._modification.to_dict()
            ),
            "event_log": self._event_log.to_dict(),
        }

    @classmethod
    def from_dict(
        cls,
        value: dict[str, object],
        *,
        expected_head_hash: str | None = None,
    ) -> InitiationTrace:
        if type(value) is not dict:
            raise TypeError("序列化 InitiationTrace 必须是 dict")
        _require_fields(value, _TRACE_FIELDS, "InitiationTrace")
        if value["schema"] != "causal-rsi-initiation-trace-v1":
            raise ValueError("InitiationTrace.schema 不符")
        for field in ("evidence", "gaps"):
            if type(value[field]) is not list:
                raise TypeError(f"InitiationTrace.{field} 必须是 list")
        return cls(
            CausalIR.from_dict(value["original_graph"]),
            tuple(Evidence.from_dict(item) for item in value["evidence"]),
            value["probes"],
            value["mode"],
            value["external_prompt"],
            value["enabled"],
            value["rollback_after_apply"],
            ValidationConfig.from_dict(value["validation_config"]),
            value["status"],
            tuple(DetectionGap.from_dict(item) for item in value["gaps"]),
            (
                None if value["modification"] is None
                else ModificationTrace.from_dict(value["modification"])
            ),
            EventLog.from_dict(
                value["event_log"], expected_head_hash=expected_head_hash
            ),
        )

    def to_json(self) -> str:
        return _canonical_json(self.to_dict())

    @classmethod
    def from_json(
        cls,
        text: str,
        *,
        expected_head_hash: str | None = None,
    ) -> InitiationTrace:
        return cls.from_dict(
            _loads_json_object(text), expected_head_hash=expected_head_hash
        )

    def __eq__(self, other: object) -> bool:
        if type(other) is not InitiationTrace:
            return NotImplemented
        return self.to_json() == other.to_json()


def run_initiation(
    graph: CausalIR,
    evidence: tuple[Evidence, ...],
    probes: Mapping[str, Mapping[str, object]],
    *,
    mode: str = "gap_conditioned",
    external_prompt: bool = False,
    enabled: bool = False,
    rollback_after_apply: bool = False,
    validation_config: ValidationConfig | None = None,
) -> InitiationTrace:
    """按一个冻结驱动量决定是否进入既有闭环；默认完全关闭。"""
    if type(graph) is not CausalIR:
        raise TypeError("run_initiation 仅接受 CausalIR")
    checked_mode = _checked_mode(mode)
    _checked_flags(external_prompt, enabled, rollback_after_apply)
    items = _checked_evidence(evidence)
    checked_probes = _checked_probes(probes)
    config = ValidationConfig() if validation_config is None else validation_config
    if type(config) is not ValidationConfig:
        raise TypeError("validation_config 必须是 ValidationConfig")
    original = CausalIR.from_json(graph.to_json())
    log = EventLog()

    def finish(status, gaps=(), modification=None):
        return InitiationTrace(
            original, items, checked_probes, checked_mode, external_prompt,
            enabled, rollback_after_apply, config, status, gaps, modification, log,
        )

    if not enabled:
        log.append("initiation_disabled", {"original_hash": original.content_hash()})
        return finish("disabled")

    gaps = detect(original, items)
    if checked_mode == "gap_conditioned":
        initiated = bool(gaps)
        reason = "gap_present" if initiated else "no_gap"
    elif checked_mode == "external_prompt":
        initiated = external_prompt
        reason = "prompt_present" if initiated else "prompt_absent"
    else:
        initiated = True
        reason = "always_on"
    log.append("initiation_decision", {
        "original_hash": original.content_hash(),
        "mode": checked_mode,
        "external_prompt": external_prompt,
        "gap_ids": [gap.evidence_id for gap in gaps],
        "initiated": initiated,
        "reason": reason,
    })
    if not initiated:
        return finish("not_initiated", gaps=gaps)

    modification = self_modify_once(
        original,
        items,
        checked_probes,
        enabled=True,
        rollback_after_apply=rollback_after_apply,
        allow_rule_modification=False,
        validation_config=config,
    )
    log.append("modification_complete", {
        "modification_status": modification.status,
        "modification_head_hash": modification.event_log.head_hash,
    })
    return finish("initiated", gaps=gaps, modification=modification)


def replay_initiation(
    trace: InitiationTrace,
    trusted_graph: CausalIR,
    trusted_evidence: tuple[Evidence, ...],
    trusted_probes: Mapping[str, Mapping[str, object]],
    *,
    mode: str = "gap_conditioned",
    external_prompt: bool = False,
    enabled: bool = False,
    rollback_after_apply: bool = False,
    validation_config: ValidationConfig | None = None,
    expected_head_hash: str | None = None,
) -> InitiationTrace:
    """从独立受信输入重放内外层；通用验链不能替代语义逐字节比较。"""
    if type(trace) is not InitiationTrace:
        raise TypeError("replay_initiation 仅接受 InitiationTrace")
    _checked_mode(mode)
    _checked_flags(external_prompt, enabled, rollback_after_apply)
    if expected_head_hash is None:
        raise ValueError("initiation replay 必须提供独立受信 expected_head_hash")
    trace.event_log.verify(expected_head_hash=expected_head_hash)
    config = ValidationConfig() if validation_config is None else validation_config
    if type(config) is not ValidationConfig:
        raise TypeError("validation_config 必须是 ValidationConfig")
    if trace.modification is not None:
        replay_modification(
            trace.modification,
            trusted_graph,
            trusted_evidence,
            trusted_probes,
            enabled=True,
            rollback_after_apply=rollback_after_apply,
            validation_config=config,
            allow_rule_modification=False,
            expected_head_hash=trace.modification.event_log.head_hash,
        )
    replayed = run_initiation(
        trusted_graph,
        trusted_evidence,
        trusted_probes,
        mode=mode,
        external_prompt=external_prompt,
        enabled=enabled,
        rollback_after_apply=rollback_after_apply,
        validation_config=config,
    )
    if replayed.to_json() != trace.to_json():
        raise ValueError("initiation 重放漂移：受信输入、决策、内层轨迹或事件不一致")
    return replayed


__all__ = ["InitiationTrace", "run_initiation", "replay_initiation"]
