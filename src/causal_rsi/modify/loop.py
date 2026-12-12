"""M1 默认关闭的单次闭环及不可变审计轨迹。纲领坐标：Q1/L1。"""
from __future__ import annotations

from collections.abc import Mapping

from ..audit.eventlog import EventLog
from ..ir.expr import Lit, _canonical_json, _loads_json_object
from ..ir.graph import CausalIR
from ..ir.node import _copy_json
from .apply import apply_candidate, rollback_candidate
from .detect import DetectionGap, _checked_evidence, detect
from .evidence import Evidence, _require_fields
from .propose import CandidatePatch, propose
from .rule import _is_executable_propose
from .validate import (
    ValidationConfig,
    ValidationReport,
    _checked_probes,
    validate,
)


# 0115 R2：默认绑定原方法（旗标关＝基线逐位路径）；compression.set_compression_enabled
# 开启时替换为调用作用域工厂。被测热路径不读取旗标、零新增执行行。
_hash = CausalIR.content_hash
# 0123/0124：候选生成绑定，默认＝propose 本身（零漂移）；
# propose.bind_quadratic_propose(True) 切换为 V11 降阶二次分派。
_propose_fn = propose


def _multiple_valid_passed_ids(validations: tuple[ValidationReport, ...]) -> list[str]:
    """普通候选的多解检查；rule 报告必须在调用之后才生成。"""
    passed = [report.candidate.candidate_id for report in validations if report.passed]
    return passed if len(passed) >= 2 else []


_STATUSES = {"disabled", "no_gap", "no_valid_candidate", "applied", "rolled_back",
             "propose_failed", "abstained_multiple_valid"}
_TRACE_FIELDS_V1 = {
    "schema", "original_graph", "evidence", "probes", "enabled",
    "rollback_after_apply", "validation_config", "status", "gaps",
    "candidates", "validations", "applied_graph", "final_graph", "event_log",
}
_TRACE_FIELDS_V2 = _TRACE_FIELDS_V1 | {"allow_rule_modification"}
_TRACE_FIELDS_V3 = _TRACE_FIELDS_V2 | {"abstain_on_multiple_valid"}


class ModificationTrace:
    """绑定原始输入、配置、各阶段报告、图快照和事件链的完整轨迹。"""

    __slots__ = (
        "_original_graph", "_evidence", "_probes", "_enabled",
        "_rollback_after_apply", "_validation_config", "_status", "_gaps",
        "_candidates", "_validations", "_applied_graph", "_final_graph", "_event_log",
        "_allow_rule_modification", "_abstain_on_multiple_valid", "_schema_version",
    )

    def __init__(
        self,
        original_graph: CausalIR,
        evidence: tuple[Evidence, ...],
        probes: Mapping[str, Mapping[str, object]],
        enabled: bool,
        rollback_after_apply: bool,
        validation_config: ValidationConfig,
        status: str,
        gaps: tuple[DetectionGap, ...],
        candidates: tuple[CandidatePatch, ...],
        validations: tuple[ValidationReport, ...],
        applied_graph: CausalIR | None,
        final_graph: CausalIR,
        event_log: EventLog,
        allow_rule_modification: bool = False,
        abstain_on_multiple_valid: bool = False,
        schema_version: str | None = None,
    ) -> None:
        if type(original_graph) is not CausalIR or type(final_graph) is not CausalIR:
            raise TypeError("ModificationTrace 图字段必须是 CausalIR")
        if applied_graph is not None and type(applied_graph) is not CausalIR:
            raise TypeError("ModificationTrace.applied_graph 必须是 CausalIR 或 None")
        if (
            type(enabled) is not bool
            or type(rollback_after_apply) is not bool
            or type(allow_rule_modification) is not bool
            or type(abstain_on_multiple_valid) is not bool
        ):
            raise TypeError("ModificationTrace flag 必须是 bool")
        if type(validation_config) is not ValidationConfig:
            raise TypeError("ModificationTrace.validation_config 类型错误")
        if type(status) is not str or status not in _STATUSES:
            raise ValueError("ModificationTrace.status 非法")
        if type(event_log) is not EventLog:
            raise TypeError("ModificationTrace.event_log 必须是 EventLog")
        self._original_graph = CausalIR.from_json(original_graph.to_json())
        self._evidence = _checked_evidence(evidence)
        self._probes = _checked_probes(probes)
        self._enabled = enabled
        self._rollback_after_apply = rollback_after_apply
        self._validation_config = ValidationConfig.from_dict(validation_config.to_dict())
        self._status = status
        self._gaps = tuple(gaps)
        self._candidates = tuple(candidates)
        self._validations = tuple(validations)
        if any(type(item) is not DetectionGap for item in self._gaps):
            raise TypeError("ModificationTrace.gaps 类型错误")
        if any(type(item) is not CandidatePatch for item in self._candidates):
            raise TypeError("ModificationTrace.candidates 类型错误")
        if any(type(item) is not ValidationReport for item in self._validations):
            raise TypeError("ModificationTrace.validations 类型错误")
        self._applied_graph = (
            None if applied_graph is None
            else CausalIR.from_json(applied_graph.to_json())
        )
        self._final_graph = CausalIR.from_json(final_graph.to_json())
        self._event_log = EventLog.from_json(event_log.to_json())
        self._allow_rule_modification = allow_rule_modification
        self._abstain_on_multiple_valid = abstain_on_multiple_valid
        if schema_version is None:
            schema_version = "v3" if abstain_on_multiple_valid else (
                "v2" if allow_rule_modification else "v1")
        if schema_version not in {"v1", "v2", "v3"}:
            raise ValueError("ModificationTrace schema_version 非法")
        if schema_version == "v3" and not abstain_on_multiple_valid:
            raise ValueError("v3 必须显式绑定 abstain_on_multiple_valid=True")
        if schema_version == "v2" and not allow_rule_modification:
            raise ValueError("v2 必须显式绑定 allow_rule_modification=True")
        if schema_version == "v2" and abstain_on_multiple_valid:
            raise ValueError("v2 不得绑定 abstain_on_multiple_valid=True")
        if schema_version == "v1" and (allow_rule_modification or abstain_on_multiple_valid):
            raise ValueError("v1 不得绑定新增 flag")
        self._schema_version = schema_version
        self._check_state_invariants()

    def _check_base_state_invariants(self) -> None:
        """轻量交叉检查状态字段；完整语义判别仍由独立输入 replay 完成。"""
        def invalid(reason: str) -> None:
            raise ValueError(f"ModificationTrace 状态不变量失败: {reason}")

        if self._event_log.events:
            first_payload = self._event_log.events[0].payload
            has_policy_marker = "abstain_on_multiple_valid" in first_payload
            if self._schema_version == "v3":
                if first_payload.get("abstain_on_multiple_valid") is not True:
                    invalid("v3 首个事件必须绑定多解弃权策略标记")
            elif has_policy_marker:
                invalid("旧 schema 不得携带多解弃权策略标记")

        if self._status == "disabled":
            if self._enabled or self._gaps or self._candidates or self._validations:
                invalid("disabled 不得含执行阶段")
            if self._applied_graph is not None or self._final_graph != self._original_graph:
                invalid("disabled 图状态不符")
            if [event.kind for event in self._event_log.events] != ["self_modify_disabled"]:
                invalid("disabled 事件序列不符")
            return
        if not self._enabled:
            invalid("非 disabled 状态必须 enabled")
        if self._status == "no_gap":
            if self._gaps or self._candidates or self._validations:
                invalid("no_gap 阶段结果不符")
            if self._applied_graph is not None or self._final_graph != self._original_graph:
                invalid("no_gap 图状态不符")
            return
        if self._status == "propose_failed":
            if not self._gaps or self._candidates or self._validations:
                invalid("propose_failed 阶段结果不符")
            if self._applied_graph is not None or self._final_graph != self._original_graph:
                invalid("propose_failed 图状态不符")
            return
        if self._abstain_on_multiple_valid:
            kinds = [event.kind for event in self._event_log.events]
            rule_event_count = kinds.count("propose_rule")
            if rule_event_count > 1:
                invalid("propose_rule 事件至多 1 个")
            has_rule_event = rule_event_count == 1
            if has_rule_event and (
                len(self._candidates) < 2 or len(self._validations) != len(self._candidates)
                or self._candidates[-1].target != "propose"
            ):
                invalid("rule 候选/报告形状不符")
            n_ordinary = len(self._candidates) - (1 if has_rule_event else 0)
            ordinary_passed = sum(report.passed for report in self._validations[:n_ordinary])
            if ordinary_passed >= 2 and self._status != "abstained_multiple_valid":
                invalid("普通候选多解时必须弃权")
        if self._status == "abstained_multiple_valid":
            if not self._abstain_on_multiple_valid:
                invalid("未启用多解弃权旗标时不得出现该终态")
            if not self._gaps or not self._candidates or \
                    len(self._validations) != len(self._candidates) or ordinary_passed < 2:
                invalid("弃权候选/报告或多解计数不符")
            if has_rule_event or any(event.kind in {"apply", "rollback"}
                                     for event in self._event_log.events):
                invalid("弃权不得进入 rule/apply/rollback")
            if self._applied_graph is not None or self._final_graph != self._original_graph:
                invalid("弃权必须保持原图且无 applied_graph")
            kinds = [event.kind for event in self._event_log.events]
            expected = (["detect", "propose"] + ["validate"] * len(self._candidates)
                        + ["abstain_multiple_valid"])
            if kinds != expected:
                invalid("弃权事件序列不符")
            payload = self._event_log.events[-1].payload
            passed_ids = [report.candidate.candidate_id for report in self._validations
                          if report.passed]
            if payload.get("original_hash") != self._original_graph.content_hash() or \
                    payload.get("candidate_ids") != [c.candidate_id for c in self._candidates] or \
                    payload.get("passed_candidate_ids") != passed_ids or \
                    payload.get("passed_count") != len(passed_ids):
                invalid("弃权事件承诺与真实报告不符")
            return
        if self._status == "no_valid_candidate":
            if not self._candidates or len(self._validations) != len(self._candidates):
                invalid("no_valid_candidate 候选/报告数量不符")
            if any(report.passed for report in self._validations):
                invalid("no_valid_candidate 不得含通过报告")
            if self._applied_graph is not None or self._final_graph != self._original_graph:
                invalid("no_valid_candidate 图状态不符")
            return
        if not self._candidates or len(self._validations) != len(self._candidates):
            invalid("落地/回滚轨迹候选/报告数量不符")
        if not any(report.passed for report in self._validations):
            invalid("落地/回滚轨迹缺少通过报告")
        if self._status == "applied":
            if self._rollback_after_apply or self._applied_graph is None:
                invalid("applied flag/图状态不符")
            if self._final_graph != self._applied_graph:
                invalid("applied final_graph 必须等于 applied_graph")
            return
        if self._status == "rolled_back":
            if self._final_graph != self._original_graph:
                invalid("rolled_back 未恢复原图")
            if self._applied_graph is not None:
                if not self._rollback_after_apply:
                    invalid("显式 rolled_back 必须启用 rollback_after_apply")
                return
            events = self._event_log.events
            if not events or events[-1].kind != "rollback" or events[-1].payload.get("reason") != "apply_failed":
                invalid("无 applied_graph 的 rolled_back 仅限 apply_failed")

    def _check_state_invariants(self) -> None:
        self._check_base_state_invariants()

        def invalid(reason: str) -> None:
            raise ValueError(f"ModificationTrace {self._schema_version} 状态不变量失败: {reason}")

        if self._schema_version != "v3" and not self._allow_rule_modification:
            return
        kinds = [event.kind for event in self._event_log.events]
        if self._schema_version == "v3" and \
                self._status not in {"disabled", "no_gap", "propose_failed"}:
            propose_events = [event for event in self._event_log.events
                              if event.kind == "propose"]
            if len(propose_events) != 1:
                invalid("propose 事件必须恰为 1 个")
            propose_payload = propose_events[0].payload
            proposed_candidates = propose_payload.get("candidates")
            ordinary_count = len(self._candidates) - int(
                any(event.kind == "propose_rule" for event in self._event_log.events))
            if not isinstance(proposed_candidates, list) or len(proposed_candidates) != ordinary_count:
                invalid("propose 事件候选数不符")
            if propose_payload.get("original_hash") != self._original_graph.content_hash() \
                    or proposed_candidates != [
                        candidate.to_dict() for candidate in self._candidates[:ordinary_count]
                    ]:
                invalid("propose 事件候选承诺不符")
            validate_events = [event for event in self._event_log.events
                               if event.kind == "validate"]
            if len(validate_events) != len(self._validations):
                invalid("validate 事件数必须等于报告数")
            for index, (event, report) in enumerate(zip(validate_events, self._validations)):
                if report.candidate != self._candidates[index]:
                    invalid("validate 报告必须按位置绑定对应候选")
                if event.payload.get("original_hash") != self._original_graph.content_hash() \
                        or event.payload.get("report") != report.to_dict():
                    invalid("validate 事件报告承诺与顶层报告不符")

        rule_events = [event for event in self._event_log.events
                       if event.kind == "propose_rule"]
        if rule_events and not self._allow_rule_modification:
            invalid("allow_rule_modification=False 不得出现 rule 事件")
        if rule_events:
            if len(rule_events) != 1 or not self._candidates \
                    or rule_events[0].payload.get("candidate") != self._candidates[-1].to_dict():
                invalid("propose_rule 事件与 rule 候选不符")
            if self._candidates[-1].target != "propose":
                invalid("rule 候选 target 必须为 propose")

        if self._status == "abstained_multiple_valid":
            return
        if self._status == "disabled":
            return
        if self._status == "no_gap":
            if kinds != ["detect", "no_gap"]:
                invalid("v2 no_gap 事件序列不符")
            return
        if self._status == "propose_failed":
            if kinds != ["detect", "propose_failed"]:
                invalid("v2 propose_failed 事件序列不符")
            return
        if self._status == "no_valid_candidate":
            rule_count = int("propose_rule" in kinds)
            n_ordinary = len(self._candidates) - rule_count
            expected = (["detect", "propose"] + ["validate"] * n_ordinary
                        + (["propose_rule"] if rule_count else [])
                        + ["validate"] * rule_count + ["no_valid_candidate"])
            if kinds != expected:
                invalid("no_valid_candidate 事件序列不符")
            if kinds[-1] != "no_valid_candidate":
                invalid("no_valid_candidate 必须位于末尾")
            return

        apply_events = [event for event in self._event_log.events if event.kind == "apply"]
        if self._status == "rolled_back" and self._applied_graph is None:
            if apply_events:
                invalid("v2 apply_failed 不得含 apply 事件")
            if "propose_rule" in kinds:
                n_ordinary = len(self._candidates) - 1
                if n_ordinary < 2 or self._candidates[-1].target != "propose":
                    invalid("v2 apply_failed rule 候选顺序不符")
                expected = (["detect", "propose"] + ["validate"] * n_ordinary
                            + ["propose_rule", "validate", "rollback"])
            else:
                expected = (
                    ["detect", "propose"]
                    + ["validate"] * len(self._candidates)
                    + ["rollback"]
                )
            if kinds != expected:
                invalid("v2 apply_failed 事件序列不符")
            return
        if len(apply_events) != 1:
            invalid("v2 apply 计数必须恰为 1")
        if self._status == "rolled_back" and kinds[-1] != "rollback":
            invalid("v2 rollback 必须位于末尾")
        if self._status == "applied" and kinds[-1] != "apply":
            invalid("v2 applied 必须以 apply 结束")
        if self._applied_graph is None:
            return

        apply_event = apply_events[0]
        if (
            apply_event.payload.get("before_hash") != self._original_graph.content_hash()
            or apply_event.payload.get("after_hash") != self._applied_graph.content_hash()
        ):
            invalid("v2 apply 图哈希承诺不符")
        applied_candidate = CandidatePatch.from_dict(apply_event.payload["candidate"])
        matching = [
            report for report in self._validations
            if report.passed and report.candidate == applied_candidate
        ]
        if len(matching) != 1:
            invalid("v2 apply candidate 与通过报告不符")
        diff = self._original_graph.diff(self._applied_graph)
        if (
            diff["added"]
            or diff["removed"]
            or [item["nid"] for item in diff["changed"]] != [applied_candidate.target]
        ):
            invalid("v2 apply 唯一目标 diff 不符")

        if applied_candidate.target == "propose":
            n_ordinary = len(self._candidates) - 1
            if n_ordinary < 2 or self._candidates[-1] != applied_candidate:
                invalid("v2 rule apply 候选顺序不符")
            expected = (["detect", "propose"] + ["validate"] * n_ordinary
                        + ["propose_rule", "validate", "apply"])
        elif "propose_rule" in kinds:
            n_ordinary = len(self._candidates) - 1
            if (
                n_ordinary < 2
                or self._candidates[-1].target != "propose"
                or self._validations[-1].passed
            ):
                invalid("v2 rule 拒绝后的变量回退不符")
            expected = (["detect", "propose"] + ["validate"] * n_ordinary
                        + ["propose_rule", "validate", "apply"])
        else:
            expected = ["detect", "propose"] + ["validate"] * len(self._candidates) + ["apply"]
        if self._status == "rolled_back":
            expected.append("rollback")
        if kinds != expected:
            invalid("v2 apply/rollback 事件序列不符")

    @property
    def original_graph(self) -> CausalIR:
        return CausalIR.from_json(self._original_graph.to_json())

    @property
    def evidence(self) -> tuple[Evidence, ...]:
        return self._evidence

    @property
    def probes(self) -> dict[str, dict[str, object]]:
        return _copy_json(self._probes, "probes")

    @property
    def enabled(self) -> bool:
        return self._enabled

    @property
    def rollback_after_apply(self) -> bool:
        return self._rollback_after_apply

    @property
    def allow_rule_modification(self) -> bool:
        return self._allow_rule_modification

    @property
    def abstain_on_multiple_valid(self) -> bool:
        return self._abstain_on_multiple_valid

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
    def candidates(self) -> tuple[CandidatePatch, ...]:
        return self._candidates

    @property
    def validations(self) -> tuple[ValidationReport, ...]:
        return self._validations

    @property
    def applied_graph(self) -> CausalIR | None:
        return None if self._applied_graph is None else CausalIR.from_json(self._applied_graph.to_json())

    @property
    def final_graph(self) -> CausalIR:
        return CausalIR.from_json(self._final_graph.to_json())

    @property
    def event_log(self) -> EventLog:
        return EventLog.from_json(self._event_log.to_json())

    def to_dict(self) -> dict[str, object]:
        result = {
            "schema": {
                "v1": "causal-rsi-modification-trace-v1",
                "v2": "causal-rsi-modification-trace-v2",
                "v3": "causal-rsi-modification-trace-v3",
            }[self._schema_version],
            "original_graph": self._original_graph.to_dict(),
            "evidence": [item.to_dict() for item in self._evidence],
            "probes": self.probes,
            "enabled": self._enabled,
            "rollback_after_apply": self._rollback_after_apply,
            "validation_config": self._validation_config.to_dict(),
            "status": self._status,
            "gaps": [item.to_dict() for item in self._gaps],
            "candidates": [item.to_dict() for item in self._candidates],
            "validations": [item.to_dict() for item in self._validations],
            "applied_graph": None if self._applied_graph is None else self._applied_graph.to_dict(),
            "final_graph": self._final_graph.to_dict(),
            "event_log": self._event_log.to_dict(),
        }
        if self._schema_version in {"v2", "v3"}:
            result["allow_rule_modification"] = self._allow_rule_modification
        if self._schema_version == "v3":
            result["abstain_on_multiple_valid"] = True
        return result

    @classmethod
    def from_dict(
        cls,
        value: dict[str, object],
        *,
        expected_head_hash: str | None = None,
    ) -> ModificationTrace:
        if type(value) is not dict:
            raise TypeError("序列化 ModificationTrace 必须是 dict")
        schema = value.get("schema")
        if schema == "causal-rsi-modification-trace-v1":
            _require_fields(value, _TRACE_FIELDS_V1, "ModificationTrace")
            allow_rule_modification = False
            abstain_on_multiple_valid = False
            schema_version = "v1"
        elif schema == "causal-rsi-modification-trace-v2":
            _require_fields(value, _TRACE_FIELDS_V2, "ModificationTrace")
            if value["allow_rule_modification"] is not True:
                raise ValueError("ModificationTrace v2 必须显式绑定 rule flag=True")
            allow_rule_modification = True
            abstain_on_multiple_valid = False
            schema_version = "v2"
        elif schema == "causal-rsi-modification-trace-v3":
            _require_fields(value, _TRACE_FIELDS_V3, "ModificationTrace")
            if type(value["allow_rule_modification"]) is not bool or \
                    value["abstain_on_multiple_valid"] is not True:
                raise ValueError("ModificationTrace v3 flag 绑定不符")
            allow_rule_modification = value["allow_rule_modification"]
            abstain_on_multiple_valid = True
            schema_version = "v3"
        else:
            raise ValueError("ModificationTrace.schema 不符")
        for field in ("evidence", "gaps", "candidates", "validations"):
            if type(value[field]) is not list:
                raise TypeError(f"ModificationTrace.{field} 必须是 list")
        return cls(
            CausalIR.from_dict(value["original_graph"]),
            tuple(Evidence.from_dict(item) for item in value["evidence"]),
            value["probes"],
            value["enabled"],
            value["rollback_after_apply"],
            ValidationConfig.from_dict(value["validation_config"]),
            value["status"],
            tuple(DetectionGap.from_dict(item) for item in value["gaps"]),
            tuple(CandidatePatch.from_dict(item) for item in value["candidates"]),
            tuple(ValidationReport.from_dict(item) for item in value["validations"]),
            None if value["applied_graph"] is None else CausalIR.from_dict(value["applied_graph"]),
            CausalIR.from_dict(value["final_graph"]),
            EventLog.from_dict(value["event_log"], expected_head_hash=expected_head_hash),
            allow_rule_modification,
            abstain_on_multiple_valid,
            schema_version,
        )

    def to_json(self) -> str:
        return _canonical_json(self.to_dict())

    @classmethod
    def from_json(
        cls,
        text: str,
        *,
        expected_head_hash: str | None = None,
    ) -> ModificationTrace:
        return cls.from_dict(
            _loads_json_object(text), expected_head_hash=expected_head_hash
        )

    def __eq__(self, other: object) -> bool:
        if type(other) is not ModificationTrace:
            return NotImplemented
        return self.to_json() == other.to_json()


def self_modify_once(
    graph: CausalIR,
    evidence: tuple[Evidence, ...],
    probes: Mapping[str, Mapping[str, object]],
    *,
    enabled: bool = False,
    rollback_after_apply: bool = False,
    allow_rule_modification: bool = False,
    validation_config: ValidationConfig | None = None,
    abstain_on_multiple_valid: bool = False,
) -> ModificationTrace:
    """执行至多一次变量修改；默认仅记录 disabled，不运行任何修改阶段。"""
    if type(graph) is not CausalIR:
        raise TypeError("self_modify_once 仅接受 CausalIR")
    if (
        type(enabled) is not bool
        or type(rollback_after_apply) is not bool
        or type(allow_rule_modification) is not bool
        or type(abstain_on_multiple_valid) is not bool
    ):
        raise TypeError("enabled/rollback_after_apply/allow_rule_modification/"
                        "abstain_on_multiple_valid 必须是 bool")
    items = _checked_evidence(evidence)
    checked_probes = _checked_probes(probes)
    config = ValidationConfig() if validation_config is None else validation_config
    if type(config) is not ValidationConfig:
        raise TypeError("validation_config 必须是 ValidationConfig")
    original = CausalIR.from_json(graph.to_json())
    log = EventLog()

    def finish(status, gaps=(), candidates=(), validations=(), applied=None, final=None):
        return ModificationTrace(
            original, items, checked_probes, enabled, rollback_after_apply,
            config, status, gaps, candidates, validations, applied,
            original if final is None else final, log, allow_rule_modification,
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
        validate(original, candidate, items, checked_probes, config)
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
    if allow_rule_modification and _is_executable_propose(original):
        first_valid = next(
            (index for index, report in enumerate(validations) if report.passed),
            None,
        )
        if first_valid == 1 and candidates[1].candidate_id == "affine_fit":
            rule_candidate = CandidatePatch(
                "prefer_first_valid_affine_fit",
                "propose",
                Lit("affine_fit,counterexample_offset"),
            )
            log.append("propose_rule", {
                "original_hash": _hash(original),
                "candidate": rule_candidate.to_dict(),
            })
            rule_report = validate(original, rule_candidate, items, checked_probes, config)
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
        return finish(
            "no_valid_candidate", gaps, candidates, validations
        )

    try:
        applied = apply_candidate(original, accepted, items, checked_probes, config)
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


__all__ = ["ModificationTrace", "self_modify_once"]
