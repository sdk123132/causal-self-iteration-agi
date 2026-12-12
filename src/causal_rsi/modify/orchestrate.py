"""M5-88：方案 A1 外层编排（docs/0173 冻结装置）。

外层不得修改既有闭环：关闭态只调用 `self_modify_once` 并原样返回同一对象；
开启态仅在既有闭环返回 `no_valid_candidate`、且分解前置条件成立时接管，
候选一律交既有四关与既有落地原语，接受依据只取既有报告的 `passed`。

本模块不读任何任务侧答案、族参数或种子；触发量只取既有轨迹的状态与失败原因。
"""
from __future__ import annotations

import contextlib
import copy
from collections.abc import Mapping

from ..concepts.decompose import decompose, should_decompose
from ..concepts.decompose_nested import decompose_nested
from ..ir.expr import _canonical_json, _loads_json_object
from ..ir.graph import CausalIR
from .apply import apply_candidate, rollback_candidate
from .evidence import Evidence
from .loop import ModificationTrace, self_modify_once
from .validate import ValidationConfig

# 单开关：默认关闭。关闭时本模块不参与既有闭环的任何执行路径。
_OUTER_DECOMPOSITION = False

_TRIGGER_REASON = "counterexample_not_explained"
_STATUSES = ("decomposed_applied", "decomposed_rolled_back", "decomposed_rejected")
_FIELDS = (
    "schema",
    "status",
    "flags",
    "failure_reason",
    "split_points",
    "inner",
    "candidates",
    "validations",
    "passed_candidate_id",
    "applied_graph",
    "final_graph",
)


def _failure_reason(trace: ModificationTrace) -> str:
    """只从既有报告的失败门原因集合里取原因；不推断、不读外部信息。"""
    reasons = []
    for report in trace.validations:
        for gate in report.gates:
            if not gate.passed and gate.reason not in reasons:
                reasons.append(gate.reason)
    if _TRIGGER_REASON in reasons:
        return _TRIGGER_REASON
    return reasons[0] if reasons else ""


def _splits_of(candidates) -> tuple[int, ...]:
    """切分点由候选标识回读（候选本身由证据位置算出，非预置网格）。"""
    out = []
    for candidate in candidates:
        tail = candidate.candidate_id.rsplit("_", 1)[-1]
        tail = tail.lstrip("0") or "0"
        if tail.isdigit():
            out.append(int(tail))
    return tuple(sorted(set(out)))


class ComposedTrace:
    """独立的组合轨迹：既有轨迹 + 分解阶段 + 落地结果，规范化后可哈希。"""

    __slots__ = (
        "_status",
        "_flags",
        "_reason",
        "_splits",
        "_inner",
        "_candidates",
        "_validations",
        "_passed",
        "_applied",
        "_final",
    )

    def __init__(
        self,
        status: str,
        flags: Mapping[str, object],
        reason: str,
        splits: tuple[int, ...],
        inner: dict,
        candidates: tuple,
        validations: tuple,
        passed: str | None,
        applied: str | None,
        final: str,
    ) -> None:
        if type(status) is not str or status not in _STATUSES:
            raise ValueError("ComposedTrace.status 非法")
        if type(inner) is not dict or type(final) is not str:
            raise TypeError("ComposedTrace 字段类型错误")
        if type(candidates) is not tuple or type(validations) is not tuple:
            raise TypeError("ComposedTrace 候选/报告必须是 tuple")
        if len(candidates) != len(validations):
            raise ValueError("ComposedTrace 候选与报告数量不符")
        if type(splits) is not tuple or any(type(item) is not int for item in splits):
            raise TypeError("ComposedTrace.split_points 必须是 int 元组")
        if status == "decomposed_rejected" and (passed is not None or applied is not None):
            raise ValueError("decomposed_rejected 不得含通过或落地结果")
        if status != "decomposed_rejected" and (passed is None or applied is None):
            raise ValueError("落地状态必须含通过与落地结果")
        self._status = status
        self._flags = copy.deepcopy({key: flags[key] for key in sorted(flags)})
        self._reason = reason
        self._splits = splits
        self._inner = copy.deepcopy(inner)
        self._candidates = copy.deepcopy(tuple(candidates))
        self._validations = copy.deepcopy(tuple(validations))
        self._passed = passed
        self._applied = applied
        self._final = final

    @property
    def status(self) -> str:
        return self._status

    @property
    def failure_reason(self) -> str:
        return self._reason

    @property
    def split_points(self) -> tuple[int, ...]:
        return self._splits

    @property
    def passed_candidate_id(self) -> str | None:
        return self._passed

    @property
    def applied_graph(self) -> str | None:
        return self._applied

    @property
    def final_graph(self) -> str:
        return self._final

    @property
    def decompose_candidates(self) -> tuple:
        return copy.deepcopy(self._candidates)

    @property
    def decompose_validations(self) -> tuple:
        return copy.deepcopy(self._validations)

    @property
    def inner_trace(self) -> dict:
        return copy.deepcopy(self._inner)

    @property
    def flags(self) -> dict:
        return copy.deepcopy(self._flags)

    def to_dict(self) -> dict:
        return {
            "schema": "outer_orchestration_v1",
            "status": self._status,
            "flags": copy.deepcopy(self._flags),
            "failure_reason": self._reason,
            "split_points": list(self._splits),
            "inner": copy.deepcopy(self._inner),
            "candidates": copy.deepcopy(list(self._candidates)),
            "validations": copy.deepcopy(list(self._validations)),
            "passed_candidate_id": self._passed,
            "applied_graph": self._applied,
            "final_graph": self._final,
        }

    def to_json(self) -> str:
        return _canonical_json(self.to_dict())

    @classmethod
    def from_dict(cls, value: dict) -> "ComposedTrace":
        if type(value) is not dict or set(value) != set(_FIELDS):
            raise ValueError("ComposedTrace 字段集不符")
        if value["schema"] != "outer_orchestration_v1":
            raise ValueError("ComposedTrace schema 不符")
        return cls(
            value["status"],
            value["flags"],
            value["failure_reason"],
            tuple(value["split_points"]),
            value["inner"],
            tuple(value["candidates"]),
            tuple(value["validations"]),
            value["passed_candidate_id"],
            value["applied_graph"],
            value["final_graph"],
        )

    @classmethod
    def from_json(cls, text: str) -> "ComposedTrace":
        return cls.from_dict(_loads_json_object(text))

    def __eq__(self, other: object) -> bool:
        if type(other) is not ComposedTrace:
            return NotImplemented
        return self.to_json() == other.to_json()

    def __repr__(self) -> str:
        return f"ComposedTrace(status={self._status!r}, splits={self._splits!r})"


def _should_take_over(
    origin: CausalIR,
    items: tuple[Evidence, ...],
    reason: str,
    probes: Mapping[str, Mapping[str, object]],
    config: ValidationConfig,
    plan_out: list | None = None,
    outer_max_node_ast: int | None = None,
) -> bool:
    """接管判据（docs/0255）：原门槛 或 收窄后的 L2 专用门槛。

    候选与四关报告只造一次；成立时经 `plan_out` 交给 `_carry` 复用（docs/0283）。
    """
    from .validate import validate

    config = _outer_config(config, outer_max_node_ast)
    counters = [e for e in items if getattr(e, "role", None) == "counterexample"]
    strict = should_decompose(origin, items, failure_reason=reason)
    if not strict and len(counters) < 2:
        return False

    l1 = decompose(origin, items)
    l2 = decompose_nested(origin, items)
    candidates = tuple(l1) + tuple(l2)
    reports = tuple(validate(origin, cand, items, probes, config) for cand in candidates)

    if strict:
        ok = True
    elif any(report.passed for report in reports[: len(l1)]):
        ok = False
    else:
        ok = any(report.passed for report in reports[len(l1):])

    if ok and plan_out is not None:
        plan_out.append((candidates, reports))
    return ok


_OUTER_MAX_NODE_AST: int | None = None
_CACHE_DEPTH = 0
_CACHE_ORIGINAL = None


@contextlib.contextmanager
def _predict_cache():
    """局部 predict 缓存（docs/0295 甲）；带深度计数，支持嵌套与重入。"""
    global _CACHE_DEPTH, _CACHE_ORIGINAL
    import importlib as _importlib
    import json as _json

    mod = _importlib.import_module("causal_rsi.modify.validate")
    if _CACHE_DEPTH == 0:
        _CACHE_ORIGINAL = mod.predict
        cache: dict = {}
        missing = object()

        def _memo(graph, observations, *args, **kwargs):
            try:
                key = (graph.to_json(), _json.dumps(observations, sort_keys=True, default=str))
            except Exception:
                return _CACHE_ORIGINAL(graph, observations, *args, **kwargs)
            hit = cache.get(key, missing)
            if hit is missing:
                hit = _CACHE_ORIGINAL(graph, observations, *args, **kwargs)
                cache[key] = hit
            return hit

        mod.predict = _memo
    _CACHE_DEPTH += 1
    try:
        yield
    finally:
        _CACHE_DEPTH -= 1
        if _CACHE_DEPTH == 0:
            mod.predict = _CACHE_ORIGINAL


def bind_outer_budget(max_node_ast_nodes: int | None = None) -> None:
    """外层验证的局部预算（docs/0295 乙）；None 表示沿用传入配置。"""
    global _OUTER_MAX_NODE_AST
    if max_node_ast_nodes is not None and (
        type(max_node_ast_nodes) is not int or max_node_ast_nodes <= 0
    ):
        raise ValueError("max_node_ast_nodes 必须是正 int 或 None")
    _OUTER_MAX_NODE_AST = max_node_ast_nodes


def _outer_config(
    config: ValidationConfig,
    outer_max_node_ast: int | None = None,
) -> ValidationConfig:
    if outer_max_node_ast is None:
        return config
    return ValidationConfig(
        max_total_ast_nodes=max(config.max_total_ast_nodes, outer_max_node_ast + 8),
        max_node_ast_nodes=outer_max_node_ast,
        max_total_ops=config.max_total_ops,
    )


def _carry(
    inner: ModificationTrace,
    probes: Mapping[str, Mapping[str, object]],
    config: ValidationConfig,
    rollback_after_apply: bool,
    outer_max_node_ast: int | None,
    gate_ok: bool = False,
    plan: tuple | None = None,
) -> ComposedTrace:
    """组合阶段入口：注入局部 predict 缓存，结束后无论如何恢复（docs/0295 甲）。"""
    with _predict_cache():
        return _carry_body(inner, probes, config, rollback_after_apply,
                           outer_max_node_ast, gate_ok, plan)


def _carry_body(
    inner: ModificationTrace,
    probes: Mapping[str, Mapping[str, object]],
    config: ValidationConfig,
    rollback_after_apply: bool,
    outer_max_node_ast: int | None,
    gate_ok: bool = False,
    plan: tuple | None = None,
) -> ComposedTrace:
    """组合阶段：既有轨迹 -> 分解候选 -> 既有四关 -> 既有落地。"""
    from .validate import _ast_size, validate

    cfg = _outer_config(config, outer_max_node_ast)

    items = inner.evidence
    origin = inner.original_graph
    reason = _failure_reason(inner)
    flags = {
        "enabled": inner.enabled,
        "rollback_after_apply": bool(rollback_after_apply),
        "allow_rule_modification": bool(inner.allow_rule_modification),
        "outer_decomposition": True,
        "outer_max_node_ast": outer_max_node_ast,
        "validation_config": config.to_dict(),
    }
    if plan is not None:
        candidates, reports = plan
    else:
        if gate_ok is not True and not _should_take_over(
            origin, items, reason, probes, config, outer_max_node_ast=outer_max_node_ast
        ):
            raise ValueError("内层轨迹不满足分解前置条件")
        # L1 在前、L2 兜底（docs/0251 冻结）；通过的候选取最小 AST
        candidates = decompose(origin, items) + decompose_nested(origin, items)
        reports = tuple(
            validate(origin, candidate, items, probes, cfg) for candidate in candidates
        )
    splits = _splits_of(candidates)
    # docs/0305：通过的候选取最小 AST（同 S1 选择规则的键）；平局按 id
    accepted = min(
        (report for report in reports if report.passed),
        key=lambda report: (_ast_size(report.candidate.body), report.candidate.candidate_id),
        default=None,
    )
    inner_dict = inner.to_dict()
    if accepted is None:
        return ComposedTrace(
            "decomposed_rejected",
            flags,
            reason,
            splits,
            inner_dict,
            tuple(candidate.to_dict() for candidate in candidates),
            tuple(report.to_dict() for report in reports),
            None,
            None,
            origin.to_json(),
        )

    applied = apply_candidate(origin, accepted, items, probes, cfg)
    if rollback_after_apply:
        final = rollback_candidate(applied, origin, applied.content_hash())
        status = "decomposed_rolled_back"
    else:
        final = applied
        status = "decomposed_applied"
    return ComposedTrace(
        status,
        flags,
        reason,
        splits,
        inner_dict,
        tuple(candidate.to_dict() for candidate in candidates),
        tuple(report.to_dict() for report in reports),
        accepted.candidate.candidate_id,
        applied.to_json(),
        final.to_json(),
    )


def self_modify_with_decomposition(
    graph: CausalIR,
    evidence: tuple[Evidence, ...],
    probes: Mapping[str, Mapping[str, object]],
    *,
    enabled: bool = False,
    rollback_after_apply: bool = False,
    allow_rule_modification: bool = False,
    validation_config: ValidationConfig | None = None,
    outer_decomposition: bool = False,
) -> ModificationTrace | ComposedTrace:
    """既有闭环 + 可选外层接管；关闭态逐位等于既有闭环。"""
    if type(outer_decomposition) is not bool:
        raise TypeError("outer_decomposition 必须是 bool")
    switch = outer_decomposition
    outer_max_node_ast = _OUTER_MAX_NODE_AST if switch else None
    inner = self_modify_once(
        graph,
        evidence,
        probes,
        enabled=enabled,
        rollback_after_apply=rollback_after_apply,
        allow_rule_modification=allow_rule_modification,
        validation_config=validation_config,
    )
    if not switch:
        return inner
    if inner.status != "no_valid_candidate":
        return inner
    config = ValidationConfig() if validation_config is None else validation_config
    plan: list = []
    with _predict_cache():
        if not _should_take_over(
            inner.original_graph, inner.evidence, _failure_reason(inner), probes, config, plan,
            outer_max_node_ast=outer_max_node_ast,
        ):
            return inner
        return _carry(inner, probes, config, rollback_after_apply, outer_max_node_ast,
                      gate_ok=True, plan=plan[0] if plan else None)


def replay_composed(
    trace: ComposedTrace,
    trusted_graph: CausalIR,
    trusted_evidence: tuple[Evidence, ...],
    trusted_probes: Mapping[str, Mapping[str, object]],
    *,
    enabled: bool = False,
    rollback_after_apply: bool | None = None,
    allow_rule_modification: bool = False,
    validation_config: ValidationConfig | None = None,
) -> ComposedTrace:
    """从受信输入重算组合轨迹；不调用本模块的公开入口。"""
    if type(trace) is not ComposedTrace:
        raise TypeError("replay_composed 仅接受 ComposedTrace")
    flags = trace.flags
    if bool(enabled) is not bool(flags["enabled"]):
        raise ValueError("replay enabled 与轨迹不符")
    if bool(allow_rule_modification) is not bool(flags["allow_rule_modification"]):
        raise ValueError("replay rule flag 与轨迹不符")
    try:
        config_dict = flags["validation_config"]
        outer_max_node_ast = flags["outer_max_node_ast"]
        recorded_rollback = flags["rollback_after_apply"]
    except KeyError as exc:
        raise ValueError(f"轨迹缺少回放配置: {exc.args[0]}") from exc
    config = ValidationConfig.from_dict(config_dict)
    if validation_config is not None and type(validation_config) is not ValidationConfig:
        raise TypeError("replay validation_config 类型错误")
    if validation_config is not None and validation_config.to_dict() != config_dict:
        raise ValueError("replay validation_config 与轨迹不符")
    if outer_max_node_ast is not None and (
        type(outer_max_node_ast) is not int or outer_max_node_ast <= 0
    ):
        raise ValueError("轨迹 outer_max_node_ast 非法")
    if type(recorded_rollback) is not bool:
        raise ValueError("轨迹 rollback_after_apply 非法")
    if rollback_after_apply is not None and rollback_after_apply is not recorded_rollback:
        raise ValueError("replay rollback_after_apply 与轨迹不符")
    inner = self_modify_once(
        trusted_graph,
        trusted_evidence,
        trusted_probes,
        enabled=enabled,
        rollback_after_apply=recorded_rollback,
        allow_rule_modification=allow_rule_modification,
        validation_config=config,
    )
    if inner.status != "no_valid_candidate":
        raise ValueError("replay 未复现 no_valid_candidate")
    return _carry(inner, trusted_probes, config, recorded_rollback, outer_max_node_ast)


__all__ = ["ComposedTrace", "replay_composed", "self_modify_with_decomposition"]
