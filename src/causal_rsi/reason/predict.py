"""M0-3：小型 SCM 的确定性前向预测。纲领坐标：Q1/L0。"""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
import re
from types import MappingProxyType

from ..ir.expr import (
    Expr,
    If,
    Lit,
    Op,
    Var,
    _canonical_json,
    _json_scalar_equal,
    _loads_json_object,
    _validate_name,
)
from ..ir.graph import CausalIR


_HASH_PATTERN = re.compile(r"[0-9a-f]{64}")


def _require_numeric(values: tuple[object, ...], op: str) -> None:
    if any(type(value) not in (int, float) for value in values):
        raise ValueError(f"算子 {op!r} 仅接受 int/float，且不接受 bool")


def _require_bool(value: object, context: str) -> None:
    if type(value) is not bool:
        raise ValueError(f"{context} 必须产生 bool")


def _evaluate(expr: Expr, values: Mapping[str, object]) -> object:
    if type(expr) is Lit:
        return expr.value
    if type(expr) is Var:
        return values[expr.name]
    if type(expr) is If:
        condition = _evaluate(expr.cond, values)
        _require_bool(condition, "If 条件")
        return _evaluate(expr.then if condition else expr.otherwise, values)
    if type(expr) is not Op:
        raise ValueError(f"未知 AST 节点: {type(expr).__name__}")

    args = tuple(_evaluate(arg, values) for arg in expr.args)
    op = expr.op
    if op in {"add", "sub", "mul", "div", "neg", "lt", "le", "gt", "ge"}:
        _require_numeric(args, op)
    if op == "add":
        return args[0] + args[1]
    if op == "sub":
        return args[0] - args[1]
    if op == "mul":
        return args[0] * args[1]
    if op == "div":
        return args[0] / args[1]
    if op == "neg":
        return -args[0]
    if op == "eq":
        return _json_scalar_equal(args[0], args[1])
    if op == "ne":
        return not _json_scalar_equal(args[0], args[1])
    if op == "lt":
        return args[0] < args[1]
    if op == "le":
        return args[0] <= args[1]
    if op == "gt":
        return args[0] > args[1]
    if op == "ge":
        return args[0] >= args[1]
    if op in {"and", "or"}:
        _require_bool(args[0], f"算子 {op!r} 左参数")
        _require_bool(args[1], f"算子 {op!r} 右参数")
        return args[0] and args[1] if op == "and" else args[0] or args[1]
    if op == "not":
        _require_bool(args[0], "算子 'not' 参数")
        return not args[0]
    raise ValueError(f"未实现的白名单算子: {op!r}")


def _validated_value(value: object, context: str) -> object:
    try:
        Lit(value)
    except (TypeError, ValueError) as exc:
        raise type(exc)(f"{context} 非法: {exc}") from exc
    return value


def _copy_observations(value: Mapping[str, object]) -> dict[str, object]:
    if not isinstance(value, Mapping):
        raise TypeError("observations 必须是 Mapping[str, JSON 标量]")
    copied: dict[str, object] = {}
    for nid, item in value.items():
        _validate_name(nid, "观测节点 id")
        _validated_value(item, f"观测值 {nid!r}")
        copied[nid] = item
    return {nid: copied[nid] for nid in sorted(copied)}


@dataclass(frozen=True, slots=True)
class PredictionStep:
    """一个按拓扑序产生的观测或求值步骤；value 仅为不可变 JSON 标量。"""

    nid: str
    source: str
    value: object

    def __post_init__(self) -> None:
        _validate_name(self.nid, "PredictionStep.nid")
        if type(self.source) is not str:
            raise TypeError("PredictionStep.source 必须是字符串")
        if self.source not in {"observed", "computed"}:
            raise ValueError("PredictionStep.source 必须是 observed 或 computed")
        _validated_value(self.value, "轨迹步骤值")

    def to_dict(self) -> dict[str, object]:
        return {"nid": self.nid, "source": self.source, "value": self.value}

    @classmethod
    def from_dict(cls, value: dict[str, object]) -> PredictionStep:
        if type(value) is not dict:
            raise TypeError("序列化轨迹步骤必须是 dict")
        required = {"nid", "source", "value"}
        if set(value) != required:
            raise ValueError(f"轨迹步骤字段不符: {sorted(value)!r}")
        return cls(value["nid"], value["source"], value["value"])


class PredictionTrace:
    """绑定图内容哈希和观测的完整预测轨迹，可严格序列化并重放。"""

    __slots__ = ("_graph_hash", "_observations", "_steps")

    def __init__(
        self,
        graph_hash: str,
        observations: Mapping[str, object],
        steps: tuple[PredictionStep, ...],
    ) -> None:
        if type(graph_hash) is not str or _HASH_PATTERN.fullmatch(graph_hash) is None:
            raise ValueError("PredictionTrace.graph_hash 必须是 64 位小写 SHA256")
        if type(steps) is not tuple or any(type(step) is not PredictionStep for step in steps):
            raise TypeError("PredictionTrace.steps 必须是 tuple[PredictionStep, ...]")
        nids = [step.nid for step in steps]
        if len(set(nids)) != len(nids):
            raise ValueError("PredictionTrace.steps 含重复节点 id")
        self._graph_hash = graph_hash
        self._observations = MappingProxyType(_copy_observations(observations))
        self._steps = steps

    @property
    def graph_hash(self) -> str:
        return self._graph_hash

    @property
    def observations(self) -> dict[str, object]:
        return dict(self._observations)

    @property
    def steps(self) -> tuple[PredictionStep, ...]:
        return self._steps

    @property
    def values(self) -> dict[str, object]:
        return {step.nid: step.value for step in self._steps}

    def to_dict(self) -> dict[str, object]:
        return {
            "graph_hash": self._graph_hash,
            "observations": dict(self._observations),
            "steps": [step.to_dict() for step in self._steps],
        }

    @classmethod
    def from_dict(cls, value: dict[str, object]) -> PredictionTrace:
        if type(value) is not dict:
            raise TypeError("序列化 PredictionTrace 必须是 dict")
        required = {"graph_hash", "observations", "steps"}
        if set(value) != required:
            missing = sorted(required - set(value))
            extra = sorted(set(value) - required)
            raise ValueError(f"PredictionTrace 字段不符；缺少={missing}，额外={extra}")
        if type(value["observations"]) is not dict:
            raise TypeError("PredictionTrace.observations 必须是 dict")
        if type(value["steps"]) is not list:
            raise TypeError("PredictionTrace.steps 必须是 list")
        return cls(
            value["graph_hash"],
            value["observations"],
            tuple(PredictionStep.from_dict(step) for step in value["steps"]),
        )

    def to_json(self) -> str:
        return _canonical_json(self.to_dict())

    @classmethod
    def from_json(cls, text: str) -> PredictionTrace:
        return cls.from_dict(_loads_json_object(text))

    def __eq__(self, other: object) -> bool:
        if type(other) is not type(self):
            return NotImplemented
        return self.to_json() == other.to_json()


def predict(
    graph: CausalIR,
    observations: Mapping[str, object] | None = None,
) -> PredictionTrace:
    """按拓扑序前向求值；观测覆盖对应值，不执行概率逆推或 do 干预。"""
    if type(graph) is not CausalIR:
        raise TypeError("predict 仅接受 CausalIR")
    rule_nodes = sorted(item.nid for item in graph.nodes if item.kind != "variable")
    if rule_nodes:
        raise ValueError(f"predict 仅支持 variable 节点，实际规则节点: {rule_nodes}")
    observed = _copy_observations({} if observations is None else observations)
    unknown = sorted(set(observed) - {item.nid for item in graph.nodes})
    if unknown:
        raise KeyError(f"未知观测节点 id: {unknown}")

    values: dict[str, object] = {}
    steps: list[PredictionStep] = []
    for nid in graph.topological_order:
        if nid in observed:
            value = observed[nid]
            source = "observed"
        else:
            item = graph.node(nid)
            try:
                value = _evaluate(item.body, values)
                _validated_value(value, "求值结果")
            except (TypeError, ValueError, ZeroDivisionError, OverflowError) as exc:
                raise ValueError(f"节点 {nid!r} 求值失败: {exc}") from exc
            source = "computed"
        values[nid] = value
        steps.append(PredictionStep(nid, source, value))
    return PredictionTrace(graph.content_hash(), observed, tuple(steps))


def replay_prediction(graph: CausalIR, trace: PredictionTrace) -> PredictionTrace:
    """绑定同一图哈希重算预测；任何观测、步骤、值或类型漂移均拒绝。"""
    if type(trace) is not PredictionTrace:
        raise TypeError("replay_prediction 仅接受 PredictionTrace")
    if type(graph) is not CausalIR:
        raise TypeError("replay_prediction 仅接受 CausalIR")
    if trace.graph_hash != graph.content_hash():
        raise ValueError("prediction 图内容哈希不符，拒绝跨图重放")
    replayed = predict(graph, trace.observations)
    if replayed.to_json() != trace.to_json():
        raise ValueError("prediction 重放漂移：轨迹与确定性重算不一致")
    return replayed


__all__ = ["PredictionStep", "PredictionTrace", "predict", "replay_prediction"]
