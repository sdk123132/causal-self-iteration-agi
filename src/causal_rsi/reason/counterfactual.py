"""M0-3：外生根完全给定时的确定性反事实。纲领坐标：Q1/L0。"""
from __future__ import annotations

from collections.abc import Mapping
import re
from types import MappingProxyType

from ..ir.expr import (
    Lit,
    _canonical_json,
    _json_scalar_equal,
    _loads_json_object,
    _validate_name,
)
from ..ir.graph import CausalIR
from ..ir.node import Node
from .intervene import InterventionTrace, intervene
from .predict import PredictionStep, PredictionTrace, _validated_value, predict


_HASH_PATTERN = re.compile(r"[0-9a-f]{64}")


def _require_graph_hash(value: object) -> str:
    if type(value) is not str or _HASH_PATTERN.fullmatch(value) is None:
        raise ValueError("CounterfactualTrace.graph_hash 必须是 64 位小写 SHA256")
    return value


def _copy_factual(value: Mapping[str, object]) -> dict[str, object]:
    if not isinstance(value, Mapping):
        raise TypeError("factual 必须是 Mapping[str, JSON 标量]")
    copied: dict[str, object] = {}
    for nid, item in value.items():
        _validate_name(nid, "事实观测节点 id")
        _validated_value(item, f"事实值 {nid!r}")
        copied[nid] = item
    return {nid: copied[nid] for nid in sorted(copied)}


def _abducted_graph(graph: CausalIR, abduction: Mapping[str, object]) -> CausalIR:
    nodes: list[Node] = []
    for item in graph.nodes:
        if not item.inputs:
            nodes.append(Node(
                item.nid,
                item.kind,
                (),
                Lit(abduction[item.nid]),
                item.meta,
            ))
        else:
            nodes.append(item)
    return CausalIR(nodes)


class CounterfactualTrace:
    """事实、根 abduction、事实预测与 do 干预组成的不可变反事实轨迹。"""

    __slots__ = ("_graph_hash", "_factual", "_abduction", "_factual_prediction", "_intervention")

    def __init__(
        self,
        graph_hash: str,
        factual: Mapping[str, object],
        abduction: Mapping[str, object],
        factual_prediction: PredictionTrace,
        intervention: InterventionTrace,
    ) -> None:
        self._graph_hash = _require_graph_hash(graph_hash)
        copied_factual = _copy_factual(factual)
        copied_abduction = _copy_factual(abduction)
        if not copied_abduction:
            raise ValueError("CounterfactualTrace 至少需要一个外生根 abduction")
        for nid, value in copied_abduction.items():
            if nid not in copied_factual or not _json_scalar_equal(value, copied_factual[nid]):
                raise ValueError("abduction 必须来自 factual 且具有相同 JSON 标量值")
        if type(factual_prediction) is not PredictionTrace:
            raise TypeError("CounterfactualTrace.factual_prediction 必须是 PredictionTrace")
        if factual_prediction.graph_hash != self._graph_hash:
            raise ValueError("事实预测与原图哈希不符")
        if type(intervention) is not InterventionTrace:
            raise TypeError("CounterfactualTrace.intervention 必须是 InterventionTrace")
        self._factual = MappingProxyType(copied_factual)
        self._abduction = MappingProxyType(copied_abduction)
        self._factual_prediction = factual_prediction
        self._intervention = intervention

    @property
    def graph_hash(self) -> str:
        return self._graph_hash

    @property
    def factual(self) -> dict[str, object]:
        return dict(self._factual)

    @property
    def abduction(self) -> dict[str, object]:
        return dict(self._abduction)

    @property
    def factual_prediction(self) -> PredictionTrace:
        return self._factual_prediction

    @property
    def intervention(self) -> InterventionTrace:
        return self._intervention

    @property
    def actions(self) -> dict[str, object]:
        return self._intervention.actions

    @property
    def values(self) -> dict[str, object]:
        return self._intervention.values

    @property
    def steps(self) -> tuple[PredictionStep, ...]:
        return self._intervention.steps

    def to_dict(self) -> dict[str, object]:
        return {
            "graph_hash": self._graph_hash,
            "factual": dict(self._factual),
            "abduction": dict(self._abduction),
            "factual_prediction": self._factual_prediction.to_dict(),
            "intervention": self._intervention.to_dict(),
        }

    @classmethod
    def from_dict(cls, value: dict[str, object]) -> CounterfactualTrace:
        if type(value) is not dict:
            raise TypeError("序列化 CounterfactualTrace 必须是 dict")
        required = {"graph_hash", "factual", "abduction", "factual_prediction", "intervention"}
        if set(value) != required:
            missing = sorted(required - set(value))
            extra = sorted(set(value) - required)
            raise ValueError(f"CounterfactualTrace 字段不符；缺少={missing}，额外={extra}")
        _require_graph_hash(value["graph_hash"])
        if type(value["factual"]) is not dict or type(value["abduction"]) is not dict:
            raise TypeError("CounterfactualTrace.factual/abduction 必须是 dict")
        return cls(
            value["graph_hash"],
            value["factual"],
            value["abduction"],
            PredictionTrace.from_dict(value["factual_prediction"]),
            InterventionTrace.from_dict(value["intervention"]),
        )

    def to_json(self) -> str:
        return _canonical_json(self.to_dict())

    @classmethod
    def from_json(cls, text: str) -> CounterfactualTrace:
        return cls.from_dict(_loads_json_object(text))

    def __eq__(self, other: object) -> bool:
        if type(other) is not type(self):
            return NotImplemented
        return self.to_json() == other.to_json()


def counterfactual(
    graph: CausalIR,
    factual: Mapping[str, object],
    actions: Mapping[str, object],
) -> CounterfactualTrace:
    """执行 abduction→action→prediction；不支持缺失外生根的一般逆推。"""
    if type(graph) is not CausalIR:
        raise TypeError("counterfactual 仅接受 CausalIR")
    copied_factual = _copy_factual(factual)
    known = {item.nid for item in graph.nodes}
    unknown = sorted(set(copied_factual) - known)
    if unknown:
        raise KeyError(f"未知事实观测节点 id: {unknown}")
    roots = sorted(item.nid for item in graph.nodes if not item.inputs)
    missing = sorted(set(roots) - set(copied_factual))
    if missing:
        raise ValueError(f"缺少外生根观测，拒绝非唯一逆推: {missing}")
    abduction = {nid: copied_factual[nid] for nid in roots}
    factual_prediction = predict(graph, abduction)
    factual_values = factual_prediction.values
    for nid, observed in copied_factual.items():
        if not _json_scalar_equal(observed, factual_values[nid]):
            raise ValueError(
                f"事实观测与结构方程不一致: 节点 {nid!r}，"
                f"观测={observed!r}，计算={factual_values[nid]!r}"
            )
    abducted_graph = _abducted_graph(graph, abduction)
    intervention = intervene(abducted_graph, actions)
    return CounterfactualTrace(
        graph.content_hash(),
        copied_factual,
        abduction,
        factual_prediction,
        intervention,
    )


def replay_counterfactual(graph: CausalIR, trace: CounterfactualTrace) -> CounterfactualTrace:
    """从原图、事实和动作重跑三步，拒绝任何 abduction 或预测漂移。"""
    if type(trace) is not CounterfactualTrace:
        raise TypeError("replay_counterfactual 仅接受 CounterfactualTrace")
    if type(graph) is not CausalIR:
        raise TypeError("replay_counterfactual 仅接受 CausalIR")
    if trace.graph_hash != graph.content_hash():
        raise ValueError("counterfactual 原图内容哈希不符，拒绝跨图重放")
    replayed = counterfactual(graph, trace.factual, trace.actions)
    if replayed.to_json() != trace.to_json():
        raise ValueError("反事实重放漂移：轨迹与确定性重算不一致")
    return replayed


__all__ = ["CounterfactualTrace", "counterfactual", "replay_counterfactual"]
