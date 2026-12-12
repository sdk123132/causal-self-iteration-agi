"""M0-3：小型 SCM 的 do 干预、切边与可重放轨迹。纲领坐标：Q1/L0。"""
from __future__ import annotations

from collections.abc import Mapping
import re
from types import MappingProxyType

from ..ir.expr import (
    Lit,
    _canonical_json,
    _loads_json_object,
    _validate_name,
)
from ..ir.graph import CausalIR
from ..ir.node import Node
from .predict import PredictionStep, PredictionTrace, _validated_value, predict


_HASH_PATTERN = re.compile(r"[0-9a-f]{64}")


def _require_graph_hash(value: object) -> str:
    if type(value) is not str or _HASH_PATTERN.fullmatch(value) is None:
        raise ValueError("InterventionTrace.graph_hash 必须是 64 位小写 SHA256")
    return value


def _copy_actions(value: Mapping[str, object]) -> dict[str, object]:
    if not isinstance(value, Mapping):
        raise TypeError("actions 必须是 Mapping[str, JSON 标量]")
    copied: dict[str, object] = {}
    for nid, item in value.items():
        _validate_name(nid, "干预节点 id")
        _validated_value(item, f"干预值 {nid!r}")
        copied[nid] = item
    return {nid: copied[nid] for nid in sorted(copied)}


def _snapshot(graph: CausalIR) -> CausalIR:
    return CausalIR.from_dict(graph.to_dict())


class InterventionTrace:
    """原图、do 值、切边后图和前向预测四者互相绑定的不可变轨迹。"""

    __slots__ = ("_graph_hash", "_actions", "_intervened_graph", "_prediction")

    def __init__(
        self,
        graph_hash: str,
        actions: Mapping[str, object],
        intervened_graph: CausalIR,
        prediction: PredictionTrace,
    ) -> None:
        self._graph_hash = _require_graph_hash(graph_hash)
        copied_actions = _copy_actions(actions)
        if not copied_actions:
            raise ValueError("InterventionTrace 至少需要一个 do 干预")
        if type(intervened_graph) is not CausalIR:
            raise TypeError("InterventionTrace.intervened_graph 必须是 CausalIR")
        if type(prediction) is not PredictionTrace:
            raise TypeError("InterventionTrace.prediction 必须是 PredictionTrace")
        if prediction.graph_hash != intervened_graph.content_hash():
            raise ValueError("预测轨迹与干预图哈希不符")
        self._actions = MappingProxyType(copied_actions)
        self._intervened_graph = _snapshot(intervened_graph)
        self._prediction = prediction

    @property
    def graph_hash(self) -> str:
        return self._graph_hash

    @property
    def actions(self) -> dict[str, object]:
        return dict(self._actions)

    @property
    def intervened_graph(self) -> CausalIR:
        return _snapshot(self._intervened_graph)

    @property
    def prediction(self) -> PredictionTrace:
        return self._prediction

    @property
    def values(self) -> dict[str, object]:
        return self._prediction.values

    @property
    def steps(self) -> tuple[PredictionStep, ...]:
        return self._prediction.steps

    def to_dict(self) -> dict[str, object]:
        return {
            "graph_hash": self._graph_hash,
            "actions": dict(self._actions),
            "intervened_graph": self._intervened_graph.to_dict(),
            "prediction": self._prediction.to_dict(),
        }

    @classmethod
    def from_dict(cls, value: dict[str, object]) -> InterventionTrace:
        if type(value) is not dict:
            raise TypeError("序列化 InterventionTrace 必须是 dict")
        required = {"graph_hash", "actions", "intervened_graph", "prediction"}
        if set(value) != required:
            missing = sorted(required - set(value))
            extra = sorted(set(value) - required)
            raise ValueError(f"InterventionTrace 字段不符；缺少={missing}，额外={extra}")
        _require_graph_hash(value["graph_hash"])
        if type(value["actions"]) is not dict:
            raise TypeError("InterventionTrace.actions 必须是 dict")
        return cls(
            value["graph_hash"],
            value["actions"],
            CausalIR.from_dict(value["intervened_graph"]),
            PredictionTrace.from_dict(value["prediction"]),
        )

    def to_json(self) -> str:
        return _canonical_json(self.to_dict())

    @classmethod
    def from_json(cls, text: str) -> InterventionTrace:
        return cls.from_dict(_loads_json_object(text))

    def __eq__(self, other: object) -> bool:
        if type(other) is not type(self):
            return NotImplemented
        return self.to_json() == other.to_json()


def intervene(graph: CausalIR, actions: Mapping[str, object]) -> InterventionTrace:
    """把每个 do 目标替换为无输入 Lit，切断其全部入边后确定性前向求值。"""
    if type(graph) is not CausalIR:
        raise TypeError("intervene 仅接受 CausalIR")
    copied_actions = _copy_actions(actions)
    if not copied_actions:
        raise ValueError("至少一个 do 干预目标是必需的")
    unknown = sorted(set(copied_actions) - {item.nid for item in graph.nodes})
    if unknown:
        raise KeyError(f"未知干预节点 id: {unknown}")

    nodes: list[Node] = []
    for item in graph.nodes:
        if item.nid in copied_actions:
            nodes.append(Node(
                item.nid,
                item.kind,
                (),
                Lit(copied_actions[item.nid]),
                item.meta,
            ))
        else:
            nodes.append(item)
    intervened_graph = CausalIR(nodes)
    prediction = predict(intervened_graph)
    return InterventionTrace(graph.content_hash(), copied_actions, intervened_graph, prediction)


def replay_intervention(graph: CausalIR, trace: InterventionTrace) -> InterventionTrace:
    """从同一原图与 do 值重建切边图和预测，任何结构或值漂移均拒绝。"""
    if type(trace) is not InterventionTrace:
        raise TypeError("replay_intervention 仅接受 InterventionTrace")
    if type(graph) is not CausalIR:
        raise TypeError("replay_intervention 仅接受 CausalIR")
    if trace.graph_hash != graph.content_hash():
        raise ValueError("intervention 原图内容哈希不符，拒绝跨图重放")
    replayed = intervene(graph, trace.actions)
    if replayed.to_json() != trace.to_json():
        raise ValueError("干预重放漂移：轨迹与确定性重算不一致")
    return replayed


__all__ = ["InterventionTrace", "intervene", "replay_intervention"]
