"""M1 反例检测：历史覆盖校验与最早直接失配定位。纲领坐标：Q1/L1。"""
from __future__ import annotations

from collections.abc import Iterable

from ..ir.expr import _canonical_json, _json_scalar_equal, _loads_json_object, _validate_name
from ..ir.graph import CausalIR
from ..reason.predict import predict
from .evidence import Evidence, _copy_scalar_mapping, _require_fields
from .projection import variable_projection


class DetectionGap:
    """一个反例中全部失配及按拓扑序定位的最早直接失配节点。"""

    __slots__ = ("_evidence_id", "_target", "_actual", "_expected")

    def __init__(
        self,
        evidence_id: str,
        target: str,
        actual: dict[str, object],
        expected: dict[str, object],
    ) -> None:
        _validate_name(evidence_id, "DetectionGap.evidence_id")
        _validate_name(target, "DetectionGap.target")
        self._evidence_id = evidence_id
        self._target = target
        self._actual = _copy_scalar_mapping(actual, "DetectionGap.actual")
        self._expected = _copy_scalar_mapping(expected, "DetectionGap.expected")
        if set(self._actual) != set(self._expected):
            raise ValueError("DetectionGap actual/expected 键必须一致")
        if target not in self._expected:
            raise ValueError("DetectionGap.target 必须位于失配集合中")

    @property
    def evidence_id(self) -> str:
        return self._evidence_id

    @property
    def target(self) -> str:
        return self._target

    @property
    def actual(self) -> dict[str, object]:
        return dict(self._actual)

    @property
    def expected(self) -> dict[str, object]:
        return dict(self._expected)

    def to_dict(self) -> dict[str, object]:
        return {
            "evidence_id": self._evidence_id,
            "target": self._target,
            "actual": self.actual,
            "expected": self.expected,
        }

    @classmethod
    def from_dict(cls, value: dict[str, object]) -> DetectionGap:
        _require_fields(value, {"evidence_id", "target", "actual", "expected"}, "DetectionGap")
        return cls(value["evidence_id"], value["target"], value["actual"], value["expected"])

    def to_json(self) -> str:
        return _canonical_json(self.to_dict())

    @classmethod
    def from_json(cls, text: str) -> DetectionGap:
        return cls.from_dict(_loads_json_object(text))

    def __eq__(self, other: object) -> bool:
        if type(other) is not DetectionGap:
            return NotImplemented
        return self.to_json() == other.to_json()


def _checked_evidence(evidence: Iterable[Evidence]) -> tuple[Evidence, ...]:
    try:
        items = tuple(evidence)
    except TypeError as exc:
        raise TypeError("evidence 必须是 Evidence 可迭代对象") from exc
    if not items or any(type(item) is not Evidence for item in items):
        raise TypeError("evidence 必须是非空 Evidence 可迭代对象")
    ids = [item.eid for item in items]
    if len(set(ids)) != len(ids):
        raise ValueError("evidence 含重复 eid")
    return tuple(sorted(items, key=lambda item: item.eid))


def detect(graph: CausalIR, evidence: Iterable[Evidence]) -> tuple[DetectionGap, ...]:
    """历史失配视为装置错误；反例只把最早失配变量作为修改根因。"""
    if type(graph) is not CausalIR:
        raise TypeError("detect 仅接受 CausalIR")
    items = _checked_evidence(evidence)
    projected = variable_projection(graph)
    known = {node.nid for node in projected.nodes}
    gaps: list[DetectionGap] = []
    for item in items:
        unknown = sorted((set(item.observations) | set(item.expected)) - known)
        if unknown:
            raise KeyError(f"证据 {item.eid!r} 含未知节点: {unknown}")
        values = predict(projected, item.observations).values
        actual = {
            nid: values[nid]
            for nid in sorted(item.expected)
            if not _json_scalar_equal(values[nid], item.expected[nid])
        }
        if not actual:
            continue
        if item.role == "history":
            raise ValueError(f"历史证据 {item.eid!r} 在原图未覆盖: {sorted(actual)}")
        expected = {nid: item.expected[nid] for nid in actual}
        target = next(nid for nid in projected.topological_order if nid in actual)
        gaps.append(DetectionGap(item.eid, target, actual, expected))
    return tuple(gaps)


__all__ = ["DetectionGap", "detect"]
