"""M1 修改闭环的严格 JSON 数据对象。纲领坐标：Q1/L1。"""
from __future__ import annotations

from collections.abc import Mapping
import math

from ..ir.expr import _canonical_json, _loads_json_object, _validate_name
from ..ir.expr import Lit


def _copy_scalar_mapping(value: Mapping[str, object], field: str) -> dict[str, object]:
    if not isinstance(value, Mapping):
        raise TypeError(f"{field} 必须是 Mapping[str, JSON 标量]")
    copied: dict[str, object] = {}
    for key, item in value.items():
        _validate_name(key, f"{field} 键")
        Lit(item)
        copied[key] = item
    if not copied:
        raise ValueError(f"{field} 不得为空")
    return {key: copied[key] for key in sorted(copied)}


def _require_fields(value: dict[str, object], expected: set[str], kind: str) -> None:
    if type(value) is not dict:
        raise TypeError(f"序列化 {kind} 必须是 dict")
    if set(value) != expected:
        missing = sorted(expected - set(value))
        extra = sorted(set(value) - expected)
        raise ValueError(f"{kind} 字段不符；缺少={missing}，额外={extra}")


class Evidence:
    """一条不可变历史或反例证据；映射只含 JSON 标量。"""

    __slots__ = ("_eid", "_role", "_observations", "_expected")

    def __init__(
        self,
        eid: str,
        role: str,
        observations: Mapping[str, object],
        expected: Mapping[str, object],
    ) -> None:
        _validate_name(eid, "Evidence.eid")
        if type(role) is not str or role not in {"history", "counterexample"}:
            raise ValueError("Evidence.role 必须是 history 或 counterexample")
        self._eid = eid
        self._role = role
        self._observations = _copy_scalar_mapping(observations, "Evidence.observations")
        self._expected = _copy_scalar_mapping(expected, "Evidence.expected")

    @property
    def eid(self) -> str:
        return self._eid

    @property
    def role(self) -> str:
        return self._role

    @property
    def observations(self) -> dict[str, object]:
        return dict(self._observations)

    @property
    def expected(self) -> dict[str, object]:
        return dict(self._expected)

    def to_dict(self) -> dict[str, object]:
        return {
            "eid": self._eid,
            "role": self._role,
            "observations": self.observations,
            "expected": self.expected,
        }

    @classmethod
    def from_dict(cls, value: dict[str, object]) -> Evidence:
        _require_fields(value, {"eid", "role", "observations", "expected"}, "Evidence")
        return cls(value["eid"], value["role"], value["observations"], value["expected"])

    def to_json(self) -> str:
        return _canonical_json(self.to_dict())

    @classmethod
    def from_json(cls, text: str) -> Evidence:
        return cls.from_dict(_loads_json_object(text))

    def __eq__(self, other: object) -> bool:
        if type(other) is not Evidence:
            return NotImplemented
        return self.to_json() == other.to_json()


__all__ = ["Evidence"]
