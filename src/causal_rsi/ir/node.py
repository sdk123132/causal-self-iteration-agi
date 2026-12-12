"""M0-1：变量与规则共用的统一节点。纲领坐标：Q1/L0。"""
from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import ClassVar

from .expr import (
    Expr,
    _canonical_json,
    _json_scalar_equal,
    _loads_json_object,
    _require_expr,
    _validate_name,
    expr_from_dict,
    expr_to_dict,
)


def _copy_json(value: object, path: str = "meta") -> object:
    """验证并深拷贝 JSON 数据，拒绝 NaN、非字符串键和自定义对象。"""
    if value is None or type(value) in (bool, int, str):
        return value
    if type(value) is float:
        if not math.isfinite(value):
            raise ValueError(f"{path} 不接受 NaN 或无穷大")
        return value
    if type(value) is list:
        return [_copy_json(item, f"{path}[{index}]") for index, item in enumerate(value)]
    if type(value) is dict:
        result: dict[str, object] = {}
        for key, item in value.items():
            if type(key) is not str:
                raise TypeError(f"{path} 的 JSON 对象键必须是字符串")
            result[key] = _copy_json(item, f"{path}.{key}")
        return result
    raise TypeError(f"{path} 含非 JSON 值: {type(value).__name__}")


def _json_equal(left: object, right: object) -> bool:
    """递归比较合法 JSON，避免 Python 把 true、1、1.0 合并。"""
    if type(left) is not type(right):
        return False
    if type(left) is list:
        return len(left) == len(right) and all(
            _json_equal(a, b) for a, b in zip(left, right)
        )
    if type(left) is dict:
        return left.keys() == right.keys() and all(
            _json_equal(left[key], right[key]) for key in left
        )
    return _json_scalar_equal(left, right)


@dataclass(slots=True, eq=False)
class Node:
    nid: str
    kind: str
    inputs: tuple[str, ...]
    body: Expr
    meta: dict = field(default_factory=dict)

    KINDS: ClassVar[frozenset[str]] = frozenset({"variable", "rule"})

    def __post_init__(self) -> None:
        self._validate_fields()
        self.meta = _copy_json(self.meta)

    def _validate_fields(self) -> None:
        """构造与序列化出口共用校验，防止公开赋值绕过不变量。"""
        _validate_name(self.nid, "Node.nid")
        if type(self.kind) is not str:
            raise TypeError("Node.kind 必须是字符串")
        if self.kind not in Node.KINDS:
            raise ValueError(f"Node.kind 必须是 variable 或 rule，实际为 {self.kind!r}")
        if type(self.inputs) is not tuple:
            raise TypeError("Node.inputs 必须是 tuple[str, ...]")
        for index, input_id in enumerate(self.inputs):
            _validate_name(input_id, f"Node.inputs[{index}]")
        _require_expr(self.body)
        if type(self.meta) is not dict:
            raise TypeError("Node.meta 必须是 dict")

    def __eq__(self, other: object) -> bool:
        if type(other) is not type(self):
            return NotImplemented
        return (
            self.nid == other.nid
            and self.kind == other.kind
            and self.inputs == other.inputs
            and self.body == other.body
            and _json_equal(self.meta, other.meta)
        )

    def to_dict(self) -> dict[str, object]:
        self._validate_fields()
        return {
            "nid": self.nid,
            "kind": self.kind,
            "inputs": list(self.inputs),
            "body": expr_to_dict(self.body),
            "meta": _copy_json(self.meta),
        }

    @classmethod
    def from_dict(cls, value: dict[str, object]) -> Node:
        if not isinstance(value, dict):
            raise TypeError("序列化 Node 必须是 dict")
        required = {"nid", "kind", "inputs", "body"}
        allowed = required | {"meta"}
        actual = set(value)
        if not required.issubset(actual) or not actual.issubset(allowed):
            missing = sorted(required - actual)
            extra = sorted(actual - allowed)
            raise ValueError(f"Node 字段不符；缺少={missing}，额外={extra}")
        inputs = value["inputs"]
        if type(inputs) is not list:
            raise TypeError("序列化 Node.inputs 必须是 list")
        return cls(
            nid=value["nid"],
            kind=value["kind"],
            inputs=tuple(inputs),
            body=expr_from_dict(value["body"]),
            meta=value.get("meta", {}),
        )

    def to_json(self) -> str:
        return _canonical_json(self.to_dict())

    @classmethod
    def from_json(cls, text: str) -> Node:
        return cls.from_dict(_loads_json_object(text))


__all__ = ["Node"]
