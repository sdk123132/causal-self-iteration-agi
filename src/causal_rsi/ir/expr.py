"""M0-1：受限、可序列化且不可变的表达式 AST。纲领坐标：Q1/L0。"""
from __future__ import annotations

from dataclasses import dataclass
import json
import math
from types import MappingProxyType
from typing import Union


# M0 固定算子白名单及元数；后续扩展必须显式修改契约，而不是执行任意代码。
OP_ARITY = MappingProxyType({
    "add": 2,
    "sub": 2,
    "mul": 2,
    "div": 2,
    "neg": 1,
    "eq": 2,
    "ne": 2,
    "lt": 2,
    "le": 2,
    "gt": 2,
    "ge": 2,
    "and": 2,
    "or": 2,
    "not": 1,
})


def _int_to_decimal(value: int) -> str:
    """不经过受 Python 位数上限保护的 str(int)，支持任意精度整数。"""
    if value == 0:
        return "0"
    negative = value < 0
    remaining = -value if negative else value
    chunks: list[int] = []
    while remaining:
        remaining, chunk = divmod(remaining, 1_000_000_000)
        chunks.append(chunk)
    text = str(chunks[-1]) + "".join(f"{chunk:09d}" for chunk in reversed(chunks[:-1]))
    return "-" + text if negative else text


def _parse_json_int(text: str) -> int:
    """分块解析 JSON 整数，避免默认 int(text) 的全局位数限制。"""
    negative = text.startswith("-")
    digits = text[1:] if negative else text
    value = 0
    for offset in range(0, len(digits), 9):
        chunk = digits[offset:offset + 9]
        value = value * (10 ** len(chunk)) + int(chunk)
    return -value if negative else value


def _canonical_json(value: object) -> str:
    """规范 JSON：排序、紧凑、ASCII，并支持任意精度整数和孤立代理项。"""
    if value is None:
        return "null"
    if type(value) is bool:
        return "true" if value else "false"
    if type(value) is int:
        return _int_to_decimal(value)
    if type(value) is float:
        return json.dumps(value, allow_nan=False)
    if type(value) is str:
        return json.dumps(value, ensure_ascii=True)
    if type(value) in (list, tuple):
        return "[" + ",".join(_canonical_json(item) for item in value) + "]"
    if type(value) is dict:
        if any(type(key) is not str for key in value):
            raise TypeError("JSON 对象键必须是字符串")
        return "{" + ",".join(
            _canonical_json(key) + ":" + _canonical_json(value[key])
            for key in sorted(value)
        ) + "}"
    raise TypeError(f"含非 JSON 值: {type(value).__name__}")


def _object_from_pairs(pairs: list[tuple[str, object]]) -> dict[str, object]:
    result: dict[str, object] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"JSON 对象含重复键: {key!r}")
        result[key] = value
    return result


def _reject_json_constant(value: str) -> None:
    raise ValueError(f"非法 JSON 数值: {value}")


def _loads_json_object(text: str) -> dict[str, object]:
    if not isinstance(text, str):
        raise TypeError("JSON 输入必须是字符串")
    value = json.loads(
        text,
        object_pairs_hook=_object_from_pairs,
        parse_int=_parse_json_int,
        parse_constant=_reject_json_constant,
    )
    if not isinstance(value, dict):
        raise ValueError("序列化节点顶层必须是 JSON 对象")
    return value


def _validate_name(value: object, field: str) -> None:
    if type(value) is not str:
        raise TypeError(f"{field} 必须是字符串")
    if not value.strip():
        raise ValueError(f"{field} 不得为空或仅含空白")


def _validate_literal(value: object) -> None:
    # 只接受不可变 JSON 标量；容器会使 frozen AST 仅表面不可变。
    if value is None or type(value) in (bool, int, str):
        return
    if type(value) is float:
        if not math.isfinite(value):
            raise ValueError("Lit 不接受 NaN 或无穷大")
        return
    raise TypeError("Lit.value 仅接受 None、bool、int、有限 float 或 str")


def _json_scalar_equal(left: object, right: object) -> bool:
    """JSON 标量按类型比较，并保留浮点零的符号。"""
    if type(left) is not type(right):
        return False
    if type(left) is float and left == 0.0 and right == 0.0:
        return math.copysign(1.0, left) == math.copysign(1.0, right)
    return left == right


def _require_expr(value: object) -> None:
    # 精确类型白名单也拒绝自定义子类，避免借继承混入未审计结构。
    if type(value) not in (Lit, Var, Op, If):
        raise TypeError(f"非法 Expr 结构: {type(value).__name__}")


class _ExprBase:
    """为四种白名单节点提供统一序列化入口。"""

    def to_dict(self) -> dict[str, object]:
        return expr_to_dict(self)

    def to_json(self) -> str:
        return expr_to_json(self)


@dataclass(frozen=True, slots=True, eq=False)
class Lit(_ExprBase):
    value: object

    def __post_init__(self) -> None:
        _validate_literal(self.value)

    def __eq__(self, other: object) -> bool:
        if type(other) is not Lit:
            return NotImplemented
        return _json_scalar_equal(self.value, other.value)

    def __hash__(self) -> int:
        zero_sign = (
            math.copysign(1.0, self.value)
            if type(self.value) is float and self.value == 0.0
            else None
        )
        return hash((Lit, type(self.value), self.value, zero_sign))


@dataclass(frozen=True, slots=True)
class Var(_ExprBase):
    name: str

    def __post_init__(self) -> None:
        _validate_name(self.name, "Var.name")


@dataclass(frozen=True, slots=True)
class Op(_ExprBase):
    op: str
    args: tuple[Expr, ...]

    def __post_init__(self) -> None:
        if type(self.op) is not str:
            raise TypeError("Op.op 必须是字符串")
        if self.op not in OP_ARITY:
            raise ValueError(f"算子不在白名单中: {self.op!r}")
        if type(self.args) is not tuple:
            raise TypeError("Op.args 必须是 tuple，以确保表达式不可变")
        if len(self.args) != OP_ARITY[self.op]:
            raise ValueError(
                f"算子 {self.op!r} 需要 {OP_ARITY[self.op]} 个参数，"
                f"实际为 {len(self.args)}"
            )
        for arg in self.args:
            _require_expr(arg)


@dataclass(frozen=True, slots=True)
class If(_ExprBase):
    cond: Expr
    then: Expr
    otherwise: Expr

    def __post_init__(self) -> None:
        _require_expr(self.cond)
        _require_expr(self.then)
        _require_expr(self.otherwise)


Expr = Union[Lit, Var, Op, If]


def expr_to_dict(expr: Expr) -> dict[str, object]:
    """把白名单 AST 转为仅含 JSON 数据的显式标签结构。"""
    _require_expr(expr)
    if type(expr) is Lit:
        return {"type": "lit", "value": expr.value}
    if type(expr) is Var:
        return {"type": "var", "name": expr.name}
    if type(expr) is Op:
        return {
            "type": "op",
            "op": expr.op,
            "args": [expr_to_dict(arg) for arg in expr.args],
        }
    return {
        "type": "if",
        "cond": expr_to_dict(expr.cond),
        "then": expr_to_dict(expr.then),
        "otherwise": expr_to_dict(expr.otherwise),
    }


def _require_schema(value: dict[str, object], expected: set[str]) -> None:
    actual = set(value)
    if actual != expected:
        missing = sorted(expected - actual)
        extra = sorted(actual - expected)
        raise ValueError(f"AST 字段不符；缺少={missing}，额外={extra}")


def expr_from_dict(value: dict[str, object]) -> Expr:
    """从显式标签结构恢复 AST；未知标签和额外字段一律拒绝。"""
    if not isinstance(value, dict):
        raise TypeError("序列化 Expr 必须是 dict")
    tag = value.get("type")
    if type(tag) is not str:
        raise ValueError("Expr 缺少字符串 type 标签")

    if tag == "lit":
        _require_schema(value, {"type", "value"})
        return Lit(value["value"])
    if tag == "var":
        _require_schema(value, {"type", "name"})
        return Var(value["name"])
    if tag == "op":
        _require_schema(value, {"type", "op", "args"})
        args = value["args"]
        if type(args) is not list:
            raise TypeError("序列化 Op.args 必须是 list")
        return Op(value["op"], tuple(expr_from_dict(arg) for arg in args))
    if tag == "if":
        _require_schema(value, {"type", "cond", "then", "otherwise"})
        return If(
            expr_from_dict(value["cond"]),
            expr_from_dict(value["then"]),
            expr_from_dict(value["otherwise"]),
        )
    raise ValueError(f"未知 Expr 标签: {tag!r}")


def expr_to_json(expr: Expr) -> str:
    return _canonical_json(expr_to_dict(expr))


def expr_from_json(text: str) -> Expr:
    return expr_from_dict(_loads_json_object(text))


__all__ = [
    "Expr",
    "If",
    "Lit",
    "OP_ARITY",
    "Op",
    "Var",
    "expr_from_dict",
    "expr_from_json",
    "expr_to_dict",
    "expr_to_json",
]
