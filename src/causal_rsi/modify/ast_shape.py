"""0864/0866：AST 形状哈希与白名单形状闭包（纯符号，默认关闭，不改默认路径）。

冻结依据 docs/0866 §2：
- shape_hash：变量名与数值字面量抽象化；比较算子（lt/le/gt/ge/eq/ne）第二参数
  若为 Lit 则保留其值（阈值是结构语义）。仅用于存档记录与结构敏感性测试。
- closure_hash：全部 Lit（含比较阈值）抽象化。新颖性判定与 A1 守卫一律用
  closure_hash(候选) ∈ whitelist_shape_closure()。
- 闭包＝8 类模板形状全集（含默认关闭模板、piecewise、slope-anchored cubic/quartic）。
- 不 import numpy、不调用任何拟合函数；canonical_json 沿 ir/expr.py。
"""
from __future__ import annotations

import hashlib

from ..ir.expr import Expr, If, Lit, Op, Var, _canonical_json

_COMPARISON_OPS = frozenset({"lt", "le", "gt", "ge", "eq", "ne"})


def _normalize(expr: Expr, keep_threshold: bool) -> dict:
    if type(expr) is Lit:
        return {"type": "lit"}
    if type(expr) is Var:
        return {"type": "var"}
    if type(expr) is Op:
        args = []
        for index, arg in enumerate(expr.args):
            if (
                keep_threshold
                and expr.op in _COMPARISON_OPS
                and index == 1
                and type(arg) is Lit
            ):
                args.append({"type": "lit", "value": arg.value})
            else:
                args.append(_normalize(arg, keep_threshold))
        return {"type": "op", "op": expr.op, "args": args}
    if type(expr) is If:
        return {
            "type": "if",
            "cond": _normalize(expr.cond, keep_threshold),
            "then": _normalize(expr.then, keep_threshold),
            "otherwise": _normalize(expr.otherwise, keep_threshold),
        }
    raise TypeError(f"非法 Expr 结构: {type(expr).__name__}")


def _hash(expr: Expr, keep_threshold: bool) -> str:
    return hashlib.sha256(
        _canonical_json(_normalize(expr, keep_threshold)).encode("utf-8")
    ).hexdigest()


def shape_hash(expr: Expr) -> str:
    """结构敏感哈希（比较阈值保留值）；仅记录用，不参与新颖性判定。"""
    return _hash(expr, keep_threshold=True)


def closure_hash(expr: Expr) -> str:
    """全抽象化哈希；新颖性判定与 A1 守卫的唯一口径。"""
    return _hash(expr, keep_threshold=False)


def _v(name="x"):
    return Var(name)


def _l(value=0):
    return Lit(value)


def _pow(var: Var, n: int) -> Expr:
    expr: Expr = var
    for _ in range(n - 1):
        expr = Op("mul", (expr, var))
    return expr


def _closure_members() -> dict[str, Expr]:
    """8 类模板符号构造（全部字面量占位 0；形状与具体参数无关）。"""
    v, l = _v(), _l()
    mul = Op("mul", (v, l))
    affine = Op("add", (mul, l))
    cubic_inner = Op("add", (
        Op("add", (Op("mul", (l, _pow(v, 3))), Op("mul", (l, _pow(v, 2))))),
        Op("mul", (l, v))))
    return {
        "counterexample_offset": Op("add", (v, l)),
        "affine_fit": affine,
        "quadratic_fit": Op("add", (Op("mul", (l, _pow(v, 2))), l)),
        "quintic_fit": Op("add", (Op("mul", (l, _pow(v, 5))), l)),
        "multivariable_affine_fit": Op("add", (mul, Op("mul", (v, l)))),
        "piecewise_fit": If(Op("lt", (v, l)), affine, affine),
        "slope_anchored_cubic_fit": Op("add", (cubic_inner, l)),
        "reduced_quartic_fit": Op("add", (Op("mul", (l, _pow(v, 4))), l)),
    }


def whitelist_shape_closure() -> frozenset[str]:
    """8 成员模板的 closure_hash 集合（新颖性判定口径）。"""
    return frozenset(closure_hash(expr) for expr in _closure_members().values())


def whitelist_closure_seal_hash() -> str:
    """闭包封存哈希：8 成员 closure_hash 按成员名排序后 canonical_json 列表的 sha256。"""
    members = _closure_members()
    ordered = [closure_hash(members[name]) for name in sorted(members)]
    return hashlib.sha256(_canonical_json(ordered).encode("utf-8")).hexdigest()


__all__ = [
    "shape_hash",
    "closure_hash",
    "whitelist_shape_closure",
    "whitelist_closure_seal_hash",
]