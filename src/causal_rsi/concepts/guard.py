"""M3-2/M3-3：概念发明判别装置（按 docs/0047 冻结实现）。

纲领坐标：Q3+Q7/L3。纯分类器：输入（原图、概念候选、物化图、提议侧证据、
留出侧证据），输出四值判词。不生成候选——候选生成机制属外部受信信任根
（同 M2"外部硬编码生成器驱动"纪律）。零修改既有 ir/reason/modify 包。
"""
from __future__ import annotations

from collections.abc import Iterable
from fractions import Fraction
import math

from ..ir.expr import (
    Expr,
    Lit,
    Op,
    Var,
    _canonical_json,
    _loads_json_object,
    _validate_name,
    expr_from_dict,
    expr_to_dict,
)
from ..ir.graph import CausalIR
from ..modify.evidence import Evidence, _require_fields
from ..reason.predict import predict

_VERDICTS = frozenset({
    "not_invention_affine_body",
    "not_invention_affine_explanation",
    "not_invention_polynomial_explanation",
    "rejected_no_support",
    "concept_candidate_restricted",
})


class ConceptCandidate:
    """词汇表外新变量 + 单目标改写的候选；不包含隐式安装权限。"""

    __slots__ = (
        "_candidate_id",
        "_new_variable",
        "_definition",
        "_rewire_target",
        "_rewire_body",
    )

    def __init__(
        self,
        candidate_id: str,
        new_variable: str,
        definition: Expr,
        rewire_target: str,
        rewire_body: Expr,
    ) -> None:
        _validate_name(candidate_id, "ConceptCandidate.candidate_id")
        _validate_name(new_variable, "ConceptCandidate.new_variable")
        _validate_name(rewire_target, "ConceptCandidate.rewire_target")
        # 往返一次复用 M0 的精确 AST 白名单与防御性数据契约。
        self._definition = expr_from_dict(expr_to_dict(definition))
        self._rewire_body = expr_from_dict(expr_to_dict(rewire_body))
        self._candidate_id = candidate_id
        self._new_variable = new_variable
        self._rewire_target = rewire_target

    @property
    def candidate_id(self) -> str:
        return self._candidate_id

    @property
    def new_variable(self) -> str:
        return self._new_variable

    @property
    def definition(self) -> Expr:
        return self._definition

    @property
    def rewire_target(self) -> str:
        return self._rewire_target

    @property
    def rewire_body(self) -> Expr:
        return self._rewire_body

    def to_dict(self) -> dict[str, object]:
        return {
            "candidate_id": self._candidate_id,
            "new_variable": self._new_variable,
            "definition": expr_to_dict(self._definition),
            "rewire_target": self._rewire_target,
            "rewire_body": expr_to_dict(self._rewire_body),
        }

    @classmethod
    def from_dict(cls, value: dict[str, object]) -> ConceptCandidate:
        _require_fields(
            value,
            {"candidate_id", "new_variable", "definition", "rewire_target", "rewire_body"},
            "ConceptCandidate",
        )
        return cls(
            value["candidate_id"],
            value["new_variable"],
            expr_from_dict(value["definition"]),
            value["rewire_target"],
            expr_from_dict(value["rewire_body"]),
        )

    def to_json(self) -> str:
        return _canonical_json(self.to_dict())

    @classmethod
    def from_json(cls, text: str) -> ConceptCandidate:
        return cls.from_dict(_loads_json_object(text))

    def __eq__(self, other: object) -> bool:
        if type(other) is not ConceptCandidate:
            return NotImplemented
        return self.to_json() == other.to_json()


class ConceptVerdict:
    """装置判词；checks 中未执行步骤记 None。"""

    __slots__ = ("_verdict", "_checks", "_details")

    def __init__(
        self,
        verdict: str,
        checks: dict[str, bool | None],
        details: dict[str, object],
    ) -> None:
        if type(verdict) is not str or verdict not in _VERDICTS:
            raise ValueError(f"未知判词: {verdict!r}")
        if type(checks) is not dict or set(checks) != {
            "s2_affine_body",
            "s3_heldout_supported",
            "s4_affine_reachable",
        }:
            raise ValueError("checks 必须恰含三个冻结键")
        for key, item in checks.items():
            if item is not None and type(item) is not bool:
                raise ValueError(f"checks[{key!r}] 必须是 bool 或 None")
        if type(details) is not dict:
            raise TypeError("details 必须是 dict")
        self._verdict = verdict
        self._checks = dict(checks)
        self._details = details

    @property
    def verdict(self) -> str:
        return self._verdict

    @property
    def checks(self) -> dict[str, bool | None]:
        return dict(self._checks)

    @property
    def details(self) -> dict[str, object]:
        return dict(self._details)

    def to_dict(self) -> dict[str, object]:
        return {
            "verdict": self._verdict,
            "checks": dict(self._checks),
            "details": dict(self._details),
        }

    @classmethod
    def from_dict(cls, value: dict[str, object]) -> ConceptVerdict:
        _require_fields(value, {"verdict", "checks", "details"}, "ConceptVerdict")
        return cls(value["verdict"], value["checks"], value["details"])

    def to_json(self) -> str:
        return _canonical_json(self.to_dict())

    @classmethod
    def from_json(cls, text: str) -> ConceptVerdict:
        return cls.from_dict(_loads_json_object(text))

    def __eq__(self, other: object) -> bool:
        if type(other) is not ConceptVerdict:
            return NotImplemented
        return self.to_json() == other.to_json()


def _number(value: object, field: str) -> Fraction:
    if type(value) not in (int, float):
        raise ValueError(f"{field} 必须是 int/float 且不接受 bool")
    result = Fraction(value)
    if not math.isfinite(float(result)):
        raise ValueError(f"{field} 必须有限")
    return result


def _json_number(value: Fraction) -> int | float:
    if value.denominator == 1:
        return value.numerator
    result = float(value)
    if not math.isfinite(result):
        raise ValueError("仿射参数必须有限")
    return result


def _is_affine(expr: Expr) -> bool:
    """S2 递归判定：定义体是否为既有变量的仿射表达式（docs/0047 §1.2）。"""
    if type(expr) is Lit or type(expr) is Var:
        return True
    if type(expr) is Op:
        if expr.op in ("add", "sub"):
            return _is_affine(expr.args[0]) and _is_affine(expr.args[1])
        if expr.op == "mul":
            left, right = expr.args
            if type(right) is Lit:
                return _is_affine(left)
            if type(left) is Lit:
                return _is_affine(right)
            return False
        if expr.op == "div":
            left, right = expr.args
            if (
                type(right) is Lit
                and type(right.value) in (int, float)
                and right.value != 0
            ):
                return _is_affine(left)
            return False
    return False


def _expr_variables(expr: Expr) -> set[str]:
    if type(expr) is Var:
        return {expr.name}
    if type(expr) is Op:
        result: set[str] = set()
        for arg in expr.args:
            result |= _expr_variables(arg)
        return result
    return set()


def _heldout_supported(
    materialized: CausalIR,
    target: str,
    evidences: tuple[Evidence, ...],
) -> tuple[bool, dict[str, object]]:
    """S3：物化图上逐条 predict，目标预测与留出期望精确比对。"""
    for item in evidences:
        if target not in item.expected:
            raise ValueError(f"留出证据 {item.eid!r} 缺少目标期望值")
        trace = predict(materialized, item.observations)
        values = {step.nid: step.value for step in trace.steps}
        if target not in values:
            raise ValueError(f"预测轨迹缺少目标 {target!r}")
        actual = _number(values[target], f"留出预测[{item.eid}]")
        expected = _number(item.expected[target], f"留出期望[{item.eid}]")
        if actual != expected:
            return False, {
                "unsupported_eid": item.eid,
                "actual": _json_number(actual),
                "expected": _json_number(expected),
            }
    return True, {}


def _affine_reachable(
    original: CausalIR,
    target: str,
    heldout: tuple[Evidence, ...],
) -> tuple[bool, dict[str, object]]:
    """S4：枚举被观测、非目标的既有变量，两点精确拟合 a*v+b 全解释则可达。"""
    observed: set[str] | None = None
    for item in heldout:
        keys = set(item.observations)
        observed = keys if observed is None else (observed & keys)
    if not observed:
        return False, {}
    existing = {node.nid for node in original.nodes}
    variables = sorted(name for name in observed if name != target and name in existing)
    ordered = tuple(sorted(heldout, key=lambda item: item.eid))
    for variable in variables:
        points: list[tuple[str, Fraction, Fraction]] = []
        for item in ordered:
            if variable not in item.observations or target not in item.expected:
                raise ValueError(
                    f"留出证据 {item.eid!r} 缺少 {variable!r} 观测或目标期望值"
                )
            points.append(
                (
                    item.eid,
                    _number(item.observations[variable], f"留出观测[{item.eid}]"),
                    _number(item.expected[target], f"留出期望[{item.eid}]"),
                )
            )
        count = len(points)
        for i in range(count):
            for j in range(i + 1, count):
                x_i, y_i = points[i][1], points[i][2]
                x_j, y_j = points[j][1], points[j][2]
                if x_i == x_j:
                    continue
                a = (y_j - y_i) / (x_j - x_i)
                b = y_i - a * x_i
                if all(a * x + b == y for _, x, y in points):
                    return True, {
                        "affine_witness": {
                            "variable": variable,
                            "a": _json_number(a),
                            "b": _json_number(b),
                        }
                    }
    return False, {}


def classify_concept_candidate(
    original: CausalIR,
    candidate: ConceptCandidate,
    materialized: CausalIR,
    proposal_evidence: Iterable[Evidence],
    heldout: Iterable[Evidence],
) -> ConceptVerdict:
    """按 docs/0047 §1.2 五步流水线输出判词。"""
    if type(original) is not CausalIR:
        raise TypeError("classify 仅接受 CausalIR 原图")
    if type(candidate) is not ConceptCandidate:
        raise TypeError("classify 仅接受 ConceptCandidate")
    if type(materialized) is not CausalIR:
        raise TypeError("classify 仅接受 CausalIR 物化图")
    proposal = tuple(proposal_evidence)
    holds = tuple(heldout)
    for item in proposal + holds:
        if type(item) is not Evidence:
            raise TypeError("证据必须是 Evidence")
    if not proposal:
        raise ValueError("提议侧证据不得为空")
    if len(holds) < 3:
        raise ValueError("留出侧证据至少 3 条")
    overlap = {item.eid for item in proposal} & {item.eid for item in holds}
    if overlap:
        raise ValueError(f"提议侧与留出侧 eid 相交: {sorted(overlap)}")
    for item in holds:
        if item.role != "counterexample":
            raise ValueError("留出侧证据必须为 counterexample 角色")

    target = candidate.rewire_target
    if target not in original:
        raise ValueError(f"invalid_candidate: rewire 目标不存在: {target!r}")
    if original.node(target).kind != "variable":
        raise ValueError("invalid_candidate: rewire 目标必须是 variable 节点")
    if candidate.new_variable in original:
        raise ValueError("invalid_candidate: new_variable 必须在当前词汇表外")

    declared = {node.nid for node in original.nodes}
    dangling = _expr_variables(candidate.definition) - declared
    if dangling:
        raise ValueError(f"invalid_candidate: definition 悬空引用 {sorted(dangling)}")
    rewire_refs = _expr_variables(candidate.rewire_body)
    if not rewire_refs <= (declared | {candidate.new_variable}):
        raise ValueError(
            f"invalid_candidate: rewire_body 悬空引用 "
            f"{sorted(rewire_refs - (declared | {candidate.new_variable}))}"
        )

    diff = original.diff(materialized)
    if diff["removed"]:
        raise ValueError("invalid_candidate: 物化图不得删除节点")
    added = [item["nid"] for item in diff["added"]]
    if added != [candidate.new_variable]:
        raise ValueError(
            "invalid_candidate: 物化差异必须恰为单点新增与单目标改写"
        )
    changed = [item["nid"] for item in diff["changed"]]
    if changed != [target]:
        raise ValueError(
            "invalid_candidate: 物化差异必须恰为单点新增与单目标改写"
        )
    if diff["added"][0]["body"] != expr_to_dict(candidate.definition):
        raise ValueError("invalid_candidate: 新增节点 body 与 definition 不符")
    if diff["changed"][0]["after"]["body"] != expr_to_dict(candidate.rewire_body):
        raise ValueError("invalid_candidate: 改写节点 body 与 rewire_body 不符")

    s2 = _is_affine(candidate.definition)
    if s2:
        return ConceptVerdict(
            "not_invention_affine_body",
            {"s2_affine_body": True, "s3_heldout_supported": None, "s4_affine_reachable": None},
            {},
        )

    supported, s3_details = _heldout_supported(materialized, target, holds)
    if not supported:
        return ConceptVerdict(
            "rejected_no_support",
            {"s2_affine_body": False, "s3_heldout_supported": False, "s4_affine_reachable": None},
            s3_details,
        )

    reachable, s4_details = _affine_reachable(original, target, holds)
    if reachable:
        return ConceptVerdict(
            "not_invention_affine_explanation",
            {"s2_affine_body": False, "s3_heldout_supported": True, "s4_affine_reachable": True},
            s4_details,
        )
    return ConceptVerdict(
        "concept_candidate_restricted",
        {"s2_affine_body": False, "s3_heldout_supported": True, "s4_affine_reachable": False},
        {},
    )


__all__ = ["ConceptCandidate", "ConceptVerdict", "classify_concept_candidate"]
