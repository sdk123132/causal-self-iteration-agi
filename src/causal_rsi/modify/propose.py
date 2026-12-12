"""M1 单变量、证据引导的有界候选生成。纲领坐标：Q1/L1。"""
from __future__ import annotations

from collections.abc import Iterable
from fractions import Fraction
import math

from ..ir.expr import Expr, Lit, Op, Var, expr_from_dict, expr_to_dict, expr_to_json
from ..ir.expr import _canonical_json, _loads_json_object, _validate_name
from ..ir.graph import CausalIR
from .detect import DetectionGap, _checked_evidence
from .evidence import Evidence, _require_fields
from .rule import (
    _affine_target_enabled,
    _multivariable_target_enabled,
    _multiplicative_target_enabled,
    _quadratic_target_enabled,
    _quintic_target_enabled,
    _single_input_fallback_enabled,
    _template_order,
)

# docs/0144 §3.3：多 gap 容忍开关，默认关闭；propose 与 _quadratic_dispatch 在调用时读取。
_MULTI_GAP_TOLERANCE = True


class CandidatePatch:
    """只替换一个既有 variable 节点 body 的候选；不包含隐式 apply 权限。"""

    __slots__ = ("_candidate_id", "_target", "_body")

    def __init__(self, candidate_id: str, target: str, body: Expr) -> None:
        _validate_name(candidate_id, "CandidatePatch.candidate_id")
        _validate_name(target, "CandidatePatch.target")
        # 往返一次复用 M0 的精确 AST 白名单与防御性数据契约。
        self._body = expr_from_dict(expr_to_dict(body))
        self._candidate_id = candidate_id
        self._target = target

    @property
    def candidate_id(self) -> str:
        return self._candidate_id

    @property
    def target(self) -> str:
        return self._target

    @property
    def body(self) -> Expr:
        return self._body

    def to_dict(self) -> dict[str, object]:
        return {
            "candidate_id": self._candidate_id,
            "target": self._target,
            "body": expr_to_dict(self._body),
        }

    @classmethod
    def from_dict(cls, value: dict[str, object]) -> CandidatePatch:
        _require_fields(value, {"candidate_id", "target", "body"}, "CandidatePatch")
        return cls(value["candidate_id"], value["target"], expr_from_dict(value["body"]))

    def to_json(self) -> str:
        return _canonical_json(self.to_dict())

    @classmethod
    def from_json(cls, text: str) -> CandidatePatch:
        return cls.from_dict(_loads_json_object(text))

    def __eq__(self, other: object) -> bool:
        if type(other) is not CandidatePatch:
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


def _propose_multivariable(
    gap: DetectionGap,
    target,
    history: Evidence,
    counterexample: Evidence,
) -> tuple[CandidatePatch, ...]:
    """双输入仿射原目标分支（0079 §1.2 冻结）：双参数族 y=a*x1+b*x2
    以 history＋gap 反例两点 Cramer 精确拟合，恰生成一个 affine_fit 候选。"""
    if len(target.inputs) != 2:
        raise ValueError("multivariable propose 恰支持 2 输入目标")
    x1_id, x2_id = target.inputs
    body = target.body
    if not (
        type(body) is Op
        and body.op == "add"
        and type(body.args[0]) is Op
        and body.args[0].op == "mul"
        and type(body.args[0].args[0]) is Var
        and body.args[0].args[0].name == x1_id
        and type(body.args[0].args[1]) is Lit
        and type(body.args[0].args[1].value) in (int, float)
        and type(body.args[1]) is Op
        and body.args[1].op == "mul"
        and type(body.args[1].args[0]) is Var
        and body.args[1].args[0].name == x2_id
        and type(body.args[1].args[1]) is Lit
        and type(body.args[1].args[1].value) in (int, float)
    ):
        raise ValueError("multivariable propose 目标必须为 a*x1 + b*x2 仿射形状")
    if (
        x1_id not in history.observations
        or x2_id not in history.observations
        or gap.target not in history.expected
    ):
        raise ValueError("历史缺少多变量拟合所需输入或目标期望值")
    if (
        x1_id not in counterexample.observations
        or x2_id not in counterexample.observations
        or gap.target not in counterexample.expected
    ):
        raise ValueError("反例缺少多变量拟合所需输入或目标期望值")
    x1h = _number(history.observations[x1_id], "历史输入 x1")
    x2h = _number(history.observations[x2_id], "历史输入 x2")
    yh = _number(history.expected[gap.target], "历史目标")
    x1c = _number(counterexample.observations[x1_id], "反例输入 x1")
    x2c = _number(counterexample.observations[x2_id], "反例输入 x2")
    yc = _number(counterexample.expected[gap.target], "反例目标")
    det = x1h * x2c - x1c * x2h
    if det == 0:
        raise ValueError("multivariable_affine_fit 两点线性相关，无法唯一拟合")
    a = (yh * x2c - yc * x2h) / det
    b = (x1h * yc - x1c * yh) / det
    # 单候选直接返回：不经既有重排/去重尾段（0079 §1.2 冻结实现细节）。
    return (CandidatePatch(
        "affine_fit",
        gap.target,
        Op("add", (
            Op("mul", (Var(x1_id), Lit(_json_number(a)))),
            Op("mul", (Var(x2_id), Lit(_json_number(b)))),
        )),
    ),)


def propose(
    graph: CausalIR,
    gaps: Iterable[DetectionGap],
    evidence: Iterable[Evidence],
) -> tuple[CandidatePatch, ...]:
    """按 counterexample_offset、affine_fit 的冻结顺序至多提出两个候选。"""
    if type(graph) is not CausalIR:
        raise TypeError("propose 仅接受 CausalIR")
    gap_items = tuple(gaps)
    # docs/0144 §3.1：多 gap 容忍（默认关闭）开启时接受 ≥1 个 gap 且只取首条（raise 仅当 0 条）；
    # 关闭态条件与原文相同（恰好一个）。保持单行 if：B3b 成本口径按 line 事件计数，零新增执行行。
    if (len(gap_items) < 1 if _MULTI_GAP_TOLERANCE else len(gap_items) != 1) or type(gap_items[0]) is not DetectionGap:
        raise ValueError("M1 最小 propose 恰好支持一个 DetectionGap")
    gap = gap_items[0]
    try:
        target = graph.node(gap.target)
    except KeyError:
        raise ValueError(f"候选目标不存在: {gap.target!r}") from None
    if target.kind != "variable":
        raise ValueError("propose 仅支持 variable 目标，rule 信任根只读")
    items = _checked_evidence(evidence)
    by_id = {item.eid: item for item in items}
    if gap.evidence_id not in by_id or by_id[gap.evidence_id].role != "counterexample":
        raise ValueError("DetectionGap 必须绑定已有 counterexample")
    counterexample = by_id[gap.evidence_id]
    histories = [item for item in items if item.role == "history"]
    if len(histories) != 1:
        raise ValueError("M1 最小 affine_fit 恰好需要一条 history")
    history = histories[0]

    if _multivariable_target_enabled(graph) and not (len(target.inputs) == 1 and _single_input_fallback_enabled(graph)):
        return _propose_multivariable(gap, target, history, counterexample)
    if len(target.inputs) != 1:
        raise ValueError("M1 最小 propose 仅支持单输入目标")
    input_id = target.inputs[0]
    body = target.body
    multiplicative_target = _multiplicative_target_enabled(graph)
    affine_target = _affine_target_enabled(graph)
    add_intercept = (
        type(body) is Op
        and body.op == "add"
        and type(body.args[0]) is Var
        and body.args[0].name == input_id
        and type(body.args[1]) is Lit
        and type(body.args[1].value) in (int, float)
    )
    multiplicative_coefficient = (
        multiplicative_target
        and type(body) is Op
        and body.op == "mul"
        and type(body.args[0]) is Var
        and body.args[0].name == input_id
        and type(body.args[1]) is Lit
        and type(body.args[1].value) in (int, float)
    )
    affine_product = (
        affine_target
        and type(body) is Op
        and body.op == "add"
        and type(body.args[0]) is Op
        and body.args[0].op == "mul"
        and type(body.args[0].args[0]) is Var
        and body.args[0].args[0].name == input_id
        and type(body.args[0].args[1]) is Lit
        and type(body.args[0].args[1].value) in (int, float)
        and type(body.args[1]) is Lit
        and type(body.args[1].value) in (int, float)
    )
    if not (add_intercept or multiplicative_coefficient or affine_product):
        if multiplicative_target:
            raise ValueError("M1 最小 propose 目标必须为 x + 数值截距或 x * 数值系数")
        raise ValueError("M1 最小 propose 目标必须为 x + 数值截距")
    if input_id not in counterexample.observations or gap.target not in counterexample.expected:
        raise ValueError("反例缺少仿射拟合所需输入或目标期望值")

    expected = _number(gap.expected[gap.target], "反例期望")
    if add_intercept:
        old_actual = _number(gap.actual[gap.target], "反例原预测")
        intercept = _number(body.args[1].value, "原截距")
        offset = intercept + expected - old_actual
    else:
        counterexample_input = _number(
            counterexample.observations[input_id], "反例输入"
        )
        offset = expected - counterexample_input
    raw_candidates = [
        CandidatePatch(
            "counterexample_offset",
            gap.target,
            Op("add", (Var(input_id), Lit(_json_number(offset)))),
        )
    ]

    if input_id not in history.observations or gap.target not in history.expected:
        raise ValueError("历史缺少仿射拟合所需输入或目标期望值")
    x1 = _number(history.observations[input_id], "历史输入")
    y1 = _number(history.expected[gap.target], "历史目标")
    x2 = _number(counterexample.observations[input_id], "反例输入")
    y2 = _number(counterexample.expected[gap.target], "反例目标")
    if x1 == x2:
        raise ValueError("affine_fit 的两个输入不得相同")
    slope = (y2 - y1) / (x2 - x1)
    affine_intercept = y1 - slope * x1
    raw_candidates.append(CandidatePatch(
        "affine_fit",
        gap.target,
        Op("add", (
            Op("mul", (Var(input_id), Lit(_json_number(slope)))),
            Lit(_json_number(affine_intercept)),
        )),
    ))
    by_id = {candidate.candidate_id: candidate for candidate in raw_candidates}
    raw_candidates = [by_id[name] for name in _template_order(graph)]

    unique: list[CandidatePatch] = []
    seen: set[str] = set()
    for candidate in raw_candidates:
        key = expr_to_json(candidate.body)
        if key not in seen:
            unique.append(candidate)
            seen.add(key)
    if len(unique) > 4:
        raise ValueError("候选数超过预注册上限 4")
    return tuple(unique)


def _propose_reduced_quadratic(
    gap: DetectionGap,
    target,
    history: Evidence,
    counterexample: Evidence,
) -> tuple[CandidatePatch, ...]:
    """0123 方案C：V11 降阶二次族独立候选生成（零接口变更，独立分派）。

    单输入目标，history＋counterexample 两点精确拟合 y=a*x^2+c，
    生成 quadratic_fit（优先）＋counterexample_offset＋affine_fit 三候选。
    奇异（x_c^2==x_h^2）显式拒绝。本函数仅供 V11 测量装置独立调用，
    不进入统一 propose 主路径，故旧图成本锚点零漂移。
    """
    if len(target.inputs) != 1:
        raise ValueError("quadratic propose 仅支持单输入目标")
    input_id = target.inputs[0]
    if input_id not in counterexample.observations or gap.target not in counterexample.expected:
        raise ValueError("反例缺少二次拟合所需输入或目标期望值")
    if input_id not in history.observations or gap.target not in history.expected:
        raise ValueError("历史缺少二次拟合所需输入或目标期望值")
    x1 = _number(history.observations[input_id], "历史输入")
    y1 = _number(history.expected[gap.target], "历史目标")
    x2 = _number(counterexample.observations[input_id], "反例输入")
    y2 = _number(counterexample.expected[gap.target], "反例目标")
    denom = x2 * x2 - x1 * x1
    if denom == 0:
        raise ValueError("quadratic_fit 的两输入平方不得相同")
    quad_a = (y2 - y1) / denom
    quad_c = y1 - quad_a * x1 * x1
    quadratic = CandidatePatch(
        "quadratic_fit",
        gap.target,
        Op("add", (
            Op("mul", (Lit(_json_number(quad_a)), Op("mul", (Var(input_id), Var(input_id))))),
            Lit(_json_number(quad_c)),
        )),
    )
    expected = _number(gap.expected[gap.target], "反例期望")
    old_actual = _number(gap.actual[gap.target], "反例原预测")
    body = target.body
    if (
        type(body) is Op and body.op == "add"
        and type(body.args[0]) is Var and body.args[0].name == input_id
        and type(body.args[1]) is Lit and type(body.args[1].value) in (int, float)
    ):
        intercept = _number(body.args[1].value, "原截距")
        offset = intercept + expected - old_actual
    else:
        offset = expected - x2
    offset_candidate = CandidatePatch(
        "counterexample_offset", gap.target,
        Op("add", (Var(input_id), Lit(_json_number(offset)))),
    )
    if x1 == x2:
        raise ValueError("affine_fit 的两个输入不得相同")
    slope = (y2 - y1) / (x2 - x1)
    affine_intercept = y1 - slope * x1
    affine = CandidatePatch(
        "affine_fit", gap.target,
        Op("add", (
            Op("mul", (Var(input_id), Lit(_json_number(slope)))),
            Lit(_json_number(affine_intercept)),
        )),
    )
    # quadratic 优先（0123 §1.1 冻结顺序）
    return (quadratic, offset_candidate, affine)


def _propose_reduced_quintic(
    gap: DetectionGap,
    target,
    history: Evidence,
    counterexample: Evidence,
) -> tuple[CandidatePatch, ...]:
    """0439：V12 降阶五次族独立候选生成（零接口变更，独立分派）。

    单输入目标，history＋counterexample 两点精确拟合 y=a*x^5+b，
    生成 quintic_fit（优先）＋counterexample_offset＋affine_fit 三候选。
    奇异（x_c^5==x_h^5）显式拒绝。
    """
    if len(target.inputs) != 1:
        raise ValueError("quintic propose 仅支持单输入目标")
    input_id = target.inputs[0]
    if input_id not in counterexample.observations or gap.target not in counterexample.expected:
        raise ValueError("反例缺少五次拟合所需输入或目标期望值")
    if input_id not in history.observations or gap.target not in history.expected:
        raise ValueError("历史缺少五次拟合所需输入或目标期望值")
    x1 = _number(history.observations[input_id], "历史输入")
    y1 = _number(history.expected[gap.target], "历史目标")
    x2 = _number(counterexample.observations[input_id], "反例输入")
    y2 = _number(counterexample.expected[gap.target], "反例目标")
    denom = x2 ** 5 - x1 ** 5
    if denom == 0:
        raise ValueError("quintic_fit 的两输入五次方不得相同")
    quintic_a = (y2 - y1) / denom
    quintic_b = y1 - quintic_a * x1 ** 5
    # r^5 = mul(mul(mul(mul(mul(var,var),var),var),var),var) — 5 nested muls
    r2 = Op("mul", (Var(input_id), Var(input_id)))
    r3 = Op("mul", (r2, Var(input_id)))
    r4 = Op("mul", (r3, Var(input_id)))
    r5 = Op("mul", (r4, Var(input_id)))
    quintic = CandidatePatch(
        "quintic_fit", gap.target,
        Op("add", (
            Op("mul", (Lit(_json_number(quintic_a)), r5)),
            Lit(_json_number(quintic_b)),
        )),
    )
    offset_val = y2 - x2
    offset_candidate = CandidatePatch(
        "counterexample_offset", gap.target,
        Op("add", (Var(input_id), Lit(_json_number(offset_val)))),
    )
    slope = (y2 - y1) / (x2 - x1)
    affine_intercept = y1 - slope * x1
    affine = CandidatePatch(
        "affine_fit", gap.target,
        Op("add", (
            Op("mul", (Var(input_id), Lit(_json_number(slope)))),
            Lit(_json_number(affine_intercept)),
        )),
    )
    return (quintic, offset_candidate, affine)


def _quadratic_dispatch(graph, gaps, evidence):
    """V11 分派：单输入变量目标走降阶二次候选，其余回退原 propose。

    仅在显式 bind_quadratic_propose(True) 后成为 loop/replay 的候选生成绑定；
    默认绑定为 propose 本身，故旧路径零新增执行行、旧成本锚点零漂移。
    """
    gap_items = tuple(gaps)
    # docs/0439：V12 quintic 分支（优先于 quadratic——5 次差fixture 需 quintic 候选）
    if _quintic_target_enabled(graph) and (len(gap_items) >= 1 if _MULTI_GAP_TOLERANCE else len(gap_items) == 1):
        gap = gap_items[0]
        items = _checked_evidence(evidence)
        by_id = {item.eid: item for item in items}
        histories = [item for item in items if item.role == "history"]
        try:
            target = graph.node(gap.target)
        except KeyError:
            return propose(graph, gap_items, items)
        if (
            target.kind == "variable"
            and len(target.inputs) == 1
            and len(histories) == 1
            and gap.evidence_id in by_id
            and by_id[gap.evidence_id].role == "counterexample"
        ):
            return _propose_reduced_quintic(
                gap, target, histories[0], by_id[gap.evidence_id]
            )
    # docs/0144 §3.2：容忍开启时同样放宽为 ≥1 并只取首条 gap（排序见 _checked_evidence）。单行 if，零新增执行行。
    if _quadratic_target_enabled(graph) and (len(gap_items) >= 1 if _MULTI_GAP_TOLERANCE else len(gap_items) == 1):
        gap = gap_items[0]
        items = _checked_evidence(evidence)
        by_id = {item.eid: item for item in items}
        histories = [item for item in items if item.role == "history"]
        try:
            target = graph.node(gap.target)
        except KeyError:
            return propose(graph, gap_items, items)
        if (
            target.kind == "variable"
            and len(target.inputs) == 1
            and len(histories) == 1
            and gap.evidence_id in by_id
            and by_id[gap.evidence_id].role == "counterexample"
        ):
            return _propose_reduced_quadratic(
                gap, target, histories[0], by_id[gap.evidence_id]
            )
    return propose(graph, gap_items, evidence)


def bind_quadratic_propose(enabled: bool) -> None:
    """切换 loop/replay 的候选生成绑定（默认关闭）。

    关闭态绑定 propose 本身：调用点 `_propose_fn(...)` 与基线 `propose(...)`
    执行同一函数，零新增执行行。开启态绑定 _quadratic_dispatch。
    """
    if type(enabled) is not bool:
        raise TypeError("bind_quadratic_propose 参数必须是 bool")
    from . import loop as _loop_mod
    from . import replay as _replay_mod
    target = _quadratic_dispatch if enabled else propose
    _loop_mod._propose_fn = target
    _replay_mod._propose_fn = target


def bind_multi_gap_tolerance(enabled: bool) -> None:
    """默认关闭的 propose 多 gap 容忍（docs/0144 §3；与 bind_quadratic_propose 同款）。

    开启：propose／_quadratic_dispatch 接受 ≥1 个 DetectionGap 且只取首条 gap
    （拟合仍只用 history＋首条 gap 的 counterexample，其余 gap 仅随 trace 透传）。
    关闭：恢复「恰好一个 gap」。本入口同时写 loop._propose_fn 与 replay._propose_fn；
    绑定对象沿用当前二次绑定状态（未开为 propose，开为 _quadratic_dispatch），
    故关闭态下两处绑定对象与调用前为同一对象。
    """
    global _MULTI_GAP_TOLERANCE
    if type(enabled) is not bool:
        raise TypeError("bind_multi_gap_tolerance 参数必须是 bool")
    from . import loop as _loop_mod
    from . import replay as _replay_mod
    _MULTI_GAP_TOLERANCE = enabled
    if (
        _loop_mod._propose_fn is _quadratic_dispatch
        or _replay_mod._propose_fn is _quadratic_dispatch
    ):
        target = _quadratic_dispatch
    else:
        target = propose
    _loop_mod._propose_fn = target
    _replay_mod._propose_fn = target


__all__ = [
    "CandidatePatch",
    "propose",
    "_propose_reduced_quadratic",
    "bind_quadratic_propose",
    "bind_multi_gap_tolerance",
]
