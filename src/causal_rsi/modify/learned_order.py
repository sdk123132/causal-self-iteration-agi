"""0814：不可变 PURE q 规则与默认关闭的 proposer 绑定。

只重排同一候选池，不生成/修改 AST，不读取真律、留出成绩或评价器私有状态。
"""
from __future__ import annotations

from collections.abc import Callable, Iterable
from contextlib import contextmanager
from fractions import Fraction
import hashlib
import json
from pathlib import Path
import re

from ..ir.expr import _canonical_json
from ..ir.graph import CausalIR
from .detect import DetectionGap
from .evidence import Evidence
from .propose import CandidatePatch, _propose_reduced_quadratic


_SHA256 = re.compile(r"[0-9a-f]{64}")
_DEFAULT_RULE = Path(__file__).with_name("learned_order_pure_q2.json")
_FIELDS = {
    "schema", "rule_id", "q_a_exact", "source_result_sha256",
    "history_result_sha256", "scope",
}
_EXPECTED_SOURCE_SHA = "24cfc3f4d71c1337780425337b3977358a8d726cb55b6808fc540e97bec76ccc"
_EXPECTED_HISTORY_SHA = "9e565f94cad035a64eb7cf283384d0f7f65bcb0c34ed8fc643d197359f831a94"


class LearnedOrderError(ValueError):
    """规则、证据或候选池不满足冻结边界；禁止静默回退。"""


class LearnedOrderRule:
    __slots__ = ("_data", "_q_threshold", "_digest")

    def __init__(self, data: dict[str, object]) -> None:
        if type(data) is not dict or set(data) != _FIELDS:
            raise LearnedOrderError("learned-order artifact 字段不符")
        if data["schema"] != "causal-rsi-learned-order-v1":
            raise LearnedOrderError("unknown learned-order schema")
        if data["rule_id"] != "pure_q2_quadratic_first":
            raise LearnedOrderError("unknown rule_id")
        if not isinstance(data["scope"], str) or not data["scope"]:
            raise LearnedOrderError("scope 必须是非空字符串")
        for key, expected in (("source_result_sha256", _EXPECTED_SOURCE_SHA),
                              ("history_result_sha256", _EXPECTED_HISTORY_SHA)):
            value = data[key]
            if type(value) is not str or not _SHA256.fullmatch(value):
                raise LearnedOrderError(f"{key} 必须是小写 SHA256")
            if value != expected:
                raise LearnedOrderError(f"{key} 与冻结的 0810/0768 来源不符")
        q_text = data["q_a_exact"]
        if type(q_text) is not str:
            raise LearnedOrderError("q_a_exact 必须是字符串")
        try:
            threshold = Fraction(q_text)
        except (ValueError, ZeroDivisionError) as exc:
            raise LearnedOrderError("q_a_exact 不是有理数") from exc
        if threshold != 2:
            raise LearnedOrderError("本实现只允许冻结阈值 q_a_exact=2")
        self._data = dict(data)
        self._q_threshold = threshold
        self._digest = hashlib.sha256(
            _canonical_json(self._data).encode("utf-8")
        ).hexdigest()

    @classmethod
    def from_dict(cls, data: dict[str, object]) -> "LearnedOrderRule":
        return cls(data)

    @classmethod
    def load(cls, path: str | Path | None = None) -> "LearnedOrderRule":
        rule_path = _DEFAULT_RULE if path is None else Path(path)
        try:
            data = json.loads(rule_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise LearnedOrderError("无法读取 learned-order artifact") from exc
        return cls.from_dict(data)

    @property
    def q_threshold(self) -> Fraction:
        return self._q_threshold

    @property
    def digest(self) -> str:
        return self._digest

    def to_dict(self) -> dict[str, object]:
        return dict(self._data)


def _number(value: object, label: str) -> Fraction:
    if type(value) is int:
        return Fraction(value)
    if type(value) is float:
        return Fraction(str(value))
    raise LearnedOrderError(f"{label} 必须是 int/float")


def evidence_q_a(
    gaps: tuple[DetectionGap, ...],
    evidence: tuple[Evidence, ...],
) -> Fraction:
    if len(gaps) != 1:
        raise LearnedOrderError("PURE 排序要求恰好一个 gap")
    gap = gaps[0]
    by_id = {item.eid: item for item in evidence}
    if len(by_id) != len(evidence):
        raise LearnedOrderError("evidence eid 重复")
    histories = [item for item in evidence if item.role == "history"]
    if len(histories) != 1:
        raise LearnedOrderError("PURE 排序要求恰好一条 history")
    history = histories[0]
    if gap.evidence_id not in by_id:
        raise LearnedOrderError("gap 绑定的 counterexample 不存在")
    counter = by_id[gap.evidence_id]
    if counter.role != "counterexample":
        raise LearnedOrderError("gap 绑定证据不是 counterexample")
    target = gap.target
    try:
        hx = _number(history.observations["x"], "history.x")
        cx = _number(counter.observations["x"], "counterexample.x")
        hy = _number(history.expected[target], "history.target")
        cy = _number(counter.expected[target], "counterexample.target")
    except KeyError as exc:
        raise LearnedOrderError(f"缺少 q 证据字段: {exc.args[0]}") from None
    denominator = cx*cx-hx*hx
    if denominator == 0:
        raise LearnedOrderError("q_a 分母为零")
    return (cy-hy)/denominator


def reduced_quadratic_source(graph, gaps, evidence):
    """0810 的三候选生成语义；从受信 graph/gap/evidence 确定性重建。"""
    if len(gaps) != 1:
        raise LearnedOrderError("reduced_quadratic_source 要求恰好一个 gap")
    gap = gaps[0]
    by_id = {item.eid: item for item in evidence}
    histories = [item for item in evidence if item.role == "history"]
    if len(histories) != 1 or gap.evidence_id not in by_id:
        raise LearnedOrderError("reduced_quadratic_source 证据不唯一")
    return _propose_reduced_quadratic(
        gap, graph.node(gap.target), histories[0], by_id[gap.evidence_id]
    )


def _checked_pool(candidates: tuple[CandidatePatch, ...]) -> None:
    if type(candidates) is not tuple or not 1 <= len(candidates) <= 3:
        raise LearnedOrderError("候选池必须是 1..3 的 tuple")
    if any(type(item) is not CandidatePatch for item in candidates):
        raise LearnedOrderError("候选池仅允许精确 CandidatePatch")
    ids = [item.candidate_id for item in candidates]
    if len(set(ids)) != len(ids):
        raise LearnedOrderError("候选 ID 重复")


def _affine_first(candidates: tuple[CandidatePatch, ...]) -> tuple[CandidatePatch, ...]:
    by_id = {item.candidate_id: item for item in candidates}
    if "affine_fit" not in by_id:
        return candidates
    ordered = []
    if "counterexample_offset" in by_id:
        ordered.append(by_id["counterexample_offset"])
    ordered.append(by_id["affine_fit"])
    ordered.extend(item for item in candidates
                   if item.candidate_id not in {"counterexample_offset", "affine_fit"})
    return tuple(ordered)


def learned_order_proposer(
    rule: LearnedOrderRule,
    candidate_source: Callable[..., tuple[CandidatePatch, ...]] | None = None,
) -> Callable[[CausalIR, tuple[DetectionGap, ...], tuple[Evidence, ...]],
              tuple[CandidatePatch, ...]]:
    if type(rule) is not LearnedOrderRule:
        raise LearnedOrderError("rule 必须是 LearnedOrderRule")
    source = reduced_quadratic_source if candidate_source is None else candidate_source
    if not callable(source):
        raise LearnedOrderError("candidate_source 必须可调用")

    def propose_ordered(graph, gaps, evidence):
        candidates = source(graph, gaps, evidence)
        _checked_pool(candidates)
        q = evidence_q_a(gaps, evidence)
        by_id = {item.candidate_id: item for item in candidates}
        if q >= rule.q_threshold and "quadratic_fit" in by_id and "affine_fit" in by_id:
            ordered = [by_id["quadratic_fit"]]
            ordered.extend(item for item in candidates if item.candidate_id != "quadratic_fit")
            return tuple(ordered)
        return _affine_first(candidates)

    return propose_ordered


def affine_first_proposer(
    candidate_source: Callable[..., tuple[CandidatePatch, ...]] | None = None,
) -> Callable[[CausalIR, tuple[DetectionGap, ...], tuple[Evidence, ...]],
              tuple[CandidatePatch, ...]]:
    """0811 OLD_ORDER 参照：offset, affine, quadratic（其余相对顺序不变）。"""
    source = reduced_quadratic_source if candidate_source is None else candidate_source

    def propose_affine_first(graph, gaps, evidence):
        candidates = source(graph, gaps, evidence)
        _checked_pool(candidates)
        return _affine_first(candidates)

    return propose_affine_first


@contextmanager
def bound_learned_order(rule: LearnedOrderRule):
    """仅在上下文内同时绑定 loop/replay，退出恢复原函数。"""
    from . import loop as loop_module
    from . import replay as replay_module

    previous_loop = loop_module._propose_fn
    previous_replay = replay_module._propose_fn
    proposer = learned_order_proposer(rule)
    loop_module._propose_fn = proposer
    replay_module._propose_fn = proposer
    try:
        yield proposer
    finally:
        loop_module._propose_fn = previous_loop
        replay_module._propose_fn = previous_replay


def quadratic_first_proposer():
    """V11 原顺序；每轮从受信输入重建三候选。"""
    def propose_old(graph, gaps, evidence):
        candidates = reduced_quadratic_source(graph, gaps, evidence)
        _checked_pool(candidates)
        return candidates
    return propose_old


@contextmanager
def bound_proposer(proposer):
    """OLD/AFFINE_FIRST 的显式绑定；同样恢复 loop/replay。"""
    from . import loop as loop_module
    from . import replay as replay_module

    previous_loop = loop_module._propose_fn
    previous_replay = replay_module._propose_fn
    loop_module._propose_fn = proposer
    replay_module._propose_fn = proposer
    try:
        yield
    finally:
        loop_module._propose_fn = previous_loop
        replay_module._propose_fn = previous_replay


__all__ = [
    "LearnedOrderError", "LearnedOrderRule", "affine_first_proposer",
    "bound_learned_order", "bound_proposer", "evidence_q_a",
    "learned_order_proposer", "quadratic_first_proposer", "reduced_quadratic_source",
]
