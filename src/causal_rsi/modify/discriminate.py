"""主动判别候选源：以受信干预区分四关不可分的候选对手。纲领坐标：Q1/Q3/L2→L3（docs/0404 §3.1）。

设计依据：docs/0401 §3（目标盲排序的结构性两难）与 docs/0402/0403（六族留出对照
ACTIVE_DISCRIMINATION_MODIFIER_PASS_SCOPED）。四关在有限证据拓扑下无法区分真律与
精确插值对手（观测等价类）；本模块在候选层加入主动判别步骤：当候选间在某冻结
判别点预测分歧时，向受信环境请求一次干预，并按与干预结果的一致性稳定重排候选。

信任边界：不读评价器私有答案——干预结果只经调用方注入的受信回调获得（与 G2
主动干预同一信任面）；四关与 loop.py:497-498 first-passed 采用逻辑零改动；本模块
只重排候选，不改候选集合（multiset 保持）。默认关闭：不触碰 loop/replay 绑定，
调用方经 ``loop._propose_fn = discriminating_proposer(...)`` 显式启用并自行恢复。
"""
from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping

from ..ir.graph import CausalIR
from ..reason.predict import predict
from .detect import DetectionGap
from .evidence import Evidence
from .patch import materialize_candidate
from .propose import CandidatePatch, propose
from .projection import variable_projection
from .validate import _evidence_scalar_equal


CandidateSource = Callable[
    [CausalIR, tuple[DetectionGap, ...], tuple[Evidence, ...]],
    tuple[CandidatePatch, ...],
]
InterventionFn = Callable[[Mapping[str, object]], Mapping[str, object]]

DEFAULT_DISCRIMINATION_POINTS = (3, 4)


def _single_prediction(graph: CausalIR, candidate: CandidatePatch,
                       point: dict[str, object], target: str) -> object:
    candidate_graph = materialize_candidate(graph, candidate)
    values = predict(variable_projection(candidate_graph), point).values
    if target not in values:
        raise ValueError(f"候选预测缺少目标节点值: {target!r}")
    return values[target]


def discriminating_proposer(
    intervention_fn: InterventionFn,
    *,
    candidate_source: CandidateSource | None = None,
    points: tuple[int | float, ...] = DEFAULT_DISCRIMINATION_POINTS,
) -> CandidateSource:
    """包装候选来源：按受信干预结果把一致候选稳定排到不一致候选之前。

    - 候选少于 2 或所有候选在某判别点预测全同：不请求干预，原序返回；
    - 判别点取冻结 points 中第一个出现"至少两个候选预测不同"的点，恰一次干预；
    - 干预结果与全部候选一致或与全部候选不一致：不重排（原序返回，诚实回退）；
    - 一致性语义与 validate._evidence_scalar_equal 相同（int/float 数值相等、
      bool 不合并、-0.0 不等）。
    """
    if not callable(intervention_fn):
        raise TypeError("intervention_fn 必须是 callable")
    if candidate_source is not None and not callable(candidate_source):
        raise TypeError("candidate_source 必须是 callable 或 None")
    if type(points) is not tuple or not points \
            or any(type(value) not in (int, float) or isinstance(value, bool) for value in points):
        raise TypeError("points 必须是非空 (int|float, ...) 元组且不含 bool")
    source = propose if candidate_source is None else candidate_source

    def ranked(
        graph: CausalIR,
        gaps: Iterable[DetectionGap],
        evidence: Iterable[Evidence],
    ) -> tuple[CandidatePatch, ...]:
        candidates = source(graph, gaps, evidence)
        if type(candidates) is not tuple:
            raise TypeError("candidate_source 必须返回精确 tuple")
        if any(type(candidate) is not CandidatePatch for candidate in candidates):
            raise TypeError("candidate_source 必须仅返回精确 CandidatePatch")
        candidate_ids = [candidate.candidate_id for candidate in candidates]
        if len(set(candidate_ids)) != len(candidate_ids):
            raise ValueError("candidate_source 返回重复候选 id")
        if len(candidates) < 2:
            return candidates
        gap_items = tuple(gaps)
        if not gap_items:
            return candidates
        target = gap_items[0].target
        try:
            inputs = graph.node(target).inputs
        except KeyError:
            return candidates
        if not inputs:
            return candidates
        input_id = inputs[0]
        chosen_point: dict[str, object] | None = None
        predictions: dict[str, object] = {}
        for value in points:
            point = {input_id: value}
            point_predictions = {
                candidate.candidate_id: _single_prediction(graph, candidate, point, target)
                for candidate in candidates
            }
            values = list(point_predictions.values())
            has_disagreement = any(
                not _evidence_scalar_equal(left, right)
                for index, left in enumerate(values)
                for right in values[index + 1:]
            )
            if has_disagreement:
                chosen_point = point
                predictions = point_predictions
                break
        if chosen_point is None:
            return candidates
        outcome = intervention_fn(chosen_point)
        if not isinstance(outcome, Mapping) or target not in outcome:
            raise ValueError("干预结果必须是含目标节点的 Mapping")
        expected = outcome[target]
        consistent = [candidate for candidate in candidates
                      if _evidence_scalar_equal(predictions[candidate.candidate_id], expected)]
        inconsistent = [candidate for candidate in candidates
                        if not _evidence_scalar_equal(predictions[candidate.candidate_id], expected)]
        if not consistent or not inconsistent:
            return candidates
        return tuple(consistent + inconsistent)

    return ranked


__all__ = ["DEFAULT_DISCRIMINATION_POINTS", "CandidateSource", "InterventionFn",
           "discriminating_proposer"]
