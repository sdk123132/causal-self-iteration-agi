"""M2 迭代加深策略：在一级判别源的 consistent 集上逐扫描点分离。纲领坐标：Q1/Q2/L4 前置（docs/0416 §3.1）。

设计依据：docs/0408 §4（4 次差对手的回退面）、docs/0410（设计证明：D5 族 M1 提交
错误 S、M2 在点 5 分离选真律）、docs/0412（跨代正式落判 M2>M1）。

信任边界：与 discriminating_proposer 同一信任面（受信回调注入，不读评价器私有
答案）；本模块只重排候选（multiset 保持），四关与 first-passed 采用零改动；默认
关闭（不触碰 loop/replay 绑定），组合方式＝
``deepening_proposer(discriminating_proposer(...), fn)``。
"""
from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping

from ..ir.graph import CausalIR
from ..reason.predict import predict
from .detect import DetectionGap
from .evidence import Evidence
from .patch import materialize_candidate
from .projection import variable_projection
from .validate import _evidence_scalar_equal


BaseSource = Callable[
    [CausalIR, tuple[DetectionGap, ...], tuple[Evidence, ...]],
    tuple,
]
InterventionFn = Callable[[Mapping[str, object]], Mapping[str, object]]

DEFAULT_SCAN_POINTS = (5, 4)


def _single_prediction(graph: CausalIR, candidate, point: dict[str, object], target: str) -> object:
    candidate_graph = materialize_candidate(graph, candidate)
    values = predict(variable_projection(candidate_graph), point).values
    if target not in values:
        raise ValueError(f"候选预测缺少目标节点值: {target!r}")
    return values[target]


def deepening_proposer(
    base_source: BaseSource,
    intervention_fn: InterventionFn,
    *,
    scan_points: tuple[int | float, ...] = DEFAULT_SCAN_POINTS,
) -> BaseSource:
    """包装一级候选源：在扫描点上分离 consistent 集，恰一候选一致时稳定提前。

    - 某扫描点恰一候选与干预结果一致：该候选稳定提前（其余保持原相对序）；
    - 全部一致或全不一致：该点无信息，继续下一扫描点；
    - 扫描耗尽仍无分离：原序返回（诚实回退）。
    """
    if not callable(base_source):
        raise TypeError("base_source 必须是 callable")
    if not callable(intervention_fn):
        raise TypeError("intervention_fn 必须是 callable")
    if type(scan_points) is not tuple or not scan_points \
            or any(type(value) not in (int, float) or isinstance(value, bool) for value in scan_points):
        raise TypeError("scan_points 必须是非空 (int|float, ...) 元组且不含 bool")

    def ranked(
        graph: CausalIR,
        gaps: Iterable[DetectionGap],
        evidence: Iterable[Evidence],
    ) -> tuple:
        candidates = base_source(graph, gaps, evidence)
        if type(candidates) is not tuple or len(candidates) < 2:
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
        for value in scan_points:
            point = {input_id: value}
            outcome = intervention_fn(point)
            if not isinstance(outcome, Mapping) or target not in outcome:
                raise ValueError("干预结果必须是含目标节点的 Mapping")
            expected = outcome[target]
            same = [c for c in candidates
                    if _evidence_scalar_equal(
                        _single_prediction(graph, c, point, target), expected)]
            if len(same) == 1:
                others = [c for c in candidates if c.candidate_id != same[0].candidate_id]
                return tuple([same[0]] + others)
            if len(same) == 0:
                return candidates
        return candidates

    return ranked


__all__ = ["DEFAULT_SCAN_POINTS", "BaseSource", "InterventionFn", "deepening_proposer"]
