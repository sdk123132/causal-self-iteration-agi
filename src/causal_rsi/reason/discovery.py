"""M7-2：版本化候选因果状态、观测/干预收缩与门控采用。纲领坐标：Q1/L1→L2。"""
from __future__ import annotations

from collections.abc import Mapping
from copy import deepcopy

from ..ir.expr import _canonical_json, _json_scalar_equal
from ..ir.graph import CausalIR
from .intervene import intervene
from .predict import predict


def _snapshot(graph: CausalIR) -> CausalIR:
    if type(graph) is not CausalIR:
        raise TypeError("候选与受信图必须是 CausalIR")
    return CausalIR.from_json(graph.to_json())


def _roots(graph: CausalIR) -> tuple[str, ...]:
    roots = tuple(sorted(item.nid for item in graph.nodes if not item.inputs))
    if len(roots) != 1:
        raise ValueError("M7-2 候选仅支持单外生根 SCM")
    return roots


def _checked_outcome(graph: CausalIR, values: Mapping[str, object]) -> dict[str, object]:
    if not isinstance(values, Mapping):
        raise TypeError("观测/干预结果必须是 Mapping")
    expected = {item.nid for item in graph.nodes}
    if set(values) != expected:
        raise ValueError(f"结果节点集合必须恰为 {sorted(expected)}")
    return dict(values)


def _prediction(graph: CausalIR, observations: Mapping[str, object]) -> dict[str, object]:
    root = _roots(graph)[0]
    if root not in observations:
        raise ValueError(f"观测缺少候选外生根 {root!r}")
    values = predict(graph, {root: observations[root]}).values
    return {nid: values[nid] for nid in sorted(values)}


def _same_values(left: Mapping[str, object], right: Mapping[str, object]) -> bool:
    return set(left) == set(right) and all(
        _json_scalar_equal(left[nid], right[nid]) for nid in left
    )


def observation_errors(
    candidates: Mapping[str, CausalIR],
    samples: list[Mapping[str, object]] | tuple[Mapping[str, object], ...],
) -> dict[str, float]:
    """返回联合观测绝对误差；仅用于负对照，不用于任意唯一化。"""
    if type(samples) not in (list, tuple):
        raise TypeError("观测样本必须是 list/tuple")
    totals = {nid: 0.0 for nid in sorted(candidates)}
    for sample in samples:
        if not isinstance(sample, Mapping):
            raise TypeError("每条观测必须是 Mapping")
        for nid, graph in candidates.items():
            expected = _checked_outcome(graph, sample)
            actual = _prediction(graph, sample)
            for variable in expected:
                if type(expected[variable]) not in (int, float) or type(actual[variable]) not in (int, float):
                    raise TypeError("M7-2 误差仅支持数值节点")
                totals[nid] += abs(actual[variable] - expected[variable])
    return totals


class CandidateState:
    """不可变候选集合快照；非单例时只允许弃权并保留受信旧图。"""

    __slots__ = ("_candidates", "_trusted", "_history")

    def __init__(
        self,
        candidates: Mapping[str, CausalIR],
        *,
        trusted: CausalIR | None = None,
        history: tuple[dict[str, object], ...] = (),
    ) -> None:
        if not isinstance(candidates, Mapping):
            raise TypeError("candidates 必须是 Mapping[str, CausalIR]")
        copied: dict[str, CausalIR] = {}
        for nid, graph in candidates.items():
            if type(nid) is not str or not nid:
                raise ValueError("候选 id 必须是非空字符串")
            copied[nid] = _snapshot(graph)
            _roots(copied[nid])
        self._candidates = {nid: copied[nid] for nid in sorted(copied)}
        self._trusted = None if trusted is None else _snapshot(trusted)
        self._history = deepcopy(tuple(history))

    @property
    def candidates(self) -> dict[str, CausalIR]:
        return {nid: _snapshot(graph) for nid, graph in self._candidates.items()}

    @property
    def candidate_ids(self) -> tuple[str, ...]:
        return tuple(self._candidates)

    @property
    def history(self) -> tuple[dict[str, object], ...]:
        return deepcopy(self._history)

    def _extend(self, candidates: dict[str, CausalIR], record: dict[str, object]) -> CandidateState:
        return CandidateState(
            candidates,
            trusted=self._trusted,
            history=(*self._history, record),
        )

    def filter_observations(self, samples: list[Mapping[str, object]] | tuple[Mapping[str, object], ...]) -> CandidateState:
        candidates = self.candidates
        survivors: dict[str, CausalIR] = {}
        for nid, graph in candidates.items():
            keep = True
            for sample in samples:
                expected = _checked_outcome(graph, sample)
                if not _same_values(_prediction(graph, sample), expected):
                    keep = False
                    break
            if keep:
                survivors[nid] = graph
        return self._extend(survivors, {
            "kind": "observation",
            "sample_count": len(samples),
            "candidate_ids": tuple(sorted(survivors)),
        })

    def intervention_diagnostics(self, actions: tuple[Mapping[str, object], ...] | list[Mapping[str, object]]) -> list[dict[str, object]]:
        if type(actions) not in (list, tuple):
            raise TypeError("动作集合必须是 list/tuple")
        diagnostics = []
        for action in actions:
            if not isinstance(action, Mapping) or not action:
                raise ValueError("干预动作必须是非空 Mapping")
            partitions: dict[str, list[str]] = {}
            for nid, graph in self._candidates.items():
                values = intervene(graph, action).values
                key = _canonical_json(values)
                partitions.setdefault(key, []).append(nid)
            groups = [tuple(sorted(group)) for _, group in sorted(partitions.items())]
            diagnostics.append({
                "action": dict(action),
                "distinct_outcomes": len(groups),
                "partitions": groups,
            })
        return diagnostics

    def choose_intervention(self, actions: tuple[Mapping[str, object], ...] | list[Mapping[str, object]]) -> dict[str, object] | None:
        diagnostics = self.intervention_diagnostics(actions)
        best = 1
        chosen = None
        for item in diagnostics:
            if item["distinct_outcomes"] > best:
                best = item["distinct_outcomes"]
                chosen = item["action"]
        return chosen

    def filter_intervention(
        self,
        action: Mapping[str, object],
        environment_outcome: Mapping[str, object],
    ) -> CandidateState:
        if not isinstance(action, Mapping) or not action:
            raise ValueError("干预动作必须是非空 Mapping")
        candidates = self.candidates
        survivors: dict[str, CausalIR] = {}
        for nid, graph in candidates.items():
            expected = _checked_outcome(graph, environment_outcome)
            actual = intervene(graph, action).values
            if _same_values(actual, expected):
                survivors[nid] = graph
        return self._extend(survivors, {
            "kind": "intervention",
            "action": dict(action),
            "environment_outcome": dict(environment_outcome),
            "candidate_ids": tuple(sorted(survivors)),
        })

    def adopt(self) -> dict[str, object]:
        if len(self._candidates) == 1:
            nid = next(iter(self._candidates))
            return {
                "status": "adopted",
                "candidate_id": nid,
                "graph": _snapshot(self._candidates[nid]),
            }
        return {
            "status": "abstain",
            "candidate_id": None,
            "candidate_ids": self.candidate_ids,
            "graph": None if self._trusted is None else _snapshot(self._trusted),
            "reason": "observationally_or_interventionally_nonidentifiable",
        }


__all__ = ["CandidateState", "observation_errors"]
