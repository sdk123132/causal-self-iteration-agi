"""M7-3：固定/随机/自适应主动干预策略的确定性执行框架。纲领坐标：Q1/L2。"""
from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence

from .discovery import CandidateState


_STRATEGIES = {"fixed", "random", "adaptive"}


def _checked_actions(actions: Sequence[Mapping[str, object]]) -> tuple[dict[str, object], ...]:
    if type(actions) not in (list, tuple) or not actions:
        raise ValueError("actions 必须是非空 list/tuple")
    checked = []
    for action in actions:
        if not isinstance(action, Mapping) or not action:
            raise ValueError("每个动作必须是非空 Mapping")
        checked.append(dict(action))
    return tuple(checked)


def _checked_order(order: Sequence[int] | None, action_count: int) -> tuple[int, ...]:
    if order is None or type(order) not in (list, tuple):
        raise ValueError("fixed/random 需要显式 order")
    indexes = tuple(order)
    if sorted(indexes) != list(range(action_count)):
        raise ValueError("order 必须是动作索引的完整排列")
    return indexes


def run_identification(
    state: CandidateState,
    observations: Sequence[Mapping[str, object]],
    actions: Sequence[Mapping[str, object]],
    environment_outcome: Callable[[dict[str, object]], Mapping[str, object]],
    *,
    strategy: str,
    order: Sequence[int] | None = None,
    max_interventions: int | None = None,
) -> dict[str, object]:
    """在候选状态上执行策略；环境答案只能由调用方独立提供。"""
    if type(state) is not CandidateState:
        raise TypeError("state 必须是 CandidateState")
    if strategy not in _STRATEGIES:
        raise ValueError(f"未知 strategy: {strategy!r}")
    if type(observations) not in (list, tuple):
        raise ValueError("observations 必须是 list/tuple")
    checked_actions = _checked_actions(actions)
    if not callable(environment_outcome):
        raise TypeError("environment_outcome 必须可调用")
    if strategy in {"fixed", "random"}:
        sequence = _checked_order(order, len(checked_actions))
    else:
        sequence = ()
    if max_interventions is None:
        max_interventions = len(checked_actions)
    if type(max_interventions) is not int or max_interventions < 0:
        raise ValueError("max_interventions 必须是非负 int")
    max_interventions = min(max_interventions, len(checked_actions))

    current = state.filter_observations(list(observations))
    post_observation = current.candidate_ids
    history: list[dict[str, object]] = []
    real_cost = 0
    for index in range(max_interventions):
        if len(current.candidate_ids) <= 1:
            break
        if strategy == "adaptive":
            action = current.choose_intervention(checked_actions)
            if action is None:
                break
        else:
            action = checked_actions[sequence[index]]
        outcome = environment_outcome(action)
        current = current.filter_intervention(action, outcome)
        history.append(dict(action))
        real_cost += len(action)
    decision = current.adopt()
    return {
        "schema": "causal-rsi-active-identification-v1",
        "strategy": strategy,
        "post_observation_candidates": post_observation,
        "actions_used": len(history),
        "real_cost": real_cost,
        "action_history": history,
        "final_candidates": current.candidate_ids,
        "decision": decision,
        "state_history": current.history,
    }


__all__ = ["run_identification"]
