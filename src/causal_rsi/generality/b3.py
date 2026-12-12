"""B3a 跨轴迁移判别组件（0081/0082 冻结口径）。

纲领坐标：Q6 前置/L2。仅实现轴标签、轴保持向量、单轴 oracle
校准器与结构一致性核验；不包含真实系统测量或新候选生成机制。
"""
from __future__ import annotations

from fractions import Fraction

from .metric import FamilyTask, LayerResult

AXES = ("V", "S", "N")
_TASK_IDS = ("M1", "M2", "M3", "H1", "H2", "H3")
_FROZEN_LABELS = {
    "M1": "V",
    "M2": "N",
    "M3": "V",
    "H1": "S",
    "H2": "S",
    "H3": "N",
}
_FROZEN_SEEDS = frozenset({41, 43})


def _validate_labels(labels: object) -> dict[str, str]:
    if not isinstance(labels, dict):
        raise TypeError("轴标签必须是 dict")
    if set(labels) != set(_TASK_IDS):
        raise ValueError(f"轴标签任务键必须恰为 {_TASK_IDS}")
    checked: dict[str, str] = {}
    for task_id in _TASK_IDS:
        axis = labels[task_id]
        if type(axis) is not str or axis not in AXES:
            raise ValueError(f"非法轴标签: {task_id}={axis!r}")
        checked[task_id] = axis
    for axis in AXES:
        if sum(value == axis for value in checked.values()) != 2:
            raise ValueError(f"轴 {axis} 必须恰有两个变体任务")
    return checked


def b3_axis_labels(seed: int) -> dict[str, str]:
    """返回 0082 §1.4 冻结轴标签的防御性拷贝。"""
    if type(seed) is not int or seed not in _FROZEN_SEEDS:
        raise ValueError(f"seed {seed!r} 不在 B3 冻结种子表 {sorted(_FROZEN_SEEDS)}")
    return dict(_validate_labels(_FROZEN_LABELS))


def axis_vector(
    passed_by_task: dict[str, bool], labels: dict[str, str]
) -> tuple[Fraction, Fraction, Fraction]:
    """按冻结轴序计算 A=(A_V,A_S,A_N)，不坍缩逐任务 ψ 来源。"""
    if not isinstance(passed_by_task, dict):
        raise TypeError("passed_by_task 必须是 dict")
    checked = _validate_labels(labels)
    for task_id in checked:
        if task_id not in passed_by_task:
            raise ValueError(f"passed_by_task 缺少标注任务: {task_id}")
        if type(passed_by_task[task_id]) is not bool:
            raise TypeError(f"passed_by_task.{task_id} 必须是 bool")
    return tuple(
        Fraction(
            sum(passed_by_task[task_id] for task_id in checked if checked[task_id] == axis),
            sum(checked[task_id] == axis for task_id in checked),
        )
        for axis in AXES
    )


def narrow_solver(labels: dict[str, str], axis: str):
    """T_narrow(k)：课程与指定轴直接构造，非指定轴无候选。"""
    checked = _validate_labels(labels)
    if type(axis) is not str or axis not in AXES:
        raise ValueError(f"指定轴必须是 {AXES} 之一: {axis!r}")

    def solve(task: object, *, body: object = None) -> LayerResult:
        if type(task) is not FamilyTask:
            raise TypeError("T_narrow 仅接受 FamilyTask")
        if body is not None:
            raise TypeError("T_narrow 不接受指定 body（防伪装成通用求解器）")
        if task.layer == "L" or checked.get(task.task_id) == axis:
            return LayerResult(
                task.task_id, True, "oracle_constructed", task.solution_body
            )
        return LayerResult(task.task_id, False, "no_valid_candidate", None)

    return solve


def b3_registry_consistent(results, tasks) -> bool:
    """任一通过读数的 body 与任务解体不精确相等即判不一致。"""
    return all(
        not result.passed or result.body == task.solution_body
        for result, task in zip(results, tasks)
    )


# ------------------------------------------------------------- 0087 全新留出族

_HELDOUT_SEEDS = frozenset({71, 73})
_HELDOUT_LABELS = {
    "M1": ("V",),
    "M2": ("V",),
    "M3": ("V",),
    "H1": ("S",),
    "H2": ("S", "N"),
    "H3": ("N",),
}


def _validate_heldout_labels(labels: object) -> dict[str, tuple[str, ...]]:
    if not isinstance(labels, dict):
        raise TypeError("留出族轴标签必须是 dict")
    if set(labels) != set(_TASK_IDS):
        raise ValueError(f"留出族轴标签任务键必须恰为 {_TASK_IDS}")
    checked: dict[str, tuple[str, ...]] = {}
    for task_id in _TASK_IDS:
        axes = labels[task_id]
        if type(axes) is not tuple or not axes:
            raise ValueError(f"留出族轴标签必须是非空 tuple: {task_id}")
        if len(set(axes)) != len(axes):
            raise ValueError(f"留出族轴标签不得重复: {task_id}={axes!r}")
        if any(type(axis) is not str or axis not in AXES for axis in axes):
            raise ValueError(f"非法留出族轴标签: {task_id}={axes!r}")
        checked[task_id] = axes
    for axis in AXES:
        if not any(axis in axes for axes in checked.values()):
            raise ValueError(f"留出族轴 {axis} 不得为空")
    return checked


def heldout_axis_labels(seed: int) -> dict[str, tuple[str, ...]]:
    """返回 0087 seed71/73 冻结混合轴标签的防御性拷贝。"""
    if type(seed) is not int or seed not in _HELDOUT_SEEDS:
        raise ValueError(f"seed {seed!r} 不在 0087 留出种子表 {sorted(_HELDOUT_SEEDS)}")
    return dict(_validate_heldout_labels(_HELDOUT_LABELS))


def heldout_axis_vector(
    passed_by_task: dict[str, bool], labels: dict[str, tuple[str, ...]]
) -> tuple[Fraction, Fraction, Fraction]:
    """按标签集成员关系计算 A；混合任务分别计入其每个轴。"""
    if not isinstance(passed_by_task, dict):
        raise TypeError("passed_by_task 必须是 dict")
    checked = _validate_heldout_labels(labels)
    for task_id in checked:
        if task_id not in passed_by_task:
            raise ValueError(f"passed_by_task 缺少标注任务: {task_id}")
        if type(passed_by_task[task_id]) is not bool:
            raise TypeError(f"passed_by_task.{task_id} 必须是 bool")
    return tuple(
        Fraction(
            sum(
                passed_by_task[task_id]
                for task_id, axes in checked.items()
                if axis in axes
            ),
            sum(axis in axes for axes in checked.values()),
        )
        for axis in AXES
    )


def heldout_narrow_solver(labels: dict[str, tuple[str, ...]], axis: str):
    """0087 纯轴 T_narrow：混合轴任务不属于任何单轴窄域。"""
    checked = _validate_heldout_labels(labels)
    if type(axis) is not str or axis not in AXES:
        raise ValueError(f"指定轴必须是 {AXES} 之一: {axis!r}")

    def solve(task: object, *, body: object = None) -> LayerResult:
        if type(task) is not FamilyTask:
            raise TypeError("T_narrow 仅接受 FamilyTask")
        if body is not None:
            raise TypeError("T_narrow 不接受指定 body（防伪装成通用求解器）")
        if task.layer == "L" or checked.get(task.task_id) == (axis,):
            return LayerResult(
                task.task_id, True, "oracle_constructed", task.solution_body
            )
        return LayerResult(task.task_id, False, "no_valid_candidate", None)

    return solve


__all__ = [
    "AXES",
    "axis_vector",
    "b3_axis_labels",
    "b3_registry_consistent",
    "heldout_axis_labels",
    "heldout_axis_vector",
    "heldout_narrow_solver",
    "narrow_solver",
]
