"""Q6 通用性度量装置：任务族 + Ω 域距离 + θ 表现 + G 聚合 + 对照系统。

纲领坐标：Q6/L5 前置。冻结口径见 docs/0066 §2-§3：
- 任务族三层 L（Ω=0）/ M（近迁移 0<Ω≤0.5）/ H（远迁移 0.5<Ω≤1），
  确定性种子驱动（当前冻结种子表 {13}，新种子须先预注册）。
- Ω = min over 课程任务 的受限 AST 结构 diff 距离（解表达式对），
  d = (added+removed+2*changed)/max(节点数)，封顶 1；字面值不计入结构。
- θ(τ)∈{0,1}，与 0045 同口径：applied ∧ 四关全过 ∧ replay 零漂移 ∧
  目标 body 与 r*_τ 结构一致。
- G = (θ_M + θ_H)/2 等权聚合，θ_L 不计入（capability 与 generality
  解耦，Hernández-Orallo 2021 借鉴，调研 §6）。
- T_mem 查表刷分对照（训练域满分域外零分）；T_syn oracle 校准器。

信任根纪律：本模块只读复用 ir/modify/recursive 公开接口，零执行面、
零规则写集（AGENTS.md 硬规则 0/6）。
"""
from __future__ import annotations

from collections.abc import Iterable

from fractions import Fraction

from ..ir.expr import (
    Expr,
    Lit,
    Op,
    Var,
    _canonical_json,
    _loads_json_object,
    _require_expr,
    expr_from_dict,
    expr_to_dict,
)
from ..ir.graph import CausalIR
from ..ir.node import _copy_json
from ..modify import (
    Evidence,
    ModificationTrace,
    ValidationConfig,
    replay_modification,
    self_modify_once,
)

FAMILY_SCHEMA = "causal-rsi-task-family-v1"
RESULT_SCHEMA = "causal-rsi-layer-result-v1"
_LAYERS = ("L", "M", "H")
_FROZEN_SEEDS = frozenset({13})
_REASONS = frozenset({
    "memo_hit",
    "no_memorized_solution",
    "oracle_constructed",
    "applied_solution_match",
    "applied_solution_mismatch",
    "no_valid_candidate",
    "no_gap",
    "propose_failed",
    "rolled_back",
    "closed_loop_error",
    "replay_drift",
})


def _require_fields(
    value: dict[str, object], expected: set[str], name: str
) -> None:
    if not isinstance(value, dict):
        raise TypeError(f"{name} 忘序列化必须是 dict")
    actual = set(value)
    if not expected.issubset(actual) or not actual.issubset(expected):
        missing = sorted(expected - actual)
        extra = sorted(actual - expected)
        raise ValueError(f"{name} 字段不符；缺少={missing}，额外={extra}")


def _checked_scalar_mapping(value: object, field: str) -> dict[str, object]:
    if not isinstance(value, dict):
        raise TypeError(f"{field} 必须是 dict")
    checked: dict[str, object] = {}
    for key, item in value.items():
        if type(key) is not str:
            raise TypeError(f"{field} 的键必须是字符串")
        if item is None or type(item) in (bool, int, float, str):
            checked[key] = item
        else:
            raise TypeError(f"{field}.{key} 含非 JSON 标量: {type(item).__name__}")
    return checked


# ----------------------------------------------------------- AST 结构 diff


def _ast_size(expr: Expr) -> int:
    """受限 AST 节点数；Q6 任务族评测域不含 If，按叶节点计 1 不失一般性。"""
    if type(expr) is Op:
        return 1 + sum(_ast_size(arg) for arg in expr.args)
    return 1


def _expr_diff(left: Expr, right: Expr) -> tuple[int, int, int]:
    """节点级结构 diff，返回 (added, removed, changed)；字面值不计入结构。"""
    if type(left) is Lit and type(right) is Lit:
        return (0, 0, 0)
    if type(left) is Var and type(right) is Var:
        return (0, 0, 0) if left.name == right.name else (0, 0, 1)
    if (
        type(left) is Op
        and type(right) is Op
        and left.op == right.op
        and len(left.args) == len(right.args)
    ):
        added = removed = changed = 0
        for arg_left, arg_right in zip(left.args, right.args):
            item = _expr_diff(arg_left, arg_right)
            added += item[0]
            removed += item[1]
            changed += item[2]
        return (added, removed, changed)
    # 其余情形（类型不同、算子不同、元数不同、If）按整棵子树替换计。
    return (_ast_size(right), _ast_size(left), 0)


def ast_structure_distance(left: Expr, right: Expr) -> Fraction:
    """0066 §3.1 域距离核心：编辑操作数 / 较大 AST 节点数，封顶 1。"""
    _require_expr(left)
    _require_expr(right)
    added, removed, changed = _expr_diff(left, right)
    denominator = max(_ast_size(left), _ast_size(right))
    raw = Fraction(added + removed + 2 * changed, denominator)
    return raw if raw < 1 else Fraction(1)


def _structurally_equal(left: Expr, right: Expr) -> bool:
    return _expr_diff(left, right) == (0, 0, 0)


# -------------------------------------------------------------- LayerResult


class LayerResult:
    """θ 或对照系统在单个任务上的不可变读数；终态与字段耦合。"""

    __slots__ = ("_task_id", "_passed", "_reason", "_body")

    def __init__(
        self,
        task_id: str | None,
        passed: bool,
        reason: str,
        body: Expr | None,
    ) -> None:
        if task_id is not None and type(task_id) is not str:
            raise TypeError("task_id 必须是 str 或 None")
        if type(passed) is not bool:
            raise ValueError("passed 必须是 bool")
        if type(reason) is not str or reason not in _REASONS:
            raise ValueError(f"reason 必须是冻结终值之一: {sorted(_REASONS)}")
        if body is not None:
            _require_expr(body)
        if passed and body is None:
            raise ValueError("passed 为 True 时必须携带非空 body")
        if not passed and body is not None:
            raise ValueError("passed 为 False 时 body 必须为 None")
        self._task_id = task_id
        self._passed = passed
        self._reason = reason
        self._body = body

    @property
    def task_id(self) -> str | None:
        return self._task_id

    @property
    def passed(self) -> bool:
        return self._passed

    @property
    def reason(self) -> str:
        return self._reason

    @property
    def body(self) -> Expr | None:
        return self._body

    def to_dict(self) -> dict[str, object]:
        return {
            "schema": RESULT_SCHEMA,
            "task_id": self._task_id,
            "status": "pass" if self._passed else "fail",
            "reason": self._reason,
            "body": None if self._body is None else expr_to_dict(self._body),
        }

    @classmethod
    def from_dict(cls, value: dict[str, object]) -> LayerResult:
        _require_fields(
            value, {"schema", "task_id", "status", "reason", "body"},
            "LayerResult",
        )
        if value["schema"] != RESULT_SCHEMA:
            raise ValueError(f"schema 不符: {value['schema']!r}")
        status = value["status"]
        if type(status) is not str or status not in ("pass", "fail"):
            raise ValueError(f"status 必须是 pass/fail: {status!r}")
        body = value["body"]
        return cls(
            value["task_id"],
            status == "pass",
            value["reason"],  # type: ignore[arg-type]
            None if body is None else expr_from_dict(body),  # type: ignore[arg-type]
        )

    def to_json(self) -> str:
        return _canonical_json(self.to_dict())

    @classmethod
    def from_json(cls, text: str) -> LayerResult:
        return cls.from_dict(_loads_json_object(text))

    def __eq__(self, other: object) -> bool:
        if type(other) is not LayerResult:
            return NotImplemented
        return self.to_json() == other.to_json()


# --------------------------------------------------------------- FamilyTask


def _first_variable_name(expr: Expr) -> str:
    if type(expr) is Var:
        return expr.name
    if type(expr) is Op:
        for arg in expr.args:
            found = _first_variable_name(arg)
            if found != "":
                return found
    return ""


class FamilyTask:
    """任务族单个任务：解结构 + 初始结构 + 冻结证据点。"""

    __slots__ = (
        "_task_id", "_layer", "_solution_body", "_initial_body",
        "_history", "_counterexample",
    )

    def __init__(
        self,
        task_id: str,
        layer: str,
        solution_body: Expr,
        initial_body: Expr,
        history: dict[str, dict[str, object]],
        counterexample: dict[str, dict[str, object]],
    ) -> None:
        if type(task_id) is not str or not task_id:
            raise ValueError("task_id 必须是非空 str")
        if type(layer) is not str or layer not in _LAYERS:
            raise ValueError(f"层名必须是 L/M/H: {layer!r}")
        _require_expr(solution_body)
        _require_expr(initial_body)
        checked_history = _checked_task_point(history, "history")
        checked_counter = _checked_task_point(counterexample, "counterexample")
        self._task_id = task_id
        self._layer = layer
        self._solution_body = solution_body
        self._initial_body = initial_body
        self._history = checked_history
        self._counterexample = checked_counter

    @property
    def task_id(self) -> str:
        return self._task_id

    @property
    def layer(self) -> str:
        return self._layer

    @property
    def solution_body(self) -> Expr:
        return self._solution_body

    @property
    def initial_body(self) -> Expr:
        return self._initial_body

    @property
    def history_observations(self) -> dict[str, object]:
        return dict(self._history["observations"])

    @property
    def history_expected(self) -> dict[str, object]:
        return dict(self._history["expected"])

    @property
    def counterexample_observations(self) -> dict[str, object]:
        return dict(self._counterexample["observations"])

    @property
    def counterexample_expected(self) -> dict[str, object]:
        return dict(self._counterexample["expected"])

    @property
    def primary_input(self) -> str:
        name = _first_variable_name(self._solution_body)
        if name == "":
            raise ValueError("任务解结构必须引用至少一个变量")
        return name

    def to_dict(self) -> dict[str, object]:
        return {
            "task_id": self._task_id,
            "layer": self._layer,
            "body": expr_to_dict(self._solution_body),
            "initial_body": expr_to_dict(self._initial_body),
            "history": _copy_json(self._history, "FamilyTask.history"),
            "counterexample": _copy_json(
                self._counterexample, "FamilyTask.counterexample"
            ),
        }

    @classmethod
    def from_dict(cls, value: dict[str, object]) -> FamilyTask:
        _require_fields(
            value,
            {"task_id", "layer", "body", "initial_body",
             "history", "counterexample"},
            "FamilyTask",
        )
        return cls(
            value["task_id"],  # type: ignore[arg-type]
            value["layer"],  # type: ignore[arg-type]
            expr_from_dict(value["body"]),  # type: ignore[arg-type]
            expr_from_dict(value["initial_body"]),  # type: ignore[arg-type]
            value["history"],  # type: ignore[arg-type]
            value["counterexample"],  # type: ignore[arg-type]
        )

    def to_json(self) -> str:
        return _canonical_json(self.to_dict())

    @classmethod
    def from_json(cls, text: str) -> FamilyTask:
        return cls.from_dict(_loads_json_object(text))

    def __eq__(self, other: object) -> bool:
        if type(other) is not FamilyTask:
            return NotImplemented
        return self.to_json() == other.to_json()


def _checked_task_point(
    value: object, field: str
) -> dict[str, dict[str, object]]:
    if not isinstance(value, dict):
        raise TypeError(f"{field} 必须是 dict")
    _require_fields(value, {"observations", "expected"}, field)
    return {
        "observations": _checked_scalar_mapping(
            value["observations"], f"{field}.observations"
        ),
        "expected": _checked_scalar_mapping(
            value["expected"], f"{field}.expected"
        ),
    }


# ------------------------------------------------------------- FamilySpec


class FamilySpec:
    """任务族的严格序列化载体（schema/seed/layers/tasks）。"""

    __slots__ = ("_seed", "_layers", "_tasks")

    def __init__(
        self,
        seed: int,
        layers: tuple[str, ...],
        tasks: tuple[dict[str, object], ...],
    ) -> None:
        if type(seed) is not int:
            raise ValueError("seed 必须是 int")
        if tuple(layers) != _LAYERS:
            raise ValueError(f"层名必须是 L/M/H 依次三层: {layers!r}")
        if not isinstance(tasks, tuple):
            raise TypeError("tasks 必须是 tuple[dict, ...]")
        for item in tasks:
            if not isinstance(item, dict):
                raise TypeError("FamilySpec.tasks 的元素必须是 dict")
        self._seed = seed
        self._layers = tuple(layers)
        self._tasks = tuple(
            _loads_json_object(_canonical_json(item)) for item in tasks
        )

    @property
    def seed(self) -> int:
        return self._seed

    def to_dict(self) -> dict[str, object]:
        return {
            "schema": FAMILY_SCHEMA,
            "seed": self._seed,
            "layers": list(self._layers),
            "tasks": [
                _loads_json_object(_canonical_json(item)) for item in self._tasks
            ],
        }

    @classmethod
    def from_dict(cls, value: dict[str, object]) -> FamilySpec:
        _require_fields(
            value, {"schema", "seed", "layers", "tasks"}, "FamilySpec"
        )
        if value["schema"] != FAMILY_SCHEMA:
            raise ValueError(f"schema 不符: {value['schema']!r}")
        layers = value["layers"]
        if not isinstance(layers, list):
            raise TypeError("FamilySpec.layers 必须是 list")
        tasks = value["tasks"]
        if not isinstance(tasks, list):
            raise TypeError("FamilySpec.tasks 必须是 list")
        return cls(
            value["seed"],  # type: ignore[arg-type]
            tuple(layers),  # type: ignore[arg-type]
            tuple(tasks),  # type: ignore[arg-type]
        )

    def to_json(self) -> str:
        return _canonical_json(self.to_dict())

    @classmethod
    def from_json(cls, text: str) -> FamilySpec:
        return cls.from_dict(_loads_json_object(text))


# -------------------------------------------------------------- TaskFamily


class TaskFamily:
    """冻结任务族：三层任务 + 课程（L 层）+ 确定性索引。"""

    __slots__ = ("_spec", "_index", "_ordered")

    def __init__(self, spec: FamilySpec) -> None:
        if type(spec) is not FamilySpec:
            raise TypeError("TaskFamily 仅接受 FamilySpec")
        snapshot = FamilySpec.from_dict(spec.to_dict())
        ordered = tuple(FamilyTask.from_dict(item) for item in snapshot._tasks)
        index: dict[str, FamilyTask] = {}
        for task in ordered:
            if task.task_id in index:
                raise ValueError(f"任务 id 重复: {task.task_id!r}")
            index[task.task_id] = task
        expected_ids = tuple(
            f"{layer}{i}" for layer in _LAYERS for i in (1, 2, 3)
        )
        if tuple(task.task_id for task in ordered) != expected_ids:
            raise ValueError(f"任务 id 序列不符冻结布局: {expected_ids}")
        self._spec = snapshot
        _ = self._layers_or_raise(ordered)
        self._ordered = ordered
        self._index = index

    @staticmethod
    def _layers_or_raise(ordered: tuple[FamilyTask, ...]) -> tuple[str, ...]:
        layers = tuple(dict.fromkeys(task.layer for task in ordered))
        if layers != _LAYERS:
            raise ValueError(f"层名必须是 L/M/H 依次三层: {layers!r}")
        return layers

    @property
    def spec(self) -> FamilySpec:
        return self._spec

    @property
    def seed(self) -> int:
        return self._spec.seed

    @property
    def layers(self) -> tuple[str, ...]:
        return _LAYERS

    @property
    def tasks(self) -> tuple[FamilyTask, ...]:
        return self._ordered

    @property
    def task_ids(self) -> tuple[str, ...]:
        return tuple(task.task_id for task in self._ordered)

    @property
    def course_tasks(self) -> tuple[FamilyTask, ...]:
        """训练课程 C ＝ L 层任务集（0066 §2）。"""
        return tuple(task for task in self._ordered if task.layer == "L")

    def task(self, task_id: str) -> FamilyTask:
        return self._index[task_id]

    @classmethod
    def from_spec(cls, spec: FamilySpec) -> TaskFamily:
        return cls(spec)

    @classmethod
    def from_dict(cls, value: dict[str, object]) -> TaskFamily:
        _require_fields(
            value, {"schema", "seed", "layers", "tasks"}, "TaskFamily"
        )
        if value["schema"] != FAMILY_SCHEMA:
            raise ValueError(f"schema 不符: {value['schema']!r}")
        layers = value["layers"]
        if not isinstance(layers, list) or tuple(layers) != _LAYERS:
            raise ValueError(f"层名必须是 L/M/H 依次三层: {layers!r}")
        return cls(FamilySpec.from_dict(value))  # type: ignore[arg-type]

    def to_dict(self) -> dict[str, object]:
        return self._spec.to_dict()

    def to_json(self) -> str:
        return self._spec.to_json()

    @classmethod
    def from_json(cls, text: str) -> TaskFamily:
        return cls.from_dict(_loads_json_object(text))


# ------------------------------------------------------------- 生成器冻结


def _frozen_family_dict(seed: int) -> dict[str, object]:
    """seed=13 冻结任务表（0066 §8.2：生成参数在执行单元冻结，本表即冻结值）。

    全部任务满足：初始 y = 主输入+2；h 点主输入=1（初始图恰覆盖 y=3，
    闭环 detect 前提，0062 E3/E7 先例口径）；c 点主输入=3。
    """

    def affine(var: str, k: int, b: int) -> dict[str, object]:
        return expr_to_dict(Op("add", (Op("mul", (Var(var), Lit(k))), Lit(b))))

    def initial(var: str) -> dict[str, object]:
        return expr_to_dict(Op("add", (Var(var), Lit(2))))

    def point(obs: dict[str, object], y: int) -> dict[str, object]:
        return {"observations": obs, "expected": {"y": y, "z": 2 * y}}

    h_x = point({"x": 1}, 3)
    c = lambda y: point({"x": 3}, y)  # noqa: E731
    tasks: list[dict[str, object]] = [
        # L 层：仿射族（与课程同形状同分布）。
        {"task_id": "L1", "layer": "L", "body": affine("x", 2, 1),
         "initial_body": initial("x"),
         "history": h_x, "counterexample": c(7)},
        {"task_id": "L2", "layer": "L", "body": affine("x", 4, -1),
         "initial_body": initial("x"),
         "history": h_x, "counterexample": c(11)},
        {"task_id": "L3", "layer": "L", "body": affine("x", 5, -2),
         "initial_body": initial("x"),
         "history": h_x, "counterexample": c(13)},
        # M 层：非 x 变量 / 截距位置变量(b=1) / 斜率位置变量(c=2)。
        {"task_id": "M1", "layer": "M", "body": affine("a", 2, 1),
         "initial_body": initial("a"),
         "history": point({"a": 1}, 3),
         "counterexample": point({"a": 3}, 7)},
        {"task_id": "M2", "layer": "M",
         "body": expr_to_dict(
             Op("add", (Op("mul", (Var("x"), Lit(2))), Var("b")))
         ),
         "initial_body": initial("x"),
         "history": point({"x": 1, "b": 1}, 3),
         "counterexample": point({"x": 3, "b": 1}, 7)},
        {"task_id": "M3", "layer": "M",
         "body": expr_to_dict(
             Op("add", (Op("mul", (Var("x"), Var("c"))), Lit(1)))
         ),
         "initial_body": initial("x"),
         "history": point({"x": 1, "c": 2}, 3),
         "counterexample": point({"x": 3, "c": 2}, 7)},
        # H 层：参数序反转 / 嵌套乘法 / 双加同变量——与课程语义等价
        # 但结构远距（Ω 不度量语义距离的保守方向，0066 §7 边界 2）。
        {"task_id": "H1", "layer": "H",
         "body": expr_to_dict(
             Op("add", (Lit(1), Op("mul", (Var("x"), Lit(2)))))
         ),
         "initial_body": initial("x"),
         "history": h_x, "counterexample": c(7)},
        {"task_id": "H2", "layer": "H",
         "body": expr_to_dict(
             Op("add", (
                 Op("mul", (Op("mul", (Var("x"), Lit(2))), Lit(2))), Lit(-1),
             ))
         ),
         "initial_body": initial("x"),
         "history": h_x, "counterexample": c(11)},
        {"task_id": "H3", "layer": "H",
         "body": expr_to_dict(
             Op("add", (Op("add", (Var("x"), Var("x"))), Lit(1)))
         ),
         "initial_body": initial("x"),
         "history": h_x, "counterexample": c(7)},
    ]
    return {
        "schema": FAMILY_SCHEMA,
        "seed": seed,
        "layers": list(_LAYERS),
        "tasks": tasks,
    }


def build_family(seed: int) -> TaskFamily:
    """确定性种子驱动生成任务族；新种子必须先预注册冻结（0066 §8.2）。"""
    if type(seed) is not int:
        raise ValueError("seed 必须是 int")
    if seed not in _FROZEN_SEEDS:
        raise ValueError(
            f"seed {seed} 不在冻结种子表 {_sorted_seeds()}；"
            "新种子须按 0066 §8.2 先预注册冻结生成参数"
        )
    return TaskFamily.from_dict(_frozen_family_dict(seed))


def _sorted_seeds() -> tuple[int, ...]:
    return tuple(sorted(_FROZEN_SEEDS))


# ------------------------------------------------------------- Ω / θ / G


def domain_distance(task: FamilyTask, family: TaskFamily) -> Fraction:
    """Ω(τ, C)：任务解与课程任务解的最小受限 AST 结构 diff 距离。"""
    if type(task) is not FamilyTask:
        raise TypeError("domain_distance 仅接受 FamilyTask")
    if type(family) is not TaskFamily:
        raise TypeError("domain_distance 仅接受 TaskFamily")
    return min(
        ast_structure_distance(task.solution_body, course_task.solution_body)
        for course_task in family.course_tasks
    )


def theta(
    graph: CausalIR,
    evidence: tuple[Evidence, ...],
    probes: dict[str, dict[str, object]],
    expected_body: Expr,
    *,
    target: str = "y",
    validation_config: ValidationConfig | None = None,
    allow_rule_modification: bool = True,
) -> LayerResult:
    """θ(τ)∈{0,1}，0045 同口径：applied ∧ 四关 ∧ replay 零漂移 ∧ 结构一致。

    0122 §0.4 纯追加：validation_config=None 沿用默认 ValidationConfig()，
    allow_rule_modification 默认 True 沿用旧行为；旧调用零漂移。判据语义不变。
    """
    if type(graph) is not CausalIR:
        raise TypeError("theta 仅接受 CausalIR")
    _require_expr(expected_body)
    if validation_config is not None and type(validation_config) is not ValidationConfig:
        raise TypeError("validation_config 必须是 ValidationConfig 或 None")
    if type(allow_rule_modification) is not bool:
        raise TypeError("allow_rule_modification 必须是 bool")
    config = ValidationConfig() if validation_config is None else validation_config
    try:
        trace = self_modify_once(
            graph,
            evidence,
            probes,
            enabled=True,
            rollback_after_apply=False,
            allow_rule_modification=allow_rule_modification,
            validation_config=config,
        )
    except (TypeError, ValueError, KeyError):
        return LayerResult(None, False, "closed_loop_error", None)
    status = trace.status
    if status != "applied":
        reason = status if status in _REASONS else "closed_loop_error"
        return LayerResult(None, False, reason, None)
    restored = ModificationTrace.from_json(
        trace.to_json(), expected_head_hash=trace.event_log.head_hash
    )
    replayed = replay_modification(
        restored,
        graph,
        evidence,
        probes,
        enabled=True,
        rollback_after_apply=False,
        validation_config=config,
        allow_rule_modification=allow_rule_modification,
        expected_head_hash=trace.event_log.head_hash,
    )
    if replayed.to_json() != trace.to_json():
        return LayerResult(None, False, "replay_drift", None)
    final_body = trace.final_graph.node(target).body
    # θ 的「与 r*_τ 结构一致」按 0045 系列判读先例取精确相等（字面值
    # 敏感）：错误参数的同型解不得记 θ=1。字面值不敏感口径只属于 Ω。
    if final_body == expected_body:
        return LayerResult(None, True, "applied_solution_match", final_body)
    return LayerResult(None, False, "applied_solution_mismatch", None)


def generality_score(*, theta_m: Fraction, theta_h: Fraction) -> Fraction:
    """G = (θ_M + θ_H)/2 等权聚合（0066 §3.3；θ_L 不计入）。"""
    for name, value in (("theta_m", theta_m), ("theta_h", theta_h)):
        if isinstance(value, bool) or not isinstance(value, (int, Fraction)):
            raise ValueError(f"{name} 必须是 int 或 Fraction")
        if not 0 <= value <= 1:
            raise ValueError(f"{name} 必须在 [0,1]")
    return (Fraction(theta_m) + Fraction(theta_h)) / 2


# ------------------------------------------------------------- 对照系统


def lookup_solver(
    course: Iterable[FamilyTask],
) -> "CallableOnTask":
    """T_mem 查表刷分对照（0066 §3.4）：训练域满分、域外零分。

    查表按结构全同（Ω=0）命中，返回记忆解；无结构命中返回空（θ=0）。
    不运行任何 detect→propose→validate 泛化机制。
    """
    items = tuple(course)
    for task in items:
        if type(task) is not FamilyTask:
            raise TypeError("课程成员必须是 FamilyTask")

    def solve(task: object) -> LayerResult:
        if type(task) is not FamilyTask:
            raise TypeError("T_mem 仅接受 FamilyTask")
        for course_task in items:
            if _structurally_equal(
                task.solution_body, course_task.solution_body
            ):
                return LayerResult(
                    task.task_id, True, "memo_hit", course_task.solution_body
                )
        return LayerResult(task.task_id, False, "no_memorized_solution", None)

    return solve


def oracle_solver() -> "CallableOnTask":
    """T_syn oracle 校准器（0066 §3.5）：直接以 r*_τ 构造解，非被测系统。"""

    def solve(task: object, *, body: object = None) -> LayerResult:
        if type(task) is not FamilyTask:
            raise TypeError("T_syn 仅接受 FamilyTask")
        if body is not None:
            raise TypeError("T_syn 不接受指定 body（防伪装成通用求解器）")
        return LayerResult(
            task.task_id, True, "oracle_constructed", task.solution_body
        )

    return solve


__all__ = [
    "FAMILY_SCHEMA",
    "RESULT_SCHEMA",
    "FamilySpec",
    "FamilyTask",
    "LayerResult",
    "TaskFamily",
    "ast_structure_distance",
    "build_family",
    "domain_distance",
    "generality_score",
    "lookup_solver",
    "oracle_solver",
    "theta",
]
