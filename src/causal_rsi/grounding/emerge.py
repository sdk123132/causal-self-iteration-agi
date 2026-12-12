"""M3-10：接地接口化——受限口径的接地涌现抽取程序（按 docs/0054 §3 实现）。

纲领坐标：Q4/L4（主）；Q7 装置判别力先行；Q2 信任根边界延续。
定位：**受信输入构造器**。消费可插拔 GroundingSource 产出的
"感知-行动-结果" 样本流，用固定抽取程序 emerge_concept（有穷假设空间
H={mul(x,x), mul(mul(x,x),x)} 按序精确 Fraction 残差检验＋留出段独立验证）
产出可直接喂既有 run_concept_loop 的六元组。输出仅由流内容决定；
世界源属环境侧，不在信任根内。零修改既有生产代码。
"""
from __future__ import annotations

from collections.abc import Callable, Mapping

from ..concepts.guard import ConceptCandidate
from ..concepts.loop import LadderPoints
from ..ir.expr import (
    Expr,
    Lit,
    Op,
    Var,
    _canonical_json,
    _loads_json_object,
    _validate_name,
)
from ..ir.graph import CausalIR
from ..ir.node import Node
from ..concepts.loop import Evidence

# 固定抽取程序的冻结常量（docs/0054 §2/§3）。
_N_PROP = 2
_N_HOLD = 3
_HOLD_SEED = 0


def _copy_int_mapping(value: Mapping[str, object], field: str) -> dict[str, int]:
    """严格校验并防御性拷贝 int 值域映射（不接受 bool/float）。"""
    if not isinstance(value, Mapping):
        raise TypeError(f"{field} 必须是 Mapping[str, int]")
    copied: dict[str, int] = {}
    for key, item in value.items():
        _validate_name(key, f"{field} 键")
        if type(item) is not int:
            raise ValueError(f"{field}[{key!r}] 必须是 int 且不接受 bool")
        copied[key] = item
    if not copied:
        raise ValueError(f"{field} 不得为空")
    return {key: copied[key] for key in sorted(copied)}


class GroundingSample:
    """不可变的感知-行动-结果三元组；int 值域、防御性拷贝。"""

    __slots__ = ("_observations", "_actions", "_expected")

    def __init__(
        self,
        observations: Mapping[str, int],
        actions: Mapping[str, int],
        expected: Mapping[str, int],
    ) -> None:
        self._observations = _copy_int_mapping(observations, "observations")
        self._actions = _copy_int_mapping(actions, "actions")
        self._expected = _copy_int_mapping(expected, "expected")

    @property
    def observations(self) -> dict[str, int]:
        return dict(self._observations)

    @property
    def actions(self) -> dict[str, int]:
        return dict(self._actions)

    @property
    def expected(self) -> dict[str, int]:
        return dict(self._expected)

    def to_dict(self) -> dict[str, object]:
        return {
            "observations": dict(self._observations),
            "actions": dict(self._actions),
            "expected": dict(self._expected),
        }

    def __eq__(self, other: object) -> bool:
        if type(other) is not GroundingSample:
            return NotImplemented
        return self.to_dict() == other.to_dict()

    def __hash__(self) -> int:
        return hash(_canonical_json(self.to_dict()))


GroundingSource = Callable[[int, int, int], "tuple[GroundingSample, ...]"]


def _eval_hypothesis(expr: Expr, x: int) -> int:
    """在 int 值域上求值深度 <=2 的乘法假设体。"""
    if type(expr) is Var:
        return x
    if type(expr) is Op and expr.op == "mul":
        left, right = expr.args
        return _eval_hypothesis(left, x) * _eval_hypothesis(right, x)
    raise ValueError("假设空间仅含 Var(x) 的 mul 嵌套")


def _hypothesis_variables(expr: Expr) -> set[str]:
    """递归收集假设体引用的变量名。"""
    if type(expr) is Var:
        return {expr.name}
    if type(expr) is Op:
        result: set[str] = set()
        for arg in expr.args:
            result |= _hypothesis_variables(arg)
        return result
    return set()


class EmergeOutcome:
    """emerge_concept 的产出；emerged 时六元组齐备，否则仅含状态与流。"""

    __slots__ = (
        "_status",
        "_original",
        "_candidate",
        "_materialized",
        "_proposal_evidence",
        "_heldout",
        "_ladder_points",
    )

    def __init__(
        self,
        status: str,
        original: CausalIR | None,
        candidate: ConceptCandidate | None,
        materialized: CausalIR | None,
        proposal_evidence: tuple[Evidence, ...] | None,
        heldout: tuple[Evidence, ...] | None,
        ladder_points: LadderPoints | None,
    ) -> None:
        if status not in ("emerged", "no_emergent_candidate"):
            raise ValueError(f"未知 emerge 状态: {status!r}")
        if status == "emerged":
            if any(
                item is None
                for item in (
                    original, candidate, materialized,
                    proposal_evidence, heldout, ladder_points,
                )
            ):
                raise ValueError("emerged 状态必须六元组齐备")
        else:
            if any(
                item is not None
                for item in (
                    candidate, materialized,
                    proposal_evidence, heldout, ladder_points,
                )
            ):
                raise ValueError("no_emergent_candidate 状态不得携带产出")
        self._status = status
        self._original = original
        self._candidate = candidate
        self._materialized = materialized
        self._proposal_evidence = proposal_evidence
        self._heldout = heldout
        self._ladder_points = ladder_points

    @property
    def status(self) -> str:
        return self._status

    @property
    def original(self) -> CausalIR | None:
        return self._original

    @property
    def candidate(self) -> ConceptCandidate | None:
        return self._candidate

    @property
    def materialized(self) -> CausalIR | None:
        return self._materialized

    @property
    def proposal_evidence(self) -> tuple[Evidence, ...] | None:
        return self._proposal_evidence

    @property
    def heldout(self) -> tuple[Evidence, ...] | None:
        return self._heldout

    @property
    def ladder_points(self) -> LadderPoints | None:
        return self._ladder_points

    def to_dict(self) -> dict[str, object]:
        return {
            "status": self._status,
            "original": (
                self._original.to_dict() if self._original is not None else None
            ),
            "candidate": (
                self._candidate.to_dict() if self._candidate is not None else None
            ),
            "materialized": (
                self._materialized.to_dict()
                if self._materialized is not None
                else None
            ),
            "proposal_evidence": (
                [item.to_dict() for item in self._proposal_evidence]
                if self._proposal_evidence is not None
                else None
            ),
            "heldout": (
                [item.to_dict() for item in self._heldout]
                if self._heldout is not None
                else None
            ),
            "ladder_points": (
                self._ladder_points.to_dict()
                if self._ladder_points is not None
                else None
            ),
        }

    def to_json(self) -> str:
        return _canonical_json(self.to_dict())

    @classmethod
    def from_json(cls, text: str) -> EmergeOutcome:
        value = _loads_json_object(text)
        if set(value) != {
            "status", "original", "candidate", "materialized",
            "proposal_evidence", "heldout", "ladder_points",
        }:
            raise ValueError("EmergeOutcome 字段不符")
        return cls(
            value["status"],
            CausalIR.from_dict(value["original"]) if value["original"] is not None else None,
            ConceptCandidate.from_dict(value["candidate"]) if value["candidate"] is not None else None,
            CausalIR.from_dict(value["materialized"]) if value["materialized"] is not None else None,
            tuple(Evidence.from_dict(item) for item in value["proposal_evidence"]) if value["proposal_evidence"] is not None else None,
            tuple(Evidence.from_dict(item) for item in value["heldout"]) if value["heldout"] is not None else None,
            LadderPoints.from_dict(value["ladder_points"]) if value["ladder_points"] is not None else None,
        )

    def __eq__(self, other: object) -> bool:
        if type(other) is not EmergeOutcome:
            return NotImplemented
        return self.to_json() == other.to_json()


def emerge_concept(
    source: GroundingSource,
    target: str,
    variable_prefix: str = "m",
    base_graph: "CausalIR | None" = None,
) -> EmergeOutcome:
    """固定抽取程序：消费流 -> 产出可喂 run_concept_loop 的六元组。

    冻结协议（docs/0054 §2/§3；docs/0058 §3 修正扩展）：
    - 流分提议段（n_prop=2）与留出段（n_hold=3，hold_seed=0 轮转）；
    - 有穷假设空间 H 按固定顺序枚举，取首个提议段全解释的假设，
      再以留出段独立验证；任一段失败 -> 显式 no_emergent_candidate；
    - 输出（新变量名、候选、E_prop/E_hold、LadderPoints）仅由流内容决定；
    - ladder 查询点取自流中实际出现的观测/行动值（冻结规则）；
    - base_graph=None 走 fresh G0 路径（与 0054 逐字节一致）；
      base_graph 给定时走修正路径：候选/证据/阶梯仍仅由流决定，
      物化落点改为在 base_graph 上单点新增＋单目标改写（docs/0058），
      旧接地变量保留不删除；词汇冲突显式拒绝，不静默重装。
    """
    _validate_name(target, "emerge_concept.target")
    _validate_name(variable_prefix, "emerge_concept.variable_prefix")
    stream = source(_N_PROP, _N_HOLD, _HOLD_SEED)
    if not stream:
        raise ValueError("样本流提议段为空: 无候选、无图改动")
    if len(stream) < _N_PROP + 1:
        raise ValueError(
            f"样本流长度不足: 需要提议 {_N_PROP} 条＋至少 1 条留出，"
            f"实际 {len(stream)} 条"
        )
    for sample in stream:
        if type(sample) is not GroundingSample:
            raise TypeError("流元素必须是 GroundingSample")

    proposal = stream[:_N_PROP]
    heldout = stream[_N_PROP:]
    for sample in proposal + heldout:
        if target not in sample.expected:
            raise ValueError(f"流样本缺少目标期望值 {target!r}")

    # 感知/行动变量集（跨样本交集），驱动变量 x 为其交集的有序最小元素。
    observed: set[str] | None = None
    for sample in stream:
        keys = set(sample.observations) | set(sample.actions)
        observed = keys if observed is None else (observed & keys)
    if not observed:
        raise ValueError("流样本无跨样本一致的感知/行动变量")
    driver = min(observed)
    for sample in stream:
        if driver not in sample.observations or driver not in sample.actions:
            raise ValueError(f"流样本缺少驱动变量 {driver!r} 的观测或行动值")
    if base_graph is not None:
        if type(base_graph) is not CausalIR:
            raise TypeError("base_graph 必须是 CausalIR 或 None")
        if driver not in base_graph:
            raise ValueError(f"base_graph 缺少驱动变量节点 {driver!r}")
        if target not in base_graph:
            raise ValueError(f"base_graph 缺少目标变量节点 {target!r}")

    # 有穷假设空间（冻结顺序）：mul(x,x) -> mul(mul(x,x),x)。
    x = Var(driver)
    hypotheses: tuple[Expr, str, int] = (
        (Op("mul", (x, x)), f"{variable_prefix}2", 2),
        (Op("mul", (Op("mul", (x, x)), x)), f"{variable_prefix}3", 3),
    )

    selected = None
    for definition, new_variable, order in hypotheses:
        if _hypothesis_variables(definition) != {driver}:
            continue
        if all(
            _eval_hypothesis(definition, sample.observations[driver])
            == sample.expected[target]
            for sample in proposal
        ):
            selected = (definition, new_variable, order)
            break
    if selected is None:
        return EmergeOutcome(
            "no_emergent_candidate", None, None, None, None, None, None
        )
    definition, new_variable, _order = selected
    if base_graph is not None and new_variable in base_graph:
        raise ValueError(
            f"词汇冲突: 接地变量 {new_variable!r} 已在 base_graph 中，"
            "拒绝在同一信念图上重装既有概念（世界回摆需显式新前缀）"
        )
    heldout_supported = all(
        _eval_hypothesis(definition, sample.observations[driver])
        == sample.expected[target]
        for sample in heldout
    )
    if not heldout_supported:
        return EmergeOutcome(
            "no_emergent_candidate", None, None, None, None, None, None
        )

    # 证据构造：eid 由流内容派生（段序号＋流读数，区分提议/留出段与世界）。
    proposal_evidence = tuple(
        Evidence(
            f"p{index}_{sample.observations[driver]}_{sample.expected[target]}",
            "counterexample",
            dict(sample.observations),
            dict(sample.expected),
        )
        for index, sample in enumerate(proposal, start=1)
    )
    heldout_evidence = tuple(
        Evidence(
            f"h{index}_{sample.observations[driver]}_{sample.expected[target]}",
            "counterexample",
            dict(sample.observations),
            dict(sample.expected),
        )
        for index, sample in enumerate(heldout, start=1)
    )

    # 信念图：fresh 路径为初始错误信念 G0（target=driver，0054 口径）；
    # 修正路径为 base_graph 的防御性快照（docs/0058 §3.1）。
    if base_graph is None:
        original = CausalIR((
            Node(driver, "variable", (), Lit(0)),
            Node(target, "variable", (driver,), Var(driver)),
        ))
    else:
        original = CausalIR.from_dict(base_graph.to_dict())
    # 物化：fresh 路径新增 new_variable 节点并改写 target；
    # 修正路径在 base_graph 上同样单点新增＋单目标改写，
    # 旧接地变量（如 m2）原样保留，不删除（docs/0058 §2 替换语义）。
    if base_graph is None:
        materialized = CausalIR((
            Node(driver, "variable", (), Lit(0)),
            Node(new_variable, "variable", (driver,), definition),
            Node(target, "variable", (new_variable,), Var(new_variable)),
        ))
    else:
        kept = tuple(node for node in base_graph.nodes if node.nid != target)
        materialized = CausalIR(kept + (
            Node(new_variable, "variable", (driver,), definition),
            Node(target, "variable", (new_variable,), Var(new_variable)),
        ))
    candidate = ConceptCandidate(
        f"c_{new_variable}", new_variable, definition,
        target, Var(new_variable),
    )

    # ladder 查询点（冻结规则，全部取自流值）：
    # l1 取提议段最大观测 x；l2 取留出段首个行动值 x；
    # l3 factual 取提议段最小观测 x、actions 取留出段最大行动值 x。
    prop_obs = [sample.observations[driver] for sample in proposal]
    hold_actions = [sample.actions[driver] for sample in heldout]
    l1_x = max(prop_obs)
    l2_x = heldout[0].actions[driver]
    l3_factual_x = min(prop_obs)
    l3_actions_x = max(hold_actions)
    eval_fn = lambda value: _eval_hypothesis(definition, value)  # noqa: E731
    ladder_points = LadderPoints(
        {driver: l1_x},
        {driver: l2_x},
        {driver: l3_factual_x},
        {driver: l3_actions_x},
        eval_fn(l1_x),
        eval_fn(l2_x),
        eval_fn(l3_actions_x),
    )
    return EmergeOutcome(
        "emerged",
        original,
        candidate,
        materialized,
        proposal_evidence,
        heldout_evidence,
        ladder_points,
    )


__all__ = [
    "EmergeOutcome",
    "GroundingSample",
    "GroundingSource",
    "emerge_concept",
]
