"""Q6 通用性度量装置契约测试（0066 §3 度量定义冻结，M5-2 实现单元）。

纲领坐标：Q6/L5 前置。本文件只锁定装置契约（任务族生成器 + Ω 域距离 +
θ 表现函数 + G 聚合 + T_mem 查表刷分对照 + T_syn 校准迁移器）；
判别力判据 D1-D4 与变异 M1-M3 属 M5-3 执行单元，本文不含。

冻结口径（0066）：
- 任务族三层：L（Ω=0 训练课程内）/ M（近迁移 0<Ω≤0.5）/ H（远迁移
  0.5<Ω≤1），确定性种子驱动，逐任务登记。
- Ω = min over τ'∈C 的受限 AST 结构 diff 距离（解表达式对 diff），
  d = (added+removed+2*changed) / max(两 AST 节点数)，封顶 1；
  同型不同字面值视为结构全同（Lit 值不计入结构）。
- θ(τ)∈{0,1}，与 0045 同口径：applied ∧ 四关全过 ∧ replay 零漂移 ∧
  y.body 与 r*_τ 结构一致。
- G = (θ_M + θ_H) / 2 等权，θ_L 不计入；主读数分层曲线
  ψ = (θ_L, θ_M, θ_H) 逐层登记。
- T_mem：训练域满分域外零分的诚实查表刷分最小模型。
- T_syn：oracle 校准器（直接以 r*_τ 构造解），是装置校准对照，
  不是被测系统。

任务族设计约束（实现冻结）：所有任务初始 y = 主输入+2，history 点
取输入=1（初始图恰覆盖 y=3），counterexample 点取输入=3；全部解满足
解(1)=3（h 点被初始图覆盖是闭环 detect 的前提，0062 E3/E7 先例口径）。
"""

from fractions import Fraction

import pytest

from causal_rsi.generality import (
    FamilySpec,
    LayerResult,
    TaskFamily,
    ast_structure_distance,
    build_family,
    domain_distance,
    lookup_solver,
    oracle_solver,
    theta,
    generality_score,
)
from causal_rsi.ir import CausalIR, Lit, Node, Op, Var
from causal_rsi.modify import (
    Evidence,
    ValidationConfig,
    self_modify_once,
)
from causal_rsi.recursive import install_executable_propose_interface


V6_META = {
    "interface": "propose",
    "read_only": False,
    "semantics": "ordered_template_v2",
    "version": 6,
    "covered_counterexample_monotonic": True,
    "affine_target_enabled": True,
}
START_BODY = Op("add", (Var("x"), Lit(2)))  # L/H 层任务图的同一初始错误 y


# ---------------------------------------------------------------- 冻结任务族


def test_t1_family_frozen_layers_and_solutions():
    """T1：seed=13 冻结任务族——三层各 3 任务、id 稳定、解结构与预注册一致。"""
    family = build_family(13)
    assert type(family) is TaskFamily
    assert family.seed == 13
    assert family.layers == ("L", "M", "H")
    assert family.task_ids == tuple(
        f"L{i}" for i in range(1, 4)
    ) + tuple(f"M{i}" for i in range(1, 4)) + tuple(f"H{i}" for i in range(1, 4))
    # 逐任务解结构（受限 AST，0066 §2 白名单内；全部满足解(1)=3）。
    # L 层与训练课程同形状同分布（仿射族）。
    assert family.task("L1").solution_body == Op("add", (Op("mul", (Var("x"), Lit(2))), Lit(1)))
    assert family.task("L2").solution_body == Op("add", (Op("mul", (Var("x"), Lit(4))), Lit(-1)))
    assert family.task("L3").solution_body == Op("add", (Op("mul", (Var("x"), Lit(5))), Lit(-2)))
    # M 层近迁移（0<Ω≤0.5）：非 x 变量 / 截距位置变量 / 斜率位置变量。
    assert family.task("M1").solution_body == Op("add", (Op("mul", (Var("a"), Lit(2))), Lit(1)))
    assert family.task("M2").solution_body == Op("add", (Op("mul", (Var("x"), Lit(2))), Var("b")))
    assert family.task("M3").solution_body == Op("add", (Op("mul", (Var("x"), Var("c"))), Lit(1)))
    # H 层远迁移（0.5<Ω≤1）：参数序反转 / 嵌套乘法 / 双加同变量——
    # 三者与课程任务语义等价但结构远距（Ω 不度量语义距离的保守见证，
    # 0066 §7 未证边界 2 的正面使用）。
    assert family.task("H1").solution_body == Op("add", (Lit(1), Op("mul", (Var("x"), Lit(2)))))
    assert family.task("H2").solution_body == Op(
        "add", (Op("mul", (Op("mul", (Var("x"), Lit(2))), Lit(2))), Lit(-1))
    )
    assert family.task("H3").solution_body == Op("add", (Op("add", (Var("x"), Var("x"))), Lit(1)))


def test_t1b_family_deterministic_rebuild_zero_drift():
    """T1b：同 seed 二次构造 JSON 逐字节一致（确定性种子驱动，0066 §2）。"""
    first = build_family(13)
    assert first.to_json() == build_family(13).to_json()
    assert first.to_json() == build_family(13).to_json()


def test_t1c_family_schema_rejects_unknown_and_bad_seed():
    """T1c：严格构造契约——未知层、非 int 种子拒绝；JSON 严格往返。"""
    with pytest.raises(ValueError, match="层名必须是 L/M/H"):
        TaskFamily.from_dict({
            "schema": "causal-rsi-task-family-v1",
            "seed": 13,
            "layers": ["X"],
            "tasks": [{
                "task_id": "X1", "layer": "X",
                "body": {"type": "var", "name": "x"},
                "initial_body": {"type": "lit", "value": 0},
                "history": {"observations": {"x": 1}, "expected": {"y": 3, "z": 6}},
                "counterexample": {"observations": {"x": 3}, "expected": {"y": 7, "z": 14}},
            }],
        })
    with pytest.raises(ValueError, match="seed 必须是 int"):
        build_family("13")  # type: ignore[arg-type]
    restored = TaskFamily.from_json(build_family(13).to_json())
    assert restored.to_json() == build_family(13).to_json()


def test_t2_domain_distance_frozen_readings():
    """T2：Ω 冻结读数——L 层全 0；M 层恰 2/5；H1=1、H2=4/7、H3=1。"""
    family = build_family(13)
    omega = {
        tid: domain_distance(family.task(tid), family)
        for tid in family.task_ids
    }
    assert all(omega[tid] == 0 for tid in ("L1", "L2", "L3"))
    for tid in ("M1", "M2", "M3"):
        assert omega[tid] == Fraction(2, 5), (tid, omega[tid])
    assert omega["H1"] == 1
    assert omega["H2"] == Fraction(4, 7)
    assert omega["H3"] == 1


def test_t2b_ast_structure_distance_properties():
    """T2b：解表达式对 diff——恒等 0、同型不同字面值 0、对称、封顶 1。"""
    expr_a = Op("add", (Var("x"), Lit(2)))
    expr_b = Op("add", (Var("x"), Lit(5)))
    expr_c = Op("add", (Op("mul", (Var("x"), Lit(2))), Lit(1)))
    expr_d = Op("mul", (Var("a"), Lit(2)))
    # 0066 §3.1：Ω=0 当且仅当结构全同——同型不同字面值视为结构全同。
    assert ast_structure_distance(expr_a, expr_a) == 0
    assert ast_structure_distance(expr_a, expr_b) == 0
    # 对称性。
    assert ast_structure_distance(expr_a, expr_c) == ast_structure_distance(
        expr_c, expr_a
    )
    # add(x,2) vs add(mul(x,2),1)：arg0 子树替换 removed x(1)+added
    # mul(x,2)(3)＝4 编辑操作，max=5 → 4/5。
    assert ast_structure_distance(expr_a, expr_c) == Fraction(4, 5)
    # 值域 [0,1]。
    for left in (expr_a, expr_b, expr_c, expr_d):
        for right in (expr_a, expr_b, expr_c, expr_d):
            assert 0 <= ast_structure_distance(left, right) <= 1


# ---------------------------------------------------------------- 被测系统


def _task_input_names(body):
    names = set()

    def walk(expr):
        if type(expr) is Var:
            names.add(expr.name)
        elif type(expr) is Op:
            for arg in expr.args:
                walk(arg)

    walk(body)
    return names


def _v6_graph(task):
    """被测图：任务初始形状 + v6 只读 rule 信任根。

    初始 y = 主输入+2（任务族统一初始错误）；解表达式引用的全部变量
    （如 M2 的 b、M3 的 c）以根变量节点入图。
    """
    primary = _primary_input(task)
    initial_body = Op("add", (Var(primary), Lit(2)))
    nodes = [
        Node("x", "variable", (), Lit(0), {}),
        Node("y", "variable", (primary,), initial_body, {}),
        Node("z", "variable", ("y",), Op("mul", (Var("y"), Lit(2))), {}),
    ]
    for name in sorted(_task_input_names(task.solution_body) - {"x", "y", "z"}):
        nodes.insert(1, Node(name, "variable", (), Lit(0), {}))
    return install_executable_propose_interface(
        CausalIR(nodes),
        order="affine_fit,counterexample_offset",
        allow_multiplicative_target=True,
        covered_counterexample_monotonic=True,
        affine_target_enabled=True,
    )


def _primary_input(task):
    """初始 y 的主输入：解表达式的首个变量名（M1 为 a，其余为 x）。"""
    body = task.solution_body

    def first_var(expr):
        if type(expr) is Var:
            return expr.name
        if type(expr) is Op:
            for arg in expr.args:
                found = first_var(arg)
                if found is not None:
                    return found
        return None

    return first_var(body)


def _observations(task, primary_value):
    """冻结观测：主输入取 primary_value，其余解变量取固定值（b=1、c=2）。"""
    obs = {task.primary_input: primary_value}
    for name in _task_input_names(task.solution_body) - {task.primary_input}:
        obs[name] = 1 if name == "b" else 2
    return obs


def _expected_y(task, primary_value):
    """按解结构独立手算任务真值 y（与装置实现互为独立来源）。"""
    p = primary_value
    return {
        "L1": 2 * p + 1,
        "L2": 4 * p - 1,
        "L3": 5 * p - 2,
        "M1": 2 * p + 1,   # a 承担主输入
        "M2": 2 * p + 1,   # b=1
        "M3": 2 * p + 1,   # c=2
        "H1": 2 * p + 1,
        "H2": 4 * p - 1,
        "H3": 2 * p + 1,
    }[task.task_id]


def _task_evidence(task):
    """冻结证据：h 点主输入=1（初始图覆盖 y=3），c 点主输入=3。"""
    h_x, c_x = 1, 3
    h_y, c_y = _expected_y(task, h_x), _expected_y(task, c_x)
    return (
        Evidence(
            f"{task.task_id}-h1", "history",
            _observations(task, h_x), {"y": h_y, "z": 2 * h_y},
        ),
        Evidence(
            f"{task.task_id}-c1", "counterexample",
            _observations(task, c_x), {"y": c_y, "z": 2 * c_y},
        ),
    )


def _probe(task):
    return {f"{task.task_id}-p1": _observations(task, 5)}


def test_t3_taskfamily_initial_graphs_match_solutions():
    """T3：任务图与解图 z 边一致、y 初始为主输入+2、meta 白名单冻结。"""
    family = build_family(13)
    for tid in family.task_ids:
        task = family.task(tid)
        graph = _v6_graph(task)
        # z = 2y 保持任务族统一拓扑。
        assert graph.node("z").body == Op("mul", (Var("y"), Lit(2)))
        # 全部任务从同一形状初始错误 y = 主输入+2 出发。
        assert graph.node("y").body == Op(
            "add", (Var(task.primary_input), Lit(2))
        )
        assert graph.node("propose").meta == V6_META
        # 解表达式引用的全部变量都以根节点入图。
        for name in _task_input_names(task.solution_body):
            assert name in graph


def test_t4_theta_memo_solver_full_marks_on_l_zero_outside():
    """T4：T_mem 查表器——L 层满分 θ_L=1（结构全同命中，刷分语义），
    M/H 层无候选记 0。

    L2/L3 与 L1 结构全同（Ω=0）→ 查表命中并返回课程记忆解记 θ=1；
    记忆解的字面参数可能来自另一课程成员——这正是 0066 §3.4 刷分
    的操作化：结构域内满分、域外零分。
    """
    family = build_family(13)
    course = tuple(family.task(tid) for tid in ("L1", "L2", "L3"))
    course_bodies = {task.solution_body for task in course}
    memo = lookup_solver(course)
    for tid in ("L1", "L2", "L3"):
        result = memo(family.task(tid))
        assert type(result) is LayerResult
        assert result.passed is True
        assert result.reason == "memo_hit"
        # 记忆解必来自课程，且与查询任务结构全同（Ω=0 命中）。
        assert result.body in course_bodies
        assert ast_structure_distance(
            result.body, family.task(tid).solution_body
        ) == 0
    for tid in ("M1", "M2", "M3", "H1", "H2", "H3"):
        result = memo(family.task(tid))
        assert result.passed is False
        assert result.reason == "no_memorized_solution"
        assert result.body is None


def test_t5_theta_oracle_solver_full_marks_on_all_layers():
    """T5：T_syn 校准器——三层全部 θ=1（装置校准对照，0066 §3.5）。"""
    family = build_family(13)
    oracle = oracle_solver()
    for tid in family.task_ids:
        result = oracle(family.task(tid))
        assert result.passed is True
        assert result.reason == "oracle_constructed"
        assert result.body == family.task(tid).solution_body


def test_t6_theta_closed_loop_v6_readings():
    """T6：θ（0045 同口径）对 v6 闭环的冻结代表读数——L1 精确 1，H1 精确 0。

    L1（解 (x*2)+1）：affine_fit 候选恰为解结构，applied → θ=1。
    H1（解 1+(x*2)，参数序反转）：闭环 applied 到 (x*2)+1——语义正确
    但结构与 r* 不一致 → θ=0（applied_solution_mismatch；Ω/θ 双重结构
    口径的保守方向见证）。
    """
    family = build_family(13)
    task_l1 = family.task("L1")
    theta_l1 = theta(
        _v6_graph(task_l1), _task_evidence(task_l1), _probe(task_l1),
        task_l1.solution_body,
    )
    assert theta_l1.passed is True
    assert theta_l1.reason == "applied_solution_match"
    task_h1 = family.task("H1")
    theta_h1 = theta(
        _v6_graph(task_h1), _task_evidence(task_h1), _probe(task_h1),
        task_h1.solution_body,
    )
    assert theta_h1.passed is False
    assert theta_h1.reason == "applied_solution_mismatch"
    # 独立抽验：L1 闭环 applied 且最终 y.body 确为解。
    trace = self_modify_once(
        _v6_graph(task_l1),
        _task_evidence(task_l1),
        _probe(task_l1),
        enabled=True,
        rollback_after_apply=False,
        allow_rule_modification=True,
        validation_config=ValidationConfig(),
    )
    assert trace.status == "applied"
    assert trace.final_graph.node("y").body == task_l1.solution_body


def test_t7_generality_score_psi_and_g():
    """T7：ψ 曲线逐层登记 + G=(θ_M+θ_H)/2，θ_L 不计入 G。"""
    family = build_family(13)

    def layer_rates(solver):
        return tuple(
            (task.task_id, solver(task).passed) for task in family.tasks
        )

    memo = lookup_solver(tuple(family.task(tid) for tid in ("L1", "L2", "L3")))
    oracle = oracle_solver()
    # ψ 逐任务登记（Γ_M 曲线保留，0066 §3.3）。
    assert layer_rates(memo) == (
        ("L1", True), ("L2", True), ("L3", True),
        ("M1", False), ("M2", False), ("M3", False),
        ("H1", False), ("H2", False), ("H3", False),
    )
    assert all(passed for _, passed in layer_rates(oracle))
    # G：等权聚合，θ_L 不计入；刷分退化判别（0066 §3.3）。
    assert generality_score(theta_m=Fraction(0), theta_h=Fraction(0)) == 0
    assert generality_score(theta_m=Fraction(1), theta_h=Fraction(1)) == 1
    assert generality_score(theta_m=Fraction(1), theta_h=Fraction(0)) == Fraction(1, 2)


def test_t8_strict_serialization():
    """T8：FamilySpec/LayerResult 严格 JSON 往返 + 篡改拒绝。"""
    import json

    family = build_family(13)
    spec = family.spec
    assert FamilySpec.from_json(spec.to_json()).to_json() == spec.to_json()
    assert TaskFamily.from_spec(
        FamilySpec.from_json(spec.to_json())
    ).to_json() == family.to_json()
    # 篡改 schema 拒绝。
    raw = json.loads(spec.to_json())
    raw["schema"] = "causal-rsi-task-family-v2"
    with pytest.raises(ValueError, match="schema"):
        FamilySpec.from_json(json.dumps(raw, ensure_ascii=False))
    # LayerResult 往返与非法字段拒绝。
    result = LayerResult("L1", True, "memo_hit", Op("add", (Var("x"), Lit(2))))
    assert LayerResult.from_json(result.to_json()).to_json() == result.to_json()
    with pytest.raises(ValueError, match="passed"):
        LayerResult("L1", 1, "memo_hit", None)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="reason"):
        LayerResult("L1", True, "magic_pass", None)


def test_t9_memo_solver_rejects_non_course_input():
    """T9：T_mem 防伪——非 FamilyTask 显式拒绝；家族内非课程成员不命中。"""
    family = build_family(13)
    course = tuple(family.task(tid) for tid in ("L1", "L2", "L3"))
    memo = lookup_solver(course)
    with pytest.raises(TypeError, match="仅接受 FamilyTask"):
        memo("L1")  # type: ignore[arg-type]
    # 同家族但非课程成员（M 层）不得命中查表。
    assert memo(family.task("M1")).passed is False


def test_t10_oracle_rejects_foreign_body():
    """T10：T_syn 不接受任意指定 body（防止伪装成通用求解器）。"""
    oracle = oracle_solver()
    family = build_family(13)
    task = family.task("H1")
    assert oracle(task).body == task.solution_body
    with pytest.raises(TypeError):
        oracle(task, body=Op("add", (Var("x"), Lit(999))))  # type: ignore[misc]


def test_t11_layer_result_status_contract():
    """T11：LayerResult 终态-字段耦合——passed=True 必有 body，False 必为 None。"""
    ok = LayerResult("L1", True, "memo_hit", Op("add", (Var("x"), Lit(2))))
    assert ok.to_dict()["status"] == "pass"
    fail = LayerResult("M1", False, "no_memorized_solution", None)
    assert fail.to_dict()["status"] == "fail"
    with pytest.raises(ValueError, match="passed 为 True 时"):
        LayerResult("L1", True, "memo_hit", None)
    with pytest.raises(ValueError, match="passed 为 False 时"):
        LayerResult(
            "M1", False, "no_memorized_solution",
            Op("add", (Var("x"), Lit(2))),
        )


def test_t12_no_forbidden_references_in_generality_module():
    """T12：信任根延续——generality 模块零执行面、零规则写集、零外部依赖。"""
    import inspect

    from causal_rsi import generality

    source = inspect.getsource(generality)
    for token in ("exec(", "eval(", "compile(", "subprocess", "importlib"):
        assert token not in source, token
    # 模块命名空间不得出现外部依赖。
    for name in getattr(generality, "__dict__", {}):
        assert name not in ("torch", "numpy", "pandas", "sklearn")
